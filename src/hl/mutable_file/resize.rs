use std::io::{Read, Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::chunk_grid::{chunk_skips_filters, DONT_FILTER_PARTIAL_BOUND_CHUNKS};
use crate::format::fixed_array::FixedArrayElement;
use crate::format::messages::data_layout::{ChunkIndexType, LayoutClass};
use crate::format::object_header::{
    self, HDR_ATTR_STORE_PHASE_CHANGE, HDR_CHUNK0_SIZE_MASK, HDR_STORE_TIMES, HDR_V2_KNOWN_FLAGS,
};

use super::chunk_btree_v1::NewBTreeV1ChunkIndex;
use super::chunk_btree_v2::NewBTreeV2ChunkIndex;
use super::chunk_extensible_array::NewExtensibleArrayChunkIndex;
use super::chunk_fill::{ResizeChunkFill, ALLOC_TIME_EARLY};
use super::chunk_implicit::{resize_chunk_counts, visit_new_chunks, NewIndexChunks};
use super::MutableFile;

pub(super) struct ObjectHeaderMessageLocation {
    pub(super) msg_data_offset: u64,
    pub(super) msg_data_len: usize,
    pub(super) v2_checksum: Option<(u64, usize)>,
}

struct ResizedEdgeChunk {
    offset: Vec<u64>,
    filter_mask: u32,
    addr: u64,
    size: u64,
    was_unfiltered: bool,
    scrub: bool,
}

struct EarlyChunkAllocation {
    old_counts: Vec<u64>,
    new_counts: Vec<u64>,
    chunk: Vec<u8>,
    chunk_shape: Vec<usize>,
    element_size: usize,
    heap_fill: Option<ResizeChunkFill>,
    new_index: Option<NewChunkIndex>,
}

enum NewChunkIndex {
    BTreeV1(NewBTreeV1ChunkIndex),
    BTreeV2(NewBTreeV2ChunkIndex),
    ExtensibleArray(NewExtensibleArrayChunkIndex),
}

impl MutableFile {
    /// Resize a chunked dataset to new dimensions.
    ///
    /// The new dimensions must not exceed the dataset's maximum dimensions.
    /// Shrinking discards data outside the new extent. The dataset's fill
    /// policy applies to newly visible regions without stored chunk values.
    ///
    /// A resize that fails part-way, for instance because the file's address
    /// range runs out while allocating chunks early, leaves the file as it
    /// was. (libhdf5 keeps whatever it had written.)
    pub fn resize_dataset(&mut self, path: &str, new_dims: &[u64]) -> Result<()> {
        self.with_rollback(|file| file.resize_dataset_steps(path, new_dims))
    }

    fn resize_dataset_steps(&mut self, path: &str, new_dims: &[u64]) -> Result<()> {
        let ds = self.local_dataset(path)?;
        let info = ds.info()?;

        if info.layout.layout_class != LayoutClass::Chunked {
            return Err(Error::InvalidFormat(
                "can only resize chunked datasets".into(),
            ));
        }

        if new_dims.len() != info.dataspace.dims.len() {
            return Err(Error::InvalidFormat(format!(
                "dimension count mismatch: dataset has {} dims, new shape has {}",
                info.dataspace.dims.len(),
                new_dims.len()
            )));
        }

        if let Some(ref max_dims) = info.dataspace.max_dims {
            for (i, (&new_d, &max_d)) in new_dims.iter().zip(max_dims.iter()).enumerate() {
                if max_d != u64::MAX && new_d > max_d {
                    return Err(Error::InvalidFormat(format!(
                        "dimension {i}: new size {new_d} exceeds max {max_d}"
                    )));
                }
            }
        }
        let index_type = info.layout.chunk_index_type;
        let chunk_dims = Self::chunk_data_dims(&info)?;
        if chunk_dims.contains(&0) {
            return Err(Error::InvalidFormat("zero chunk dimension".into()));
        }
        if index_type == Some(ChunkIndexType::SingleChunk)
            && new_dims
                .iter()
                .zip(chunk_dims)
                .any(|(new, chunk)| new > chunk)
        {
            return Err(Error::InvalidFormat(
                "new extent exceeds the single-chunk layout's capacity".into(),
            ));
        }

        let ds_addr = ds.addr();
        let location = self.find_message_in_oh(ds_addr, object_header::MSG_DATASPACE)?;
        let mut new_space = info.dataspace.clone();
        new_space.dims = new_dims.to_vec();
        let mut new_ds_bytes = Vec::new();
        new_space.encode_into_with_existing_size(
            &mut new_ds_bytes,
            self.superblock.sizeof_size,
            location.msg_data_len,
        )?;
        let matches_v1_padding = location.v2_checksum.is_none()
            && new_ds_bytes.len().next_multiple_of(8) == location.msg_data_len;
        if new_ds_bytes.len() != location.msg_data_len && !matches_v1_padding {
            return Err(Error::InvalidFormat(format!(
                "dataspace message size changed ({} -> {}); in-place resize not possible",
                location.msg_data_len,
                new_ds_bytes.len()
            )));
        }

        let shrinks = new_dims
            .iter()
            .zip(&info.dataspace.dims)
            .any(|(&new_dim, &old_dim)| new_dim < old_dim);
        let changes_fixed_grid = index_type == Some(ChunkIndexType::FixedArray)
            && info.dataspace.max_dims.is_none()
            && chunk_dims.len() > 1
            && new_dims
                .iter()
                .zip(&info.dataspace.dims)
                .zip(chunk_dims)
                .any(|((&new, &old), &chunk)| new.div_ceil(chunk) != old.div_ceil(chunk));
        let early_allocation = if changes_fixed_grid {
            None
        } else {
            self.prepare_early_chunk_allocation(ds_addr, &info, new_dims, chunk_dims)?
        };
        if changes_fixed_grid {
            let index_addr = info.layout.chunk_index_addr.ok_or_else(|| {
                Error::InvalidFormat("fixed-array dataset missing chunk index address".into())
            })?;
            if !crate::io::reader::is_undef_addr(index_addr) {
                self.rewrite_resized_edge_chunks(path, &ds, &info, new_dims, chunk_dims)?;
            }
            self.rebuild_fixed_array_for_resize(ds_addr, index_addr, &info, new_dims, chunk_dims)?;
            self.finish_chunk_resize()?;
        } else if index_type == Some(ChunkIndexType::Implicit) && new_dims != info.dataspace.dims {
            self.resize_implicit_chunks(&ds, &info, new_dims)?;
        } else if index_type == Some(ChunkIndexType::SingleChunk) && new_dims != info.dataspace.dims
        {
            if self.resize_single_chunk(ds_addr, &info, new_dims)? {
                self.finish_chunk_resize()?;
            }
        } else if shrinks {
            self.discard_chunks_outside_extent(path, &ds, &info, new_dims)?;
        } else if matches!(
            index_type,
            Some(
                ChunkIndexType::BTreeV2
                    | ChunkIndexType::FixedArray
                    | ChunkIndexType::ExtensibleArray
            )
        ) && info
            .layout
            .chunk_index_addr
            .is_some_and(|addr| !crate::io::reader::is_undef_addr(addr))
        {
            self.rewrite_resized_edge_chunks(path, &ds, &info, new_dims, chunk_dims)?;
        }

        if let Some(allocation) = early_allocation {
            self.allocate_early_indexed_chunks(ds_addr, &info, new_dims, chunk_dims, allocation)?;
        }

        let msg_data_offset = self.physical_addr(location.msg_data_offset, "dataspace message")?;
        self.write_handle.seek(SeekFrom::Start(msg_data_offset))?;
        self.write_handle.write_all(&new_ds_bytes)?;
        if let Some((oh_start, oh_check_len)) = location.v2_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        self.write_handle.flush()?;
        self.reopen_reader()?;

        Ok(())
    }

    fn prepare_early_chunk_allocation(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
    ) -> Result<Option<EarlyChunkAllocation>> {
        if !info
            .fill_value
            .as_ref()
            .is_some_and(|fill| fill.alloc_time == ALLOC_TIME_EARLY)
        {
            return Ok(None);
        }
        let fixed_array = info.layout.chunk_index_type == Some(ChunkIndexType::FixedArray);
        let index_addr = info
            .layout
            .chunk_index_addr
            .filter(|&addr| !crate::io::reader::is_undef_addr(addr));
        let index_type = info
            .layout
            .chunk_index_type
            .or_else(|| (info.layout.version <= 3).then_some(ChunkIndexType::BTreeV1));
        let supports_index = matches!(
            index_type,
            Some(
                ChunkIndexType::BTreeV1 | ChunkIndexType::BTreeV2 | ChunkIndexType::ExtensibleArray
            )
        );
        let needs_index = index_addr.is_none() && info.dataspace.dims.contains(&0);
        if !(fixed_array && info.dataspace.max_dims.is_some()
            || supports_index && (index_addr.is_some() || needs_index))
        {
            return Ok(None);
        }

        let old_counts = resize_chunk_counts(&info.dataspace.dims, chunk_dims);
        let new_counts = resize_chunk_counts(new_dims, chunk_dims);
        let Some(growing_axis) = old_counts
            .iter()
            .zip(&new_counts)
            .position(|(old, new)| old < new)
        else {
            return Ok(None);
        };
        if new_counts.contains(&0) {
            return Ok(None);
        }
        let new_index = if needs_index {
            match index_type {
                Some(ChunkIndexType::BTreeV1) => Some(NewChunkIndex::BTreeV1(
                    self.prepare_new_btree_v1_chunk_index(
                        dataset_addr,
                        info,
                        chunk_dims,
                        &new_counts,
                    )?,
                )),
                Some(ChunkIndexType::BTreeV2) => Some(NewChunkIndex::BTreeV2(
                    self.prepare_new_btree_v2_chunk_index(
                        dataset_addr,
                        info,
                        chunk_dims,
                        &new_counts,
                    )?,
                )),
                Some(ChunkIndexType::ExtensibleArray) => Some(NewChunkIndex::ExtensibleArray(
                    self.prepare_new_extensible_array_chunk_index(
                        dataset_addr,
                        info,
                        chunk_dims,
                        &new_counts,
                    )?,
                )),
                _ => None,
            }
        } else {
            None
        };

        let pipeline = info
            .filter_pipeline
            .as_ref()
            .filter(|p| !p.filters.is_empty());
        if let Some(pipeline) = pipeline {
            let skip_partial =
                info.layout.chunk_flags.unwrap_or(0) & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0;
            let full_counts = new_dims
                .iter()
                .zip(chunk_dims)
                .map(|(&dim, &chunk)| dim / chunk);
            if !skip_partial
                || full_counts.clone().all(|count| count > 0)
                    && full_counts.zip(&old_counts).any(|(new, &old)| new > old)
            {
                Self::validate_chunk_write_filters(pipeline)?;
            }
        }
        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero datatype size".into()));
        }
        let chunk_len = Self::expected_chunk_len(chunk_dims, element_size)?;
        if let Some(index_addr) = index_addr.filter(|_| !fixed_array) {
            if info.layout.version <= 3 {
                self.validate_btree_v1_chunk_mutation(index_addr)?;
            } else if info.layout.chunk_index_type == Some(ChunkIndexType::ExtensibleArray) {
                // Each element's geometry is checked with the growth below.
                let mut first_chunk = vec![0; chunk_dims.len()];
                first_chunk[growing_axis] = old_counts[growing_axis]
                    .checked_mul(chunk_dims[growing_axis])
                    .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
                self.validate_extensible_array_chunk_write(
                    index_addr,
                    info,
                    &first_chunk,
                    chunk_dims,
                    chunk_len,
                )?;
            } else {
                self.validate_btree_v2_chunk_index(index_addr, info, chunk_dims.len(), chunk_len)?;
            }
        }
        let mut chunk = Vec::new();
        chunk.try_reserve_exact(chunk_len).map_err(|err| {
            Error::InvalidFormat(format!("early chunk allocation buffer failed: {err}"))
        })?;
        chunk.resize(chunk_len, 0);
        let chunk_shape = chunk_dims
            .iter()
            .map(|&dim| Self::u64_to_usize(dim, "chunk dimension"))
            .collect::<Result<Vec<_>>>()?;
        let heap_fill = match self.prepare_early_storage_fill(info, element_size)? {
            Some(ResizeChunkFill::Fixed(value)) => {
                for element in chunk.chunks_exact_mut(element_size) {
                    element.copy_from_slice(&value);
                }
                None
            }
            heap_fill => heap_fill,
        };
        if let Some(index_addr) = index_addr.filter(|_| {
            info.layout.version > 3
                && info.layout.chunk_index_type == Some(ChunkIndexType::ExtensibleArray)
        }) {
            // The chunks go into the existing array one by one, so check up
            // front that all of them and the blocks they need fit.
            let mut growth = self.extensible_array_growth(index_addr, info, chunk_dims)?;
            let mut probe = chunk.clone();
            let empty_chunk = vec![0; chunk_shape.len()];
            // Per variant (filtered or not): fill-heap bytes without their
            // alignment padding, if any, and the stored chunk size.
            let mut sizes = [None; 2];
            visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                let skips_filters =
                    chunk_skips_filters(info.layout.chunk_flags, new_dims, chunk_dims, offset);
                let (heap_bytes, chunk_bytes) = match sizes[usize::from(skips_filters)] {
                    Some(sizes) => sizes,
                    None => {
                        let eof = self.write_handle.seek(SeekFrom::End(0))?;
                        let heaps = match heap_fill.as_ref() {
                            Some(fill) => self.stage_resize_chunk_fill(
                                &mut probe,
                                &chunk_shape,
                                &empty_chunk,
                                fill,
                            )?,
                            None => Vec::new(),
                        };
                        let heap_bytes = (!heaps.is_empty())
                            .then(|| Self::usize_to_u64(heaps.len(), "fill heap size"))
                            .transpose()?
                            .map(|len| len - (8 - eof % 8) % 8);
                        let encoded = if skips_filters {
                            probe.len()
                        } else {
                            Self::encode_chunk_write_data(info, &probe, element_size)?.len()
                        };
                        let variant = (heap_bytes, Self::usize_to_u64(encoded, "chunk size")?);
                        sizes[usize::from(skips_filters)] = Some(variant);
                        variant
                    }
                };
                let overflow = || Error::InvalidFormat("early allocation size overflow".into());
                if let Some(heap_bytes) = heap_bytes {
                    growth.end = growth
                        .end
                        .checked_add((8 - growth.end % 8) % 8 + heap_bytes)
                        .ok_or_else(overflow)?;
                }
                growth.end = growth.end.checked_add(chunk_bytes).ok_or_else(overflow)?;
                let element = Self::array_chunk_index(info, offset, chunk_dims)?;
                Self::validate_extensible_array_growth(&mut growth.header, element)?;
                self.add_extensible_array_growth_element(&mut growth, element)
            })?;
            self.ensure_address_fits(growth.end, "early-allocated chunk storage end address")?;
        }
        Ok(Some(EarlyChunkAllocation {
            old_counts,
            new_counts,
            chunk,
            chunk_shape,
            element_size,
            heap_fill,
            new_index,
        }))
    }

    fn allocate_early_indexed_chunks(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
        allocation: EarlyChunkAllocation,
    ) -> Result<()> {
        let EarlyChunkAllocation {
            old_counts,
            new_counts,
            mut chunk,
            chunk_shape,
            element_size,
            heap_fill,
            new_index,
        } = allocation;
        let unfiltered_chunk_bytes = chunk.len();
        let empty_chunk = vec![0; chunk_shape.len()];
        let fill_heaps = |file: &mut Self, chunk: &mut [u8]| match heap_fill.as_ref() {
            Some(fill) => file.stage_resize_chunk_fill(chunk, &chunk_shape, &empty_chunk, fill),
            None => Ok(Vec::new()),
        };
        // Every chunk holds the same fill, so it is filtered once and reused
        // (as H5D__chunk_allocate does), except for a variable-length fill,
        // whose heap objects are staged anew for each chunk.
        let mut filtered_fill: Option<Vec<u8>> = None;
        let mut append_chunk = |file: &mut Self, offset: &[u64], size_width: usize| {
            let heaps = fill_heaps(file, &mut chunk)?;
            let restaged;
            let encoded: &[u8] =
                if chunk_skips_filters(info.layout.chunk_flags, new_dims, chunk_dims, offset) {
                    &chunk
                } else if heap_fill.is_some() {
                    restaged = Self::encode_chunk_write_data(info, &chunk, element_size)?;
                    &restaged
                } else {
                    if filtered_fill.is_none() {
                        filtered_fill = Some(
                            Self::encode_chunk_write_data(info, &chunk, element_size)?.into_owned(),
                        );
                    }
                    filtered_fill.as_deref().unwrap_or_default()
                };
            let len = Self::usize_to_u64(encoded.len(), "stored chunk size")?;
            if size_width != 0 {
                Self::encode_uint_le_into(len, &mut [0; 8], size_width, "stored chunk size")?;
            }
            let addr = file.append_chunk_storage(encoded, &heaps, len)?;
            Ok((addr, len))
        };
        // A new index (or a replacement fixed array) is staged after the end
        // of the file and published last, so dropping what was appended
        // undoes a failure part-way, such as the address range running out.
        let old_eof = self.write_handle.seek(SeekFrom::End(0))?;
        if let Some(index) = new_index {
            let grown = NewIndexChunks::Grown {
                old: &old_counts,
                new: &new_counts,
            };
            let staged = match index {
                NewChunkIndex::BTreeV1(index) => {
                    self.allocate_new_btree_v1_chunk_index(index, grown, chunk_dims, append_chunk)
                }
                NewChunkIndex::BTreeV2(index) => {
                    self.allocate_new_btree_v2_chunk_index(index, grown, chunk_dims, append_chunk)
                }
                NewChunkIndex::ExtensibleArray(index) => self
                    .allocate_new_extensible_array_chunk_index(
                        index,
                        info,
                        grown,
                        chunk_dims,
                        unfiltered_chunk_bytes,
                        append_chunk,
                    ),
            };
            return self.finish_staged_chunk_allocation(old_eof, staged);
        }
        if info.layout.chunk_index_type == Some(ChunkIndexType::FixedArray) {
            let grid = Self::array_chunk_grid(info, chunk_dims)?;
            let staged = self.allocate_fixed_array_for_resize(
                dataset_addr,
                info,
                chunk_dims,
                |file, elements, size_width| {
                    visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                        let element = elements.get_mut(grid.index(offset)?).ok_or_else(|| {
                            Error::InvalidFormat(
                                "early fixed-array chunk slot is out of bounds".into(),
                            )
                        })?;
                        let (addr, len) = append_chunk(file, offset, size_width)?;
                        *element = FixedArrayElement {
                            addr,
                            nbytes: (size_width != 0).then_some(len),
                            filter_mask: 0,
                        };
                        Ok(())
                    })
                },
            );
            return self.finish_staged_chunk_allocation(old_eof, staged);
        }
        let index_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing index address".into()))?;
        let index_type = info
            .layout
            .chunk_index_type
            .or_else(|| (info.layout.version <= 3).then_some(ChunkIndexType::BTreeV1));
        // An existing index: open it once and insert every new chunk
        // through it (H5D__chunk_allocate).
        let staged = match index_type {
            Some(ChunkIndexType::BTreeV1) => {
                let mut editor =
                    self.open_btree_v1_chunk_editor(index_addr, chunk_dims, info.datatype.size)?;
                visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                    let (addr, len) = append_chunk(self, offset, 4)?;
                    let len = Self::u64_to_u32(len, "v1 B-tree chunk size")?;
                    self.insert_btree_v1_chunk(&mut editor, offset, len, 0, addr)
                })
                .and_then(|()| self.finish_btree_v1_chunk_editor(editor))
            }
            Some(ChunkIndexType::ExtensibleArray) => {
                let mut editor = self.open_extensible_array_chunk_editor(
                    index_addr,
                    info,
                    chunk_dims,
                    unfiltered_chunk_bytes,
                )?;
                let size_width = editor.chunk_size_width();
                visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                    let (addr, len) = append_chunk(self, offset, size_width)?;
                    self.set_extensible_array_chunk(&mut editor, offset, addr, len)
                })
                .and_then(|()| self.finish_extensible_array_chunk_editor(editor))
            }
            Some(ChunkIndexType::BTreeV2) => {
                let mut editor = self.open_btree_v2_chunk_editor(
                    index_addr,
                    info,
                    chunk_dims.len(),
                    unfiltered_chunk_bytes,
                )?;
                let filtered = info
                    .filter_pipeline
                    .as_ref()
                    .is_some_and(|pipeline| !pipeline.filters.is_empty());
                let size_width = if filtered {
                    Self::filtered_chunk_size_len(
                        info.layout.version,
                        unfiltered_chunk_bytes,
                        self.superblock.sizeof_size,
                    )
                } else {
                    0
                };
                visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                    let (addr, len) = append_chunk(self, offset, size_width)?;
                    self.insert_btree_v2_chunk(&mut editor, offset, chunk_dims, len, addr)
                })
                .and_then(|()| self.finish_btree_v2_chunk_editor(editor))
            }
            _ => Err(Error::Unsupported(
                "early allocation into this chunk index is not supported".into(),
            )),
        };
        self.finish_staged_chunk_allocation(old_eof, staged)
    }

    fn discard_chunks_outside_extent(
        &mut self,
        path: &str,
        ds: &crate::hl::dataset::Dataset,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
    ) -> Result<()> {
        let index_addr = info.layout.chunk_index_addr.ok_or_else(|| {
            Error::InvalidFormat("chunked dataset missing chunk index address".into())
        })?;
        if crate::io::reader::is_undef_addr(index_addr) {
            return Ok(());
        }
        let index_type = info
            .layout
            .chunk_index_type
            .or_else(|| (info.layout.version <= 3).then_some(ChunkIndexType::BTreeV1));
        let chunk_dims = Self::chunk_data_dims(info)?;
        match index_type {
            Some(
                index_type @ (ChunkIndexType::BTreeV1
                | ChunkIndexType::BTreeV2
                | ChunkIndexType::FixedArray
                | ChunkIndexType::ExtensibleArray),
            ) => {
                self.rewrite_resized_edge_chunks(path, ds, info, new_dims, chunk_dims)?;
                match index_type {
                    ChunkIndexType::BTreeV1 => {
                        self.prune_btree_v1_chunks_outside_extent(index_addr, new_dims)?;
                    }
                    ChunkIndexType::BTreeV2 => {
                        self.prune_btree_v2_chunks_outside_extent(
                            index_addr, info, new_dims, chunk_dims,
                        )?;
                    }
                    ChunkIndexType::FixedArray => {
                        self.prune_fixed_array_chunks_outside_extent(
                            index_addr, info, new_dims, chunk_dims,
                        )?;
                    }
                    ChunkIndexType::ExtensibleArray => {
                        self.prune_extensible_array_chunks_outside_extent(
                            index_addr, info, new_dims, chunk_dims,
                        )?;
                    }
                    _ => unreachable!("checked array or B-tree chunk index"),
                }
            }
            _ => return Ok(()),
        }

        self.finish_chunk_resize()
    }

    fn finish_staged_chunk_allocation(&mut self, old_eof: u64, staged: Result<()>) -> Result<()> {
        if let Err(err) = staged {
            self.write_handle.set_len(old_eof)?;
            return Err(err);
        }
        self.finish_chunk_resize()
    }

    /// Fail unless a file can end at physical address `end`.
    fn ensure_address_fits(&self, end: u64, context: &str) -> Result<()> {
        let mut encoded = [0; 8];
        let encoded = Self::encode_uint_le_into(
            end,
            &mut encoded,
            usize::from(self.superblock.sizeof_addr),
            context,
        )?;
        if encoded.iter().all(|&byte| byte == u8::MAX) {
            return Err(Error::InvalidFormat(format!(
                "{context} exceeds file address range"
            )));
        }
        Ok(())
    }

    fn finish_chunk_resize(&mut self) -> Result<()> {
        self.rewrite_superblock_eof()?;
        self.reopen_reader()
    }

    fn rewrite_resized_edge_chunks(
        &mut self,
        path: &str,
        ds: &crate::hl::dataset::Dataset,
        info: &crate::hl::dataset::DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
    ) -> Result<()> {
        let old_dims = &info.dataspace.dims;
        let has_partial_boundary = old_dims.iter().zip(new_dims).zip(chunk_dims).any(
            |((&old_dim, &new_dim), &chunk_dim)| new_dim < old_dim && new_dim % chunk_dim != 0,
        );
        let flags = info.layout.chunk_flags;
        let pipeline = info
            .filter_pipeline
            .as_ref()
            .filter(|p| !p.filters.is_empty());
        let unfiltered_edges =
            flags.unwrap_or(0) & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0 && pipeline.is_some();
        let can_enable_edge_filters = unfiltered_edges
            && old_dims
                .iter()
                .zip(new_dims)
                .zip(chunk_dims)
                .any(|((&old, &new), &chunk)| old % chunk != 0 && new / chunk > old / chunk);
        if !has_partial_boundary && !can_enable_edge_filters {
            return Ok(());
        }

        let mut pending = Vec::new();
        let mut needs_filter_encoder = false;
        ds.visit_chunk_infos(|offset, filter_mask, addr, size| {
            let entirely_outside = offset
                .iter()
                .zip(new_dims)
                .zip(old_dims)
                .any(|((&start, &new_dim), &old_dim)| start >= new_dim.min(old_dim));
            if entirely_outside {
                return Ok(());
            }
            let scrub = has_partial_boundary
                && offset
                    .iter()
                    .zip(new_dims)
                    .zip(old_dims)
                    .zip(chunk_dims)
                    .any(|(((&start, &new_dim), &old_dim), &chunk_dim)| {
                        new_dim < old_dim && new_dim - start < chunk_dim
                    });
            let was_unfiltered =
                unfiltered_edges && chunk_skips_filters(flags, old_dims, chunk_dims, offset);
            let enable_filters =
                was_unfiltered && !chunk_skips_filters(flags, new_dims, chunk_dims, offset);
            needs_filter_encoder |= enable_filters;
            if scrub || enable_filters {
                pending.push(ResizedEdgeChunk {
                    offset: offset.to_vec(),
                    filter_mask,
                    addr,
                    size,
                    was_unfiltered,
                    scrub,
                });
            }
            Ok(())
        })?;
        if pending.is_empty() {
            return Ok(());
        }
        if let Some(pipeline) = pipeline.filter(|_| needs_filter_encoder) {
            Self::validate_chunk_write_filters(pipeline)?;
        }

        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero datatype size".into()));
        }
        let chunk_bytes = Self::chunk_unfiltered_byte_len(info, chunk_dims)?;
        let fill = if pending.iter().any(|chunk| chunk.scrub) {
            Some(self.prepare_resize_chunk_fill(info, element_size)?)
        } else {
            None
        };
        let chunk_dims = chunk_dims
            .iter()
            .map(|&dim| Self::u64_to_usize(dim, "chunk dimension"))
            .collect::<Result<Vec<_>>>()?;
        let mut stored = Vec::new();
        let mut decoded = Vec::new();
        for ResizedEdgeChunk {
            offset,
            filter_mask,
            addr,
            size,
            was_unfiltered,
            scrub,
        } in pending
        {
            stored.resize(Self::u64_to_usize(size, "stored chunk size")?, 0);
            {
                let mut guard = self.inner.lock();
                guard.reader.seek(addr)?;
                guard.reader.read_exact(&mut stored)?;
            }
            let chunk = if let Some(pipeline) = pipeline.filter(|_| !was_unfiltered) {
                crate::filters::apply_pipeline_reverse_with_mask_expected_into(
                    &stored,
                    pipeline,
                    element_size,
                    filter_mask,
                    chunk_bytes,
                    &mut decoded,
                )?;
                &mut decoded
            } else {
                &mut stored
            };
            if chunk.len() != chunk_bytes {
                return Err(Error::InvalidFormat(
                    "stored chunk length does not match chunk extent".into(),
                ));
            }

            let fill_heaps = if let Some(fill) = fill.as_ref().filter(|_| scrub) {
                let retained = offset
                    .iter()
                    .zip(new_dims)
                    .zip(&chunk_dims)
                    .map(|((&start, &new_dim), &chunk_dim)| {
                        usize::try_from(new_dim - start)
                            .unwrap_or(usize::MAX)
                            .min(chunk_dim)
                    })
                    .collect::<Vec<_>>();
                self.stage_resize_chunk_fill(chunk, &chunk_dims, &retained, fill)?
            } else {
                Vec::new()
            };
            self.write_chunk_for_storage_extent(path, &offset, chunk, new_dims, &fill_heaps)?;
        }
        Ok(())
    }

    /// Find a message of the given type in an object header.
    pub(super) fn find_message_in_oh(
        &self,
        oh_addr: u64,
        target_msg_type: u16,
    ) -> Result<ObjectHeaderMessageLocation> {
        let mut guard = self.inner.lock();
        let reader = &mut guard.reader;
        reader.seek(oh_addr)?;

        let mut first_bytes = [0u8; 4];
        reader.read_bytes_into(&mut first_bytes)?;
        if first_bytes != [b'O', b'H', b'D', b'R'] {
            reader.seek(oh_addr)?;
            return Self::find_message_in_v1_oh(reader, target_msg_type);
        }

        let version = reader.read_u8()?;
        if version != 2 {
            return Err(Error::Unsupported(
                "resize only supported for v2 object headers".into(),
            ));
        }

        let flags = reader.read_u8()?;
        if flags & !HDR_V2_KNOWN_FLAGS != 0 {
            return Err(Error::InvalidFormat(format!(
                "object header v2 flags contain reserved bits: {flags:#04x}"
            )));
        }
        if flags & HDR_STORE_TIMES != 0 {
            reader.skip(16)?;
        }
        if flags & HDR_ATTR_STORE_PHASE_CHANGE != 0 {
            reader.skip(4)?;
        }

        let chunk0_size_bytes = 1u8 << (flags & HDR_CHUNK0_SIZE_MASK);
        let chunk0_data_size = reader.read_uint(chunk0_size_bytes)?;
        let chunk0_data_start = reader.position()?;
        let chunk0_data_end = chunk0_data_start
            .checked_add(chunk0_data_size)
            .ok_or_else(|| Error::InvalidFormat("object-header chunk range overflow".into()))?;
        let oh_check_len = usize::try_from(chunk0_data_end - oh_addr)
            .map_err(|_| Error::InvalidFormat("object-header checksum range overflow".into()))?;

        while reader.position()? < chunk0_data_end {
            let msg_header_pos = reader.position()?;
            if msg_header_pos
                .checked_add(4)
                .is_none_or(|end| end > chunk0_data_end)
            {
                break;
            }

            let msg_type = u16::from(reader.read_u8()?);
            let msg_size = usize::from(reader.read_u16()?);
            let _msg_flags = reader.read_u8()?;

            if flags & object_header::HDR_ATTR_CRT_ORDER_TRACKED != 0 {
                reader.skip(2)?;
            }

            let msg_data_offset = reader.position()?;
            let msg_size_u64 = Self::usize_to_u64(msg_size, "object-header message size")?;
            if msg_data_offset
                .checked_add(msg_size_u64)
                .is_none_or(|end| end > chunk0_data_end)
            {
                return Err(Error::InvalidFormat(
                    "object-header message payload exceeds chunk".into(),
                ));
            }

            if msg_type == target_msg_type {
                return Ok(ObjectHeaderMessageLocation {
                    msg_data_offset,
                    msg_data_len: msg_size,
                    v2_checksum: Some((oh_addr, oh_check_len)),
                });
            }

            reader.skip(msg_size_u64)?;
        }

        Err(Error::InvalidFormat(format!(
            "message type {target_msg_type:#06x} not found in object header"
        )))
    }

    fn find_message_in_v1_oh<R: Read + Seek>(
        reader: &mut crate::io::reader::HdfReader<R>,
        target_msg_type: u16,
    ) -> Result<ObjectHeaderMessageLocation> {
        let version = reader.read_u8()?;
        if version != 1 {
            return Err(Error::Unsupported(format!(
                "resize only supports v1/v2 object headers, got version {version}"
            )));
        }
        reader.skip(1)?;
        let _num_messages = reader.read_u16()?;
        let _refcount = reader.read_u32()?;
        let chunk_data_size = u64::from(reader.read_u32()?);
        reader.skip(4)?;

        let chunk_start = reader.position()?;
        let chunk_end = chunk_start
            .checked_add(chunk_data_size)
            .ok_or_else(|| Error::InvalidFormat("object header v1 chunk range overflow".into()))?;
        let mut continuations = Vec::new();
        if let Some(location) = Self::find_message_in_v1_message_chunk(
            reader,
            chunk_end,
            target_msg_type,
            &mut continuations,
        )? {
            return Ok(location);
        }

        while let Some((addr, len)) = continuations.pop() {
            reader.seek(addr)?;
            let chunk_end = addr.checked_add(len).ok_or_else(|| {
                Error::InvalidFormat("object header v1 continuation range overflow".into())
            })?;
            if let Some(location) = Self::find_message_in_v1_message_chunk(
                reader,
                chunk_end,
                target_msg_type,
                &mut continuations,
            )? {
                return Ok(location);
            }
        }

        Err(Error::InvalidFormat(format!(
            "message type {target_msg_type:#06x} not found in object header"
        )))
    }

    fn find_message_in_v1_message_chunk<R: Read + Seek>(
        reader: &mut crate::io::reader::HdfReader<R>,
        chunk_end: u64,
        target_msg_type: u16,
        continuations: &mut Vec<(u64, u64)>,
    ) -> Result<Option<ObjectHeaderMessageLocation>> {
        while reader.position()? < chunk_end {
            let msg_header_pos = reader.position()?;
            if msg_header_pos
                .checked_add(8)
                .is_none_or(|end| end > chunk_end)
            {
                break;
            }

            let msg_type = reader.read_u16()?;
            let msg_size = usize::from(reader.read_u16()?);
            let _msg_flags = reader.read_u8()?;
            reader.skip(3)?;
            let msg_data_offset = reader.position()?;
            let aligned_size = Self::align_u64(
                Self::usize_to_u64(msg_size, "object-header message size")?,
                8,
                "object-header message alignment",
            )?;
            let msg_end = msg_data_offset.checked_add(aligned_size).ok_or_else(|| {
                Error::InvalidFormat("object-header message range overflow".into())
            })?;
            if msg_end > chunk_end {
                return Err(Error::InvalidFormat(
                    "object-header message payload exceeds chunk".into(),
                ));
            }

            if msg_type == target_msg_type {
                return Ok(Some(ObjectHeaderMessageLocation {
                    msg_data_offset,
                    msg_data_len: msg_size,
                    v2_checksum: None,
                }));
            }

            if msg_type == object_header::MSG_HEADER_CONTINUATION {
                let used = u64::from(reader.sizeof_addr())
                    .checked_add(u64::from(reader.sizeof_size()))
                    .ok_or_else(|| {
                        Error::InvalidFormat("object-header continuation width overflow".into())
                    })?;
                let msg_size_u64 = Self::usize_to_u64(msg_size, "object-header message size")?;
                if msg_size_u64 < used {
                    return Err(Error::InvalidFormat(
                        "object-header continuation message is truncated".into(),
                    ));
                }
                let cont_addr = reader.read_addr()?;
                let cont_len = reader.read_length()?;
                continuations.push((cont_addr, cont_len));
            }

            reader.seek(msg_end)?;
        }
        Ok(None)
    }

    fn align_u64(value: u64, align: u64, what: &str) -> Result<u64> {
        let mask = align
            .checked_sub(1)
            .ok_or_else(|| Error::InvalidFormat(format!("{what} overflow")))?;
        value
            .checked_add(mask)
            .map(|value| value & !mask)
            .ok_or_else(|| Error::InvalidFormat(format!("{what} overflow")))
    }
}

#[cfg(test)]
mod tests {
    use crate::format::messages::dataspace::{DataspaceMessage, DataspaceType};

    #[test]
    fn v1_dataspace_encode_preserves_message_layout() {
        let space = DataspaceMessage {
            version: 1,
            space_type: DataspaceType::Simple,
            ndims: 1,
            dims: vec![322],
            max_dims: Some(vec![u64::MAX]),
        };
        let encoded = space.encode().unwrap();
        assert_eq!(encoded.len(), 24);
        assert_eq!(DataspaceMessage::decode(&encoded).unwrap(), space);
    }
}
