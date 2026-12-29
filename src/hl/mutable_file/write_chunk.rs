use std::borrow::Cow;
use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::btree_v2::BTreeV2Header;
use crate::format::chunk_grid::chunk_skips_filters;
use crate::format::messages::data_layout::{ChunkIndexType, LayoutClass};
use crate::format::messages::filter_pipeline::{
    FilterPipelineMessage, FILTER_DEFLATE, FILTER_FLETCHER32, FILTER_SHUFFLE,
};

use super::chunk_implicit::NewIndexChunks;
use super::MutableFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WritableChunkIndexKind {
    BTreeV1,
    FixedArray,
    ExtensibleArray,
    BTreeV2,
}

enum ChunkWriteFilter {
    Shuffle,
    Deflate,
    Fletcher32,
}

impl TryFrom<u16> for ChunkWriteFilter {
    type Error = Error;

    fn try_from(filter_id: u16) -> Result<Self> {
        match filter_id {
            FILTER_SHUFFLE => Ok(Self::Shuffle),
            FILTER_DEFLATE => Ok(Self::Deflate),
            FILTER_FLETCHER32 => Ok(Self::Fletcher32),
            other => Err(Error::Unsupported(format!(
                "write_chunk cannot encode filter {other}"
            ))),
        }
    }
}

/// A new chunk index, checked and encoded but not yet written.
enum PreparedFirstChunkIndex {
    BTreeV1(super::chunk_btree_v1::NewBTreeV1ChunkIndex),
    BTreeV2(super::chunk_btree_v2::NewBTreeV2ChunkIndex),
    ExtensibleArray(super::chunk_extensible_array::NewExtensibleArrayChunkIndex),
    FixedArray,
}

impl MutableFile {
    /// Write a full uncompressed chunk and update the dataset's chunk index.
    ///
    /// This supports chunked datasets written by this crate where the chunk
    /// index variant is one of the currently mutable writer-side subsets.
    pub fn write_chunk(
        &mut self,
        dataset_path: &str,
        chunk_coords: &[u64],
        data: &[u8],
    ) -> Result<()> {
        self.write_chunk_with_storage_extent(dataset_path, chunk_coords, data, None, &[])
    }

    /// Encode a chunk for the target extent before publishing it.
    pub(super) fn write_chunk_for_storage_extent(
        &mut self,
        dataset_path: &str,
        chunk_coords: &[u64],
        data: &[u8],
        storage_dims: &[u64],
        fill_heaps: &[u8],
    ) -> Result<()> {
        self.write_chunk_with_storage_extent(
            dataset_path,
            chunk_coords,
            data,
            Some(storage_dims),
            fill_heaps,
        )
    }

    fn write_chunk_with_storage_extent(
        &mut self,
        dataset_path: &str,
        chunk_coords: &[u64],
        data: &[u8],
        storage_dims: Option<&[u64]>,
        fill_heaps: &[u8],
    ) -> Result<()> {
        let ds = self.local_dataset(dataset_path)?;
        let info = ds.info()?;
        let index_kind = Self::writable_chunk_index_kind(&info);
        if info.layout.layout_class != LayoutClass::Chunked {
            return Err(Error::InvalidFormat(
                "write_chunk only supports chunked datasets".into(),
            ));
        }
        if info.layout.version > 3
            && !matches!(
                info.layout.chunk_index_type,
                Some(ChunkIndexType::BTreeV1)
                    | Some(ChunkIndexType::FixedArray)
                    | Some(ChunkIndexType::ExtensibleArray)
                    | Some(ChunkIndexType::BTreeV2)
            )
        {
            return Err(Error::Unsupported(
                "write_chunk currently supports only v1 B-tree, fixed-array, simple extensible-array, and simple v2 B-tree chunk indexes".into(),
            ));
        }

        let chunk_data_dims = Self::chunk_data_dims(&info)?;
        Self::validate_chunk_coords(
            chunk_coords,
            storage_dims.unwrap_or(&info.dataspace.dims),
            chunk_data_dims,
        )?;

        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        let expected_len = Self::expected_chunk_len(chunk_data_dims, element_size)?;
        Self::validate_chunk_write_len(data.len(), expected_len)?;
        let chunk_data = if chunk_skips_filters(
            info.layout.chunk_flags,
            storage_dims.unwrap_or(&info.dataspace.dims),
            chunk_data_dims,
            chunk_coords,
        ) {
            Cow::Borrowed(data)
        } else {
            Self::encode_chunk_write_data(&info, data, element_size)?
        };

        let index_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing B-tree address".into()))?;
        if crate::io::reader::is_undef_addr(index_addr) {
            // No chunk written yet (late allocation): create the index with
            // this chunk in it, as libhdf5 does on the first write.
            self.write_first_chunk(
                ds.addr(),
                &info,
                index_kind,
                chunk_coords,
                chunk_data_dims,
                &chunk_data,
                fill_heaps,
                expected_len,
            )?;
            self.rewrite_superblock_eof()?;
            self.write_handle.flush()?;
            self.reopen_reader()?;
            return Ok(());
        }

        match index_kind {
            WritableChunkIndexKind::BTreeV1 => {
                self.validate_btree_v1_chunk_mutation(index_addr, chunk_coords)?;
            }
            WritableChunkIndexKind::FixedArray => self.validate_fixed_array_chunk_index(
                index_addr,
                ds.addr(),
                &info,
                chunk_coords,
                chunk_data_dims,
                expected_len,
            )?,
            WritableChunkIndexKind::ExtensibleArray => self.validate_extensible_array_chunk_write(
                index_addr,
                &info,
                chunk_coords,
                chunk_data_dims,
                expected_len,
            )?,
            WritableChunkIndexKind::BTreeV2 => self.validate_btree_v2_chunk_index(
                index_addr,
                &info,
                chunk_coords.len(),
                expected_len,
            )?,
        }

        let chunk_size = Self::usize_to_u64(chunk_data.len(), "stored chunk size")?;
        let mut encoded = [0; 8];
        if index_kind == WritableChunkIndexKind::BTreeV1 {
            Self::encode_uint_le_into(chunk_size, &mut encoded, 4, "v1 B-tree chunk size")?;
        } else if info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty())
        {
            let size_width = Self::filtered_chunk_size_len(
                info.layout.version,
                expected_len,
                self.superblock.sizeof_size,
            );
            Self::encode_uint_le_into(chunk_size, &mut encoded, size_width, "stored chunk size")?;
        }

        let old_eof = self.write_handle.seek(SeekFrom::End(0))?;
        let published = self
            .append_chunk_storage(&chunk_data, fill_heaps, chunk_size)
            .and_then(|chunk_addr| {
                self.rewrite_chunk_index(
                    index_kind,
                    index_addr,
                    ds.addr(),
                    &info,
                    chunk_coords,
                    chunk_data_dims,
                    chunk_size,
                    chunk_addr,
                    expected_len,
                    element_size,
                )
            });
        if let Err(err) = published {
            if index_kind == WritableChunkIndexKind::ExtensibleArray {
                // An extensible-array update allocates every block it needs
                // (which is where the address range can run out) before it
                // points existing metadata at any of them, so dropping what
                // was appended leaves the file as it was.
                self.write_handle.set_len(old_eof)?;
            }
            return Err(err);
        }
        self.rewrite_superblock_eof()?;
        self.write_handle.flush()?;
        self.reopen_reader()?;

        Ok(())
    }

    /// Write the first chunk of a dataset whose index address is undefined,
    /// creating the index around it. The layout message is pointed at the
    /// new index only once it is complete, and a failure before that
    /// leaves the file as it was.
    #[allow(clippy::too_many_arguments)]
    fn write_first_chunk(
        &mut self,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        index_kind: WritableChunkIndexKind,
        chunk_coords: &[u64],
        chunk_dims: &[u64],
        chunk_data: &[u8],
        fill_heaps: &[u8],
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        let chunk_size = Self::usize_to_u64(chunk_data.len(), "stored chunk size")?;
        let one = NewIndexChunks::One(chunk_coords);
        let ones = vec![1; chunk_coords.len()];
        use PreparedFirstChunkIndex as Prepared;
        let prepared = match index_kind {
            WritableChunkIndexKind::BTreeV1 => Prepared::BTreeV1(
                self.prepare_new_btree_v1_chunk_index(dataset_addr, info, chunk_dims, &ones)?,
            ),
            WritableChunkIndexKind::BTreeV2 => Prepared::BTreeV2(
                self.prepare_new_btree_v2_chunk_index(dataset_addr, info, chunk_dims, &ones)?,
            ),
            WritableChunkIndexKind::ExtensibleArray => {
                // The array must reach this chunk's element.
                let counts = chunk_coords
                    .iter()
                    .zip(chunk_dims)
                    .map(|(&coord, &dim)| coord / dim + 1)
                    .collect::<Vec<_>>();
                Prepared::ExtensibleArray(self.prepare_new_extensible_array_chunk_index(
                    dataset_addr,
                    info,
                    chunk_dims,
                    &counts,
                )?)
            }
            WritableChunkIndexKind::FixedArray => Prepared::FixedArray,
        };
        // The index is staged after the end of the file and the layout is
        // pointed at it last, so a failure (such as the address range
        // running out) is undone by dropping what was appended.
        let old_eof = self.write_handle.seek(SeekFrom::End(0))?;
        let published = self.publish_first_chunk(
            prepared,
            info,
            dataset_addr,
            one,
            chunk_dims,
            chunk_data,
            fill_heaps,
            chunk_size,
            unfiltered_chunk_bytes,
        );
        if published.is_err() {
            self.write_handle.set_len(old_eof)?;
        }
        published
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_first_chunk(
        &mut self,
        prepared: PreparedFirstChunkIndex,
        info: &crate::hl::dataset::DatasetInfo,
        dataset_addr: u64,
        one: NewIndexChunks<'_>,
        chunk_dims: &[u64],
        chunk_data: &[u8],
        fill_heaps: &[u8],
        chunk_size: u64,
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        use PreparedFirstChunkIndex as Prepared;
        let chunk_addr = self.append_chunk_storage(chunk_data, fill_heaps, chunk_size)?;
        let use_chunk = |_: &mut Self, _: &[u64], size_width: usize| {
            if size_width != 0 {
                Self::encode_uint_le_into(
                    chunk_size,
                    &mut [0; 8],
                    size_width,
                    "stored chunk size",
                )?;
            }
            Ok((chunk_addr, chunk_size))
        };
        match prepared {
            Prepared::BTreeV1(index) => {
                self.allocate_new_btree_v1_chunk_index(index, one, chunk_dims, use_chunk)
            }
            Prepared::BTreeV2(index) => {
                self.allocate_new_btree_v2_chunk_index(index, one, chunk_dims, use_chunk)
            }
            Prepared::ExtensibleArray(index) => self.allocate_new_extensible_array_chunk_index(
                index,
                info,
                one,
                chunk_dims,
                unfiltered_chunk_bytes,
                use_chunk,
            ),
            Prepared::FixedArray => self.allocate_new_fixed_array_chunk_index(
                dataset_addr,
                info,
                one,
                chunk_dims,
                use_chunk,
            ),
        }
    }

    pub(super) fn append_chunk_storage(
        &mut self,
        chunk_data: &[u8],
        fill_heaps: &[u8],
        chunk_size: u64,
    ) -> Result<u64> {
        let chunk_physical_addr = self
            .write_handle
            .seek(SeekFrom::End(0))?
            .checked_add(Self::usize_to_u64(
                fill_heaps.len(),
                "fill heap payload size",
            )?)
            .ok_or_else(|| Error::InvalidFormat("appended chunk address overflow".into()))?;
        let chunk_addr =
            self.logical_addr_from_physical(chunk_physical_addr, "appended chunk address")?;
        let eof = chunk_physical_addr
            .checked_add(chunk_size)
            .ok_or_else(|| Error::InvalidFormat("appended chunk end address overflow".into()))?;
        let mut encoded = [0; 8];
        let encoded_eof = Self::encode_uint_le_into(
            eof,
            &mut encoded,
            usize::from(self.superblock.sizeof_addr),
            "appended chunk end address",
        )?;
        if encoded_eof.iter().all(|&byte| byte == u8::MAX) {
            return Err(Error::InvalidFormat(
                "appended chunk end address exceeds file address range".into(),
            ));
        }
        self.write_handle.write_all(fill_heaps)?;
        self.write_handle.write_all(chunk_data)?;
        Ok(chunk_addr)
    }

    pub(super) fn chunk_data_dims(info: &crate::hl::dataset::DatasetInfo) -> Result<&[u64]> {
        let chunk_dims = info
            .layout
            .chunk_dims
            .as_ref()
            .ok_or_else(|| Error::InvalidFormat("chunked layout missing chunk dims".into()))?;
        if chunk_dims.len() == info.dataspace.dims.len() + 1 {
            Ok(&chunk_dims[..info.dataspace.dims.len()])
        } else if chunk_dims.len() == info.dataspace.dims.len() {
            Ok(chunk_dims)
        } else {
            Err(Error::InvalidFormat(format!(
                "chunk dimension rank {} does not match dataset rank {}",
                chunk_dims.len(),
                info.dataspace.dims.len()
            )))
        }
    }

    fn validate_chunk_coords(
        chunk_coords: &[u64],
        data_dims: &[u64],
        chunk_data_dims: &[u64],
    ) -> Result<()> {
        if chunk_coords.len() != chunk_data_dims.len() {
            return Err(Error::InvalidFormat(format!(
                "chunk coordinate rank {} does not match dataset rank {}",
                chunk_coords.len(),
                chunk_data_dims.len()
            )));
        }
        if data_dims.len() != chunk_data_dims.len() {
            return Err(Error::InvalidFormat(format!(
                "chunk dimension rank {} does not match dataset rank {}",
                chunk_data_dims.len(),
                data_dims.len()
            )));
        }
        for (((idx, &coord), &dim), &chunk) in chunk_coords
            .iter()
            .enumerate()
            .zip(data_dims)
            .zip(chunk_data_dims)
        {
            if chunk == 0 || coord % chunk != 0 {
                return Err(Error::InvalidFormat(format!(
                    "chunk coordinate {idx}={coord} is not aligned to chunk size {chunk}"
                )));
            }
            if coord >= dim {
                return Err(Error::Unsupported(format!(
                    "write_chunk coordinate {idx}={coord} is outside dataset extent {dim}"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn expected_chunk_len(
        chunk_data_dims: &[u64],
        element_size: usize,
    ) -> Result<usize> {
        let chunk_elements = chunk_data_dims.iter().try_fold(1usize, |acc, &dim| {
            let dim = Self::u64_to_usize(dim, "chunk dimension")?;
            acc.checked_mul(dim)
                .ok_or_else(|| Error::InvalidFormat("chunk element count overflow".into()))
        })?;
        chunk_elements
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk byte size overflow".into()))
    }

    fn validate_chunk_write_len(actual_len: usize, expected_len: usize) -> Result<()> {
        if actual_len != expected_len {
            return Err(Error::InvalidFormat(format!(
                "chunk data has {actual_len} bytes, expected {expected_len}",
            )));
        }
        Ok(())
    }

    pub(super) fn encode_chunk_write_data<'a>(
        info: &crate::hl::dataset::DatasetInfo,
        data: &'a [u8],
        element_size: usize,
    ) -> Result<Cow<'a, [u8]>> {
        let mut filtered = Cow::Borrowed(data);
        let mut filter_buf = Vec::new();
        if let Some(ref pipeline) = info.filter_pipeline {
            for filter in &pipeline.filters {
                match ChunkWriteFilter::try_from(filter.id)? {
                    ChunkWriteFilter::Shuffle => {
                        filter_buf.clear();
                        filter_buf.resize(filtered.len(), 0);
                        crate::filters::shuffle::shuffle_into(
                            filtered.as_ref(),
                            element_size,
                            &mut filter_buf,
                        )?;
                        Self::replace_encoded_filter_buffer(&mut filtered, &mut filter_buf);
                    }
                    ChunkWriteFilter::Deflate => {
                        let level = filter.client_data.first().copied().unwrap_or(6);
                        filter_buf.clear();
                        crate::filters::deflate::compress_into(
                            filtered.as_ref(),
                            level,
                            &mut filter_buf,
                        )?;
                        Self::replace_encoded_filter_buffer(&mut filtered, &mut filter_buf);
                    }
                    ChunkWriteFilter::Fletcher32 => {
                        crate::filters::fletcher32::append_checksum_in_place(filtered.to_mut())?;
                    }
                }
            }
        }
        Ok(filtered)
    }

    pub(super) fn validate_chunk_write_filters(pipeline: &FilterPipelineMessage) -> Result<()> {
        for filter in &pipeline.filters {
            ChunkWriteFilter::try_from(filter.id)?;
        }
        Ok(())
    }

    fn replace_encoded_filter_buffer<'a>(filtered: &mut Cow<'a, [u8]>, filter_buf: &mut Vec<u8>) {
        let previous = std::mem::replace(filtered, Cow::Owned(std::mem::take(filter_buf)));
        if let Cow::Owned(mut previous) = previous {
            previous.clear();
            *filter_buf = previous;
        }
    }

    pub(super) fn validate_btree_v2_chunk_index(
        &mut self,
        index_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        ndims: usize,
        unfiltered_chunk_bytes: usize,
    ) -> Result<()> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .map(|pipeline| !pipeline.filters.is_empty())
            .unwrap_or(false);
        let chunk_size_len = if filtered {
            Self::filtered_chunk_size_len(
                info.layout.version,
                unfiltered_chunk_bytes,
                self.superblock.sizeof_size,
            )
        } else {
            0
        };
        let expected_record_size = Self::btree_v2_preflight_record_size(
            usize::from(self.superblock.sizeof_addr),
            filtered,
            chunk_size_len,
            ndims,
        )?;

        let mut guard = self.inner.lock();
        let header = BTreeV2Header::read_at(&mut guard.reader, index_addr)?;
        if usize::from(header.record_size) != expected_record_size {
            return Err(Error::InvalidFormat(format!(
                "v2 B-tree chunk record size {} does not match expected {expected_record_size}",
                header.record_size
            )));
        }
        if header.tree_type != 10 && header.tree_type != 11 {
            return Err(Error::Unsupported(format!(
                "write_chunk cannot update v2 B-tree type {} chunk indexes",
                header.tree_type
            )));
        }
        Ok(())
    }

    fn btree_v2_preflight_record_size(
        sizeof_addr: usize,
        filtered: bool,
        chunk_size_len: usize,
        ndims: usize,
    ) -> Result<usize> {
        let filter_bytes = if filtered {
            chunk_size_len
                .checked_add(4)
                .ok_or_else(|| Error::InvalidFormat("v2 B-tree record size overflow".into()))?
        } else {
            0
        };
        let coord_bytes = ndims
            .checked_mul(8)
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree record size overflow".into()))?;
        sizeof_addr
            .checked_add(filter_bytes)
            .and_then(|value| value.checked_add(coord_bytes))
            .ok_or_else(|| Error::InvalidFormat("v2 B-tree record size overflow".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_chunk_index(
        &mut self,
        index_kind: WritableChunkIndexKind,
        index_addr: u64,
        dataset_addr: u64,
        info: &crate::hl::dataset::DatasetInfo,
        chunk_coords: &[u64],
        chunk_data_dims: &[u64],
        filtered_len: u64,
        chunk_addr: u64,
        expected_len: usize,
        element_size: usize,
    ) -> Result<()> {
        match index_kind {
            WritableChunkIndexKind::FixedArray => self.rewrite_fixed_array_chunk(
                index_addr,
                dataset_addr,
                info,
                chunk_coords,
                chunk_data_dims,
                filtered_len,
                chunk_addr,
                expected_len,
            ),
            WritableChunkIndexKind::ExtensibleArray => self.rewrite_extensible_array_chunk(
                index_addr,
                info,
                chunk_coords,
                chunk_data_dims,
                filtered_len,
                chunk_addr,
                expected_len,
            ),
            WritableChunkIndexKind::BTreeV2 => self.rewrite_btree_v2_chunk(
                index_addr,
                info,
                chunk_coords,
                chunk_data_dims,
                filtered_len,
                chunk_addr,
                expected_len,
            ),
            WritableChunkIndexKind::BTreeV1 => self.rewrite_leaf_chunk_btree(
                index_addr,
                chunk_coords,
                chunk_data_dims,
                Self::u64_to_u32(filtered_len, "filtered chunk size")?,
                chunk_addr,
                Self::usize_to_u32(element_size, "datatype size")?,
            ),
        }
    }

    fn writable_chunk_index_kind(info: &crate::hl::dataset::DatasetInfo) -> WritableChunkIndexKind {
        match info.layout.chunk_index_type {
            Some(ChunkIndexType::FixedArray) => WritableChunkIndexKind::FixedArray,
            Some(ChunkIndexType::ExtensibleArray) => WritableChunkIndexKind::ExtensibleArray,
            Some(ChunkIndexType::BTreeV2) => WritableChunkIndexKind::BTreeV2,
            _ => WritableChunkIndexKind::BTreeV1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_chunk_len_rejects_element_count_overflow() {
        let err = MutableFile::expected_chunk_len(&[usize::MAX as u64, 2], 1).unwrap_err();
        assert!(
            err.to_string().contains("chunk element count"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validate_chunk_coords_rejects_out_of_extent_chunk() {
        let err = MutableFile::validate_chunk_coords(&[10], &[10], &[5]).unwrap_err();
        assert!(
            err.to_string().contains("outside dataset extent"),
            "unexpected error: {err}"
        );
    }
}
