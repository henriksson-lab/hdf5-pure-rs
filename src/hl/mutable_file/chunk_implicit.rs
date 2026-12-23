use std::io::{Seek, SeekFrom, Write};

use crate::error::{Error, Result};
use crate::format::chunk_grid::ChunkGrid;
use crate::format::messages::fill_value::FILL_TIME_NEVER;
use crate::format::object_header::MSG_LAYOUT;
use crate::hl::dataset::{Dataset, DatasetInfo};

use super::{
    chunk_fill::{ResizeChunkFill, ALLOC_TIME_EARLY},
    MutableFile,
};

impl MutableFile {
    pub(super) fn resize_implicit_chunks(
        &mut self,
        ds: &Dataset,
        info: &DatasetInfo,
        new_dims: &[u64],
    ) -> Result<()> {
        let chunk_dims = Self::chunk_data_dims(info)?;
        let old_dims = &info.dataspace.dims;
        if chunk_dims.contains(&0) {
            return Err(Error::InvalidFormat("zero chunk dimension".into()));
        }
        let index_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("implicit storage address missing".into()))?;
        if crate::io::reader::is_undef_addr(index_addr) {
            if old_dims.contains(&0)
                && !new_dims.contains(&0)
                && info
                    .fill_value
                    .as_ref()
                    .is_some_and(|fill| fill.alloc_time == ALLOC_TIME_EARLY)
            {
                return self.allocate_implicit_chunks(ds.addr(), info, new_dims, chunk_dims);
            }
            return Ok(());
        }
        if info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty())
        {
            return Err(Error::Unsupported(
                "implicit chunk indexes do not support filters".into(),
            ));
        }

        let mut partial_chunks = Vec::new();
        if old_dims
            .iter()
            .zip(new_dims)
            .zip(chunk_dims)
            .any(|((&old_dim, &new_dim), &chunk_dim)| new_dim < old_dim && new_dim % chunk_dim != 0)
        {
            ds.visit_chunk_infos(|offset, _, addr, _| {
                let inside = offset
                    .iter()
                    .zip(new_dims)
                    .all(|(&start, &dim)| start < dim);
                let crosses_shrinking_boundary = offset
                    .iter()
                    .zip(old_dims)
                    .zip(new_dims)
                    .zip(chunk_dims)
                    .any(|(((&start, &old_dim), &new_dim), &chunk_dim)| {
                        new_dim < old_dim && new_dim.saturating_sub(start) < chunk_dim
                    });
                if inside && crosses_shrinking_boundary {
                    partial_chunks.push((offset.to_vec(), addr));
                }
                Ok(())
            })?;
        }

        let old_counts = resize_chunk_counts(old_dims, chunk_dims);
        let new_counts = resize_chunk_counts(new_dims, chunk_dims);
        if info.dataspace.max_dims.is_none() && old_counts != new_counts {
            return Err(Error::Unsupported(
                "resizing an implicit chunk grid requires explicit maximum dimensions".into(),
            ));
        }
        // Implicit storage is allocated early. Fill wholly new chunks unless
        // the allocation policy omits fill (NEVER, or IFSET with no fill value).
        let fills_new_chunks = info.fill_value.as_ref().is_none_or(|fill| {
            fill.fill_time != FILL_TIME_NEVER && (fill.fill_time == 0 || fill.defined)
        }) && !new_counts.contains(&0)
            && old_counts
                .iter()
                .zip(&new_counts)
                .any(|(old, new)| old < new);
        if partial_chunks.is_empty() && !fills_new_chunks {
            return Ok(());
        }

        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        if element_size == 0 {
            return Err(Error::InvalidFormat("zero datatype size".into()));
        }
        let chunk_len = Self::chunk_unfiltered_byte_len(info, chunk_dims)?;
        let fill = self.prepare_resize_chunk_fill(info, element_size)?;
        let heap_backed = matches!(&fill, ResizeChunkFill::Heap { .. });
        let mut chunk = vec![0; chunk_len];
        let chunk_shape = chunk_dims
            .iter()
            .map(|&dim| Self::u64_to_usize(dim, "chunk dimension"))
            .collect::<Result<Vec<_>>>()?;
        let mut heaps_appended = false;

        // HDF5 allocates newly visible whole chunks before pruning partial
        // edge chunks. Both operations keep their implicit storage addresses.
        if fills_new_chunks {
            let max_dims = info.dataspace.max_dims.as_deref().unwrap_or(old_dims);
            let grid = ChunkGrid::new(max_dims, chunk_dims)?;
            let file_chunk_len = Self::usize_to_u64(chunk_len, "implicit chunk byte size")?;
            let retained = vec![0; chunk_shape.len()];
            if !heap_backed {
                self.stage_resize_chunk_fill(&mut chunk, &chunk_shape, &retained, &fill)?;
            }
            visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                let index = Self::usize_to_u64(grid.index(offset)?, "implicit chunk index")?;
                let addr = index
                    .checked_mul(file_chunk_len)
                    .and_then(|byte_offset| index_addr.checked_add(byte_offset))
                    .ok_or_else(|| {
                        Error::InvalidFormat("implicit chunk address overflow".into())
                    })?;
                let physical = self.physical_addr(addr, "implicit chunk address")?;
                if heap_backed {
                    let images =
                        self.stage_resize_chunk_fill(&mut chunk, &chunk_shape, &retained, &fill)?;
                    self.write_handle.write_all(&images)?;
                    heaps_appended |= !images.is_empty();
                }
                self.write_handle.seek(SeekFrom::Start(physical))?;
                self.write_handle.write_all(&chunk)?;
                Ok(())
            })?;
        }

        if !partial_chunks.is_empty() {
            for (offset, addr) in partial_chunks {
                {
                    let mut guard = self.inner.lock();
                    guard.reader.seek(addr)?;
                    guard.reader.read_bytes_into(&mut chunk)?;
                }
                let retained = offset
                    .iter()
                    .zip(new_dims)
                    .zip(&chunk_shape)
                    .map(|((&start, &dim), &chunk_dim)| {
                        usize::try_from(dim - start)
                            .unwrap_or(usize::MAX)
                            .min(chunk_dim)
                    })
                    .collect::<Vec<_>>();
                let physical = self.physical_addr(addr, "implicit chunk address")?;
                let images =
                    self.stage_resize_chunk_fill(&mut chunk, &chunk_shape, &retained, &fill)?;
                if !images.is_empty() {
                    self.write_handle.write_all(&images)?;
                    heaps_appended = true;
                }
                self.write_handle.seek(SeekFrom::Start(physical))?;
                self.write_handle.write_all(&chunk)?;
            }
        }
        if heaps_appended {
            self.rewrite_superblock_eof()?;
        }
        Ok(())
    }

    fn allocate_implicit_chunks(
        &mut self,
        dataset_addr: u64,
        info: &DatasetInfo,
        new_dims: &[u64],
        chunk_dims: &[u64],
    ) -> Result<()> {
        if info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty())
        {
            return Err(Error::Unsupported(
                "implicit chunk indexes do not support filters".into(),
            ));
        }
        let max_dims = info.dataspace.max_dims.as_deref().ok_or_else(|| {
            Error::Unsupported(
                "allocating an implicit chunk grid requires explicit maximum dimensions".into(),
            )
        })?;
        if max_dims.contains(&u64::MAX) {
            return Err(Error::InvalidFormat(
                "implicit chunk grid requires finite maximum dimensions".into(),
            ));
        }
        let grid = ChunkGrid::new(max_dims, chunk_dims)?;
        let chunk_len = Self::chunk_unfiltered_byte_len(info, chunk_dims)?;
        let element_size = Self::u64_to_usize(u64::from(info.datatype.size), "datatype size")?;
        if chunk_len == 0 || element_size == 0 {
            return Err(Error::InvalidFormat(
                "implicit chunk has zero byte size".into(),
            ));
        }
        let file_chunk_len = Self::usize_to_u64(chunk_len, "implicit chunk byte size")?;
        let grid_len = max_dims.iter().zip(chunk_dims).try_fold(
            file_chunk_len,
            |len, (&extent, &chunk)| {
                len.checked_mul(extent.div_ceil(chunk))
                    .ok_or_else(|| Error::InvalidFormat("implicit chunk grid size overflow".into()))
            },
        )?;
        let location = self.find_message_in_oh(dataset_addr, MSG_LAYOUT)?;
        let layout_pos = self.physical_addr(location.msg_data_offset, "data layout message")?;
        let mut layout = vec![0; location.msg_data_len];
        self.read_fresh_bytes_into(layout_pos, &mut layout)?;
        let [4, 2, _, rank, width, ..] = layout.as_slice() else {
            return Err(Error::InvalidFormat("invalid implicit chunk layout".into()));
        };
        let index_type_at = 5 + usize::from(*rank) * usize::from(*width);
        let address_width = usize::from(self.superblock.sizeof_addr);
        if layout.get(index_type_at) != Some(&2)
            || !layout
                .get(index_type_at + 1..index_type_at + 1 + address_width)
                .is_some_and(|bytes| bytes.iter().all(|&byte| byte == u8::MAX))
        {
            return Err(Error::InvalidFormat(
                "expected an unallocated implicit chunk layout".into(),
            ));
        }
        let address_pos = layout_pos
            .checked_add(Self::usize_to_u64(
                index_type_at + 1,
                "implicit layout address offset",
            )?)
            .ok_or_else(|| {
                Error::InvalidFormat("implicit layout address position overflow".into())
            })?;
        let physical = self.write_handle.seek(SeekFrom::End(0))?;
        let index_addr = self.logical_addr_from_physical(physical, "implicit chunk grid")?;
        let eof = physical.checked_add(grid_len).ok_or_else(|| {
            Error::InvalidFormat("implicit chunk grid end address overflow".into())
        })?;
        let mut encoded = [0; 8];
        let end = Self::encode_uint_le_into(
            eof,
            &mut encoded,
            address_width,
            "implicit chunk grid end address",
        )?;
        if end.iter().all(|&byte| byte == u8::MAX) {
            return Err(Error::InvalidFormat(
                "implicit chunk grid end address exceeds file address range".into(),
            ));
        }

        let fill = self.prepare_early_storage_fill(info, element_size)?;
        let chunk_shape = chunk_dims
            .iter()
            .map(|&dim| Self::u64_to_usize(dim, "chunk dimension"))
            .collect::<Result<Vec<_>>>()?;
        let mut chunk = Vec::new();
        if fill.is_some() {
            chunk.try_reserve_exact(chunk_len).map_err(|err| {
                Error::InvalidFormat(format!("implicit chunk allocation failed: {err}"))
            })?;
            chunk.resize(chunk_len, 0);
        }
        self.write_handle.set_len(eof)?;
        if let Some(fill) = fill {
            let old_counts = vec![0; chunk_dims.len()];
            let new_counts = resize_chunk_counts(new_dims, chunk_dims);
            let retained = vec![0; chunk_dims.len()];
            let heap_backed = matches!(fill, ResizeChunkFill::Heap { .. });
            if !heap_backed {
                self.stage_resize_chunk_fill(&mut chunk, &chunk_shape, &retained, &fill)?;
            }
            visit_new_chunks(&old_counts, &new_counts, chunk_dims, |offset| {
                let slot = Self::usize_to_u64(grid.index(offset)?, "implicit chunk index")?;
                let chunk_pos = slot
                    .checked_mul(file_chunk_len)
                    .and_then(|offset| physical.checked_add(offset))
                    .ok_or_else(|| {
                        Error::InvalidFormat("implicit chunk address overflow".into())
                    })?;
                if heap_backed {
                    let images =
                        self.stage_resize_chunk_fill(&mut chunk, &chunk_shape, &retained, &fill)?;
                    let len = Self::usize_to_u64(images.len(), "implicit fill heap images")?;
                    self.append_chunk_storage(&images, &[], len)?;
                }
                self.write_handle.seek(SeekFrom::Start(chunk_pos))?;
                self.write_handle.write_all(&chunk)?;
                Ok(())
            })?;
        }

        let addr = Self::encode_uint_le_into(
            index_addr,
            &mut encoded,
            address_width,
            "implicit layout address",
        )?;
        self.write_handle.seek(SeekFrom::Start(address_pos))?;
        self.write_handle.write_all(addr)?;
        if let Some((oh_start, oh_check_len)) = location.v2_checksum {
            self.rewrite_oh_checksum(oh_start, oh_check_len)?;
        }
        self.rewrite_superblock_eof()
    }
}

pub(super) fn resize_chunk_counts(shape: &[u64], chunks: &[u64]) -> Vec<u64> {
    shape
        .iter()
        .zip(chunks)
        .map(|(&dim, &chunk)| dim.div_ceil(chunk))
        .collect()
}

/// The chunks a newly created chunk index starts with: those a resize
/// makes visible (allocated early), or the one chunk `write_chunk` writes
/// into a dataset that had none.
#[derive(Clone, Copy)]
pub(super) enum NewIndexChunks<'a> {
    Grown { old: &'a [u64], new: &'a [u64] },
    One(&'a [u64]),
}

impl NewIndexChunks<'_> {
    pub(super) fn visit(
        self,
        chunk_dims: &[u64],
        mut visitor: impl FnMut(&[u64]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Grown { old, new } => visit_new_chunks(old, new, chunk_dims, visitor),
            Self::One(offset) => visitor(offset),
        }
    }
}

pub(super) fn visit_new_chunks(
    old: &[u64],
    new: &[u64],
    chunk_dims: &[u64],
    mut visitor: impl FnMut(&[u64]) -> Result<()>,
) -> Result<()> {
    let mut lower = vec![0; new.len()];
    let mut upper = new.to_vec();
    let mut scaled = vec![0; new.len()];
    let mut offset = vec![0; new.len()];

    // Visit disjoint slabs, distinguished by the first axis outside the old
    // grid. A small extension only visits the chunks it makes visible.
    for axis in 0..new.len() {
        if old[axis] < new[axis] && !upper.contains(&0) {
            lower[axis] = old[axis];
            scaled.copy_from_slice(&lower);
            'slab: loop {
                for ((offset, &index), &chunk) in offset.iter_mut().zip(&scaled).zip(chunk_dims) {
                    *offset = index
                        .checked_mul(chunk)
                        .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
                }
                visitor(&offset)?;
                for dim in (0..scaled.len()).rev() {
                    scaled[dim] += 1;
                    if scaled[dim] < upper[dim] {
                        continue 'slab;
                    }
                    scaled[dim] = lower[dim];
                }
                break;
            }
            lower[axis] = 0;
        }
        upper[axis] = old[axis].min(new[axis]);
    }
    Ok(())
}
