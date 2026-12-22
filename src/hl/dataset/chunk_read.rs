use std::collections::HashMap;
use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::filters;
use crate::format::chunk_grid::{chunk_skips_filters, ChunkGrid, DONT_FILTER_PARTIAL_BOUND_CHUNKS};
use crate::format::fixed_array::FixedArrayElement;
use crate::format::messages::data_layout::{ChunkIndexType, LayoutClass};
use crate::hl::selection::Selection;
use crate::io::reader::HdfReader;

use super::{u64_from_usize, usize_from_u64, Dataset, DatasetInfo};

#[derive(Debug, Clone)]
pub(super) struct ChunkBTreeRecord {
    pub(super) coords: Vec<u64>,
    pub(super) chunk_addr: u64,
    pub(super) chunk_size: u64,
    pub(super) filter_mask: u32,
}

pub(super) struct ChunkReadContext<'a> {
    pub(super) idx_addr: u64,
    pub(super) data_dims: &'a [u64],
    pub(super) chunk_dims: &'a [u64],
    pub(super) chunk_bytes: usize,
    pub(super) element_size: usize,
    pub(super) total_bytes: usize,
}

pub(super) struct BorrowedChunkPayloadRead<'a> {
    pub(super) coords: &'a [u64],
    pub(super) addr: u64,
    pub(super) read_size: usize,
    pub(super) filter_mask: u32,
}

struct ChunkRead {
    coords: Vec<u64>,
    filter_mask: u32,
    addr: u64,
    size: usize,
}

/// The parts of a chunked hyperslab read that every worker shares
/// (`H5D_threaded_io_info_t`).
struct ThreadedChunkIo<'a> {
    info: &'a DatasetInfo,
    chunk_dims: &'a [u64],
    shape: &'a [u64],
    sel_start: &'a [usize],
    sel_end: &'a [usize],
    out_shape: &'a [usize],
    elem_size: usize,
    chunk_bytes: usize,
}

struct ChunkGather {
    offsets: Vec<(usize, usize)>,
    storage: Option<(u64, u64, u32)>,
}

type ChunkPointVisitor<'a> = dyn FnMut(&[u64]) -> Result<()> + 'a;

impl Dataset {
    pub(super) fn read_chunked_gather(
        &self,
        info: &DatasetInfo,
        selection: &Selection,
        count: usize,
        element_size: usize,
    ) -> Result<Vec<u8>> {
        self.read_chunked_gather_from_points(info, element_size, Some(count), |point| {
            selection.visit_points(&info.dataspace.dims, point)
        })
    }

    pub(super) fn read_chunked_gather_from_points(
        &self,
        info: &DatasetInfo,
        element_size: usize,
        expected_count: Option<usize>,
        visit: impl FnOnce(&mut ChunkPointVisitor<'_>) -> Result<()>,
    ) -> Result<Vec<u8>> {
        let shape = &info.dataspace.dims;
        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_deref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(shape, raw_chunk_dims)?;
        if chunk_dims.contains(&0) {
            return Err(Error::InvalidFormat("chunk dimension is zero".into()));
        }
        let chunk_bytes = Self::chunk_byte_len(raw_chunk_dims, chunk_dims, element_size)?;
        let idx_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing index address".into()))?;
        let unallocated = crate::io::reader::is_undef_addr(idx_addr);
        if let Some(count) = expected_count.filter(|_| unallocated) {
            return Self::filled_data(count, element_size, info);
        }

        let mut chunks = HashMap::<Vec<u64>, ChunkGather>::new();
        let mut origin = vec![0; shape.len()];
        let mut count = 0usize;
        let mut output_offset = 0;
        visit(&mut |point| {
            count = count
                .checked_add(1)
                .filter(|&count| expected_count.is_none_or(|expected| count <= expected))
                .ok_or_else(|| Error::InvalidFormat("chunk selection exceeds its output".into()))?;
            if unallocated {
                return Ok(());
            }
            let mut input_offset = 0u64;
            for ((&coord, &dim), start) in point.iter().zip(chunk_dims).zip(&mut origin) {
                let local = coord % dim;
                *start = coord - local;
                input_offset = input_offset
                    .checked_mul(dim)
                    .and_then(|offset| offset.checked_add(local))
                    .ok_or_else(|| Error::InvalidFormat("chunk point offset overflow".into()))?;
            }
            let input_offset = usize_from_u64(input_offset, "chunk point offset")?
                .checked_mul(element_size)
                .ok_or_else(|| Error::InvalidFormat("chunk point byte offset overflow".into()))?;
            let position = (input_offset, output_offset);
            if let Some(chunk) = chunks.get_mut(origin.as_slice()) {
                chunk.offsets.push(position);
            } else {
                chunks.insert(
                    origin.clone(),
                    ChunkGather {
                        offsets: vec![position],
                        storage: None,
                    },
                );
            }
            output_offset = output_offset
                .checked_add(element_size)
                .ok_or_else(|| Error::InvalidFormat("chunk selection exceeds its output".into()))?;
            Ok(())
        })?;
        if expected_count.is_some_and(|expected| count != expected) {
            return Err(Error::InvalidFormat(
                "chunk selection yielded an unexpected number of elements".into(),
            ));
        }
        let mut output = Self::filled_data(count, element_size, info)?;
        if chunks.is_empty() {
            return Ok(output);
        }

        let index_type = info
            .layout
            .chunk_index_type
            .or_else(|| (info.layout.version <= 3).then_some(ChunkIndexType::BTreeV1));
        match index_type {
            Some(ChunkIndexType::BTreeV1) => {
                let mut guard = self.inner.lock();
                let mut cache = super::chunk_btree_v1::ChunkBTreeLookupCache::default();
                for (origin, chunk) in &mut chunks {
                    chunk.storage = Self::lookup_btree_v1_chunk(
                        &mut guard.reader,
                        idx_addr,
                        shape.len(),
                        chunk_dims,
                        element_size,
                        origin,
                        &mut cache,
                    )?
                    .map(|record| (record.chunk_addr, record.chunk_size, record.filter_mask));
                }
            }
            Some(ChunkIndexType::Implicit) => {
                Self::validate_implicit_chunk_filters(info)?;
                let grid = Self::stored_chunk_grid(info, chunk_dims)?;
                let size = u64_from_usize(chunk_bytes, "implicit chunk size")?;
                for (origin, chunk) in &mut chunks {
                    let slot = u64_from_usize(grid.index(origin)?, "implicit chunk index")?;
                    let addr = slot
                        .checked_mul(size)
                        .and_then(|offset| idx_addr.checked_add(offset))
                        .ok_or_else(|| {
                            Error::InvalidFormat("implicit chunk address overflow".into())
                        })?;
                    chunk.storage = Some((addr, size, 0));
                }
            }
            _ => self.visit_chunk_infos(|offset, mask, addr, size| {
                if let Some(chunk) = chunks.get_mut(offset) {
                    chunk.storage = Some((addr, size, mask));
                }
                Ok(())
            })?,
        }

        let ctx = ChunkReadContext {
            idx_addr,
            data_dims: shape,
            chunk_dims,
            chunk_bytes,
            element_size,
            total_bytes: output.len(),
        };
        let mut guard = self.inner.lock();
        let mut stored = Vec::new();
        let mut decoded = Vec::new();
        for (origin, chunk) in chunks {
            let Some((addr, size, mask)) = chunk.storage else {
                continue;
            };
            if crate::io::reader::is_undef_addr(addr) {
                continue;
            }
            guard
                .reader
                .ensure_range_in_file(addr, size, "stored chunk")?;
            stored.resize(usize_from_u64(size, "stored chunk size")?, 0);
            guard.reader.seek(addr)?;
            guard.reader.read_exact(&mut stored)?;
            let payload = if let Some(pipeline) = Self::chunk_filter_pipeline(info, &ctx, &origin) {
                filters::apply_pipeline_reverse_with_mask_expected_into(
                    &stored,
                    pipeline,
                    element_size,
                    mask,
                    chunk_bytes,
                    &mut decoded,
                )?;
                &decoded
            } else {
                &stored
            };
            for (input, dest) in chunk.offsets {
                let source = payload
                    .get(input..)
                    .and_then(|bytes| bytes.get(..element_size))
                    .ok_or_else(|| {
                        Error::InvalidFormat(
                            "chunk data is shorter than selected point offset".into(),
                        )
                    })?;
                output[dest..dest + element_size].copy_from_slice(source);
            }
        }
        Ok(output)
    }

    pub(super) fn read_chunked_hyperslab_direct_into(
        &self,
        info: &DatasetInfo,
        shape: &[u64],
        dims: &[crate::hl::selection::HyperslabDim],
        elem_size: usize,
        raw_out: &mut [u8],
        io_threads: bool,
    ) -> Result<bool> {
        if info.layout.layout_class != LayoutClass::Chunked
            || dims.len() != shape.len()
            || dims
                .iter()
                .any(|dim| dim.stride != 1 || (dim.block != 1 && dim.count != 1))
        {
            return Ok(false);
        }
        if info.layout.chunk_index_type == Some(ChunkIndexType::Implicit) {
            Self::validate_implicit_chunk_filters(info)?;
        }

        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_ref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(shape, raw_chunk_dims)?;
        if chunk_dims.len() != shape.len() {
            return Ok(false);
        }

        let mut sel_start = Vec::with_capacity(dims.len());
        let mut sel_end = Vec::with_capacity(dims.len());
        let mut out_shape = Vec::with_capacity(dims.len());
        for (dim, &extent) in dims.iter().zip(shape) {
            let output_count = dim.count.checked_mul(dim.block).ok_or_else(|| {
                Error::InvalidFormat("hyperslab output dimension overflow".into())
            })?;
            let end = dim
                .start
                .checked_add(output_count)
                .ok_or_else(|| Error::InvalidFormat("hyperslab end overflow".into()))?;
            if end > extent {
                return Ok(false);
            }
            sel_start.push(usize_from_u64(dim.start, "hyperslab start")?);
            sel_end.push(usize_from_u64(end, "hyperslab end")?);
            out_shape.push(usize_from_u64(output_count, "hyperslab count")?);
        }

        Self::filled_data_into(raw_out.len() / elem_size, elem_size, info, raw_out)?;

        let mut reads = Vec::new();
        let is_v1_btree = matches!(info.layout.chunk_index_type, Some(ChunkIndexType::BTreeV1))
            || (info.layout.chunk_index_type.is_none() && info.layout.version <= 3);
        if is_v1_btree {
            let Some(idx_addr) = info.layout.chunk_index_addr else {
                return Ok(true);
            };
            if crate::io::reader::is_undef_addr(idx_addr) {
                return Ok(true);
            }
            let mut guard = self.inner.lock();
            Self::collect_selected_btree_v1_chunk_reads(
                &mut guard.reader,
                idx_addr,
                shape,
                chunk_dims,
                elem_size,
                &sel_start,
                &sel_end,
                &mut reads,
            )?;
        } else {
            self.visit_chunk_infos(|offset, filter_mask, addr, size| {
                if offset.len() != shape.len() || crate::io::reader::is_undef_addr(addr) {
                    return Ok(());
                }
                if Self::chunk_intersects_hyperslab(
                    offset, chunk_dims, shape, &sel_start, &sel_end,
                )? {
                    reads.push(ChunkRead {
                        coords: offset.to_vec(),
                        filter_mask,
                        addr,
                        size: usize_from_u64(size, "chunk size")?,
                    });
                }
                Ok(())
            })?;
        }
        if reads.is_empty() {
            return Ok(true);
        }

        let chunk_bytes = Self::chunk_byte_len(raw_chunk_dims, chunk_dims, elem_size)?;
        // H5D__chunk_read: only use threads if more than one chunk is selected.
        if reads.len() > 1 {
            if let Some(workers) = Self::chunk_may_use_threading(info, chunk_bytes, io_threads) {
                if let Some(_section) = crate::engine::threading::H5TSConcurrentSection::enter() {
                    let io = ThreadedChunkIo {
                        info,
                        chunk_dims,
                        shape,
                        sel_start: &sel_start,
                        sel_end: &sel_end,
                        out_shape: &out_shape,
                        elem_size,
                        chunk_bytes,
                    };
                    self.chunk_read_threaded(&io, &reads, workers.min(reads.len()), raw_out)?;
                    return Ok(true);
                }
            }
        }
        let mut guard = self.inner.lock();
        let mut chunk_scratch = Vec::new();
        for read in reads {
            guard
                .reader
                .ensure_range_in_file(read.addr, read.size as u64, "chunk")?;
            guard.reader.seek(read.addr)?;
            chunk_scratch.resize(read.size, 0);
            guard.reader.read_exact(&mut chunk_scratch)?;

            if let Some(ref pipeline) = info.filter_pipeline {
                if !pipeline.filters.is_empty()
                    && !chunk_skips_filters(
                        info.layout.chunk_flags,
                        &info.dataspace.dims,
                        chunk_dims,
                        &read.coords,
                    )
                {
                    let filtered = filters::apply_pipeline_reverse_with_mask_expected(
                        &chunk_scratch,
                        pipeline,
                        elem_size,
                        read.filter_mask,
                        chunk_bytes,
                    )?;
                    Self::copy_chunk_hyperslab_intersection(
                        &filtered,
                        &read.coords,
                        chunk_dims,
                        shape,
                        &sel_start,
                        &sel_end,
                        &out_shape,
                        elem_size,
                        raw_out,
                    )?;
                    continue;
                }
            }

            Self::copy_chunk_hyperslab_intersection(
                &chunk_scratch,
                &read.coords,
                chunk_dims,
                shape,
                &sel_start,
                &sel_end,
                &out_shape,
                elem_size,
                raw_out,
            )?;
        }
        Ok(true)
    }

    /// `H5D__chunk_may_use_threading` (upstream 1d946c7028): the global thread
    /// pool must exist, no concurrent section may be running, and the
    /// transfer must allow I/O threads. The Rust file drivers and filters never
    /// re-enter the library and there is no MPI driver, so those checks always
    /// pass. As in `H5D__chunk_read`, an unfiltered chunk is only read on a
    /// worker when it fits in the chunk cache; larger ones are read straight
    /// into the application buffer by the serial path.
    fn chunk_may_use_threading(
        info: &DatasetInfo,
        chunk_bytes: usize,
        io_threads: bool,
    ) -> Option<usize> {
        let workers = crate::engine::threading::H5TS_pool_threads();
        if workers == 0 || crate::engine::threading::H5TS_currently_concurrent() || !io_threads {
            return None;
        }
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        if !filtered && chunk_bytes > crate::engine::file_api::H5F_rdcc_nbytes() {
            return None;
        }
        Some(workers)
    }

    /// Run `H5D__chunk_thread_read` for every selected chunk on `workers`
    /// threads. Each worker takes the next chunk until none remain. As in
    /// libhdf5, a failed chunk does not stop the others; the read then fails
    /// with the first error reported.
    fn chunk_read_threaded(
        &self,
        io: &ThreadedChunkIo<'_>,
        reads: &[ChunkRead],
        workers: usize,
        raw_out: &mut [u8],
    ) -> Result<()> {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let output = parking_lot::Mutex::new(raw_out);
        let first_error = parking_lot::Mutex::new(None::<Error>);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let mut chunk = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(read) = reads.get(index) else {
                            break;
                        };
                        if let Err(err) = self.chunk_thread_read(io, read, &mut chunk, &output) {
                            first_error.lock().get_or_insert(err);
                        }
                    }
                });
            }
        });
        match first_error.into_inner() {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// `H5D__chunk_thread_read`: read one chunk from the file while holding
    /// the file lock, run the filter pipeline without it, then scatter the
    /// chunk into the application buffer under the output lock.
    fn chunk_thread_read(
        &self,
        io: &ThreadedChunkIo<'_>,
        read: &ChunkRead,
        chunk: &mut Vec<u8>,
        output: &parking_lot::Mutex<&mut [u8]>,
    ) -> Result<()> {
        {
            let mut guard = self.inner.lock();
            guard
                .reader
                .ensure_range_in_file(read.addr, read.size as u64, "chunk")?;
            guard.reader.seek(read.addr)?;
            chunk.resize(read.size, 0);
            guard.reader.read_exact(chunk)?;
        }

        let unfiltered;
        let data: &[u8] = match io.info.filter_pipeline {
            Some(ref pipeline)
                if !pipeline.filters.is_empty()
                    && !chunk_skips_filters(
                        io.info.layout.chunk_flags,
                        &io.info.dataspace.dims,
                        io.chunk_dims,
                        &read.coords,
                    ) =>
            {
                unfiltered = filters::apply_pipeline_reverse_with_mask_expected(
                    chunk,
                    pipeline,
                    io.elem_size,
                    read.filter_mask,
                    io.chunk_bytes,
                )?;
                &unfiltered
            }
            _ => chunk,
        };

        let mut out = output.lock();
        Self::copy_chunk_hyperslab_intersection(
            data,
            &read.coords,
            io.chunk_dims,
            io.shape,
            io.sel_start,
            io.sel_end,
            io.out_shape,
            io.elem_size,
            &mut out,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_selected_btree_v1_chunk_reads<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        idx_addr: u64,
        shape: &[u64],
        chunk_dims: &[u64],
        elem_size: usize,
        sel_start: &[usize],
        sel_end: &[usize],
        reads: &mut Vec<ChunkRead>,
    ) -> Result<()> {
        let mut range_starts = Vec::with_capacity(shape.len());
        let mut range_ends = Vec::with_capacity(shape.len());
        for ((&chunk_dim, &start), &end) in chunk_dims.iter().zip(sel_start).zip(sel_end) {
            if start == end {
                return Ok(());
            }
            let chunk_dim = usize_from_u64(chunk_dim, "chunk dimension")?;
            if chunk_dim == 0 {
                return Err(Error::InvalidFormat("chunk dimension is zero".into()));
            }
            range_starts.push(start / chunk_dim);
            range_ends.push((end - 1) / chunk_dim);
        }

        let mut chunk_index = range_starts.clone();
        let mut chunk_origin = vec![0u64; shape.len()];
        let mut cache = super::chunk_btree_v1::ChunkBTreeLookupCache::default();
        loop {
            for (dim, origin) in chunk_origin.iter_mut().enumerate() {
                let chunk_dim = usize_from_u64(chunk_dims[dim], "chunk dimension")?;
                let origin_usize = chunk_index[dim]
                    .checked_mul(chunk_dim)
                    .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
                *origin = u64_from_usize(origin_usize, "chunk coordinate")?;
            }

            if let Some(record) = Self::lookup_btree_v1_chunk(
                reader,
                idx_addr,
                shape.len(),
                chunk_dims,
                elem_size,
                &chunk_origin,
                &mut cache,
            )? {
                reads.push(ChunkRead {
                    coords: record.coords,
                    filter_mask: record.filter_mask,
                    addr: record.chunk_addr,
                    size: usize_from_u64(record.chunk_size, "chunk size")?,
                });
            }

            if !increment_chunk_index(&mut chunk_index, &range_starts, &range_ends) {
                break;
            }
        }

        Ok(())
    }

    pub(super) fn read_chunked_into<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        total_bytes: usize,
        out: &mut [u8],
    ) -> Result<()> {
        if out.len() != total_bytes {
            return Err(Error::InvalidFormat(format!(
                "chunked output buffer has {} bytes, expected {total_bytes}",
                out.len()
            )));
        }
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let data_dims = &info.dataspace.dims;
        let chunk_dims = info
            .layout
            .chunk_dims
            .as_ref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_data_dims = Self::chunk_data_dims(data_dims, chunk_dims)?;
        let chunk_bytes = Self::chunk_byte_len(chunk_dims, chunk_data_dims, element_size)?;
        let idx_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing index address".into()))?;

        if crate::io::reader::is_undef_addr(idx_addr) {
            return Self::filled_data_into(total_bytes / element_size, element_size, info, out);
        }

        let chunk_ctx = ChunkReadContext {
            idx_addr,
            data_dims,
            chunk_dims: chunk_data_dims,
            chunk_bytes,
            element_size,
            total_bytes,
        };

        match info.layout.chunk_index_type {
            Some(ChunkIndexType::SingleChunk) => {
                Self::read_single_chunk_into(reader, info, &chunk_ctx, out)
            }
            Some(ChunkIndexType::BTreeV1) => {
                Self::read_chunked_btree_v1_into(reader, info, &chunk_ctx, out)
            }
            Some(ChunkIndexType::Implicit) => {
                Self::read_chunked_implicit_into(reader, info, &chunk_ctx, out)
            }
            Some(ChunkIndexType::FixedArray) => {
                Self::read_chunked_fixed_array_into(reader, info, &chunk_ctx, out)
            }
            Some(ChunkIndexType::ExtensibleArray) => {
                Self::read_chunked_extensible_array_into(reader, info, &chunk_ctx, out)
            }
            Some(ChunkIndexType::BTreeV2) => {
                Self::read_chunked_btree_v2_into(reader, info, &chunk_ctx, out)
            }
            None if info.layout.version <= 3 => {
                Self::read_chunked_btree_v1_into(reader, info, &chunk_ctx, out)
            }
            _ => {
                let data = Self::read_chunked_with_index(reader, info, &chunk_ctx)?;
                out.copy_from_slice(&data);
                Ok(())
            }
        }
    }

    fn chunk_intersects_hyperslab(
        coords: &[u64],
        chunk_dims: &[u64],
        shape: &[u64],
        sel_start: &[usize],
        sel_end: &[usize],
    ) -> Result<bool> {
        for (((&coord, &chunk_dim), &extent), (&start, &end)) in coords
            .iter()
            .zip(chunk_dims)
            .zip(shape)
            .zip(sel_start.iter().zip(sel_end))
        {
            let chunk_start = usize_from_u64(coord, "chunk coordinate")?;
            let chunk_end = chunk_start
                .checked_add(usize_from_u64(chunk_dim, "chunk dimension")?)
                .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?
                .min(usize_from_u64(extent, "dataset dimension")?);
            if chunk_start >= end || chunk_end <= start {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_chunk_hyperslab_intersection(
        chunk_data: &[u8],
        coords: &[u64],
        chunk_dims: &[u64],
        shape: &[u64],
        sel_start: &[usize],
        sel_end: &[usize],
        out_shape: &[usize],
        elem_size: usize,
        raw_out: &mut [u8],
    ) -> Result<()> {
        let rank = shape.len();
        if rank == 0 {
            if raw_out.len() == elem_size && chunk_data.len() >= elem_size {
                raw_out.copy_from_slice(&chunk_data[..elem_size]);
            }
            return Ok(());
        }

        let mut chunk_start = Vec::with_capacity(rank);
        let mut inter_start = Vec::with_capacity(rank);
        let mut inter_end = Vec::with_capacity(rank);
        for (((&coord, &chunk_dim), &extent), (&start, &end)) in coords
            .iter()
            .zip(chunk_dims)
            .zip(shape)
            .zip(sel_start.iter().zip(sel_end))
        {
            let c_start = usize_from_u64(coord, "chunk coordinate")?;
            let c_end = c_start
                .checked_add(usize_from_u64(chunk_dim, "chunk dimension")?)
                .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?
                .min(usize_from_u64(extent, "dataset dimension")?);
            let i_start = c_start.max(start);
            let i_end = c_end.min(end);
            if i_start >= i_end {
                return Ok(());
            }
            chunk_start.push(c_start);
            inter_start.push(i_start);
            inter_end.push(i_end);
        }

        // Stored chunks always hold the full chunk extent, even edge chunks that
        // stick out past the dataset shape, so strides come from the full chunk
        // dimensions, not the clipped extent.
        let chunk_shape = chunk_dims
            .iter()
            .map(|&dim| usize_from_u64(dim, "chunk dimension"))
            .collect::<Result<Vec<_>>>()?;
        let chunk_strides = row_major_strides_bytes(&chunk_shape, elem_size)?;
        let out_strides = row_major_strides_bytes(out_shape, elem_size)?;
        let last = rank - 1;
        let span_elems = inter_end[last] - inter_start[last];
        let span_bytes = span_elems
            .checked_mul(elem_size)
            .ok_or_else(|| Error::InvalidFormat("hyperslab span byte count overflow".into()))?;

        if rank == 1 {
            let src_offset = (inter_start[0] - chunk_start[0])
                .checked_mul(chunk_strides[0])
                .ok_or_else(|| Error::InvalidFormat("chunk input offset overflow".into()))?;
            let dst_offset = (inter_start[0] - sel_start[0])
                .checked_mul(out_strides[0])
                .ok_or_else(|| Error::InvalidFormat("selection output offset overflow".into()))?;
            copy_checked_span(chunk_data, raw_out, src_offset, dst_offset, span_bytes)?;
            return Ok(());
        }

        let outer_counts = inter_start[..last]
            .iter()
            .zip(&inter_end[..last])
            .map(|(&start, &end)| end - start)
            .collect::<Vec<_>>();
        let mut idx = vec![0usize; last];
        loop {
            let mut src_offset = 0usize;
            let mut dst_offset = 0usize;
            for dim in 0..last {
                let global = inter_start[dim]
                    .checked_add(idx[dim])
                    .ok_or_else(|| Error::InvalidFormat("hyperslab coordinate overflow".into()))?;
                src_offset = src_offset
                    .checked_add(
                        (global - chunk_start[dim])
                            .checked_mul(chunk_strides[dim])
                            .ok_or_else(|| {
                                Error::InvalidFormat("chunk input offset overflow".into())
                            })?,
                    )
                    .ok_or_else(|| Error::InvalidFormat("chunk input offset overflow".into()))?;
                dst_offset = dst_offset
                    .checked_add(
                        (global - sel_start[dim])
                            .checked_mul(out_strides[dim])
                            .ok_or_else(|| {
                                Error::InvalidFormat("selection output offset overflow".into())
                            })?,
                    )
                    .ok_or_else(|| {
                        Error::InvalidFormat("selection output offset overflow".into())
                    })?;
            }
            src_offset = src_offset
                .checked_add(
                    (inter_start[last] - chunk_start[last])
                        .checked_mul(chunk_strides[last])
                        .ok_or_else(|| {
                            Error::InvalidFormat("chunk input offset overflow".into())
                        })?,
                )
                .ok_or_else(|| Error::InvalidFormat("chunk input offset overflow".into()))?;
            dst_offset = dst_offset
                .checked_add(
                    (inter_start[last] - sel_start[last])
                        .checked_mul(out_strides[last])
                        .ok_or_else(|| {
                            Error::InvalidFormat("selection output offset overflow".into())
                        })?,
                )
                .ok_or_else(|| Error::InvalidFormat("selection output offset overflow".into()))?;
            copy_checked_span(chunk_data, raw_out, src_offset, dst_offset, span_bytes)?;

            if !increment_row_major_index(&mut idx, &outer_counts) {
                break;
            }
        }
        Ok(())
    }

    fn read_chunked_with_index<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> Result<Vec<u8>> {
        match info.layout.chunk_index_type {
            Some(ChunkIndexType::SingleChunk) => {
                let mut raw = Self::read_single_chunk_payload(
                    reader,
                    info,
                    chunk_ctx.idx_addr,
                    chunk_ctx.chunk_bytes,
                    chunk_ctx.element_size,
                )?;
                if Self::single_chunk_is_contiguous(chunk_ctx) {
                    if raw.len() < chunk_ctx.total_bytes {
                        return Err(Error::InvalidFormat(
                            "single-chunk data shorter than dataset size".into(),
                        ));
                    }
                    raw.truncate(chunk_ctx.total_bytes);
                    return Ok(raw);
                }
                let mut output = Self::scratch_output(chunk_ctx.total_bytes);
                Self::copy_single_chunk_to_output(&raw, chunk_ctx, &mut output)?;
                Ok(output)
            }
            Some(ChunkIndexType::BTreeV1) => Self::read_chunked_btree_v1(reader, info, chunk_ctx),
            Some(ChunkIndexType::Implicit) => Self::read_chunked_implicit(reader, info, chunk_ctx),
            Some(ChunkIndexType::FixedArray) => {
                Self::read_chunked_fixed_array(reader, info, chunk_ctx)
            }
            Some(ChunkIndexType::ExtensibleArray) => {
                Self::read_chunked_extensible_array(reader, info, chunk_ctx)
            }
            Some(ChunkIndexType::BTreeV2) => Self::read_chunked_btree_v2(reader, info, chunk_ctx),
            None if info.layout.version <= 3 => {
                Self::read_chunked_btree_v1(reader, info, chunk_ctx)
            }
            None => Err(Error::InvalidFormat(
                "chunked dataset missing chunk index type".into(),
            )),
        }
    }

    pub(super) fn chunk_data_dims<'a>(
        data_dims: &[u64],
        chunk_dims: &'a [u64],
    ) -> Result<&'a [u64]> {
        let ndims = data_dims.len();
        if chunk_dims.len() == ndims + 1 {
            Ok(&chunk_dims[..ndims])
        } else if chunk_dims.len() == ndims {
            Ok(chunk_dims)
        } else {
            Err(Error::InvalidFormat(format!(
                "chunk dims rank {} does not match dataspace rank {}",
                chunk_dims.len(),
                ndims
            )))
        }
    }

    pub(super) fn chunk_byte_len(
        chunk_dims: &[u64],
        chunk_data_dims: &[u64],
        element_size: usize,
    ) -> Result<usize> {
        if chunk_dims.len() == chunk_data_dims.len() + 1 {
            let bytes = chunk_dims
                .iter()
                .copied()
                .try_fold(1u64, |a, b| a.checked_mul(b))
                .ok_or_else(|| Error::InvalidFormat("chunk byte size overflow".into()))?;
            return usize_from_u64(bytes, "chunk byte size");
        }

        let chunk_elements: u64 = chunk_data_dims
            .iter()
            .copied()
            .try_fold(1u64, |a, b| a.checked_mul(b))
            .ok_or_else(|| Error::InvalidFormat("chunk dimension product overflow".into()))?;
        usize_from_u64(chunk_elements, "chunk element count")?
            .checked_mul(element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk byte size overflow".into()))
    }

    pub(in crate::hl) fn read_single_chunk_payload<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_addr: u64,
        chunk_bytes: usize,
        element_size: usize,
    ) -> Result<Vec<u8>> {
        reader.seek(chunk_addr)?;
        let read_size = usize_from_u64(
            info.layout
                .single_chunk_filtered_size
                .unwrap_or(u64_from_usize(chunk_bytes, "single-chunk size")?),
            "single-chunk size",
        )?;
        reader.ensure_range_in_file(chunk_addr, read_size as u64, "single chunk")?;
        let mut raw = vec![0u8; read_size];
        reader.read_bytes_into(&mut raw)?;

        let flags = info.layout.chunk_flags;
        let skip_filters = if flags.unwrap_or(0) & DONT_FILTER_PARTIAL_BOUND_CHUNKS != 0 {
            let data_dims = &info.dataspace.dims;
            let chunk_dims = info.layout.chunk_dims.as_deref().ok_or_else(|| {
                Error::InvalidFormat("single-chunk layout is missing chunk dimensions".into())
            })?;
            chunk_skips_filters(
                flags,
                data_dims,
                Self::chunk_data_dims(data_dims, chunk_dims)?,
                &vec![0; data_dims.len()],
            )
        } else {
            false
        };
        if let Some(ref pipeline) = info.filter_pipeline {
            if !pipeline.filters.is_empty() && !skip_filters {
                raw = filters::apply_pipeline_reverse_with_mask_expected(
                    &raw,
                    pipeline,
                    element_size,
                    info.layout.single_chunk_filter_mask.unwrap_or(0),
                    chunk_bytes,
                )?;
            }
        }

        if raw.len() < chunk_bytes {
            return Err(Error::InvalidFormat(
                "single-chunk data shorter than chunk extent".into(),
            ));
        }
        raw.truncate(chunk_bytes);
        Ok(raw)
    }

    fn read_single_chunk_into<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
        out: &mut [u8],
    ) -> Result<()> {
        let filtered = info
            .filter_pipeline
            .as_ref()
            .map(|pipeline| !pipeline.filters.is_empty())
            .unwrap_or(false);
        if !filtered && Self::single_chunk_is_contiguous(chunk_ctx) {
            let read_size = usize_from_u64(
                info.layout
                    .single_chunk_filtered_size
                    .unwrap_or(u64_from_usize(chunk_ctx.chunk_bytes, "single-chunk size")?),
                "single-chunk size",
            )?;
            if read_size < out.len() {
                return Err(Error::InvalidFormat(
                    "single-chunk data shorter than dataset size".into(),
                ));
            }
            reader.seek(chunk_ctx.idx_addr)?;
            reader.read_exact(out)?;
            if read_size > out.len() {
                reader.skip(u64_from_usize(
                    read_size - out.len(),
                    "single-chunk trailing bytes",
                )?)?;
            }
            return Ok(());
        }

        let raw = Self::read_single_chunk_payload(
            reader,
            info,
            chunk_ctx.idx_addr,
            chunk_ctx.chunk_bytes,
            chunk_ctx.element_size,
        )?;
        Self::copy_single_chunk_to_output(&raw, chunk_ctx, out)
    }

    fn single_chunk_is_contiguous(chunk_ctx: &ChunkReadContext<'_>) -> bool {
        chunk_ctx.data_dims.get(1..) == chunk_ctx.chunk_dims.get(1..)
    }

    fn copy_single_chunk_to_output(
        raw: &[u8],
        chunk_ctx: &ChunkReadContext<'_>,
        out: &mut [u8],
    ) -> Result<()> {
        if Self::single_chunk_is_contiguous(chunk_ctx) {
            let prefix = raw.get(..out.len()).ok_or_else(|| {
                Error::InvalidFormat("single-chunk data shorter than dataset size".into())
            })?;
            out.copy_from_slice(prefix);
            return Ok(());
        }
        let origin = vec![0; chunk_ctx.data_dims.len()];
        Self::copy_chunk_to_output(
            raw,
            &origin,
            chunk_ctx.data_dims,
            chunk_ctx.chunk_dims,
            chunk_ctx.element_size,
            out,
        )
    }

    pub(super) fn read_chunked_implicit<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> Result<Vec<u8>> {
        let mut output = Self::scratch_output(chunk_ctx.total_bytes);
        Self::read_chunked_implicit_into(reader, info, chunk_ctx, &mut output)?;
        Ok(output)
    }

    pub(super) fn read_chunked_implicit_into<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
        output: &mut [u8],
    ) -> Result<()> {
        if output.len() != chunk_ctx.total_bytes {
            return Err(Error::InvalidFormat(format!(
                "implicit chunk output buffer has {} bytes, expected {}",
                output.len(),
                chunk_ctx.total_bytes
            )));
        }
        Self::validate_implicit_chunk_filters(info)?;

        let ndims = chunk_ctx.data_dims.len();
        let chunks_per_dim = Self::chunks_per_dim(chunk_ctx.data_dims, chunk_ctx.chunk_dims)?;
        let stored_grid = Self::stored_chunk_grid(info, chunk_ctx.chunk_dims)?;
        let total_chunks: usize = chunks_per_dim
            .iter()
            .try_fold(1usize, |acc, &count| acc.checked_mul(count))
            .ok_or_else(|| Error::InvalidFormat("chunk count overflow".into()))?;

        if !Self::can_skip_chunk_prefill_for_implicit_1d(chunk_ctx)? {
            Self::filled_data_into(
                chunk_ctx.total_bytes / chunk_ctx.element_size,
                chunk_ctx.element_size,
                info,
                output,
            )?;
        }
        let chunk_bytes_u64 = u64_from_usize(chunk_ctx.chunk_bytes, "implicit chunk byte size")?;
        let mut compressed_scratch = Vec::new();
        let mut shuffle_scratch = Vec::new();
        let mut raw_scratch = Vec::new();
        let mut coords = Vec::with_capacity(ndims);
        let handled = if Self::implicit_index_uses_unfiltered_coalescing(info, chunk_ctx) {
            Self::try_read_coalesced_implicit_unfiltered_chunks_1d(
                reader,
                info,
                chunk_ctx,
                total_chunks,
                chunk_bytes_u64,
                output,
            )?
        } else {
            Vec::new()
        };

        for chunk_index in 0..total_chunks {
            if handled.get(chunk_index).copied().unwrap_or(false) {
                continue;
            }
            Self::implicit_chunk_coords_into(
                chunk_index,
                chunk_ctx.chunk_dims,
                &chunks_per_dim,
                &mut coords,
            )?;
            let stored_index = stored_grid.index(&coords)?;
            let offset =
                Self::implicit_chunk_offset(chunk_ctx.idx_addr, stored_index, chunk_bytes_u64)?;
            if Self::try_read_full_chunk_1d_into_output(
                reader,
                info,
                chunk_ctx,
                &coords,
                offset,
                chunk_ctx.chunk_bytes,
                0,
                output,
                &mut compressed_scratch,
                &mut shuffle_scratch,
            )? {
                continue;
            }
            reader.seek(offset)?;
            raw_scratch.resize(chunk_ctx.chunk_bytes, 0);
            reader.read_bytes_into(&mut raw_scratch)?;
            Self::copy_chunk_to_output(
                &raw_scratch,
                &coords,
                chunk_ctx.data_dims,
                chunk_ctx.chunk_dims,
                chunk_ctx.element_size,
                output,
            )?;
        }

        Ok(())
    }

    fn validate_implicit_chunk_filters(info: &DatasetInfo) -> Result<()> {
        if info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty())
        {
            return Err(Error::Unsupported(
                "v4 implicit chunk index with filters is not implemented".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn has_full_chunk_coverage_1d(
        chunk_records: &[ChunkBTreeRecord],
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> Result<bool> {
        if chunk_ctx.data_dims.len() != 1 || chunk_ctx.chunk_dims.len() != 1 {
            return Ok(false);
        }

        let data_size = usize_from_u64(chunk_ctx.data_dims[0], "dataset dimension")?;
        let chunk_size = usize_from_u64(chunk_ctx.chunk_dims[0], "chunk dimension")?;
        if chunk_size == 0 {
            return Ok(false);
        }
        let expected_chunks = data_size.div_ceil(chunk_size);
        if chunk_records.len() != expected_chunks {
            return Ok(false);
        }

        for (index, record) in chunk_records.iter().enumerate() {
            if record.coords.len() != 1 {
                return Ok(false);
            }
            let expected_start = index
                .checked_mul(chunk_size)
                .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
            if usize_from_u64(record.coords[0], "chunk coordinate")? != expected_start {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn can_skip_chunk_prefill_for_implicit_1d(
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> Result<bool> {
        Ok(Self::expected_chunk_count_1d(chunk_ctx)?.is_some())
    }

    pub(super) fn expected_chunk_count_1d(
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> Result<Option<usize>> {
        if chunk_ctx.data_dims.len() != 1 || chunk_ctx.chunk_dims.len() != 1 {
            return Ok(None);
        }
        let data_size = usize_from_u64(chunk_ctx.data_dims[0], "dataset dimension")?;
        let chunk_size = usize_from_u64(chunk_ctx.chunk_dims[0], "chunk dimension")?;
        if chunk_size == 0 {
            return Ok(None);
        }
        Ok(Some(data_size.div_ceil(chunk_size)))
    }

    fn implicit_index_uses_unfiltered_coalescing(
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> bool {
        chunk_ctx.data_dims.len() == 1
            && chunk_ctx.chunk_dims.len() == 1
            && info
                .filter_pipeline
                .as_ref()
                .map(|pipeline| pipeline.filters.is_empty())
                .unwrap_or(true)
    }

    pub(super) fn try_read_coalesced_linear_index_unfiltered_chunks_1d<'a, R, I>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
        elements: I,
        size_context: &'static str,
        output: &mut [u8],
    ) -> Result<Vec<bool>>
    where
        R: Read + Seek,
        I: IntoIterator<Item = &'a FixedArrayElement>,
    {
        let mut handled = Vec::new();
        if !Self::can_direct_read_linear_index_unfiltered_chunks(info, chunk_ctx) {
            return Ok(handled);
        }

        let default_read_size = u64_from_usize(chunk_ctx.chunk_bytes, size_context)?;
        let mut run: Option<(u64, usize, usize)> = None;
        let mut run_start_index = 0usize;
        let mut run_end_index = 0usize;

        for (chunk_index, element) in elements.into_iter().enumerate() {
            handled.push(false);
            let read_size =
                usize_from_u64(element.nbytes.unwrap_or(default_read_size), size_context)?;
            let dst_range =
                if crate::io::reader::is_undef_addr(element.addr) || element.filter_mask != 0 {
                    None
                } else {
                    Self::linear_index_chunk_1d_output_range(chunk_index, chunk_ctx, output.len())?
                };

            let Some(dst_range) = dst_range else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            };
            if read_size != dst_range.len() {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            }

            let can_extend = run
                .as_ref()
                .and_then(|&(file_start, dst_start, len)| {
                    let next_file = file_start.checked_add(u64::try_from(len).ok()?)?;
                    let next_dst = dst_start.checked_add(len)?;
                    Some(element.addr == next_file && dst_range.start == next_dst)
                })
                .unwrap_or(false);

            if can_extend {
                if let Some((_, _, len)) = run.as_mut() {
                    *len = len.checked_add(read_size).ok_or_else(|| {
                        Error::InvalidFormat("coalesced chunk read overflow".into())
                    })?;
                }
            } else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                run = Some((element.addr, dst_range.start, read_size));
                run_start_index = chunk_index;
            }
            run_end_index = chunk_index + 1;
        }

        Self::flush_linear_coalesced_run_and_mark(
            reader,
            output,
            run.take(),
            &mut handled,
            run_start_index,
            run_end_index,
        )?;
        Ok(handled)
    }

    fn try_read_coalesced_implicit_unfiltered_chunks_1d<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
        total_chunks: usize,
        chunk_bytes_u64: u64,
        output: &mut [u8],
    ) -> Result<Vec<bool>> {
        if !Self::can_direct_read_linear_index_unfiltered_chunks(info, chunk_ctx) {
            return Ok(Vec::new());
        }

        let mut handled = vec![false; total_chunks];
        let mut run: Option<(u64, usize, usize)> = None;
        let mut run_start_index = 0usize;
        let mut run_end_index = 0usize;

        for chunk_index in 0..total_chunks {
            let offset =
                Self::implicit_chunk_offset(chunk_ctx.idx_addr, chunk_index, chunk_bytes_u64)?;
            let Some(dst_range) =
                Self::linear_index_chunk_1d_output_range(chunk_index, chunk_ctx, output.len())?
            else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            };
            if chunk_ctx.chunk_bytes != dst_range.len() {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            }

            let can_extend = run
                .as_ref()
                .and_then(|&(file_start, dst_start, len)| {
                    let next_file = file_start.checked_add(u64::try_from(len).ok()?)?;
                    let next_dst = dst_start.checked_add(len)?;
                    Some(offset == next_file && dst_range.start == next_dst)
                })
                .unwrap_or(false);

            if can_extend {
                if let Some((_, _, len)) = run.as_mut() {
                    *len = len.checked_add(chunk_ctx.chunk_bytes).ok_or_else(|| {
                        Error::InvalidFormat("coalesced chunk read overflow".into())
                    })?;
                }
            } else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                run = Some((offset, dst_range.start, chunk_ctx.chunk_bytes));
                run_start_index = chunk_index;
            }
            run_end_index = chunk_index + 1;
        }

        Self::flush_linear_coalesced_run_and_mark(
            reader,
            output,
            run.take(),
            &mut handled,
            run_start_index,
            run_end_index,
        )?;
        Ok(handled)
    }

    fn can_direct_read_linear_index_unfiltered_chunks(
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> bool {
        chunk_ctx.data_dims.len() == 1
            && chunk_ctx.chunk_dims.len() == 1
            && info
                .filter_pipeline
                .as_ref()
                .map(|pipeline| pipeline.filters.is_empty())
                .unwrap_or(true)
    }

    pub(super) fn try_read_coalesced_borrowed_unfiltered_chunks_1d<'a, R, I>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
        total_chunks: usize,
        reads: I,
        output: &mut [u8],
    ) -> Result<Vec<bool>>
    where
        R: Read + Seek,
        I: IntoIterator<Item = Result<BorrowedChunkPayloadRead<'a>>>,
    {
        if !Self::can_direct_read_borrowed_unfiltered_chunks(info, chunk_ctx) {
            return Ok(Vec::new());
        }

        let mut handled = vec![false; total_chunks];
        let mut run: Option<(u64, usize, usize)> = None;
        let mut run_start_index = 0usize;
        let mut run_end_index = 0usize;

        for (chunk_index, read) in reads.into_iter().enumerate() {
            let read = read?;
            let dst_range = if crate::io::reader::is_undef_addr(read.addr) || read.filter_mask != 0
            {
                None
            } else {
                Self::borrowed_chunk_1d_output_range(read.coords, chunk_ctx, output.len())?
            };
            let Some(dst_range) = dst_range else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            };
            if read.read_size != dst_range.len() {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                continue;
            }

            let can_extend = run
                .as_ref()
                .and_then(|&(file_start, dst_start, len)| {
                    let next_file = file_start.checked_add(u64::try_from(len).ok()?)?;
                    let next_dst = dst_start.checked_add(len)?;
                    Some(read.addr == next_file && dst_range.start == next_dst)
                })
                .unwrap_or(false);

            if can_extend {
                if let Some((_, _, len)) = run.as_mut() {
                    *len = len.checked_add(read.read_size).ok_or_else(|| {
                        Error::InvalidFormat("coalesced chunk read overflow".into())
                    })?;
                }
            } else {
                Self::flush_linear_coalesced_run_and_mark(
                    reader,
                    output,
                    run.take(),
                    &mut handled,
                    run_start_index,
                    run_end_index,
                )?;
                run = Some((read.addr, dst_range.start, read.read_size));
                run_start_index = chunk_index;
            }
            run_end_index = chunk_index + 1;
        }

        Self::flush_linear_coalesced_run_and_mark(
            reader,
            output,
            run.take(),
            &mut handled,
            run_start_index,
            run_end_index,
        )?;
        Ok(handled)
    }

    fn can_direct_read_borrowed_unfiltered_chunks(
        info: &DatasetInfo,
        chunk_ctx: &ChunkReadContext<'_>,
    ) -> bool {
        chunk_ctx.data_dims.len() == 1
            && chunk_ctx.chunk_dims.len() == 1
            && info
                .filter_pipeline
                .as_ref()
                .map(|pipeline| pipeline.filters.is_empty())
                .unwrap_or(true)
    }

    fn borrowed_chunk_1d_output_range(
        coords: &[u64],
        chunk_ctx: &ChunkReadContext<'_>,
        output_len: usize,
    ) -> Result<Option<std::ops::Range<usize>>> {
        if coords.len() != 1 || chunk_ctx.data_dims.len() != 1 || chunk_ctx.chunk_dims.len() != 1 {
            return Ok(None);
        }

        let start = usize_from_u64(coords[0], "chunk coordinate")?;
        let chunk_size = usize_from_u64(chunk_ctx.chunk_dims[0], "chunk dimension")?;
        let data_size = usize_from_u64(chunk_ctx.data_dims[0], "dataset dimension")?;
        if start >= data_size {
            return Ok(None);
        }
        let end = start
            .checked_add(chunk_size)
            .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
        if end > data_size {
            return Ok(None);
        }

        let dst_offset = start
            .checked_mul(chunk_ctx.element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk copy offset overflow".into()))?;
        let dst_len = chunk_size
            .checked_mul(chunk_ctx.element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk copy size overflow".into()))?;
        let dst_end = dst_offset
            .checked_add(dst_len)
            .ok_or_else(|| Error::InvalidFormat("chunk copy end overflow".into()))?;
        if dst_end > output_len {
            return Ok(None);
        }
        Ok(Some(dst_offset..dst_end))
    }

    fn linear_index_chunk_1d_output_range(
        chunk_index: usize,
        chunk_ctx: &ChunkReadContext<'_>,
        output_len: usize,
    ) -> Result<Option<std::ops::Range<usize>>> {
        if chunk_ctx.data_dims.len() != 1 || chunk_ctx.chunk_dims.len() != 1 {
            return Ok(None);
        }

        let chunk_size = usize_from_u64(chunk_ctx.chunk_dims[0], "chunk dimension")?;
        let data_size = usize_from_u64(chunk_ctx.data_dims[0], "dataset dimension")?;
        let start = chunk_index
            .checked_mul(chunk_size)
            .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
        if start >= data_size {
            return Ok(None);
        }
        let end = start
            .checked_add(chunk_size)
            .ok_or_else(|| Error::InvalidFormat("chunk coordinate overflow".into()))?;
        if end > data_size {
            return Ok(None);
        }

        let dst_offset = start
            .checked_mul(chunk_ctx.element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk copy offset overflow".into()))?;
        let dst_len = chunk_size
            .checked_mul(chunk_ctx.element_size)
            .ok_or_else(|| Error::InvalidFormat("chunk copy size overflow".into()))?;
        let dst_end = dst_offset
            .checked_add(dst_len)
            .ok_or_else(|| Error::InvalidFormat("chunk copy end overflow".into()))?;
        if dst_end > output_len {
            return Ok(None);
        }
        Ok(Some(dst_offset..dst_end))
    }

    fn flush_linear_coalesced_run_and_mark<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        output: &mut [u8],
        run: Option<(u64, usize, usize)>,
        handled: &mut [bool],
        run_start_index: usize,
        run_end_index: usize,
    ) -> Result<()> {
        let Some((addr, dst_start, len)) = run else {
            return Ok(());
        };
        let dst_end = dst_start
            .checked_add(len)
            .ok_or_else(|| Error::InvalidFormat("coalesced chunk output overflow".into()))?;
        reader.seek(addr)?;
        reader.read_exact(&mut output[dst_start..dst_end])?;
        for is_handled in &mut handled[run_start_index..run_end_index] {
            *is_handled = true;
        }
        Ok(())
    }

    pub(super) fn implicit_chunk_offset(
        idx_addr: u64,
        chunk_index: usize,
        chunk_bytes: u64,
    ) -> Result<u64> {
        u64_from_usize(chunk_index, "implicit chunk index")?
            .checked_mul(chunk_bytes)
            .and_then(|off| idx_addr.checked_add(off))
            .ok_or_else(|| Error::InvalidFormat("implicit chunk address overflow".into()))
    }

    pub(super) fn scratch_output(total_bytes: usize) -> Vec<u8> {
        // This intentionally avoids the fill-value prefill cost, not allocation initialization.
        // Replacing it with uninitialized memory is an optimization opportunity that needs a
        // full proof that every selected chunk path writes all bytes before observation.
        vec![0; total_bytes]
    }

    pub(super) fn filtered_chunk_size_len(
        info: &DatasetInfo,
        chunk_bytes: usize,
        sizeof_size: usize,
    ) -> Result<usize> {
        if info.layout.version > 4 {
            return Ok(sizeof_size);
        }

        let bits = if chunk_bytes == 0 {
            0
        } else {
            usize::try_from(usize::BITS - chunk_bytes.leading_zeros())
                .map_err(|_| Error::InvalidFormat("chunk size bit count overflow".into()))?
        };
        Ok(((bits + 15) / 8).clamp(2, 8))
    }

    pub(super) fn stored_chunk_grid(info: &DatasetInfo, chunk_dims: &[u64]) -> Result<ChunkGrid> {
        let max_dims = info
            .dataspace
            .max_dims
            .as_deref()
            .unwrap_or(&info.dataspace.dims);
        ChunkGrid::new(max_dims, chunk_dims)
    }

    pub(super) fn chunks_per_dim(data_dims: &[u64], chunk_dims: &[u64]) -> Result<Vec<usize>> {
        if data_dims.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "dataset rank does not match chunk rank".into(),
            ));
        }
        data_dims
            .iter()
            .zip(chunk_dims)
            .map(|(&dim, &chunk)| {
                if chunk == 0 {
                    return Err(Error::InvalidFormat("zero chunk dimension".into()));
                }
                let count = dim
                    .checked_add(chunk - 1)
                    .ok_or_else(|| Error::InvalidFormat("chunk count overflow".into()))?
                    / chunk;
                usize_from_u64(count, "chunks per dimension")
            })
            .collect()
    }

    pub(super) fn implicit_chunk_coords_into(
        chunk_index: usize,
        chunk_dims: &[u64],
        chunks_per_dim: &[usize],
        coords: &mut Vec<u64>,
    ) -> Result<()> {
        if chunk_dims.len() != chunks_per_dim.len() {
            return Err(Error::InvalidFormat(
                "chunk dimension rank does not match chunk-count rank".into(),
            ));
        }
        let ndims = chunk_dims.len();
        let mut remaining = chunk_index;
        coords.clear();
        coords.resize(ndims, 0);

        for dim in (0..ndims).rev() {
            if chunks_per_dim[dim] == 0 {
                return Err(Error::InvalidFormat(
                    "chunks per dimension contains zero".into(),
                ));
            }
            let chunk_coord = remaining % chunks_per_dim[dim];
            remaining /= chunks_per_dim[dim];
            coords[dim] = u64_from_usize(chunk_coord, "implicit chunk coordinate")?
                .checked_mul(chunk_dims[dim])
                .ok_or_else(|| Error::InvalidFormat("implicit chunk coordinate overflow".into()))?;
        }

        Ok(())
    }
}

fn row_major_strides_bytes(dims: &[usize], elem_size: usize) -> Result<Vec<usize>> {
    if dims.is_empty() {
        return Ok(Vec::new());
    }
    let mut strides = vec![elem_size; dims.len()];
    for dim in (0..dims.len().saturating_sub(1)).rev() {
        strides[dim] = strides[dim + 1]
            .checked_mul(dims[dim + 1])
            .ok_or_else(|| Error::InvalidFormat("byte stride overflow".into()))?;
    }
    Ok(strides)
}

fn copy_checked_span(
    src: &[u8],
    dst: &mut [u8],
    src_offset: usize,
    dst_offset: usize,
    len: usize,
) -> Result<()> {
    let src_end = src_offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat("chunk input range overflow".into()))?;
    let dst_end = dst_offset
        .checked_add(len)
        .ok_or_else(|| Error::InvalidFormat("selection output range overflow".into()))?;
    let src_span = src
        .get(src_offset..src_end)
        .ok_or_else(|| Error::InvalidFormat("chunk input range out of bounds".into()))?;
    let dst_span = dst
        .get_mut(dst_offset..dst_end)
        .ok_or_else(|| Error::InvalidFormat("selection output range out of bounds".into()))?;
    dst_span.copy_from_slice(src_span);
    Ok(())
}

fn increment_row_major_index(idx: &mut [usize], limits: &[usize]) -> bool {
    for dim in (0..idx.len()).rev() {
        idx[dim] += 1;
        if idx[dim] < limits[dim] {
            return true;
        }
        idx[dim] = 0;
    }
    false
}

fn increment_chunk_index(idx: &mut [usize], starts: &[usize], ends: &[usize]) -> bool {
    for dim in (0..idx.len()).rev() {
        if idx[dim] < ends[dim] {
            idx[dim] += 1;
            return true;
        }
        idx[dim] = starts[dim];
    }
    false
}
