//! Per-chunk index lookups: find the storage of one chunk from its origin,
//! dispatching on the chunk index type. Mirrors libhdf5's `H5D__chunk_lookup`
//! and the index `get_addr` callbacks (`H5D__single_idx_get_addr`,
//! `H5D__none_idx_get_addr`, `H5D__btree_idx_get_addr`,
//! `H5D__farray_idx_get_addr`, `H5D__earray_idx_get_addr`,
//! `H5D__bt2_idx_get_addr`), so a small selection costs the chunks it
//! touches rather than a walk over the whole index.

use std::cmp::Ordering;
use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::format::btree_v2::BTreeV2Finder;
use crate::format::chunk_grid::ChunkGrid;
use crate::format::extensible_array::ExtensibleArrayLookup;
use crate::format::fixed_array::{FixedArrayElement, FixedArrayLookup};
use crate::format::messages::data_layout::{ChunkIndexType, LayoutClass};
use crate::io::reader::{is_undef_addr, HdfReader};

use super::chunk_btree_v1::ChunkBTreeLookupCache;
use super::{u64_from_usize, usize_from_u64, Dataset, DatasetInfo};

/// Below this many selected chunks a per-chunk lookup is always used.
const ALWAYS_LOOKUP_CHUNKS: usize = 16;
/// Otherwise per-chunk lookups are used while the selection touches at most
/// one in this many of the dataset's chunks; past that one walk over the
/// whole index is cheaper.
const LOOKUP_SELECTED_FRACTION: usize = 4;

/// Where one stored chunk lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StoredChunk {
    pub(super) addr: u64,
    pub(super) size: u64,
    pub(super) filter_mask: u32,
}

/// A chunk index opened for lookups by chunk origin.
pub(super) enum ChunkIndexLookup {
    Single(StoredChunk),
    Implicit {
        idx_addr: u64,
        grid: ChunkGrid,
        chunk_bytes: u64,
    },
    BTreeV1 {
        idx_addr: u64,
        chunk_dims: Vec<u64>,
        element_size: usize,
        cache: ChunkBTreeLookupCache,
    },
    FixedArray {
        array: FixedArrayLookup,
        grid: ChunkGrid,
        chunk_bytes: u64,
    },
    ExtensibleArray {
        array: ExtensibleArrayLookup,
        grid: ChunkGrid,
        chunk_bytes: u64,
    },
    BTreeV2 {
        finder: BTreeV2Finder,
        filtered: bool,
        chunk_size_len: usize,
        sizeof_addr: usize,
        chunk_dims: Vec<u64>,
        chunk_bytes: usize,
        record: Vec<u8>,
        target: Vec<u64>,
        scaled: Vec<u64>,
    },
}

impl ChunkIndexLookup {
    /// Whether per-chunk lookups beat walking the whole index for a
    /// selection touching `selected` of the dataset's `logical` chunks.
    pub(super) fn prefers_lookup(&self, selected: usize, logical: usize) -> bool {
        match self {
            // Both are address arithmetic: a lookup costs nothing.
            Self::Single(_) | Self::Implicit { .. } => true,
            _ => {
                selected <= ALWAYS_LOOKUP_CHUNKS
                    || selected.saturating_mul(LOOKUP_SELECTED_FRACTION) <= logical
            }
        }
    }

    /// Look up the chunk whose origin (element coordinates, chunk-aligned)
    /// is `origin`. `None` means the chunk is not allocated.
    pub(super) fn lookup<R: Read + Seek>(
        &mut self,
        reader: &mut HdfReader<R>,
        origin: &[u64],
    ) -> Result<Option<StoredChunk>> {
        let found = match self {
            Self::Single(chunk) => origin.iter().all(|&coord| coord == 0).then_some(*chunk),
            Self::Implicit {
                idx_addr,
                grid,
                chunk_bytes,
            } => Some(StoredChunk {
                addr: Dataset::implicit_chunk_offset(*idx_addr, grid.index(origin)?, *chunk_bytes)?,
                size: *chunk_bytes,
                filter_mask: 0,
            }),
            Self::BTreeV1 {
                idx_addr,
                chunk_dims,
                element_size,
                cache,
            } => Dataset::lookup_btree_v1_chunk(
                reader,
                *idx_addr,
                chunk_dims.len(),
                chunk_dims,
                *element_size,
                origin,
                cache,
            )?
            .map(|record| StoredChunk {
                addr: record.chunk_addr,
                size: record.chunk_size,
                filter_mask: record.filter_mask,
            }),
            Self::FixedArray {
                array,
                grid,
                chunk_bytes,
            } => array
                .get(reader, grid.index(origin)?)?
                .map(|element| linear_stored_chunk(element, *chunk_bytes)),
            Self::ExtensibleArray {
                array,
                grid,
                chunk_bytes,
            } => array
                .get(
                    reader,
                    u64_from_usize(grid.index(origin)?, "extensible-array chunk index")?,
                )?
                .map(|element| linear_stored_chunk(element, *chunk_bytes)),
            Self::BTreeV2 {
                finder,
                filtered,
                chunk_size_len,
                sizeof_addr,
                chunk_dims,
                chunk_bytes,
                record,
                target,
                scaled,
            } => {
                scaled_chunk_coords_into(origin, chunk_dims, target)?;
                let key_offset = *sizeof_addr + if *filtered { *chunk_size_len + 4 } else { 0 };
                let ndims = chunk_dims.len();
                let found = finder.find(
                    reader,
                    |candidate| compare_btree_v2_chunk_record(candidate, key_offset, target),
                    record,
                )?;
                if found {
                    let (addr, size, filter_mask) = Dataset::decode_btree_v2_chunk_record_into(
                        record,
                        *filtered,
                        *chunk_size_len,
                        *sizeof_addr,
                        ndims,
                        *chunk_bytes,
                        scaled,
                    )?;
                    Some(StoredChunk {
                        addr,
                        size,
                        filter_mask,
                    })
                } else {
                    None
                }
            }
        };
        Ok(found.filter(|chunk| !is_undef_addr(chunk.addr)))
    }
}

fn linear_stored_chunk(element: FixedArrayElement, chunk_bytes: u64) -> StoredChunk {
    StoredChunk {
        addr: element.addr,
        size: element.nbytes.unwrap_or(chunk_bytes),
        filter_mask: element.filter_mask,
    }
}

/// Scaled (chunk-index) coordinates of a chunk origin.
fn scaled_chunk_coords_into(origin: &[u64], chunk_dims: &[u64], out: &mut Vec<u64>) -> Result<()> {
    if origin.len() != chunk_dims.len() {
        return Err(Error::InvalidFormat(
            "chunk origin rank does not match chunk rank".into(),
        ));
    }
    out.clear();
    for (&coord, &chunk) in origin.iter().zip(chunk_dims) {
        if chunk == 0 {
            return Err(Error::InvalidFormat("chunk dimension is zero".into()));
        }
        out.push(coord / chunk);
    }
    Ok(())
}

/// Order a v2 B-tree chunk record against the sought scaled coordinates:
/// `H5D__bt2_compare`, which compares the scaled offsets as a vector
/// (`H5VM_vector_cmp_u`). The scaled offsets follow the address and, for
/// filtered chunks, the size and filter mask.
fn compare_btree_v2_chunk_record(record: &[u8], key_offset: usize, target: &[u64]) -> Ordering {
    for (dim, &want) in target.iter().enumerate() {
        let start = key_offset + dim * 8;
        let Some(bytes) = record.get(start..start + 8) else {
            // A truncated record cannot match; order it first so the search
            // moves past it (decoding a found record reports truncation).
            return Ordering::Less;
        };
        let mut raw = [0u8; 8];
        raw.copy_from_slice(bytes);
        match u64::from_le_bytes(raw).cmp(&want) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

impl Dataset {
    /// Open the dataset's chunk index for lookups by chunk origin. `None`
    /// when no chunk index is allocated yet (every chunk reads as fill).
    pub(super) fn open_chunk_index_lookup<R: Read + Seek>(
        reader: &mut HdfReader<R>,
        info: &DatasetInfo,
    ) -> Result<Option<ChunkIndexLookup>> {
        if info.layout.layout_class != LayoutClass::Chunked {
            return Err(Error::InvalidFormat(
                "chunk index lookup on a dataset that is not chunked".into(),
            ));
        }
        let idx_addr = info
            .layout
            .chunk_index_addr
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing index address".into()))?;
        if is_undef_addr(idx_addr) {
            return Ok(None);
        }
        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_deref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(&info.dataspace.dims, raw_chunk_dims)?;
        let element_size = usize_from_u64(u64::from(info.datatype.size), "datatype size")?;
        let chunk_bytes = Self::chunk_byte_len(raw_chunk_dims, chunk_dims, element_size)?;
        let chunk_bytes_u64 = u64_from_usize(chunk_bytes, "chunk size")?;
        let filtered = info
            .filter_pipeline
            .as_ref()
            .is_some_and(|pipeline| !pipeline.filters.is_empty());
        let chunk_size_len = if filtered {
            Self::filtered_chunk_size_len(info, chunk_bytes, usize::from(reader.sizeof_size()))?
        } else {
            0
        };
        let index_type = info
            .layout
            .chunk_index_type
            .or_else(|| (info.layout.version <= 3).then_some(ChunkIndexType::BTreeV1));
        let lookup = match index_type {
            Some(ChunkIndexType::SingleChunk) => ChunkIndexLookup::Single(StoredChunk {
                addr: idx_addr,
                size: info
                    .layout
                    .single_chunk_filtered_size
                    .unwrap_or(chunk_bytes_u64),
                filter_mask: info.layout.single_chunk_filter_mask.unwrap_or(0),
            }),
            Some(ChunkIndexType::Implicit) => {
                Self::validate_implicit_chunk_filters(info)?;
                ChunkIndexLookup::Implicit {
                    idx_addr,
                    grid: Self::stored_chunk_grid(info, chunk_dims)?,
                    chunk_bytes: chunk_bytes_u64,
                }
            }
            Some(ChunkIndexType::BTreeV1) => ChunkIndexLookup::BTreeV1 {
                idx_addr,
                chunk_dims: chunk_dims.to_vec(),
                element_size,
                cache: ChunkBTreeLookupCache::default(),
            },
            Some(ChunkIndexType::FixedArray) => ChunkIndexLookup::FixedArray {
                array: FixedArrayLookup::open(reader, idx_addr, filtered, chunk_size_len)?,
                grid: Self::stored_chunk_grid(info, chunk_dims)?,
                chunk_bytes: chunk_bytes_u64,
            },
            Some(ChunkIndexType::ExtensibleArray) => ChunkIndexLookup::ExtensibleArray {
                array: ExtensibleArrayLookup::open(reader, idx_addr, filtered, chunk_size_len)?,
                grid: Self::stored_chunk_grid(info, chunk_dims)?,
                chunk_bytes: chunk_bytes_u64,
            },
            Some(ChunkIndexType::BTreeV2) => ChunkIndexLookup::BTreeV2 {
                finder: BTreeV2Finder::open(reader, idx_addr)?,
                filtered,
                chunk_size_len,
                sizeof_addr: usize::from(reader.sizeof_addr()),
                chunk_dims: chunk_dims.to_vec(),
                chunk_bytes,
                record: Vec::new(),
                target: Vec::new(),
                scaled: Vec::new(),
            },
            None => {
                return Err(Error::Unsupported(
                    "chunked dataset has no chunk index type".into(),
                ))
            }
        };
        Ok(Some(lookup))
    }

    /// Number of chunks covering the dataset's current extent.
    pub(super) fn logical_chunk_count_for(info: &DatasetInfo) -> Result<usize> {
        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_deref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(&info.dataspace.dims, raw_chunk_dims)?;
        Ok(Self::chunks_per_dim(&info.dataspace.dims, chunk_dims)?
            .into_iter()
            .fold(1usize, usize::saturating_mul))
    }

    /// Visit the stored chunks whose scaled (chunk-index) coordinates lie in
    /// the box `first..=last`, as `(origin, filter_mask, addr, size)`. Small
    /// boxes look each chunk up (`H5D__chunk_lookup` per selected chunk);
    /// large ones walk the whole index once and keep what falls in the box.
    pub(super) fn visit_chunk_infos_in_box<F>(
        &self,
        info: &DatasetInfo,
        first: &[u64],
        last: &[u64],
        mut f: F,
    ) -> Result<()>
    where
        F: FnMut(&[u64], u32, u64, u64) -> Result<()>,
    {
        let raw_chunk_dims = info
            .layout
            .chunk_dims
            .as_deref()
            .ok_or_else(|| Error::InvalidFormat("chunked dataset missing chunk dims".into()))?;
        let chunk_dims = Self::chunk_data_dims(&info.dataspace.dims, raw_chunk_dims)?;
        if first.len() != chunk_dims.len() || last.len() != chunk_dims.len() {
            return Err(Error::InvalidFormat(
                "chunk selection box rank does not match chunk rank".into(),
            ));
        }
        if first.iter().zip(last).any(|(start, end)| start > end) {
            return Ok(());
        }
        let selected = first
            .iter()
            .zip(last)
            .map(|(&start, &end)| usize::try_from(end - start + 1).unwrap_or(usize::MAX))
            .fold(1usize, usize::saturating_mul);
        let logical = Self::logical_chunk_count_for(info)?;

        let mut found = Vec::new();
        let used_lookup = {
            let mut guard = self.inner.lock();
            let Some(mut lookup) = Self::open_chunk_index_lookup(&mut guard.reader, info)? else {
                return Ok(());
            };
            if lookup.prefers_lookup(selected, logical) {
                let mut scaled = first.to_vec();
                let mut origin = vec![0u64; first.len()];
                loop {
                    for ((slot, &index), &chunk) in origin.iter_mut().zip(&scaled).zip(chunk_dims) {
                        *slot = index.checked_mul(chunk).ok_or_else(|| {
                            Error::InvalidFormat("chunk coordinate overflow".into())
                        })?;
                    }
                    if let Some(chunk) = lookup.lookup(&mut guard.reader, &origin)? {
                        found.try_reserve(1).map_err(|err| {
                            Error::InvalidFormat(format!("chunk list allocation failed: {err}"))
                        })?;
                        found.push((origin.clone(), chunk));
                    }
                    if !next_in_box(&mut scaled, first, last) {
                        break;
                    }
                }
                true
            } else {
                false
            }
        };
        if used_lookup {
            for (origin, chunk) in found {
                f(&origin, chunk.filter_mask, chunk.addr, chunk.size)?;
            }
            return Ok(());
        }
        self.visit_chunk_infos(|origin, filter_mask, addr, size| {
            if origin.len() != chunk_dims.len() || is_undef_addr(addr) {
                return Ok(());
            }
            for (((&coord, &chunk), &start), &end) in
                origin.iter().zip(chunk_dims).zip(first).zip(last)
            {
                let scaled = coord / chunk;
                if scaled < start || scaled > end {
                    return Ok(());
                }
            }
            f(origin, filter_mask, addr, size)
        })
    }
}

/// Advance `index` to the next position in the box `first..=last`
/// (row-major); false once the box is exhausted.
fn next_in_box(index: &mut [u64], first: &[u64], last: &[u64]) -> bool {
    for dim in (0..index.len()).rev() {
        if index[dim] < last[dim] {
            index[dim] += 1;
            return true;
        }
        index[dim] = first[dim];
    }
    false
}
