//! Object header continuation chunks — mirrors libhdf5's `H5Ochunk.c`.
//! `read_v1_continuation` / `read_v2_continuation` load one successor
//! chunk and report the continuation messages it contains, which the
//! caller queues (as `H5O_protect` walks its continuation list) instead of
//! recursing; `reserve_continuation_range`
//! validates that the continuation range is in-bounds and non-overlapping
//! with already-tracked chunks.

use std::collections::BTreeSet;
use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::format::checksum::checksum_metadata;
use crate::io::reader::HdfReader;

use super::msg::{read_v1_messages, read_v2_messages};
use super::{MessageLocationCollector, RawMessage, OCHK_MAGIC};

/// Byte ranges `[start, end)` of the chunks already accepted for one
/// object header, ordered by start so that the overlap check in
/// `reserve_continuation_range` only has to look at neighbours instead of
/// scanning every earlier chunk (a header may have up to 65 535 chunks).
pub(super) type ChunkRanges = BTreeSet<(u64, u64)>;

/// Start tracking the chunk ranges of a header whose first chunk spans
/// `[start, end)`.
pub(super) fn new_chunk_ranges(start: u64, end: u64) -> ChunkRanges {
    BTreeSet::from([(start, end)])
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_v1_continuation<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    length: u64,
    messages: &mut Vec<RawMessage>,
    chunk_ranges: &mut ChunkRanges,
    chunk_index: u16,
    continuations: &mut Vec<(u64, u64)>,
    collector: &mut MessageLocationCollector,
) -> Result<()> {
    reader.seek(addr)?;

    // V1 continuation chunks are just raw messages, no header.
    let chunk_end = addr
        .checked_add(length)
        .ok_or_else(|| Error::InvalidFormat("object header continuation range overflow".into()))?;
    continuations.clear();
    read_v1_messages(
        reader,
        chunk_end,
        0,
        messages,
        continuations,
        chunk_ranges,
        chunk_index,
        collector,
    )?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_v2_continuation<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    length: u64,
    has_crt_order: bool,
    messages: &mut Vec<RawMessage>,
    chunk_ranges: &mut ChunkRanges,
    chunk_index: u16,
    continuations: &mut Vec<(u64, u64)>,
    checksum_scratch: &mut Vec<u8>,
    collector: &mut MessageLocationCollector,
) -> Result<()> {
    reader.seek(addr)?;

    // V2 continuation chunks start with "OCHK" magic
    let mut magic = [0u8; 4];
    reader.read_bytes_into(&mut magic)?;
    if magic != OCHK_MAGIC {
        return Err(Error::InvalidFormat(
            "invalid continuation chunk magic".into(),
        ));
    }

    // Data runs from after magic to before checksum
    let _data_start = reader.position()?;
    let data_end = addr
        .checked_add(length)
        .and_then(|end| end.checked_sub(4))
        .ok_or_else(|| Error::InvalidFormat("object header continuation range overflow".into()))?; // minus checksum
    let check_len = usize::try_from(data_end - addr).map_err(|_| {
        Error::InvalidFormat("continuation chunk checksum span exceeds usize".into())
    })?;

    continuations.clear();
    read_v2_messages(
        reader,
        data_end,
        has_crt_order,
        messages,
        continuations,
        chunk_ranges,
        chunk_index,
        (addr, check_len),
        collector,
    )?;

    // Verify checksum
    reader.seek(data_end)?;
    let stored_checksum = reader.read_u32()?;
    reader.seek(addr)?;
    checksum_scratch.resize(check_len, 0);
    reader.read_bytes_into(checksum_scratch)?;
    let computed = checksum_metadata(checksum_scratch);

    if stored_checksum != computed {
        return Err(Error::InvalidFormat(
            "continuation chunk checksum mismatch".into(),
        ));
    }

    Ok(())
}

pub(super) fn reserve_continuation_range<R: Read + Seek>(
    reader: &mut HdfReader<R>,
    addr: u64,
    length: u64,
    min_length: u64,
    chunk_ranges: &mut ChunkRanges,
) -> Result<()> {
    if length < min_length {
        return Err(Error::InvalidFormat(
            "object header continuation chunk is too small".into(),
        ));
    }
    // H5O__cont_decode (upstream 07129ce4eb): undefined address and
    // address-plus-size overflow are rejected at decode time.
    if addr == crate::io::reader::UNDEF_ADDR {
        return Err(Error::InvalidFormat(
            "invalid continuation chunk address".into(),
        ));
    }
    let end = addr.checked_add(length).ok_or_else(|| {
        Error::InvalidFormat("continuation chunk address plus size overflows".into())
    })?;
    let file_len = reader.len()?;
    if end > file_len {
        return Err(Error::InvalidFormat(
            "object header continuation range exceeds file size".into(),
        ));
    }
    if overlaps_tracked_range(chunk_ranges, addr, end) {
        return Err(Error::InvalidFormat(
            "object header continuation range overlaps another metadata chunk".into(),
        ));
    }
    chunk_ranges.insert((addr, end));
    Ok(())
}

/// Whether `[addr, end)` (non-empty) intersects a tracked range, i.e. some
/// `(range_start, range_end)` has `addr < range_end && range_start < end`.
///
/// Only ranges starting before `end` can intersect; they are visited from
/// the highest start down. Accepted non-empty ranges are pairwise disjoint,
/// so once a non-empty range ends at or before `addr`, every range before it
/// does too and the walk stops. Empty ranges (only a degenerate first chunk
/// can be one) are not ordered that way and are simply tested and skipped.
fn overlaps_tracked_range(chunk_ranges: &ChunkRanges, addr: u64, end: u64) -> bool {
    for &(range_start, range_end) in chunk_ranges.range(..(end, 0)).rev() {
        if addr < range_end {
            return true;
        }
        if range_start < range_end {
            return false;
        }
    }
    false
}

pub(super) fn next_chunk_index(chunk_index: u16) -> Result<u16> {
    chunk_index
        .checked_add(1)
        .ok_or_else(|| Error::InvalidFormat("object header continuation depth overflow".into()))
}

#[cfg(test)]
mod tests {
    use super::{new_chunk_ranges, next_chunk_index, overlaps_tracked_range};

    /// The neighbour-only check must agree with the exhaustive pairwise
    /// predicate it replaced, including an empty first-chunk range.
    #[test]
    fn neighbour_overlap_check_matches_exhaustive_scan() {
        for first in [(40u64, 60u64), (50, 50)] {
            let mut ranges = new_chunk_ranges(first.0, first.1);
            for (a, e) in [(0u64, 8u64), (100, 124), (124, 148), (10, 30), (70, 90)] {
                ranges.insert((a, e));
            }
            for addr in 0..160u64 {
                for len in 1..40u64 {
                    let end = addr + len;
                    let exhaustive = ranges.iter().any(|&(s, e)| addr < e && s < end);
                    assert_eq!(
                        overlaps_tracked_range(&ranges, addr, end),
                        exhaustive,
                        "first={first:?} addr={addr} end={end}"
                    );
                }
            }
        }
    }

    #[test]
    fn continuation_chunk_index_rejects_overflow() {
        let err = next_chunk_index(u16::MAX).unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }
}
