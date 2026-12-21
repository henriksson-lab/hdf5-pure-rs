//! Fractal heap doubling-table geometry — mirrors libhdf5's
//! `H5HFdtable.c`. Pure-arithmetic helpers that compute block sizes,
//! row counts, and span totals from the heap header parameters.

use std::io::{Read, Seek};

use crate::error::{Error, Result};
use crate::io::reader::HdfReader;

use super::{log2_floor, log2_power2, FractalHeapHeader};

impl FractalHeapHeader {
    /// Compute the maximum number of direct rows in the doubling table, with
    /// overflow checking. Mirrors `H5HF__man_iblock_size`'s row-count math.
    pub(super) fn max_direct_rows_checked(&self) -> Result<usize> {
        let start_bits = log2_power2(self.start_block_size);
        let max_direct_bits = log2_power2(self.max_direct_block_size);
        usize::try_from(max_direct_bits - start_bits + 2)
            .map_err(|_| Error::InvalidFormat("fractal heap direct row count overflow".into()))
    }

    /// Maximum number of direct rows in the doubling table; returns
    /// `usize::MAX` on overflow rather than failing.
    pub(super) fn max_direct_rows(&self) -> usize {
        self.max_direct_rows_checked().unwrap_or(usize::MAX)
    }

    /// Compute the size covered by a span of entries in an indirect block.
    /// Mirrors `H5HF_dtable_span_size`: every row, direct or indirect,
    /// covers `row_block_size * width` bytes of heap space (a child indirect
    /// block at row `r` spans exactly `row_block_size(r)`, as libhdf5's
    /// precomputed `row_block_size` table encodes). Computed without
    /// recursing into child rows, which cost exponential time.
    pub(super) fn indirect_data_span<R: Read + Seek>(
        &self,
        _reader: &HdfReader<R>,
        nrows: usize,
    ) -> Result<u64> {
        let width = u64::from(self.table_width);
        let mut span = 0u64;

        for row in 0..nrows {
            let row_span = self
                .checked_row_block_size(row)?
                .checked_mul(width)
                .ok_or_else(|| Error::InvalidFormat("fractal heap row span overflow".into()))?;
            span = span
                .checked_add(row_span)
                .ok_or_else(|| Error::InvalidFormat("fractal heap span overflow".into()))?;
        }

        Ok(span)
    }

    /// Compute the per-block size for a given row of the doubling table,
    /// rejecting shift / multiply overflow. Row 0 is `start_block_size`;
    /// subsequent rows double.
    pub(super) fn checked_row_block_size(&self, row: usize) -> Result<u64> {
        if row == 0 {
            return Ok(self.start_block_size);
        }
        let shift = u32::try_from(row - 1)
            .ok()
            .and_then(|shift| 1u64.checked_shl(shift))
            .ok_or_else(|| Error::InvalidFormat("fractal heap row block shift overflow".into()))?;
        self.start_block_size
            .checked_mul(shift)
            .ok_or_else(|| Error::InvalidFormat("fractal heap row block size overflow".into()))
    }

    /// Number of rows in the child indirect block at the given parent row.
    /// Derived from the doubling-table geometry the way libhdf5's
    /// `H5HF__man_iblock_size`/dtable helpers compute it.
    pub(super) fn child_indirect_rows(&self, row: usize) -> Result<usize> {
        let first_row_bits =
            log2_power2(self.start_block_size) + log2_power2(u64::from(self.table_width));
        let block_bits = log2_floor(self.checked_row_block_size(row)?);
        if block_bits < first_row_bits {
            return Err(Error::InvalidFormat(
                "fractal heap indirect row geometry underflows".into(),
            ));
        }
        usize::try_from(block_bits - first_row_bits + 1)
            .map_err(|_| Error::InvalidFormat("fractal heap child row count overflow".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::FractalHeapHeader;

    fn test_header() -> FractalHeapHeader {
        FractalHeapHeader {
            heap_addr: 0,
            heap_id_len: 0,
            io_filter_len: 0,
            flags: 0,
            max_managed_obj_size: 1024,
            table_width: 4,
            start_block_size: 8,
            max_direct_block_size: 1024,
            max_heap_size: 64,
            start_root_rows: 0,
            root_block_addr: 0,
            current_root_rows: 0,
            num_managed_objects: 0,
            has_checksum: false,
            sizeof_addr: 8,
            sizeof_size: 8,
            huge_btree_addr: u64::MAX,
            root_direct_filtered_size: None,
            root_direct_filter_mask: 0,
            filter_pipeline: None,
        }
    }

    #[test]
    fn row_block_size_rejects_shift_overflow() {
        let header = test_header();
        let err = header.checked_row_block_size(65).unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }

    #[test]
    fn row_block_size_rejects_multiply_overflow() {
        let mut header = test_header();
        header.start_block_size = 8;
        let err = header.checked_row_block_size(64).unwrap_err();
        assert!(err.to_string().contains("overflow"));
    }
}
