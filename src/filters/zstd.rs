//! Reader support for the registered third-party HDF5 Zstandard filter
//! (id 32015, the plugin shipped by hdf5plugin and HDFGroup/hdf5_plugins).
//! Like the LZ4 and Blosc filters this is an intentional extension beyond
//! the filters built into libhdf5; keep it during parity/audit cleanups.
//!
//! The filter stores the chunk as one plain Zstandard frame; `cd_values[0]`
//! is only the compression level. The plugin sizes its output from the first
//! frame's content size (`ZSTD_getDecompressedSize`), so it fails on frames
//! that do not record it and on chunks holding several frames. Here the
//! output is sized from all frames (`ZSTD_decompressBound`), capped by the
//! caller's limit so a forged frame header cannot demand a huge allocation.

use zstd_pure_rs::prelude::{
    ZSTD_decompress, ZSTD_decompressBound, ZSTD_getErrorName, ZSTD_isError, ZSTD_CONTENTSIZE_ERROR,
};

use crate::error::{Error, Result};

/// Decompress one filtered chunk into `out`. `limit` is the most output the
/// caller accepts, when it knows the chunk's decoded size.
pub fn decompress_into(data: &[u8], limit: Option<usize>, out: &mut Vec<u8>) -> Result<()> {
    let bound = ZSTD_decompressBound(data);
    if bound == ZSTD_CONTENTSIZE_ERROR {
        return Err(Error::InvalidFormat(
            "zstd filter: chunk is not a valid Zstandard frame sequence".into(),
        ));
    }
    let capacity = usize::try_from(bound).map_err(|_| {
        Error::InvalidFormat(format!(
            "zstd filter: {bound} decoded bytes do not fit in memory"
        ))
    })?;
    let capacity = match limit {
        Some(limit) => capacity.min(limit),
        None => capacity,
    };
    out.clear();
    out.try_reserve_exact(capacity)
        .map_err(|err| Error::InvalidFormat(format!("zstd output allocation failed: {err}")))?;
    out.resize(capacity, 0);
    let written = ZSTD_decompress(out, data);
    if ZSTD_isError(written) {
        return Err(Error::InvalidFormat(format!(
            "zstd filter: {}",
            ZSTD_getErrorName(written)
        )));
    }
    out.truncate(written);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zstd_pure_rs::prelude::{ZSTD_compress, ZSTD_compressBound};

    fn compress(data: &[u8], level: i32) -> Vec<u8> {
        let mut out = vec![0; ZSTD_compressBound(data.len())];
        let n = ZSTD_compress(&mut out, data, level);
        assert!(!ZSTD_isError(n));
        out.truncate(n);
        out
    }

    #[test]
    fn round_trips_single_and_concatenated_frames() {
        let data: Vec<u8> = (0..50_000u32)
            .flat_map(|v| (v % 251).to_le_bytes())
            .collect();
        let mut out = Vec::new();
        decompress_into(&compress(&data, 3), Some(data.len()), &mut out).unwrap();
        assert_eq!(out, data);

        let mut two = compress(&data[..1000], 1);
        two.extend(compress(&data[1000..], 19));
        decompress_into(&two, None, &mut out).unwrap();
        assert_eq!(out, data);
    }

    #[test]
    fn rejects_garbage_truncation_and_output_beyond_limit() {
        let data = vec![7u8; 10_000];
        let frame = compress(&data, 3);
        let mut out = Vec::new();
        assert!(decompress_into(b"not zstd at all", None, &mut out).is_err());
        assert!(decompress_into(&frame[..frame.len() - 3], None, &mut out).is_err());
        assert!(decompress_into(&frame, Some(data.len() - 1), &mut out).is_err());
    }
}
