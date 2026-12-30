//! SZip filter (`H5Z_FILTER_SZIP`, id 4), ported from libhdf5's
//! `H5Zszip.c`.
//!
//! libhdf5 calls the szlib interface (`SZ_BufftoBuffDecompress`), which
//! today is provided by libaec. The szlib layer and the adaptive entropy
//! decoder behind it are pure-Rust ports of libaec v1.1.8 (BSD-2-Clause,
//! <https://github.com/MathisRosenhauer/libaec>): see [`sz_compat`] and
//! [`aec_decode`].
//!
//! Chunk layout: a 4-byte little-endian uncompressed size, then the raw
//! (headerless) szip stream. The filter's client data holds four values:
//! options mask, bits per pixel, pixels per block and pixels per scanline.

mod aec_decode;
mod sz_compat;

use crate::error::{Error, Result};

use sz_compat::{SzComT, SzError};

// Option-mask bits (`H5_SZIP_*_OPTION_MASK`).
/// `H5_SZIP_ALLOW_K13_OPTION_MASK`.
pub const H5_SZIP_ALLOW_K13_OPTION_MASK: u32 = 1;
/// `H5_SZIP_CHIP_OPTION_MASK`.
pub const H5_SZIP_CHIP_OPTION_MASK: u32 = 2;
/// `H5_SZIP_EC_OPTION_MASK`: entropy coding.
pub const H5_SZIP_EC_OPTION_MASK: u32 = 4;
/// `H5_SZIP_LSB_OPTION_MASK`: little-endian samples (set by the library).
pub const H5_SZIP_LSB_OPTION_MASK: u32 = 8;
/// `H5_SZIP_MSB_OPTION_MASK`: big-endian samples (set by the library).
pub const H5_SZIP_MSB_OPTION_MASK: u32 = 16;
/// `H5_SZIP_NN_OPTION_MASK`: nearest-neighbour preprocessing.
pub const H5_SZIP_NN_OPTION_MASK: u32 = 32;
/// `H5_SZIP_RAW_OPTION_MASK`: no szip header (always set by the library).
pub const H5_SZIP_RAW_OPTION_MASK: u32 = 128;
/// `H5_SZIP_MAX_PIXELS_PER_BLOCK`.
pub const H5_SZIP_MAX_PIXELS_PER_BLOCK: u32 = 32;

/// `SZIP_HEADER_LEN`: the uncompressed size stored before the stream.
const SZIP_HEADER_LEN: usize = 4;

/// Number of client data values the filter is applied with
/// (`H5Z_SZIP_TOTAL_NPARMS`).
pub const H5Z_SZIP_TOTAL_NPARMS: usize = 4;
/// Index of the options mask in the client data.
pub const H5Z_SZIP_PARM_MASK: usize = 0;
/// Index of the pixels per block in the client data.
pub const H5Z_SZIP_PARM_PPB: usize = 1;
/// Index of the bits per pixel in the client data.
pub const H5Z_SZIP_PARM_BPP: usize = 2;
/// Index of the pixels per scanline in the client data.
pub const H5Z_SZIP_PARM_PPS: usize = 3;

/// Copy the filter parameters into the szip parameter block, as
/// `H5Z__filter_szip` does with `H5_CHECKED_ASSIGN`.
fn szip_params(cd_values: &[u32]) -> Result<SzComT> {
    // The asserts in H5Z__filter_szip check that the libhdf5 and szlib
    // mask values agree.
    const _: () = assert!(H5_SZIP_ALLOW_K13_OPTION_MASK == sz_compat::SZ_ALLOW_K13_OPTION_MASK);
    const _: () = assert!(H5_SZIP_CHIP_OPTION_MASK == sz_compat::SZ_CHIP_OPTION_MASK);
    const _: () = assert!(H5_SZIP_EC_OPTION_MASK == sz_compat::SZ_EC_OPTION_MASK);
    const _: () = assert!(H5_SZIP_LSB_OPTION_MASK == sz_compat::SZ_LSB_OPTION_MASK);
    const _: () = assert!(H5_SZIP_MSB_OPTION_MASK == sz_compat::SZ_MSB_OPTION_MASK);
    const _: () = assert!(H5_SZIP_NN_OPTION_MASK == sz_compat::SZ_NN_OPTION_MASK);
    const _: () = assert!(H5_SZIP_RAW_OPTION_MASK == sz_compat::SZ_RAW_OPTION_MASK);

    if cd_values.len() != H5Z_SZIP_TOTAL_NPARMS {
        return Err(Error::InvalidFormat(format!(
            "invalid number of szip filter parameters: {}",
            cd_values.len()
        )));
    }
    let checked = |index: usize, what: &str| {
        i32::try_from(cd_values[index])
            .map_err(|_| Error::InvalidFormat(format!("szip {what} out of range")))
    };
    Ok(SzComT {
        options_mask: checked(H5Z_SZIP_PARM_MASK, "options mask")?,
        bits_per_pixel: checked(H5Z_SZIP_PARM_BPP, "bits per pixel")?,
        pixels_per_block: checked(H5Z_SZIP_PARM_PPB, "pixels per block")?,
        pixels_per_scanline: checked(H5Z_SZIP_PARM_PPS, "pixels per scanline")?,
    })
}

fn sz_error(err: SzError) -> Error {
    match err {
        SzError::Param => Error::InvalidFormat("szip_filter: invalid szip parameters".into()),
        SzError::Mem => Error::InvalidFormat(
            "szip_filter: decompression failed: output ends inside a sample".into(),
        ),
        SzError::Data => {
            Error::InvalidFormat("szip_filter: decompression failed: corrupt szip stream".into())
        }
    }
}

/// Decode an SZip-filtered chunk (the `H5Z_FLAG_REVERSE` branch of
/// `H5Z__filter_szip`).
///
/// `output_limit` caps the size the chunk may claim to expand to; libhdf5
/// allocates whatever the 4-byte prefix says. Unlike libhdf5, which only
/// asserts it, a stream that decodes to fewer bytes than the prefix states
/// is an error rather than a buffer with an uninitialized tail.
pub fn decompress_into(
    data: &[u8],
    cd_values: &[u32],
    output_limit: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let sz_param = szip_params(cd_values)?;

    // The uncompressed length is stored in front of the compressed stream.
    // A chunk of exactly SZIP_HEADER_LEN bytes holds no compressed data.
    if data.len() <= SZIP_HEADER_LEN {
        return Err(Error::InvalidFormat("szip chunk too short".into()));
    }
    let (header, stream) = data.split_at(SZIP_HEADER_LEN);
    let stored_nalloc = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let nalloc = usize::try_from(stored_nalloc)
        .map_err(|_| Error::InvalidFormat("szip uncompressed size exceeds usize".into()))?;
    if let Some(limit) = output_limit {
        if nalloc > limit {
            return Err(Error::InvalidFormat(format!(
                "szip chunk claims {nalloc} uncompressed bytes, more than the {limit}-byte limit"
            )));
        }
    }

    out.clear();
    out.try_reserve_exact(nalloc).map_err(|err| {
        Error::InvalidFormat(format!(
            "memory allocation failed for szip decompression: {err}"
        ))
    })?;
    out.resize(nalloc, 0);

    let size_out =
        sz_compat::sz_buff_to_buff_decompress(out, stream, &sz_param).map_err(sz_error)?;
    if size_out != nalloc {
        return Err(Error::InvalidFormat(format!(
            "szip_filter: decompression produced {size_out} of {nalloc} bytes"
        )));
    }
    Ok(())
}

/// Decode an SZip-filtered chunk into a new buffer.
pub fn decompress(data: &[u8], cd_values: &[u32]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    decompress_into(data, cd_values, None, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EC_LSB: u32 = H5_SZIP_ALLOW_K13_OPTION_MASK
        | H5_SZIP_EC_OPTION_MASK
        | H5_SZIP_LSB_OPTION_MASK
        | H5_SZIP_RAW_OPTION_MASK;

    #[test]
    fn rejects_wrong_parameter_count() {
        let err = decompress(&[8, 0, 0, 0, 0xff], &[EC_LSB, 8, 8]).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
    }

    #[test]
    fn rejects_short_chunks() {
        for data in [&[][..], &[1, 0, 0, 0][..]] {
            let err = decompress(data, &[EC_LSB, 8, 8, 16]).unwrap_err();
            assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
        }
    }

    #[test]
    fn rejects_bad_parameters() {
        for cd in [
            [EC_LSB, 7, 8, 16],
            [EC_LSB, 8, 33, 16],
            [EC_LSB, 8, 8, 0],
            [EC_LSB, 8, 8, 5000],
            [EC_LSB, 8, u32::MAX, 16],
        ] {
            let err = decompress(&[4, 0, 0, 0, 0xff, 0xff], &cd).unwrap_err();
            assert!(matches!(err, Error::InvalidFormat(_)), "{cd:?}: {err}");
        }
    }

    #[test]
    fn rejects_size_beyond_limit() {
        let mut out = Vec::new();
        let err = decompress_into(&[0, 0, 0, 1, 0], &[EC_LSB, 8, 8, 16], Some(4096), &mut out)
            .unwrap_err();
        assert!(err.to_string().contains("limit"), "{err}");
    }

    #[test]
    fn decodes_uncompressed_blocks() {
        // 8-bit samples, 8 pixels per block, one block: id 0b111 marks an
        // uncompressed block, followed by the 8 raw samples.
        let samples = [1u8, 2, 3, 4, 250, 6, 7, 8];
        let mut bits: Vec<bool> = vec![true, true, true];
        for s in samples {
            bits.extend((0..8).rev().map(|i| s >> i & 1 == 1));
        }
        let mut stream = vec![0u8; bits.len().div_ceil(8)];
        for (i, bit) in bits.iter().enumerate() {
            if *bit {
                stream[i / 8] |= 0x80 >> (i % 8);
            }
        }
        let mut chunk = 8u32.to_le_bytes().to_vec();
        chunk.extend_from_slice(&stream);
        assert_eq!(decompress(&chunk, &[EC_LSB, 8, 8, 8]).unwrap(), samples);
    }

    #[test]
    fn truncated_stream_is_an_error() {
        let mut chunk = 64u32.to_le_bytes().to_vec();
        chunk.extend_from_slice(&[0xe0, 0x01]);
        let err = decompress(&chunk, &[EC_LSB, 8, 8, 8]).unwrap_err();
        assert!(matches!(err, Error::InvalidFormat(_)), "{err}");
    }
}
