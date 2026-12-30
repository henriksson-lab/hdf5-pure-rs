//! szlib compatibility layer, ported from libaec v1.1.8 `src/sz_compat.c`
//! (<https://github.com/MathisRosenhauer/libaec>, tag `v1.1.8`,
//! BSD-2-Clause; see the license text in `aec_decode.rs`).
//!
//! This is the `SZ_BufftoBuffDecompress` interface libhdf5 calls from
//! `H5Z__filter_szip`: it maps szlib options to libaec flags, splits
//! 32- and 64-bit pixels into byte planes, and pads scanlines to whole
//! blocks.

use super::aec_decode::{
    aec_buffer_decode, AecParams, AecStatus, AEC_DATA_MSB, AEC_DATA_PREPROCESS,
};

pub(crate) const SZ_ALLOW_K13_OPTION_MASK: u32 = 1;
pub(crate) const SZ_CHIP_OPTION_MASK: u32 = 2;
pub(crate) const SZ_EC_OPTION_MASK: u32 = 4;
pub(crate) const SZ_LSB_OPTION_MASK: u32 = 8;
pub(crate) const SZ_MSB_OPTION_MASK: u32 = 16;
pub(crate) const SZ_NN_OPTION_MASK: u32 = 32;
pub(crate) const SZ_RAW_OPTION_MASK: u32 = 128;

const NOPTS: usize = 129;

/// `SZ_com_t`: szlib compression parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SzComT {
    pub options_mask: i32,
    pub bits_per_pixel: i32,
    pub pixels_per_block: i32,
    pub pixels_per_scanline: i32,
}

/// szlib status codes returned by `SZ_BufftoBuffDecompress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SzError {
    /// `SZ_PARAM_ERROR` (`AEC_CONF_ERROR`).
    Param,
    /// `SZ_MEM_ERROR` (`AEC_MEM_ERROR`).
    Mem,
    /// `AEC_DATA_ERROR`, passed through unchanged by libaec.
    Data,
}

impl From<AecStatus> for SzError {
    fn from(status: AecStatus) -> Self {
        match status {
            AecStatus::ConfError => SzError::Param,
            AecStatus::DataError => SzError::Data,
            AecStatus::MemError => SzError::Mem,
        }
    }
}

/// `convert_options`: map szlib option bits to libaec flags.
pub(crate) fn convert_options(sz_opts: i32) -> u32 {
    let mut co = [0u32; NOPTS];
    let mut opts = 0;

    co[SZ_MSB_OPTION_MASK as usize] = AEC_DATA_MSB;
    co[SZ_NN_OPTION_MASK as usize] = AEC_DATA_PREPROCESS;

    let mut i = 1usize;
    while i < NOPTS {
        if sz_opts as u32 & i as u32 != 0 {
            opts |= co[i];
        }
        i <<= 1;
    }
    opts
}

/// `bits_to_bytes`: storage size of one libaec sample.
pub(crate) fn bits_to_bytes(bit_length: u32) -> usize {
    if bit_length > 16 {
        4
    } else if bit_length > 8 {
        2
    } else {
        1
    }
}

/// `check_params`. `SZ_com_t` fields are signed, so negative values are
/// rejected before they are converted to unsigned sizes.
pub(crate) fn check_params(param: &SzComT) -> Result<(), SzError> {
    if param.pixels_per_scanline <= 0
        || param.pixels_per_scanline > 4096
        || param.pixels_per_block <= 0
        || param.pixels_per_block & 1 != 0
        || param.bits_per_pixel <= 0
        || (param.bits_per_pixel > 32 && param.bits_per_pixel != 64)
    {
        return Err(SzError::Param);
    }
    Ok(())
}

/// `deinterleave_buffer`: rebuild `wordsize`-byte pixels from byte planes.
/// Only the first `n / wordsize * wordsize` bytes of `dest` are written.
pub(crate) fn deinterleave_buffer(dest: &mut [u8], src: &[u8], n: usize, wordsize: usize) {
    let count = n / wordsize;
    let dest = &mut dest[..count * wordsize];
    let src = &src[..count * wordsize];
    match wordsize {
        4 => deinterleave_fixed::<4>(dest, src, count),
        8 => deinterleave_fixed::<8>(dest, src, count),
        _ => {
            for i in 0..count {
                for j in 0..wordsize {
                    dest[i * wordsize + j] = src[j * count + i];
                }
            }
        }
    }
}

fn deinterleave_fixed<const W: usize>(dest: &mut [u8], src: &[u8], count: usize) {
    let (pixels, _) = dest.as_chunks_mut::<W>();
    let planes: [&[u8]; W] = std::array::from_fn(|j| &src[j * count..(j + 1) * count]);
    for (i, pixel) in pixels.iter_mut().enumerate() {
        for j in 0..W {
            pixel[j] = planes[j][i];
        }
    }
}

/// `remove_padding`: drop the padding at the end of each decoded scanline,
/// compacting the scanlines at the front of `buf`.
pub(crate) fn remove_padding(
    buf: &mut [u8],
    buf_length: usize,
    line_size: usize,
    padding_size: usize,
    _pixel_size: usize,
) {
    let padded_line_size = line_size + padding_size;

    let mut i = line_size;
    let mut j = padded_line_size;
    while j < buf_length {
        // A truncated last line is moved only as far as it was decoded.
        let len = line_size.min(buf_length - j);
        buf.copy_within(j..j + len, i);
        i += line_size;
        j += padded_line_size;
    }
}

/// `SZ_BufftoBuffDecompress`: decode `source` into `dest`. Returns the
/// number of bytes decoded (`*destLen` on return), which is less than
/// `dest.len()` if the input ends early.
pub(crate) fn sz_buff_to_buff_decompress(
    dest: &mut [u8],
    source: &[u8],
    param: &SzComT,
) -> Result<usize, SzError> {
    check_params(param)?;

    let block_size = param.pixels_per_block as u32;
    let pixels_per_scanline = param.pixels_per_scanline as u32;
    let rsi = pixels_per_scanline.div_ceil(block_size);
    let flags = convert_options(param.options_mask);

    let pad_scanline = pixels_per_scanline % block_size != 0;
    let deinterleave = param.bits_per_pixel == 32 || param.bits_per_pixel == 64;
    let extra_buffer = pad_scanline || deinterleave;

    let bits_per_sample = if deinterleave {
        8
    } else {
        param.bits_per_pixel as u32
    };
    let pixel_size = bits_to_bytes(bits_per_sample);
    let aec = AecParams {
        bits_per_sample,
        block_size,
        rsi,
        flags,
    };

    let mut dest_len = dest.len();
    let padded_line_size = rsi as usize * block_size as usize * pixel_size;
    let line_size = pixels_per_scanline as usize * pixel_size;

    if !extra_buffer {
        let total_out = aec_buffer_decode(aec, source, dest)?;
        return Ok(total_out.min(dest_len));
    }

    let buf_size = if pad_scanline {
        let scanlines = (dest_len / pixel_size).div_ceil(pixels_per_scanline as usize);
        padded_line_size
            .checked_mul(scanlines)
            .ok_or(SzError::Mem)?
    } else {
        dest_len
    };
    let mut buf = Vec::new();
    buf.try_reserve_exact(buf_size).map_err(|_| SzError::Mem)?;
    buf.resize(buf_size, 0);

    let decoded = aec_buffer_decode(aec, source, &mut buf)?;

    let total_out = if pad_scanline {
        remove_padding(
            &mut buf,
            decoded,
            line_size,
            padded_line_size - line_size,
            pixel_size,
        );
        // Only count what was actually decoded.
        decoded / padded_line_size * line_size + (decoded % padded_line_size).min(line_size)
    } else {
        decoded
    };

    if total_out < dest_len {
        dest_len = total_out;
    }

    if deinterleave {
        deinterleave_buffer(dest, &buf, dest_len, param.bits_per_pixel as usize / 8);
    } else {
        dest[..dest_len].copy_from_slice(&buf[..dest_len]);
    }
    Ok(dest_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convert_options_maps_msb_and_nn_only() {
        assert_eq!(convert_options(0), 0);
        assert_eq!(convert_options(SZ_MSB_OPTION_MASK as i32), AEC_DATA_MSB);
        assert_eq!(
            convert_options(SZ_NN_OPTION_MASK as i32),
            AEC_DATA_PREPROCESS
        );
        let all = SZ_ALLOW_K13_OPTION_MASK
            | SZ_CHIP_OPTION_MASK
            | SZ_EC_OPTION_MASK
            | SZ_LSB_OPTION_MASK
            | SZ_RAW_OPTION_MASK;
        assert_eq!(convert_options(all as i32), 0);
        assert_eq!(convert_options(-1), AEC_DATA_MSB | AEC_DATA_PREPROCESS);
    }

    #[test]
    fn check_params_rejects_out_of_range_values() {
        let ok = SzComT {
            options_mask: 0,
            bits_per_pixel: 16,
            pixels_per_block: 8,
            pixels_per_scanline: 64,
        };
        assert!(check_params(&ok).is_ok());
        for bad in [
            SzComT {
                pixels_per_scanline: 0,
                ..ok
            },
            SzComT {
                pixels_per_scanline: 4097,
                ..ok
            },
            SzComT {
                pixels_per_block: 7,
                ..ok
            },
            SzComT {
                pixels_per_block: -2,
                ..ok
            },
            SzComT {
                bits_per_pixel: 0,
                ..ok
            },
            SzComT {
                bits_per_pixel: 33,
                ..ok
            },
        ] {
            assert_eq!(check_params(&bad), Err(SzError::Param));
        }
        assert!(check_params(&SzComT {
            bits_per_pixel: 64,
            ..ok
        })
        .is_ok());
    }

    #[test]
    fn deinterleave_rebuilds_pixels() {
        let src = [1u8, 2, 3, 10, 20, 30, 100, 200, 250, 7, 8, 9];
        let mut dest = [0u8; 12];
        deinterleave_buffer(&mut dest, &src, 12, 4);
        assert_eq!(dest, [1, 10, 100, 7, 2, 20, 200, 8, 3, 30, 250, 9]);
    }
}
