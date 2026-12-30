//! Reader support for the registered third-party Bitshuffle HDF5 filter
//! (id 32008, `H5Z_FILTER_BITSHUFFLE`), as written by Dectris Eiger
//! detectors, hdf5plugin and the bitshuffle Python package. Like the LZ4,
//! Blosc and Zstandard filters this is an intentional extension beyond the
//! filters built into libhdf5; keep it during parity/audit cleanups.
//!
//! Ported from the bitshuffle C library (MIT), tag 0.5.2
//! (commit 52aec3b80d05606c090956aecfe868489d96b95c):
//! - `src/bshuf_h5filter.c`: `bshuf_h5_filter`, reverse path only;
//! - `src/bitshuffle.c`: `bshuf_decompress_lz4[_block]`,
//!   `bshuf_decompress_zstd[_block]`;
//! - `src/bitshuffle_core.c`: `bshuf_default_block_size`,
//!   `bshuf_blocked_wrap_fun`, `bshuf_bitunshuffle[_block]`, the scalar
//!   `bshuf_untrans_bit_elem` and its building blocks
//!   `bshuf_trans_byte_bitrow` and `bshuf_shuffle_bit_eightelem`, and the
//!   `TRANS_BIT_8X8` 8x8 bit-matrix transpose.
//!
//! `cd_values` layout: `[0]`, `[1]` the plugin version, `[2]` the element
//! size, `[3]` the block size in elements (0 means the default), `[4]` the
//! compression (0 none, 2 LZ4, 3 Zstd) and `[5]` the Zstd level. Compressed
//! chunks start with an 8-byte big-endian uncompressed size and a 4-byte
//! big-endian block size in bytes; every block is then a 4-byte big-endian
//! compressed size followed by the payload, and the `size % 8` elements that
//! do not fill a group of eight are stored raw at the end.
//!
//! Differences from the C code: every size read from the chunk is checked
//! before it is used (the C filter trusts the headers and reads or writes out
//! of bounds on malformed chunks), the decoded size is capped by the caller's
//! limit, and the scalar code always uses the little-endian transpose on
//! little-endian loads, so the result does not depend on the host byte order.

use crate::error::{Error, Result};

/// Filter id registered for bitshuffle (`BSHUF_H5FILTER`).
pub const BSHUF_H5FILTER: u16 = 32_008;
const BSHUF_H5_COMPRESS_LZ4: u32 = 2;
const BSHUF_H5_COMPRESS_ZSTD: u32 = 3;

const BSHUF_MIN_RECOMMEND_BLOCK: usize = 128;
/// Block sizes must be a multiple of this.
const BSHUF_BLOCKED_MULT: usize = 8;
const BSHUF_TARGET_BLOCK_SIZE_B: usize = 8192;

/// Largest expansion of one LZ4 block (a 255:1 ratio, rounded up), used to
/// bound the output when the caller does not know the chunk size.
const LZ4_MAX_RATIO: usize = 256;

fn bshuf_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidFormat(format!("bitshuffle filter (32008): {message}"))
}

/// Reverse (decode) path of the HDF5 filter callback: undo bitshuffle and the
/// optional LZ4/Zstd compression of one chunk into `out`. `limit` is the most
/// output the caller accepts, when it knows the chunk's decoded size.
pub fn bshuf_h5_filter(
    cd_values: &[u32],
    data: &[u8],
    limit: Option<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    if cd_values.len() < 3 {
        return Err(bshuf_error("not enough parameters"));
    }
    let elem_size = cd_values[2] as usize;
    if elem_size == 0 {
        return Err(bshuf_error("element size is zero"));
    }
    // User specified block size.
    let mut block_size = cd_values.get(3).map_or(0, |&value| value as usize);
    if block_size == 0 {
        block_size = bshuf_default_block_size(elem_size);
    }
    let compression = cd_values.get(4).copied().unwrap_or(0);
    #[cfg(not(feature = "zstd"))]
    if compression == BSHUF_H5_COMPRESS_ZSTD {
        return Err(Error::Unsupported(
            "bitshuffle filter (32008) with Zstd compression requires the zstd feature".into(),
        ));
    }

    let compressed = compression == BSHUF_H5_COMPRESS_LZ4 || compression == BSHUF_H5_COMPRESS_ZSTD;
    let (in_buf, nbytes_uncomp) = if compressed {
        let (header, rest) = data
            .split_first_chunk::<12>()
            .ok_or_else(|| bshuf_error("truncated chunk header"))?;
        let nbytes_uncomp = bshuf_read_uint64_BE(&header[..8]);
        let nbytes_uncomp = usize::try_from(nbytes_uncomp).map_err(|_| {
            bshuf_error(format!(
                "{nbytes_uncomp} decoded bytes do not fit in memory"
            ))
        })?;
        // Override the block size with the one read from the header.
        block_size = bshuf_read_uint32_BE(&header[8..12]) as usize / elem_size;
        (rest, nbytes_uncomp)
    } else {
        (data, data.len())
    };

    if nbytes_uncomp % elem_size != 0 {
        return Err(bshuf_error(format!(
            "{nbytes_uncomp} bytes are not a whole number of {elem_size}-byte elements"
        )));
    }
    let bound = match limit {
        Some(limit) => Some(limit),
        None if compression == BSHUF_H5_COMPRESS_LZ4 => Some(
            in_buf
                .len()
                .saturating_mul(LZ4_MAX_RATIO)
                .saturating_add(elem_size.saturating_mul(BSHUF_BLOCKED_MULT)),
        ),
        None => None,
    };
    if let Some(bound) = bound {
        if nbytes_uncomp > bound {
            return Err(bshuf_error(format!(
                "chunk declares {nbytes_uncomp} decoded bytes, more than the {bound} expected"
            )));
        }
    }
    let size = nbytes_uncomp / elem_size;

    out.try_reserve_exact(nbytes_uncomp)
        .map_err(|err| bshuf_error(format!("output allocation failed: {err}")))?;

    match compression {
        BSHUF_H5_COMPRESS_LZ4 => bshuf_decompress_lz4(in_buf, out, size, elem_size, block_size)?,
        #[cfg(feature = "zstd")]
        BSHUF_H5_COMPRESS_ZSTD => bshuf_decompress_zstd(in_buf, out, size, elem_size, block_size)?,
        _ => bshuf_bitunshuffle(in_buf, out, size, elem_size, block_size)?,
    };
    if out.len() != nbytes_uncomp {
        return Err(bshuf_error(format!(
            "decoded {} bytes, expected {nbytes_uncomp}",
            out.len()
        )));
    }
    Ok(())
}

/// Default block size in elements for `elem_size`-byte elements. This has to
/// stay stable between versions, or encoded data could not be decoded.
pub fn bshuf_default_block_size(elem_size: usize) -> usize {
    let block_size = BSHUF_TARGET_BLOCK_SIZE_B / elem_size;
    // Ensure it is a required multiple.
    let block_size = (block_size / BSHUF_BLOCKED_MULT) * BSHUF_BLOCKED_MULT;
    block_size.max(BSHUF_MIN_RECOMMEND_BLOCK)
}

/// Read a big-endian 64-bit unsigned integer from the first 8 bytes of `buf`.
#[allow(non_snake_case)]
fn bshuf_read_uint64_BE(buf: &[u8]) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&buf[..8]);
    u64::from_be_bytes(bytes)
}

/// Read a big-endian 32-bit unsigned integer from the first 4 bytes of `buf`.
#[allow(non_snake_case)]
fn bshuf_read_uint32_BE(buf: &[u8]) -> u32 {
    let mut bytes = [0u8; 4];
    bytes.copy_from_slice(&buf[..4]);
    u32::from_be_bytes(bytes)
}

/// The C `ioc_chain`: input and output cursors shared by the block workers,
/// plus scratch buffers the C workers `malloc` for every block.
struct IocChain<'a> {
    input: &'a [u8],
    in_pos: usize,
    /// Output written so far; blocks append in order, up to `out_end` bytes.
    out: &'a mut Vec<u8>,
    out_end: usize,
    tmp_block: Vec<u8>,
    tmp_untrans: Vec<u8>,
}

impl<'a> IocChain<'a> {
    fn ioc_init(input: &'a [u8], out: &'a mut Vec<u8>, out_end: usize) -> Self {
        Self {
            input,
            in_pos: 0,
            out,
            out_end,
            tmp_block: Vec::new(),
            tmp_untrans: Vec::new(),
        }
    }

    /// Take the next `len` input bytes, advancing the input cursor.
    fn next_in(&mut self, len: usize) -> Result<&'a [u8]> {
        let input: &'a [u8] = self.input;
        let block = input
            .get(self.in_pos..)
            .and_then(|rest| rest.get(..len))
            .ok_or_else(|| bshuf_error("truncated block"))?;
        self.in_pos += len;
        Ok(block)
    }

    /// Range of the next `len` output bytes, advancing the output cursor.
    /// The bytes are zeroed just before the block overwrites them, while
    /// they are in cache, instead of zeroing the whole chunk up front.
    fn next_out(&mut self, len: usize) -> Result<std::ops::Range<usize>> {
        let start = self.out.len();
        let end = start
            .checked_add(len)
            .filter(|&end| end <= self.out_end)
            .ok_or_else(|| bshuf_error("block overruns the output"))?;
        self.out.resize(end, 0);
        Ok(start..end)
    }
}

/// Worker processing one block of `size` elements (`bshufBlockFunDef`).
type BshufBlockFunDef = fn(&mut IocChain<'_>, usize, usize) -> Result<usize>;

/// Wrap a function for processing a single block to process an entire
/// buffer: full blocks, then the last partial block rounded down to a
/// multiple of `BSHUF_BLOCKED_MULT`, then the leftover `size % 8` elements
/// copied raw.
fn bshuf_blocked_wrap_fun(
    fun: BshufBlockFunDef,
    input: &[u8],
    out: &mut Vec<u8>,
    size: usize,
    elem_size: usize,
    mut block_size: usize,
) -> Result<usize> {
    let mut chain = IocChain::ioc_init(input, out, size * elem_size);
    if block_size == 0 {
        block_size = bshuf_default_block_size(elem_size);
    }
    if block_size % BSHUF_BLOCKED_MULT != 0 {
        return Err(bshuf_error(format!(
            "block size {block_size} is not a multiple of {BSHUF_BLOCKED_MULT}"
        )));
    }

    let mut cum_count = 0usize;
    for _ in 0..size / block_size {
        cum_count += fun(&mut chain, block_size, elem_size)?;
    }

    let mut last_block_size = size % block_size;
    last_block_size -= last_block_size % BSHUF_BLOCKED_MULT;
    if last_block_size != 0 {
        cum_count += fun(&mut chain, last_block_size, elem_size)?;
    }

    let leftover_bytes = size % BSHUF_BLOCKED_MULT * elem_size;
    let last_in = chain.next_in(leftover_bytes)?;
    let last_out = chain.next_out(leftover_bytes)?;
    chain.out[last_out].copy_from_slice(last_in);

    Ok(cum_count + leftover_bytes)
}

/// Undo bitshuffle without compression.
fn bshuf_bitunshuffle(
    input: &[u8],
    out: &mut Vec<u8>,
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize> {
    bshuf_blocked_wrap_fun(
        bshuf_bitunshuffle_block,
        input,
        out,
        size,
        elem_size,
        block_size,
    )
}

/// Bitunshuffle a single block.
fn bshuf_bitunshuffle_block(
    chain: &mut IocChain<'_>,
    size: usize,
    elem_size: usize,
) -> Result<usize> {
    let nbytes = size * elem_size;
    let input = chain.next_in(nbytes)?;
    let out = chain.next_out(nbytes)?;
    bshuf_untrans_bit_elem(
        input,
        &mut chain.out[out],
        size,
        elem_size,
        &mut chain.tmp_untrans,
    )
}

/// Decompress and bitunshuffle an LZ4-compressed buffer.
fn bshuf_decompress_lz4(
    input: &[u8],
    out: &mut Vec<u8>,
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize> {
    bshuf_blocked_wrap_fun(
        bshuf_decompress_lz4_block,
        input,
        out,
        size,
        elem_size,
        block_size,
    )
}

/// Read a block's 4-byte big-endian compressed size and take its payload.
fn read_block_payload<'a>(chain: &mut IocChain<'a>) -> Result<&'a [u8]> {
    let header = chain
        .next_in(4)
        .map_err(|_| bshuf_error("truncated block header"))?;
    let nbytes_from_header = bshuf_read_uint32_BE(header) as usize;
    chain
        .next_in(nbytes_from_header)
        .map_err(|_| bshuf_error("truncated compressed block"))
}

/// Size the per-block scratch buffer to `nbytes` without zeroing it again.
fn block_scratch(tmp: &mut Vec<u8>, nbytes: usize) -> Result<&mut [u8]> {
    if tmp.len() < nbytes {
        tmp.try_reserve_exact(nbytes - tmp.len())
            .map_err(|err| bshuf_error(format!("block allocation failed: {err}")))?;
        tmp.resize(nbytes, 0);
    }
    Ok(&mut tmp[..nbytes])
}

/// Decompress and bitunshuffle a single LZ4 block.
fn bshuf_decompress_lz4_block(
    chain: &mut IocChain<'_>,
    size: usize,
    elem_size: usize,
) -> Result<usize> {
    let nbytes_block = size * elem_size;
    let payload = read_block_payload(chain)?;
    let out = chain.next_out(nbytes_block)?;
    let tmp_buf = block_scratch(&mut chain.tmp_block, nbytes_block)?;
    let nbytes = lz4_flex::block::decompress_into(payload, tmp_buf)
        .map_err(|err| bshuf_error(format!("LZ4 block failed to decode: {err}")))?;
    if nbytes != nbytes_block {
        return Err(bshuf_error(format!(
            "LZ4 block decoded to {nbytes} bytes, expected {nbytes_block}"
        )));
    }
    bshuf_untrans_bit_elem(
        tmp_buf,
        &mut chain.out[out],
        size,
        elem_size,
        &mut chain.tmp_untrans,
    )?;
    Ok(payload.len() + 4)
}

/// Decompress and bitunshuffle a Zstd-compressed buffer.
#[cfg(feature = "zstd")]
fn bshuf_decompress_zstd(
    input: &[u8],
    out: &mut Vec<u8>,
    size: usize,
    elem_size: usize,
    block_size: usize,
) -> Result<usize> {
    bshuf_blocked_wrap_fun(
        bshuf_decompress_zstd_block,
        input,
        out,
        size,
        elem_size,
        block_size,
    )
}

/// Decompress and bitunshuffle a single Zstd block.
#[cfg(feature = "zstd")]
fn bshuf_decompress_zstd_block(
    chain: &mut IocChain<'_>,
    size: usize,
    elem_size: usize,
) -> Result<usize> {
    use zstd_pure_rs::prelude::{ZSTD_decompress, ZSTD_getErrorName, ZSTD_isError};

    let nbytes_block = size * elem_size;
    let payload = read_block_payload(chain)?;
    let out = chain.next_out(nbytes_block)?;
    let tmp_buf = block_scratch(&mut chain.tmp_block, nbytes_block)?;
    let nbytes = ZSTD_decompress(tmp_buf, payload);
    if ZSTD_isError(nbytes) {
        return Err(bshuf_error(format!(
            "Zstd block failed to decode: {}",
            ZSTD_getErrorName(nbytes)
        )));
    }
    if nbytes != nbytes_block {
        return Err(bshuf_error(format!(
            "Zstd block decoded to {nbytes} bytes, expected {nbytes_block}"
        )));
    }
    bshuf_untrans_bit_elem(
        tmp_buf,
        &mut chain.out[out],
        size,
        elem_size,
        &mut chain.tmp_untrans,
    )?;
    Ok(payload.len() + 4)
}

/// `CHECK_MULT_EIGHT`.
fn check_mult_eight(n: usize) -> Result<()> {
    if n % 8 != 0 {
        return Err(bshuf_error(format!("{n} elements are not a multiple of 8")));
    }
    Ok(())
}

/// Transpose the 8x8 bit matrix packed into `x` (byte `k` is row `k`, bit `j`
/// of a byte is column `j`): the `TRANS_BIT_8X8` macro.
#[inline(always)]
fn trans_bit_8x8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Untranspose bits within elements (`bshuf_untrans_bit_elem_scal`). `in_`
/// and `out` hold `size * elem_size` bytes; `tmp` is reused scratch.
fn bshuf_untrans_bit_elem(
    in_: &[u8],
    out: &mut [u8],
    size: usize,
    elem_size: usize,
    tmp: &mut Vec<u8>,
) -> Result<usize> {
    check_mult_eight(size)?;
    let nbytes = size * elem_size;
    let tmp_buf = block_scratch(tmp, nbytes)?;
    bshuf_trans_byte_bitrow(in_, tmp_buf, size, elem_size)?;
    bshuf_shuffle_bit_eightelem(tmp_buf, out, size, elem_size)
}

/// For data organized into a row for each bit (`8 * elem_size` rows of
/// `size / 8` bytes), transpose the bytes:
/// `out[ii * 8 * elem_size + jj * 8 + kk] = in[(jj * 8 + kk) * nbyte_row + ii]`.
fn bshuf_trans_byte_bitrow(
    in_: &[u8],
    out: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize> {
    check_mult_eight(size)?;
    let nbyte_row = size / 8;
    let nbytes = size * elem_size;
    let (in_, out) = (&in_[..nbytes], &mut out[..nbytes]);
    if nbyte_row == 0 {
        return Ok(0);
    }
    for (jj, rows) in in_.chunks_exact(8 * nbyte_row).enumerate() {
        let mut row_iter = rows.chunks_exact(nbyte_row);
        let mut row = || row_iter.next().unwrap_or(&[]);
        let r = [row(), row(), row(), row(), row(), row(), row(), row()];
        let mut ii = 0;
        // Eight output words at a time: load a word from each of the eight
        // rows and transpose the 8x8 byte matrix with word operations.
        while ii + 8 <= nbyte_row {
            let mut w = [0u64; 8];
            for (word, row) in w.iter_mut().zip(r.iter()) {
                *word = load_u64(&row[ii..ii + 8]);
            }
            let t = trans_byte_8x8(w);
            for (kk, word) in t.iter().enumerate() {
                let at = (ii + kk) * 8 * elem_size + jj * 8;
                out[at..at + 8].copy_from_slice(&word.to_le_bytes());
            }
            ii += 8;
        }
        while ii < nbyte_row {
            let at = ii * 8 * elem_size + jj * 8;
            for (kk, row) in r.iter().enumerate() {
                out[at + kk] = row[ii];
            }
            ii += 1;
        }
    }
    Ok(nbytes)
}

#[inline(always)]
fn load_u64(bytes: &[u8]) -> u64 {
    let mut word = [0u8; 8];
    word.copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

/// Transpose an 8x8 byte matrix held as eight little-endian words (word `k`
/// is row `k`, byte `j` of a word is column `j`), using three rounds of
/// masked swaps between word pairs.
#[inline(always)]
fn trans_byte_8x8(mut w: [u64; 8]) -> [u64; 8] {
    // Swap 32-bit halves between words 4 apart.
    for k in 0..4 {
        let (a, b) = (w[k], w[k + 4]);
        w[k] = (a & 0x0000_0000_FFFF_FFFF) | (b << 32);
        w[k + 4] = (a >> 32) | (b & 0xFFFF_FFFF_0000_0000);
    }
    // Swap 16-bit lanes between words 2 apart.
    for k in [0, 1, 4, 5] {
        let (a, b) = (w[k], w[k + 2]);
        w[k] = (a & 0x0000_FFFF_0000_FFFF) | ((b & 0x0000_FFFF_0000_FFFF) << 16);
        w[k + 2] = ((a >> 16) & 0x0000_FFFF_0000_FFFF) | (b & 0xFFFF_0000_FFFF_0000);
    }
    // Swap bytes between adjacent words.
    for k in [0, 2, 4, 6] {
        let (a, b) = (w[k], w[k + 1]);
        w[k] = (a & 0x00FF_00FF_00FF_00FF) | ((b & 0x00FF_00FF_00FF_00FF) << 8);
        w[k + 1] = ((a >> 8) & 0x00FF_00FF_00FF_00FF) | (b & 0xFF00_FF00_FF00_FF00);
    }
    w
}

/// Shuffle bits within the bytes of eight-element blocks: transpose each
/// 8x8 bit matrix and scatter its rows to the eight elements.
fn bshuf_shuffle_bit_eightelem(
    in_: &[u8],
    out: &mut [u8],
    size: usize,
    elem_size: usize,
) -> Result<usize> {
    check_mult_eight(size)?;
    let nbytes = size * elem_size;
    let (mut in_, mut out) = (&in_[..nbytes], &mut out[..nbytes]);
    // Each group of eight elements holds one 8x8 bit matrix per element byte;
    // after transposing it, byte `kk` of matrix `jj` is byte `jj` of element
    // `kk`. The C code runs `jj` in the outer loop; the groups are
    // independent, so walking them in memory order is equivalent. For element
    // sizes dividing 8, eight matrices (64 bytes) are transposed side by side
    // and interleaved with word operations instead of scattering bytes.
    if matches!(elem_size, 1 | 2 | 4 | 8) {
        let mut src_chunks = in_.chunks_exact(64);
        let mut dst_chunks = out.chunks_exact_mut(64);
        for (src, dst) in (&mut src_chunks).zip(&mut dst_chunks) {
            let mut w = [0u64; 8];
            for (slot, word) in w.iter_mut().zip(src.chunks_exact(8)) {
                *slot = load_u64(word);
            }
            trans_bit_8x8_words(&mut w);
            let elements = gather_element_bytes(w, elem_size);
            for (dst, word) in dst.chunks_exact_mut(8).zip(elements) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
        }
        in_ = src_chunks.remainder();
        out = dst_chunks.into_remainder();
    }
    let group = 8 * elem_size;
    for (src, dst) in in_.chunks_exact(group).zip(out.chunks_exact_mut(group)) {
        for (jj, word) in src.chunks_exact(8).enumerate() {
            let x = trans_bit_8x8(load_u64(word)).to_le_bytes();
            for (kk, value) in x.into_iter().enumerate() {
                dst[jj + kk * elem_size] = value;
            }
        }
    }
    Ok(nbytes)
}

/// `TRANS_BIT_8X8` applied to eight independent words, written stage by
/// stage so the compiler can run the words side by side in vector registers.
#[inline(always)]
fn trans_bit_8x8_words(w: &mut [u64; 8]) {
    let mut t = [0u64; 8];
    for (t, &x) in t.iter_mut().zip(w.iter()) {
        *t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    }
    for (x, &t) in w.iter_mut().zip(t.iter()) {
        *x = *x ^ t ^ (t << 7);
    }
    for (t, &x) in t.iter_mut().zip(w.iter()) {
        *t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    }
    for (x, &t) in w.iter_mut().zip(t.iter()) {
        *x = *x ^ t ^ (t << 14);
    }
    for (t, &x) in t.iter_mut().zip(w.iter()) {
        *t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    }
    for (x, &t) in w.iter_mut().zip(t.iter()) {
        *x = *x ^ t ^ (t << 28);
    }
}

/// Interleave eight bit-transposed words (64 bytes of `elem_size`-byte
/// elements, `elem_size` dividing 8) so that each element gets its bytes:
/// byte `kk` of word `g * elem_size + jj` is byte `jj` of element `g * 8 + kk`.
#[inline(always)]
fn gather_element_bytes(w: [u64; 8], elem_size: usize) -> [u64; 8] {
    match elem_size {
        2 => {
            let mut o = [0u64; 8];
            for (o, w) in o.chunks_exact_mut(2).zip(w.chunks_exact(2)) {
                let (a, b) = (w[0], w[1]);
                o[0] = spread_bytes(a as u32) | (spread_bytes(b as u32) << 8);
                o[1] = spread_bytes((a >> 32) as u32) | (spread_bytes((b >> 32) as u32) << 8);
            }
            o
        }
        4 => {
            let mut o = [0u64; 8];
            for (o, w) in o.chunks_exact_mut(4).zip(w.chunks_exact(4)) {
                // Rows 4..8 are zero, so element `kk` lands in the low half
                // of word `kk`.
                let t = trans_byte_8x8([w[0], w[1], w[2], w[3], 0, 0, 0, 0]);
                for (o, t) in o.iter_mut().zip(t.chunks_exact(2)) {
                    *o = t[0] | (t[1] << 32);
                }
            }
            o
        }
        8 => trans_byte_8x8(w),
        _ => w,
    }
}

/// Spread the four bytes of `x` to the even bytes of a word.
#[inline(always)]
fn spread_bytes(x: u32) -> u64 {
    let mut x = u64::from(x);
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    (x | (x << 8)) & 0x00FF_00FF_00FF_00FF
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Forward transform, ported from bitshuffle_core.c (test only) ----

    /// `bshuf_trans_byte_elem_scal`.
    fn bshuf_trans_byte_elem_scal(in_: &[u8], out: &mut [u8], size: usize, elem_size: usize) {
        for ii in 0..size {
            for jj in 0..elem_size {
                out[jj * size + ii] = in_[ii * elem_size + jj];
            }
        }
    }

    /// `bshuf_trans_bit_byte_scal`.
    fn bshuf_trans_bit_byte_scal(in_: &[u8], out: &mut [u8], size: usize, elem_size: usize) {
        let nbyte_bitrow = size * elem_size / 8;
        for ii in 0..nbyte_bitrow {
            let mut x = trans_bit_8x8(load_u64(&in_[ii * 8..ii * 8 + 8]));
            for kk in 0..8 {
                out[kk * nbyte_bitrow + ii] = x as u8;
                x >>= 8;
            }
        }
    }

    /// `bshuf_trans_bitrow_eight` (via `bshuf_trans_elem`).
    fn bshuf_trans_bitrow_eight(in_: &[u8], out: &mut [u8], size: usize, elem_size: usize) {
        let nbyte_bitrow = size / 8;
        let (lda, ldb) = (8, elem_size);
        for ii in 0..lda {
            for jj in 0..ldb {
                let o = (jj * lda + ii) * nbyte_bitrow;
                let i = (ii * ldb + jj) * nbyte_bitrow;
                out[o..o + nbyte_bitrow].copy_from_slice(&in_[i..i + nbyte_bitrow]);
            }
        }
    }

    /// `bshuf_trans_bit_elem_scal`.
    fn bshuf_trans_bit_elem(in_: &[u8], size: usize, elem_size: usize) -> Vec<u8> {
        assert_eq!(size % 8, 0);
        let n = size * elem_size;
        let (mut out, mut tmp) = (vec![0; n], vec![0; n]);
        bshuf_trans_byte_elem_scal(in_, &mut out, size, elem_size);
        bshuf_trans_bit_byte_scal(&out, &mut tmp, size, elem_size);
        bshuf_trans_bitrow_eight(&tmp, &mut out, size, elem_size);
        out
    }

    /// Forward `bshuf_blocked_wrap_fun` with optional LZ4 per block.
    fn encode_blocks(data: &[u8], elem_size: usize, block_size: usize, lz4: bool) -> Vec<u8> {
        let size = data.len() / elem_size;
        let mut out = Vec::new();
        let mut pos = 0;
        let mut block = |n: usize, out: &mut Vec<u8>| {
            let bytes = &data[pos..pos + n * elem_size];
            let shuffled = bshuf_trans_bit_elem(bytes, n, elem_size);
            if lz4 {
                let c = lz4_flex::block::compress(&shuffled);
                out.extend((c.len() as u32).to_be_bytes());
                out.extend(c);
            } else {
                out.extend(shuffled);
            }
            pos += n * elem_size;
        };
        for _ in 0..size / block_size {
            block(block_size, &mut out);
        }
        let last = size % block_size - size % block_size % 8;
        if last > 0 {
            block(last, &mut out);
        }
        out.extend(&data[pos..]);
        out
    }

    fn lz4_chunk(data: &[u8], elem_size: usize, block_size: usize) -> Vec<u8> {
        let mut chunk = (data.len() as u64).to_be_bytes().to_vec();
        chunk.extend(((block_size * elem_size) as u32).to_be_bytes());
        chunk.extend(encode_blocks(data, elem_size, block_size, true));
        chunk
    }

    struct XorShift(u64);
    impl XorShift {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn decode(cd: &[u32], chunk: &[u8], limit: Option<usize>) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        bshuf_h5_filter(cd, chunk, limit, &mut out)?;
        Ok(out)
    }

    #[test]
    fn default_block_size_matches_c() {
        assert_eq!(bshuf_default_block_size(1), 8192);
        assert_eq!(bshuf_default_block_size(2), 4096);
        assert_eq!(bshuf_default_block_size(4), 2048);
        assert_eq!(bshuf_default_block_size(12), 680);
        assert_eq!(bshuf_default_block_size(100), 128);
    }

    #[test]
    fn byte_transpose_matches_definition() {
        let w: [u64; 8] =
            std::array::from_fn(|k| u64::from_le_bytes(std::array::from_fn(|j| (k * 8 + j) as u8)));
        let t = trans_byte_8x8(w);
        for (k, word) in t.iter().enumerate() {
            for (j, byte) in word.to_le_bytes().into_iter().enumerate() {
                assert_eq!(byte as usize, j * 8 + k);
            }
        }
    }

    #[test]
    fn randomized_round_trips() {
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        for case in 0..300 {
            let elem_size = [1, 2, 3, 4, 8, 12, 16][case % 7];
            let size = (rng.next() % 3000) as usize;
            let block_size = match rng.next() % 3 {
                0 => 0,
                1 => 8 * (1 + (rng.next() % 64) as usize),
                _ => 8,
            };
            let data: Vec<u8> = (0..size * elem_size)
                .map(|_| {
                    let r = rng.next();
                    if case % 2 == 0 {
                        (r % 5) as u8
                    } else {
                        r as u8
                    }
                })
                .collect();
            let effective = if block_size == 0 {
                bshuf_default_block_size(elem_size)
            } else {
                block_size
            };
            let cd = [0, 4, elem_size as u32, block_size as u32, 0];
            let plain = encode_blocks(&data, elem_size, effective, false);
            assert_eq!(
                decode(&cd, &plain, Some(data.len())).unwrap(),
                data,
                "case {case}"
            );

            let cd = [0, 4, elem_size as u32, block_size as u32, 2];
            let chunk = lz4_chunk(&data, elem_size, effective);
            assert_eq!(
                decode(&cd, &chunk, Some(data.len())).unwrap(),
                data,
                "case {case}"
            );
            assert_eq!(decode(&cd, &chunk, None).unwrap(), data, "case {case}");
        }
    }

    #[cfg(feature = "zstd")]
    #[test]
    fn zstd_blocks_round_trip() {
        use zstd_pure_rs::prelude::{ZSTD_compress, ZSTD_compressBound};
        let elem_size = 4;
        let data: Vec<u8> = (0..5003u32).flat_map(|v| (v % 300).to_le_bytes()).collect();
        let size = data.len() / elem_size;
        let block = 512;
        let mut chunk = (data.len() as u64).to_be_bytes().to_vec();
        chunk.extend(((block * elem_size) as u32).to_be_bytes());
        let mut pos = 0;
        let mut blocks: Vec<usize> = vec![block; size / block];
        blocks.push(size % block - size % 8);
        for n in blocks {
            let shuffled = bshuf_trans_bit_elem(&data[pos..pos + n * elem_size], n, elem_size);
            let mut c = vec![0; ZSTD_compressBound(shuffled.len())];
            let len = ZSTD_compress(&mut c, &shuffled, 3);
            chunk.extend((len as u32).to_be_bytes());
            chunk.extend(&c[..len]);
            pos += n * elem_size;
        }
        chunk.extend(&data[pos..]);
        let cd = [0, 4, 4, 0, 3, 3];
        assert_eq!(decode(&cd, &chunk, Some(data.len())).unwrap(), data);
    }

    #[cfg(not(feature = "zstd"))]
    #[test]
    fn zstd_blocks_need_the_zstd_feature() {
        let err = decode(&[0, 4, 4, 0, 3, 3], &[0; 16], None).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("32008"), "{err}");
    }

    #[test]
    fn rejects_malformed_parameters_and_chunks() {
        let data: Vec<u8> = (0..1000u16).flat_map(|v| (v % 7).to_le_bytes()).collect();
        let chunk = lz4_chunk(&data, 2, 64);
        let lz4 = [0, 4, 2, 0, 2];
        assert_eq!(decode(&lz4, &chunk, Some(data.len())).unwrap(), data);

        // Too few parameters and element size 0.
        assert!(decode(&[0, 4], &chunk, None).is_err());
        assert!(decode(&[0, 4, 0, 0, 2], &chunk, None).is_err());
        assert!(decode(&[0, 4, 0], &data, None).is_err());
        // Block size not a multiple of 8, from cd_values and from the header.
        assert!(decode(&[0, 4, 2, 12, 0], &data, None).is_err());
        let mut bad = chunk.clone();
        bad[8..12].copy_from_slice(&(2u32 * 12).to_be_bytes());
        assert!(decode(&lz4, &bad, None).is_err());
        // Uncompressed size not a whole number of elements, or beyond the limit.
        let mut bad = chunk.clone();
        bad[..8].copy_from_slice(&2001u64.to_be_bytes());
        assert!(decode(&lz4, &bad, None).is_err());
        let mut bad = chunk.clone();
        bad[..8].copy_from_slice(&u64::MAX.to_be_bytes());
        assert!(decode(&lz4, &bad, None).is_err());
        assert!(decode(&lz4, &chunk, Some(data.len() - 2)).is_err());
        let mut bad = chunk.clone();
        bad[..8].copy_from_slice(&(1u64 << 40).to_be_bytes());
        assert!(decode(&lz4, &bad, None).is_err());
        // Uncompressed data not a whole number of elements.
        assert!(decode(&[0, 4, 2, 0, 0], &data[..999], None).is_err());
        // Truncated chunk header, block header and block payload.
        assert!(decode(&lz4, &chunk[..11], None).is_err());
        assert!(decode(&lz4, &chunk[..14], None).is_err());
        assert!(decode(&lz4, &chunk[..40], None).is_err());
        // Truncated last block.
        assert!(decode(&lz4, &chunk[..chunk.len() - 1], None).is_err());
        // Block length larger than the remaining input.
        let mut bad = chunk.clone();
        bad[12..16].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(decode(&lz4, &bad, None).is_err());
        // An LZ4 block decoding to the wrong length.
        let short = lz4_flex::block::compress(&[0u8; 64]);
        let mut bad = 128u64.to_be_bytes().to_vec();
        bad.extend(128u32.to_be_bytes());
        bad.extend((short.len() as u32).to_be_bytes());
        bad.extend(&short);
        assert!(decode(&[0, 4, 1, 0, 2], &bad, None).is_err());
        // Garbage instead of an LZ4 block.
        let mut bad = 128u64.to_be_bytes().to_vec();
        bad.extend(128u32.to_be_bytes());
        bad.extend(8u32.to_be_bytes());
        bad.extend([0xFF; 8]);
        assert!(decode(&[0, 4, 1, 0, 2], &bad, None).is_err());
    }

    #[test]
    fn short_chunks_are_copied_raw() {
        // Fewer than eight elements: nothing is shuffled.
        let data = [1u8, 2, 3, 4, 5, 6];
        assert_eq!(decode(&[0, 4, 2, 0, 0], &data, None).unwrap(), data);
        let mut chunk = 6u64.to_be_bytes().to_vec();
        chunk.extend(8192u32.to_be_bytes());
        chunk.extend(data);
        assert_eq!(decode(&[0, 4, 2, 0, 2], &chunk, None).unwrap(), data);
    }
}
