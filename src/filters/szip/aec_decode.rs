//! Adaptive Entropy Decoder (CCSDS 121.0-B-3), ported from libaec.
//!
//! Port of `src/decode.c` and `src/decode.h` from libaec v1.1.8
//! (<https://github.com/MathisRosenhauer/libaec>, tag `v1.1.8`).
//!
//! libaec is distributed under the BSD-2-Clause license:
//!
//! ```text
//! Copyright 2026 Mathis Rosenhauer, Moritz Hanke, Joerg Behrens, Luis Kornblueh
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without
//! modification, are permitted provided that the following conditions
//! are met:
//!
//! 1. Redistributions of source code must retain the above copyright
//!    notice, this list of conditions and the following disclaimer.
//! 2. Redistributions in binary form must reproduce the above
//!    copyright notice, this list of conditions and the following
//!    disclaimer in the documentation and/or other materials provided
//!    with the distribution.
//!
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
//! ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
//! LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
//! FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
//! COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
//! INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
//! (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
//! SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
//! HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
//! STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
//! ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
//! OF THE POSSIBILITY OF SUCH DAMAGE.
//! ```
//!
//! The finite-state machine keeps libaec's states (`m_id`, `m_split`,
//! `m_se`, ...) as [`Mode`] variants and its fast/slow path split. The
//! whole input is always available here (the `aec_buffer_decode` use
//! case), but the slow paths are still needed near the end of the input,
//! where fewer than `in_blklen` bytes remain.
//!
//! Differences from the C code:
//! - every buffer access is bounds-checked; anything that would leave the
//!   reference-sample-interval buffer or the output returns
//!   [`AecStatus::DataError`] instead of corrupting memory;
//! - the RSI offset API (`aec_decode_enable_offsets`, `aec_decode_range`,
//!   `aec_buffer_seek`) is not ported: the SZip filter does not use it.

/// Samples are signed. Only used by the raw libaec interface, never by SZip.
pub(crate) const AEC_DATA_SIGNED: u32 = 1;
/// 17-24 bit samples are stored in 3 bytes instead of 4.
pub(crate) const AEC_DATA_3BYTE: u32 = 2;
/// Samples are stored with their most significant byte first.
pub(crate) const AEC_DATA_MSB: u32 = 4;
/// Samples were preprocessed (unit-delay predictor and mapping).
pub(crate) const AEC_DATA_PREPROCESS: u32 = 8;
/// Restricted set of code options for 1-4 bit samples.
pub(crate) const AEC_RESTRICTED: u32 = 16;
/// Each reference sample interval starts at a byte boundary.
pub(crate) const AEC_PAD_RSI: u32 = 32;

/// Reference to "rest of segment" in the zero-block code.
const ROS: u32 = 5;
const SE_TABLE_SIZE: usize = 90;

/// libaec's `AEC_*` status codes for decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AecStatus {
    /// `AEC_CONF_ERROR`: invalid stream parameters.
    ConfError,
    /// `AEC_DATA_ERROR`: corrupt input.
    DataError,
    /// `AEC_MEM_ERROR`: output space ends inside a sample.
    MemError,
}

/// Return value of a state function (`M_CONTINUE`, `M_EXIT`, `M_ERROR`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Continue,
    Exit,
    Error,
}

/// The states of libaec's decoder (`state->mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Id,
    NextCds,
    Split,
    SplitFs,
    SplitOutput,
    ZeroBlock,
    ZeroOutput,
    Se,
    SeDecode,
    LowEntropy,
    LowEntropyRef,
    Uncomp,
    UncompCopy,
    Error,
}

/// Output sample layout (`flush_msb_32`, `flush_lsb_16`, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushKind {
    Msb32,
    Msb24,
    Msb16,
    Lsb32,
    Lsb24,
    Lsb16,
    Byte8,
}

/// Stream parameters (the configuration part of `struct aec_stream`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AecParams {
    /// Resolution in bits per sample (1..=32).
    pub bits_per_sample: u32,
    /// Block size in samples.
    pub block_size: u32,
    /// Reference sample interval in blocks (up to 4096).
    pub rsi: u32,
    pub flags: u32,
}

/// Decoder state (`struct internal_state`).
struct InternalState {
    mode: Mode,
    /// Option ID.
    id: u32,
    /// Bit length of code option identification key.
    id_len: u32,
    /// Maps IDs to states.
    id_table: Vec<Mode>,
    flush_output: FlushKind,
    /// Previous output for post-processing.
    last_out: i32,
    /// Minimum integer for post-processing.
    xmin: u32,
    /// Maximum integer for post-processing.
    xmax: u32,
    /// Length of uncompressed input block; should be the longest legal block.
    in_blklen: usize,
    /// Length of output block in bytes.
    out_blklen: usize,
    sample_counter: u32,
    /// Accumulator for currently used bit sequence.
    acc: u64,
    /// Bit pointer to the next unused bit in the accumulator.
    bitp: u32,
    /// Last fundamental sequence in the accumulator.
    fs: u32,
    /// 1 if the current block has a reference sample.
    ref_: u32,
    /// Block size minus reference sample if present.
    encoded_block_size: u32,
    /// True if the postprocessor has to be used.
    pp: bool,
    /// Storage size of samples in bytes.
    bytes_per_sample: usize,
    /// Output buffer holding one reference sample interval.
    rsi_buffer: Vec<u32>,
    /// Current position of output in `rsi_buffer`.
    rsip: usize,
    /// RSI in samples.
    rsi_size: usize,
    /// First not yet flushed sample in `rsi_buffer`.
    flush_start: usize,
    /// Table for decoding the second extension option.
    se_table: [i32; 2 * (SE_TABLE_SIZE + 1)],
}

/// A decoding stream over a complete input buffer (`struct aec_stream`).
pub(crate) struct AecStream<'a, 'b> {
    input: &'a [u8],
    /// Index of the next input byte (`next_in`).
    next_in: usize,
    out: &'b mut [u8],
    /// Index of the next output byte (`next_out`).
    next_out: usize,
    /// Remaining free space at `next_out`, minus samples decoded into
    /// `rsi_buffer` but not yet flushed.
    avail_out: usize,
    params: AecParams,
    state: InternalState,
}

fn create_se_table(table: &mut [i32; 2 * (SE_TABLE_SIZE + 1)]) {
    let mut k = 0usize;
    for i in 0..13 {
        let ms = k as i32;
        for _ in 0..=i {
            table[2 * k] = i;
            table[2 * k + 1] = ms;
            k += 1;
        }
    }
}

/// Mask of the low `n` bits, `UINT64_MAX >> (64 - n)` for `n` in 1..=64.
#[inline(always)]
fn low_mask(n: u32) -> u64 {
    if n == 0 {
        0
    } else {
        u64::MAX >> (64 - n)
    }
}

/// Output byte writers (`put_msb_32`, ...), one per [`FlushKind`].
trait PutSample {
    const BYTES: usize;
    fn put(dst: &mut [u8], data: u32);
}

struct PutMsb32;
struct PutMsb24;
struct PutMsb16;
struct PutLsb32;
struct PutLsb24;
struct PutLsb16;
struct Put8;

impl PutSample for PutMsb32 {
    const BYTES: usize = 4;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..4].copy_from_slice(&data.to_be_bytes());
    }
}

impl PutSample for PutMsb24 {
    const BYTES: usize = 3;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..3].copy_from_slice(&data.to_be_bytes()[1..]);
    }
}

impl PutSample for PutMsb16 {
    const BYTES: usize = 2;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..2].copy_from_slice(&(data as u16).to_be_bytes());
    }
}

impl PutSample for PutLsb32 {
    const BYTES: usize = 4;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..4].copy_from_slice(&data.to_le_bytes());
    }
}

impl PutSample for PutLsb24 {
    const BYTES: usize = 3;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..3].copy_from_slice(&data.to_le_bytes()[..3]);
    }
}

impl PutSample for PutLsb16 {
    const BYTES: usize = 2;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[..2].copy_from_slice(&(data as u16).to_le_bytes());
    }
}

impl PutSample for Put8 {
    const BYTES: usize = 1;
    #[inline(always)]
    fn put(dst: &mut [u8], data: u32) {
        dst[0] = data as u8;
    }
}

/// One step of the inverse preprocessor for unsigned samples
/// (the `xmin == 0` loop of libaec's `FLUSH` macro).
#[inline(always)]
fn postprocess_unsigned(data: u32, d: u32, xmax: u32, med: u32) -> u32 {
    let half_d = (d >> 1) + (d & 1);
    // In this case: data >= med == data & med.
    let mask = if data & med != 0 { xmax } else { 0 };
    // In this case: xmax - data == xmax ^ data.
    if half_d <= (mask ^ data) {
        data.wrapping_add((d >> 1) ^ !((d & 1).wrapping_sub(1)))
    } else {
        mask ^ d
    }
}

/// One step of the inverse preprocessor for signed samples.
#[inline(always)]
fn postprocess_signed(data: u32, d: u32, xmax: u32) -> u32 {
    let half_d = (d >> 1) + (d & 1);
    if (data as i32) < 0 {
        if half_d <= xmax.wrapping_add(data).wrapping_add(1) {
            data.wrapping_add((d >> 1) ^ !((d & 1).wrapping_sub(1)))
        } else {
            d.wrapping_sub(xmax).wrapping_sub(1)
        }
    } else if half_d <= xmax.wrapping_sub(data) {
        data.wrapping_add((d >> 1) ^ !((d & 1).wrapping_sub(1)))
    } else {
        xmax.wrapping_sub(d)
    }
}

impl<'a, 'b> AecStream<'a, 'b> {
    /// `aec_decode_init`: validate the parameters and set up the state.
    pub(crate) fn decode_init(
        params: AecParams,
        input: &'a [u8],
        out: &'b mut [u8],
    ) -> Result<Self, AecStatus> {
        if params.bits_per_sample > 32
            || params.bits_per_sample == 0
            || params.rsi == 0
            || params.rsi > 4096
            || params.block_size & 1 != 0
            || params.block_size > 256
            || params.block_size == 0
        {
            return Err(AecStatus::ConfError);
        }

        let mut se_table = [0i32; 2 * (SE_TABLE_SIZE + 1)];
        create_se_table(&mut se_table);

        let bps = params.bits_per_sample;
        let flags = params.flags;
        let id_len;
        let bytes_per_sample;
        let flush_output;
        if bps > 16 {
            id_len = 5;
            if bps <= 24 && flags & AEC_DATA_3BYTE != 0 {
                bytes_per_sample = 3;
                flush_output = if flags & AEC_DATA_MSB != 0 {
                    FlushKind::Msb24
                } else {
                    FlushKind::Lsb24
                };
            } else {
                bytes_per_sample = 4;
                flush_output = if flags & AEC_DATA_MSB != 0 {
                    FlushKind::Msb32
                } else {
                    FlushKind::Lsb32
                };
            }
        } else if bps > 8 {
            bytes_per_sample = 2;
            id_len = 4;
            flush_output = if flags & AEC_DATA_MSB != 0 {
                FlushKind::Msb16
            } else {
                FlushKind::Lsb16
            };
        } else {
            if flags & AEC_RESTRICTED != 0 {
                if bps <= 4 {
                    id_len = if bps <= 2 { 1 } else { 2 };
                } else {
                    return Err(AecStatus::ConfError);
                }
            } else {
                id_len = 3;
            }
            bytes_per_sample = 1;
            flush_output = FlushKind::Byte8;
        }
        let out_blklen = params.block_size as usize * bytes_per_sample;

        let (xmin, xmax) = if flags & AEC_DATA_SIGNED != 0 {
            let xmax = ((1i64 << (bps - 1)) - 1) as u32;
            (!xmax, xmax)
        } else {
            (0, ((1u64 << bps) - 1) as u32)
        };

        let in_blklen = ((params.block_size * bps + id_len) / 8 + 16) as usize;

        let modi = 1usize << id_len;
        let mut id_table = vec![Mode::Split; modi];
        id_table[0] = Mode::LowEntropy;
        id_table[modi - 1] = Mode::Uncomp;

        let rsi_size = params.rsi as usize * params.block_size as usize;
        let mut rsi_buffer = Vec::new();
        rsi_buffer
            .try_reserve_exact(rsi_size)
            .map_err(|_| AecStatus::MemError)?;
        rsi_buffer.resize(rsi_size, 0);

        let pp = flags & AEC_DATA_PREPROCESS != 0;
        let (ref_, encoded_block_size) = if pp {
            (1, params.block_size - 1)
        } else {
            (0, params.block_size)
        };

        let avail_out = out.len();
        Ok(Self {
            input,
            next_in: 0,
            out,
            next_out: 0,
            avail_out,
            params,
            state: InternalState {
                mode: Mode::Id,
                id: 0,
                id_len,
                id_table,
                flush_output,
                last_out: 0,
                xmin,
                xmax,
                in_blklen,
                out_blklen,
                sample_counter: 0,
                acc: 0,
                bitp: 0,
                fs: 0,
                ref_,
                encoded_block_size,
                pp,
                bytes_per_sample,
                rsi_buffer,
                rsip: 0,
                rsi_size,
                flush_start: 0,
                se_table,
            },
        })
    }

    /// Number of output bytes produced so far (`total_out`).
    pub(crate) fn total_out(&self) -> usize {
        self.next_out
    }

    #[inline(always)]
    fn avail_in(&self) -> usize {
        self.input.len() - self.next_in
    }

    /// `BUFFERSPACE`: enough input and output for the fast paths.
    #[inline(always)]
    fn bufferspace(&self) -> bool {
        self.avail_in() >= self.state.in_blklen && self.avail_out >= self.state.out_blklen
    }

    /// `RSI_USED_SIZE`.
    #[inline(always)]
    fn rsi_used_size(&self) -> usize {
        self.state.rsip
    }

    /// Dispatch to `flush_msb_32`, `flush_lsb_16`, ...
    fn flush_output(&mut self) -> bool {
        match self.state.flush_output {
            FlushKind::Msb32 => self.flush::<PutMsb32>(),
            FlushKind::Msb24 => self.flush::<PutMsb24>(),
            FlushKind::Msb16 => self.flush::<PutMsb16>(),
            FlushKind::Lsb32 => self.flush::<PutLsb32>(),
            FlushKind::Lsb24 => self.flush::<PutLsb24>(),
            FlushKind::Lsb16 => self.flush::<PutLsb16>(),
            FlushKind::Byte8 => self.flush::<Put8>(),
        }
    }

    /// libaec's `FLUSH(KIND)` macro: write the samples decoded since the
    /// last flush, undoing the preprocessor if it was used. Returns false if
    /// the samples do not fit the output, which the output accounting rules
    /// out for well-formed state.
    fn flush<P: PutSample>(&mut self) -> bool {
        let state = &mut self.state;
        let flush_end = state.rsip;
        let Some(count) = flush_end.checked_sub(state.flush_start) else {
            return false;
        };
        let Some(dst) = self
            .next_out
            .checked_add(count * P::BYTES)
            .and_then(|end| self.out.get_mut(self.next_out..end))
        else {
            return false;
        };
        let Some(samples) = state.rsi_buffer.get(state.flush_start..flush_end) else {
            return false;
        };

        if state.pp {
            let mut samples = samples;
            let mut dst = dst;
            if state.flush_start == 0 && flush_end > 0 {
                state.last_out = samples[0] as i32;

                if self.params.flags & AEC_DATA_SIGNED != 0 {
                    let m = 1u32 << (self.params.bits_per_sample - 1);
                    // Reference samples have to be sign extended.
                    state.last_out = ((state.last_out as u32 ^ m).wrapping_sub(m)) as i32;
                }
                P::put(dst, state.last_out as u32);
                samples = &samples[1..];
                dst = &mut dst[P::BYTES..];
            }

            let mut data = state.last_out as u32;
            let xmax = state.xmax;

            if state.xmin == 0 {
                let med = state.xmax / 2 + 1;
                for (out, &d) in dst.chunks_exact_mut(P::BYTES).zip(samples) {
                    data = postprocess_unsigned(data, d, xmax, med);
                    P::put(out, data);
                }
            } else {
                for (out, &d) in dst.chunks_exact_mut(P::BYTES).zip(samples) {
                    data = postprocess_signed(data, d, xmax);
                    P::put(out, data);
                }
            }
            state.last_out = data as i32;
        } else {
            for (out, &d) in dst.chunks_exact_mut(P::BYTES).zip(samples) {
                P::put(out, d);
            }
        }
        self.next_out += count * P::BYTES;
        state.flush_start = state.rsip;
        true
    }

    /// `put_sample`: append one decoded sample to the RSI buffer.
    #[inline(always)]
    fn put_sample(&mut self, s: u32) -> bool {
        let state = &mut self.state;
        let Some(slot) = state.rsi_buffer.get_mut(state.rsip) else {
            return false;
        };
        *slot = s;
        state.rsip += 1;
        self.avail_out -= state.bytes_per_sample;
        true
    }

    /// Shift up to `b` more input bytes into the accumulator.
    #[inline(always)]
    fn refill(&mut self, b: usize) {
        let state = &mut self.state;
        if let Some(word) = self
            .input
            .get(self.next_in..)
            .and_then(|rest| rest.first_chunk::<8>())
        {
            // b is in 1..=7 here.
            let word = u64::from_be_bytes(*word);
            state.acc = (state.acc << (8 * b)) | (word >> (64 - 8 * b));
        } else {
            for &byte in &self.input[self.next_in..self.next_in + b] {
                state.acc = (state.acc << 8) | u64::from(byte);
            }
        }
        self.next_in += b;
        state.bitp += (b as u32) << 3;
    }

    /// `direct_get`: get `n` bits from the input stream.
    ///
    /// Fast path: the caller makes sure `avail_in >= in_blklen` first. The
    /// byte load is clamped to the available input; if fewer bytes than
    /// requested are left, the result is zero and nothing is read past the
    /// end of the buffer.
    #[inline(always)]
    fn direct_get(&mut self, n: u32) -> u32 {
        if self.state.bitp < n {
            let b = (((63 - self.state.bitp) >> 3) as usize).min(self.avail_in());
            if b > 0 {
                self.refill(b);
            }
        }

        let state = &mut self.state;
        if state.bitp < n {
            // Ran out of input; return zero rather than undefined.
            return 0;
        }

        state.bitp -= n;
        ((state.acc >> state.bitp) & low_mask(n)) as u32
    }

    /// `direct_get_fs`: interpret a fundamental sequence from the input,
    /// i.e. count the 0 bits before the next 1.
    #[inline(always)]
    fn direct_get_fs(&mut self) -> u32 {
        let mut fs = 0u32;
        let state = &mut self.state;

        if state.bitp != 0 {
            state.acc &= low_mask(state.bitp);
        } else {
            state.acc = 0;
        }

        while state.acc == 0 {
            let rest = &self.input[self.next_in..];
            if let Some(word) = rest.first_chunk::<8>() {
                state.acc = u64::from_be_bytes(*word) >> 8;
            } else if let Some(bytes) = rest.first_chunk::<7>() {
                state.acc = bytes
                    .iter()
                    .fold(0u64, |acc, &byte| (acc << 8) | u64::from(byte));
            } else {
                return 0;
            }
            self.next_in += 7;
            fs = fs.wrapping_add(state.bitp);
            state.bitp = 56;
        }

        let i = 63 - state.acc.leading_zeros();
        fs = fs.wrapping_add(state.bitp - i - 1);
        state.bitp = i;
        fs
    }

    /// `bits_ask`: make sure `n` bits are in the accumulator.
    #[inline(always)]
    fn bits_ask(&mut self, n: u32) -> bool {
        while self.state.bitp < n {
            let Some(&byte) = self.input.get(self.next_in) else {
                return false;
            };
            self.next_in += 1;
            self.state.acc = (self.state.acc << 8) | u64::from(byte);
            self.state.bitp += 8;
        }
        true
    }

    /// `bits_get`: peek at the next `n` bits of the accumulator.
    #[inline(always)]
    fn bits_get(&self, n: u32) -> u32 {
        ((self.state.acc >> (self.state.bitp - n)) & low_mask(n)) as u32
    }

    /// `bits_drop`.
    #[inline(always)]
    fn bits_drop(&mut self, n: u32) {
        self.state.bitp -= n;
    }

    /// `fs_ask`: count 0 bits into `state.fs` until the next 1 bit is
    /// in the accumulator.
    fn fs_ask(&mut self) -> bool {
        if !self.bits_ask(1) {
            return false;
        }
        while self.state.acc & (1u64 << (self.state.bitp - 1)) == 0 {
            if self.state.bitp == 1 {
                let Some(&byte) = self.input.get(self.next_in) else {
                    return false;
                };
                self.next_in += 1;
                self.state.acc = (self.state.acc << 8) | u64::from(byte);
                self.state.bitp += 8;
            }
            self.state.fs = self.state.fs.wrapping_add(1);
            self.state.bitp -= 1;
        }
        true
    }

    /// `fs_drop`.
    #[inline(always)]
    fn fs_drop(&mut self) {
        self.state.fs = 0;
        self.state.bitp -= 1;
    }

    /// `copysample`: copy one uncoded sample. Returns 0 (`false`) if the
    /// input or output is exhausted, and an error if the RSI buffer is full.
    fn copysample(&mut self) -> Result<bool, ()> {
        let bps = self.params.bits_per_sample;
        if !self.bits_ask(bps) || self.avail_out < self.state.bytes_per_sample {
            return Ok(false);
        }
        let sample = self.bits_get(bps);
        if !self.put_sample(sample) {
            return Err(());
        }
        self.bits_drop(bps);
        Ok(true)
    }

    fn m_id(&mut self) -> Status {
        let id_len = self.state.id_len;
        if self.avail_in() >= self.state.in_blklen {
            self.state.id = self.direct_get(id_len);
        } else {
            if !self.bits_ask(id_len) {
                self.state.mode = Mode::Id;
                return Status::Exit;
            }
            self.state.id = self.bits_get(id_len);
            self.bits_drop(id_len);
        }
        self.state.mode = self.state.id_table[self.state.id as usize];
        self.run_mode()
    }

    fn m_next_cds(&mut self) -> Status {
        if self.state.rsi_size == self.rsi_used_size() {
            if !self.flush_output() {
                return Status::Error;
            }
            self.state.flush_start = 0;
            self.state.rsip = 0;
            if self.state.pp {
                self.state.ref_ = 1;
                self.state.encoded_block_size = self.params.block_size - 1;
            }
            if self.params.flags & AEC_PAD_RSI != 0 {
                self.state.bitp -= self.state.bitp % 8;
            }
        } else {
            self.state.ref_ = 0;
            self.state.encoded_block_size = self.params.block_size;
        }
        self.m_id()
    }

    fn m_split_output(&mut self) -> Status {
        let k = self.state.id - 1;
        let bytes_per_sample = self.state.bytes_per_sample;

        loop {
            if !self.bits_ask(k) || self.avail_out < bytes_per_sample {
                return Status::Exit;
            }
            let add = if k != 0 { self.bits_get(k) } else { 0 };
            let state = &mut self.state;
            let Some(slot) = state.rsi_buffer.get_mut(state.rsip) else {
                return Status::Error;
            };
            *slot = slot.wrapping_add(add);
            state.rsip += 1;
            self.avail_out -= bytes_per_sample;
            self.bits_drop(k);
            self.state.sample_counter += 1;
            if self.state.sample_counter >= self.state.encoded_block_size {
                break;
            }
        }

        self.state.mode = Mode::NextCds;
        Status::Continue
    }

    fn m_split_fs(&mut self) -> Status {
        let k = self.state.id - 1;

        loop {
            if !self.fs_ask() {
                return Status::Exit;
            }
            let state = &mut self.state;
            let index = state.rsip + state.sample_counter as usize;
            let Some(slot) = state.rsi_buffer.get_mut(index) else {
                return Status::Error;
            };
            *slot = state.fs << k;
            self.fs_drop();
            self.state.sample_counter += 1;
            if self.state.sample_counter >= self.state.encoded_block_size {
                break;
            }
        }

        self.state.sample_counter = 0;
        self.state.mode = Mode::SplitOutput;
        Status::Continue
    }

    fn m_split(&mut self) -> Status {
        if self.bufferspace() {
            let k = self.state.id - 1;
            let encoded_block_size = self.state.encoded_block_size as usize;
            let binary_part = (k as usize * encoded_block_size) / 8 + 9;
            let mut rsip = self.state.rsip;

            if self.state.ref_ != 0 {
                let sample = self.direct_get(self.params.bits_per_sample);
                let Some(slot) = self.state.rsi_buffer.get_mut(rsip) else {
                    return Status::Error;
                };
                *slot = sample;
                rsip += 1;
            }

            // Decode into a scratch block first so the loops below need no
            // per-sample bounds checks on the RSI buffer.
            let end = rsip + encoded_block_size;
            if end > self.state.rsi_buffer.len() {
                return Status::Error;
            }
            let mut block = std::mem::take(&mut self.state.rsi_buffer);
            for slot in &mut block[rsip..end] {
                *slot = self.direct_get_fs() << k;
            }

            // Long fundamental sequences in corrupted data may have
            // consumed the input needed for the binary part. Only advance
            // state.rsip once we know the block is complete.
            if k != 0 && self.avail_in() < binary_part {
                self.state.rsi_buffer = block;
                return Status::Error;
            }

            if k != 0 {
                for slot in &mut block[rsip..end] {
                    *slot = slot.wrapping_add(self.direct_get(k));
                }
            }
            self.state.rsi_buffer = block;
            self.state.rsip = end;

            self.avail_out -= self.state.out_blklen;
            self.state.mode = Mode::NextCds;
        } else {
            if self.state.ref_ != 0 {
                match self.copysample() {
                    Ok(true) => {}
                    Ok(false) => return Status::Exit,
                    Err(()) => return Status::Error,
                }
            }
            self.state.sample_counter = 0;
            self.state.mode = Mode::SplitFs;
        }
        Status::Continue
    }

    fn m_zero_output(&mut self) -> Status {
        loop {
            if self.avail_out < self.state.bytes_per_sample {
                return Status::Exit;
            }
            if !self.put_sample(0) {
                return Status::Error;
            }
            self.state.sample_counter -= 1;
            if self.state.sample_counter == 0 {
                break;
            }
        }

        self.state.mode = Mode::NextCds;
        Status::Continue
    }

    fn m_zero_block(&mut self) -> Status {
        if !self.fs_ask() {
            return Status::Exit;
        }

        let mut zero_blocks = self.state.fs.wrapping_add(1);
        self.fs_drop();

        let block_size = self.params.block_size;
        if zero_blocks == ROS {
            let b = (self.rsi_used_size() / block_size as usize) as u64;
            zero_blocks = (u64::from(self.params.rsi).saturating_sub(b)).min(64 - (b % 64)) as u32;
        } else if zero_blocks > ROS {
            zero_blocks -= 1;
        }

        if zero_blocks > u32::MAX / block_size {
            return Status::Error;
        }
        let Some(zero_samples) = (zero_blocks * block_size).checked_sub(self.state.ref_) else {
            return Status::Error;
        };
        let zero_samples = zero_samples as usize;
        if self.state.rsi_size - self.rsi_used_size() < zero_samples {
            return Status::Error;
        }

        let zero_bytes = zero_samples * self.state.bytes_per_sample;
        if self.avail_out >= zero_bytes {
            let rsip = self.state.rsip;
            self.state.rsi_buffer[rsip..rsip + zero_samples].fill(0);
            self.state.rsip += zero_samples;
            self.avail_out -= zero_bytes;
            self.state.mode = Mode::NextCds;
        } else {
            if zero_samples == 0 {
                return Status::Error;
            }
            self.state.sample_counter = zero_samples as u32;
            self.state.mode = Mode::ZeroOutput;
        }
        Status::Continue
    }

    fn m_se_decode(&mut self) -> Status {
        let bytes_per_sample = self.state.bytes_per_sample;
        while self.state.sample_counter < self.params.block_size {
            if !self.fs_ask() {
                return Status::Exit;
            }
            let m = self.state.fs as usize;
            if m > SE_TABLE_SIZE {
                return Status::Error;
            }
            let d1 = (m as i32).wrapping_sub(self.state.se_table[2 * m + 1]);

            if self.state.sample_counter & 1 == 0 {
                if self.avail_out < bytes_per_sample {
                    return Status::Exit;
                }
                if !self.put_sample(self.state.se_table[2 * m].wrapping_sub(d1) as u32) {
                    return Status::Error;
                }
                self.state.sample_counter += 1;
            }

            if self.avail_out < bytes_per_sample {
                return Status::Exit;
            }
            if !self.put_sample(d1 as u32) {
                return Status::Error;
            }
            self.state.sample_counter += 1;
            self.fs_drop();
        }

        self.state.mode = Mode::NextCds;
        Status::Continue
    }

    fn m_se(&mut self) -> Status {
        if self.bufferspace() {
            let block_size = self.params.block_size as usize;
            let mut i = self.state.ref_ as usize;
            let rsip = self.state.rsip;
            let count = block_size - i;
            let end = rsip + count;
            if end > self.state.rsi_buffer.len() {
                return Status::Error;
            }
            let mut block = std::mem::take(&mut self.state.rsi_buffer);
            let mut pos = rsip;

            while i < block_size {
                let m = self.direct_get_fs() as usize;

                if m > SE_TABLE_SIZE {
                    // Keep the samples written so far, as libaec does.
                    self.state.rsi_buffer = block;
                    let written = pos - rsip;
                    self.state.rsip = pos;
                    self.avail_out -= written * self.state.bytes_per_sample;
                    return Status::Error;
                }

                let d1 = (m as i32).wrapping_sub(self.state.se_table[2 * m + 1]);

                if i & 1 == 0 {
                    block[pos] = self.state.se_table[2 * m].wrapping_sub(d1) as u32;
                    pos += 1;
                    i += 1;
                }
                block[pos] = d1 as u32;
                pos += 1;
                i += 1;
            }
            self.state.rsi_buffer = block;
            self.state.rsip = end;
            self.avail_out -= count * self.state.bytes_per_sample;
            self.state.mode = Mode::NextCds;
        } else {
            self.state.mode = Mode::SeDecode;
            self.state.sample_counter = self.state.ref_;
        }
        Status::Continue
    }

    fn m_low_entropy_ref(&mut self) -> Status {
        if self.state.ref_ != 0 {
            match self.copysample() {
                Ok(true) => {}
                Ok(false) => return Status::Exit,
                Err(()) => return Status::Error,
            }
        }

        if self.state.id == 1 {
            self.state.mode = Mode::Se;
        } else {
            self.state.mode = Mode::ZeroBlock;
        }
        Status::Continue
    }

    fn m_low_entropy(&mut self) -> Status {
        if !self.bits_ask(1) {
            return Status::Exit;
        }
        self.state.id = self.bits_get(1);
        self.bits_drop(1);
        self.state.mode = Mode::LowEntropyRef;
        Status::Continue
    }

    fn m_uncomp_copy(&mut self) -> Status {
        loop {
            match self.copysample() {
                Ok(true) => {}
                Ok(false) => return Status::Exit,
                Err(()) => return Status::Error,
            }
            self.state.sample_counter -= 1;
            if self.state.sample_counter == 0 {
                break;
            }
        }

        self.state.mode = Mode::NextCds;
        Status::Continue
    }

    fn m_uncomp(&mut self) -> Status {
        if self.bufferspace() {
            let block_size = self.params.block_size as usize;
            let rsip = self.state.rsip;
            let end = rsip + block_size;
            if end > self.state.rsi_buffer.len() {
                return Status::Error;
            }
            let bps = self.params.bits_per_sample;
            let mut block = std::mem::take(&mut self.state.rsi_buffer);
            for slot in &mut block[rsip..end] {
                *slot = self.direct_get(bps);
            }
            self.state.rsi_buffer = block;
            self.state.rsip = end;
            self.avail_out -= self.state.out_blklen;
            self.state.mode = Mode::NextCds;
        } else {
            self.state.sample_counter = self.params.block_size;
            self.state.mode = Mode::UncompCopy;
        }
        Status::Continue
    }

    /// Stay in the error state. Resuming after a data error could leave a
    /// partial block in the RSI buffer and overrun it.
    fn m_error(&mut self) -> Status {
        Status::Error
    }

    /// Call the function of the current state (`state->mode(strm)`).
    #[inline(always)]
    fn run_mode(&mut self) -> Status {
        match self.state.mode {
            Mode::Id => self.m_id(),
            Mode::NextCds => self.m_next_cds(),
            Mode::Split => self.m_split(),
            Mode::SplitFs => self.m_split_fs(),
            Mode::SplitOutput => self.m_split_output(),
            Mode::ZeroBlock => self.m_zero_block(),
            Mode::ZeroOutput => self.m_zero_output(),
            Mode::Se => self.m_se(),
            Mode::SeDecode => self.m_se_decode(),
            Mode::LowEntropy => self.m_low_entropy(),
            Mode::LowEntropyRef => self.m_low_entropy_ref(),
            Mode::Uncomp => self.m_uncomp(),
            Mode::UncompCopy => self.m_uncomp_copy(),
            Mode::Error => self.m_error(),
        }
    }

    /// `aec_decode`: run the finite-state machine until the input or the
    /// output is exhausted, then flush.
    pub(crate) fn decode(&mut self) -> Result<(), AecStatus> {
        let status = loop {
            let status = self.run_mode();
            if status != Status::Continue {
                break status;
            }
        };

        if status == Status::Error {
            self.state.mode = Mode::Error;
            return Err(AecStatus::DataError);
        }

        if !self.flush_output() {
            self.state.mode = Mode::Error;
            return Err(AecStatus::DataError);
        }

        if self.avail_out > 0 && self.avail_out < self.state.bytes_per_sample {
            // The samples already decoded were flushed above so that the
            // output position stays consistent with the free space.
            return Err(AecStatus::MemError);
        }
        Ok(())
    }
}

/// `aec_buffer_decode`: decode `input` into `out` in one call. Returns the
/// number of output bytes written (`total_out`).
pub(crate) fn aec_buffer_decode(
    params: AecParams,
    input: &[u8],
    out: &mut [u8],
) -> Result<usize, AecStatus> {
    let mut strm = AecStream::decode_init(params, input, out)?;
    strm.decode()?;
    Ok(strm.total_out())
}
