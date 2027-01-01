// SPDX-License-Identifier: GPL-2.0-only
//! The product of a `Q8B32` matrix with an activation that is quantized too.
//!
//! The kernels of [`crate::matvec`] keep the activation in `f32` and widen every
//! weight. This module does what `llama.cpp` does for a `Q8_0` weight: the
//! activation is cut into blocks of 32, each block gets a binary16 scale and 32
//! signed bytes, and a block of the product is an integer dot product of two
//! byte blocks, which is exact, times the two scales. The tokens can differ from
//! the `f32` path, because the activation is rounded; they are checked against
//! `llama.cpp`, not against `reference.json`.
//!
//! ## The canonical order
//!
//! The result of one row is defined by [`matmul_scalar`] and every kernel gives
//! the same bits. For each block of 32 columns: the scale is the product, in
//! `f32`, of the two binary16 scales; the block is split into eight groups of
//! four consecutive columns, each group sums its four products as an exact
//! integer; and each of eight lane accumulators takes
//! `lane[j] = fma(scale, group_sum[j] as f32, lane[j])`. After the last block
//! the lanes are added by the tree of [`reduce8`]. This is the order of the AVX2
//! kernel of `llama.cpp` at the commit of `bench/gguf/provenance.json`.
//!
//! The quantizer is the one of its AVX2 build (`quantize_row_q8_0` in
//! `ggml-cpu/arch/x86/quants.c`): the scale is `max / 127` rounded to binary16,
//! the multiplier is `127 / max`, and a value goes to the nearest integer, a tie
//! to the even one. The generic version of `ggml-quants.c` takes `1 / scale`
//! instead, which is not the arithmetic of the build the comparison uses.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::error::{Error, Result};
use crate::matvec::Path;
use crate::memory::zeros;
use crate::quant::{f32_to_half, half_to_f32, BLOCK, Q8_BLOCK_BYTES, SCALE_BYTES};

/// Tokens from which the AVX2 kernel takes several rows and tokens at a time.
///
/// Fewer tokens read the weights from memory, and several rows at a time read
/// them slower than one row at a time, which the hardware prefetcher follows
/// (issue 72). With four tokens or more each weight block serves several
/// products and the time is that of the arithmetic. The bits are the same
/// either way.
#[cfg(target_arch = "x86_64")]
const BATCH_TOKENS: usize = 4;

/// Tokens from which the AVX-512 kernel is used when [`set_avx512`] asked for it: with one
/// token it was slower than the AVX2 kernel on every processor measured.
#[cfg(target_arch = "x86_64")]
const AVX512_TOKENS: usize = 8;

/// Blocks ahead that the AVX2 kernel asks the cache for when it reads one row at
/// a time. On the Ryzen 5 PRO 3600 (Zen 2) 32 blocks read 1 GB of weights 10%
/// faster than 16, and 16 faster than none; a Xeon showed no such order.
#[cfg(target_arch = "x86_64")]
const PREFETCH_ONE_ROW: usize = 32;

/// The same for the batch kernel, whose weights are mostly in the cache.
#[cfg(target_arch = "x86_64")]
const PREFETCH_BATCH: usize = 16;

/// The shape the AVX2 kernel takes for four tokens or more: 0 is two rows by
/// four tokens (the default until 2026-12-17), 1 to 3 are four rows by two, three
/// and one token with the scales of the four rows converted together, and 4 and 5
/// are three rows by two and by four tokens, and 6 and 7 are the four-row kernel
/// by two and three tokens over a panel of the four rows made once. Every shape has
/// the bits of
/// [`matmul_scalar`], so the choice is a matter of speed on a processor.
///
/// The default is 6, the panel of four rows by two tokens: the rows of a group
/// are packed once (bytes, magnitudes and one broadcast scale per row) so the
/// inner loop does one multiply per product, and the result is written in token
/// order. On the Ryzen 5 PRO 3600, with the whole prompt in one batch, it read
/// the prompt 3.5% faster than llama.cpp on the same kernel, where the shape 1 was
/// 5% slower (`bench/results/compare-kvm/`, sessions of 2026-12-17).
pub const DEFAULT_BATCH_SHAPE: usize = 6;

static BATCH_SHAPE: AtomicUsize = AtomicUsize::new(DEFAULT_BATCH_SHAPE);

/// Whether batches run on the AVX-512 kernel, see [`set_avx512`].
static AVX512: AtomicBool = AtomicBool::new(false);

/// Ask for the AVX-512 kernel for batches of eight tokens or more. It is off unless asked for:
/// against AVX2, with 8 and 64 tokens, it was 1.29x and 1.21x as fast on a Xeon 8573C, 1.23x
/// and 1.07x on an EPYC 9V45 (Zen 5), and 0.95x and 0.84x, slower, on an EPYC 9V74 (Zen 4).
/// The bits are the same either way. Answers whether it is in use: not on a processor without
/// AVX-512.
pub fn set_avx512(on: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    let on = on && avx512_detected();
    #[cfg(not(target_arch = "x86_64"))]
    let on = on && false;
    AVX512.store(on, Ordering::Relaxed);
    on
}

/// Choose the shape of the batch kernel, see [`BATCH_SHAPE`]. Refuses a code
/// that is not one of them.
pub fn set_batch_shape(code: usize) -> Result<()> {
    if code > 7 {
        return Err(Error::new(format!(
            "q8int: kernel shape {code} is not one of 0 to 7"
        )));
    }
    BATCH_SHAPE.store(code, Ordering::Relaxed);
    Ok(())
}

/// An activation vector in blocks of 32 signed bytes with one scale each.
///
/// The bytes start on a 64 byte boundary, so that the 32 byte load of a block
/// never straddles two cache lines (the loads of the weights, whose blocks are
/// 34 bytes long, cannot be aligned).
pub struct Activation {
    quants: Vec<i8>,
    /// Where the bytes start in `quants`, a multiple of the alignment.
    start: usize,
    columns: usize,
    scales: Vec<f32>,
}

/// The alignment of the bytes of an activation.
const ACTIVATION_ALIGN: usize = 64;

impl core::fmt::Debug for Activation {
    /// The bytes and the scales, not where in the allocation the bytes start: two
    /// activations with the same content print the same.
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Activation")
            .field("quants", &self.bytes())
            .field("scales", &self.scales)
            .finish()
    }
}

impl Clone for Activation {
    fn clone(&self) -> Self {
        // A copy of the vector would have another alignment: copy the bytes.
        let mut copy = Self::alloc(self.columns).expect("q8int: no memory for a copy");
        copy.bytes_mut().copy_from_slice(self.bytes());
        copy.scales.copy_from_slice(&self.scales);
        copy
    }
}

impl Activation {
    /// Room for an activation of `columns` values, a whole number of blocks.
    pub fn new(columns: usize) -> Result<Self> {
        if columns == 0 || !columns.is_multiple_of(BLOCK) {
            return Err(Error::new(format!(
                "q8int: {columns} columns is not a multiple of the {BLOCK} weight block"
            )));
        }
        Self::alloc(columns)
    }

    fn alloc(columns: usize) -> Result<Self> {
        let quants = zeros::<i8>(columns + ACTIVATION_ALIGN)?;
        let start = quants.as_ptr().align_offset(ACTIVATION_ALIGN);
        Ok(Self {
            quants,
            start,
            columns,
            scales: zeros(columns / BLOCK)?,
        })
    }

    /// The quantized bytes.
    fn bytes(&self) -> &[i8] {
        &self.quants[self.start..self.start + self.columns]
    }

    fn bytes_mut(&mut self) -> &mut [i8] {
        &mut self.quants[self.start..self.start + self.columns]
    }

    /// The number of values.
    pub fn columns(&self) -> usize {
        self.columns
    }

    /// Quantize `input`, which has [`Self::columns`] values.
    pub fn quantize(&mut self, input: &[f32]) -> Result<()> {
        if input.len() != self.columns {
            return Err(Error::new("q8int: the activation length disagrees"));
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            let (start, end) = (self.start, self.start + self.columns);
            // SAFETY: `avx2` was just detected and the lengths were checked.
            unsafe { x86::quantize(input, &mut self.quants[start..end], &mut self.scales) };
            return Ok(());
        }
        self.quantize_scalar(input)
    }

    /// [`Self::quantize`] one value at a time, which defines the result.
    pub fn quantize_scalar(&mut self, input: &[f32]) -> Result<()> {
        if input.len() != self.columns {
            return Err(Error::new("q8int: the activation length disagrees"));
        }
        let (start, end) = (self.start, self.start + self.columns);
        for ((block, quants), scale) in input
            .as_chunks::<BLOCK>()
            .0
            .iter()
            .zip(
                self.quants[start..end]
                    .as_chunks_mut::<BLOCK>()
                    .0
                    .iter_mut(),
            )
            .zip(self.scales.iter_mut())
        {
            let largest = block
                .iter()
                .fold(0.0f32, |largest, value| largest.max(value.abs()));
            *scale = half_to_f32(f32_to_half(largest / 127.0));
            let multiplier = if largest != 0.0 { 127.0 / largest } else { 0.0 };
            for (slot, value) in quants.iter_mut().zip(block) {
                let rounded = (value * multiplier).round_ties_even();
                *slot = rounded.clamp(-128.0, 127.0) as i8;
            }
        }
        Ok(())
    }
}

/// Whether the processor has the vector kernel of [`matmul`] (AVX2, FMA and
/// F16C). Without it the product is the scalar one.
pub fn vector_kernel() -> bool {
    #[cfg(target_arch = "x86_64")]
    return crate::matvec::detected() == Path::Avx2 && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Whether [`matmul_with`] runs its AVX-512 kernel on the AVX2 path: the processor has the
/// foundation and the byte and word instructions, and the operating system keeps the state.
#[cfg(target_arch = "x86_64")]
pub fn avx512_detected() -> bool {
    std::is_x86_feature_detected!("avx512f")
        && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("f16c")
}

/// The integer product on 512 bit registers: two rows share one register, the low half for one
/// and the high half for the other, and each of their eight lanes adds its blocks in the order
/// of [`matmul_scalar`], so the bits are the same.
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{reduce8, Activation, BLOCK, Q8_BLOCK_BYTES, SCALE_BYTES};

    /// Blocks of the weights asked for ahead of their use.
    const AHEAD: usize = 16;

    /// # Safety
    ///
    /// The lengths were validated and [`super::avx512_detected`] holds.
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    pub(super) unsafe fn matmul(
        weights: &[u8],
        rows: usize,
        columns: usize,
        acts: &[Activation],
        out: &mut [f32],
        steps: (usize, usize),
    ) {
        let blocks = columns / BLOCK;
        let tokens = acts.len();
        let mut token = 0;
        // SAFETY: the rows and tokens of each tile exist, and the caller vouches for the rest.
        unsafe {
            while token + 8 <= tokens {
                columns_of::<2, 8>(weights, rows, blocks, acts, token, out, steps);
                token += 8;
            }
            while token + 4 <= tokens {
                columns_of::<2, 4>(weights, rows, blocks, acts, token, out, steps);
                token += 4;
            }
            while token < tokens {
                columns_of::<4, 1>(weights, rows, blocks, acts, token, out, steps);
                token += 1;
            }
        }
    }

    /// All the rows for `TOKENS` tokens from `first`, `PAIRS` pairs of rows at a time.
    ///
    /// # Safety
    ///
    /// As [`matmul`], with the tokens in range.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    unsafe fn columns_of<const PAIRS: usize, const TOKENS: usize>(
        weights: &[u8],
        rows: usize,
        blocks: usize,
        acts: &[Activation],
        first: usize,
        out: &mut [f32],
        steps: (usize, usize),
    ) {
        let mut row = 0;
        // SAFETY: the rows of each tile exist, and the caller vouches for the rest.
        unsafe {
            while row + 2 * PAIRS <= rows {
                let pairs = core::array::from_fn(|pair| [row + 2 * pair, row + 2 * pair + 1]);
                tile::<PAIRS, TOKENS>(weights, pairs, blocks, acts, first, out, steps);
                row += 2 * PAIRS;
            }
            while row < rows {
                // A last odd row goes with itself, and its copy writes the same value.
                let pair = [[row, (row + 1).min(rows - 1)]];
                tile::<1, TOKENS>(weights, pair, blocks, acts, first, out, steps);
                row += 2;
            }
        }
    }

    /// # Safety
    ///
    /// As [`matmul`], with the rows of `pairs` and `TOKENS` tokens from `first`. `PAIRS` is at
    /// most four, so the scales of the rows fit one register of eight.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    unsafe fn tile<const PAIRS: usize, const TOKENS: usize>(
        weights: &[u8],
        pairs: [[usize; 2]; PAIRS],
        blocks: usize,
        acts: &[Activation],
        first: usize,
        out: &mut [f32],
        steps: (usize, usize),
    ) {
        // SAFETY: every load is inside a block of the matrix or of an activation; a prefetch
        // does not fault.
        unsafe {
            let ones = _mm512_set1_epi16(1);
            let zero = _mm512_setzero_si512();
            let mut lane = [[_mm512_setzero_ps(); TOKENS]; PAIRS];
            // For the pair `p`, the scale of its first row in the low eight lanes and of its
            // second row in the high eight.
            let spread: [__m512i; PAIRS] = core::array::from_fn(|pair| {
                let low = 2 * pair as i32;
                _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(low), _mm512_set1_epi32(low + 1))
            });
            let act_bytes: [*const i8; TOKENS] =
                core::array::from_fn(|token| acts[first + token].bytes().as_ptr());
            let act_scales: [*const f32; TOKENS] =
                core::array::from_fn(|token| acts[first + token].scales.as_ptr());
            let start: [[*const u8; 2]; PAIRS] = pairs
                .map(|pair| pair.map(|row| weights.as_ptr().add(row * blocks * Q8_BLOCK_BYTES)));
            for block in 0..blocks {
                let at = block * Q8_BLOCK_BYTES;
                let mut halves = [0u16; 8];
                for (pair, rows) in start.iter().enumerate() {
                    for (half, row) in rows.iter().enumerate() {
                        let here = row.add(at);
                        halves[2 * pair + half] = u16::from_le_bytes([*here, *here.add(1)]);
                        _mm_prefetch::<_MM_HINT_T0>(
                            here.wrapping_add(AHEAD * Q8_BLOCK_BYTES).cast(),
                        );
                    }
                }
                let scales = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(
                    halves.as_ptr().cast(),
                )));
                let other: [__m512i; TOKENS] = core::array::from_fn(|token| {
                    _mm512_broadcast_i64x4(_mm256_loadu_si256(
                        act_bytes[token].add(block * BLOCK).cast(),
                    ))
                });
                let other_scale: [__m512; TOKENS] =
                    core::array::from_fn(|token| _mm512_set1_ps(*act_scales[token].add(block)));
                for (pair, lane) in lane.iter_mut().enumerate() {
                    let low = _mm256_loadu_si256(start[pair][0].add(at + SCALE_BYTES).cast());
                    let high = _mm256_loadu_si256(start[pair][1].add(at + SCALE_BYTES).cast());
                    let bytes = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    // `|a| * (b with the sign of a)` is `a * b`, the first operand unsigned.
                    let magnitude = _mm512_abs_epi8(bytes);
                    let negative = _mm512_movepi8_mask(bytes);
                    let of_rows = _mm512_permutexvar_ps(spread[pair], scales);
                    for (token, lane) in lane.iter_mut().enumerate() {
                        let signed =
                            _mm512_mask_sub_epi8(other[token], negative, zero, other[token]);
                        let products = _mm512_maddubs_epi16(magnitude, signed);
                        let sums = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, products));
                        // The same product of the same two numbers as the scalar kernel.
                        let both = _mm512_mul_ps(of_rows, other_scale[token]);
                        *lane = _mm512_fmadd_ps(both, sums, *lane);
                    }
                }
            }
            for (pair, lane) in pairs.iter().zip(&lane) {
                for (token, lane) in lane.iter().enumerate() {
                    let mut sixteen = [0.0f32; 16];
                    _mm512_storeu_ps(sixteen.as_mut_ptr(), *lane);
                    for (half, row) in pair.iter().enumerate() {
                        let mut eight = [0.0f32; 8];
                        eight.copy_from_slice(&sixteen[8 * half..8 * half + 8]);
                        out[row * steps.0 + (first + token) * steps.1] = reduce8(eight);
                    }
                }
            }
        }
    }
}

/// Sum eight lanes with the fixed tree of the product.
fn reduce8(lane: [f32; 8]) -> f32 {
    let t0 = lane[0] + lane[4];
    let t1 = lane[1] + lane[5];
    let t2 = lane[2] + lane[6];
    let t3 = lane[3] + lane[7];
    (t0 + t2) + (t1 + t3)
}

fn validate(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &[f32],
) -> Result<()> {
    if rows == 0 || columns == 0 || acts.is_empty() {
        return Err(Error::new("q8int: an empty product"));
    }
    if acts.iter().any(|act| act.columns() != columns) {
        return Err(Error::new(
            "q8int: an activation disagrees with the columns",
        ));
    }
    if out.len() < rows * acts.len() {
        return Err(Error::new("q8int: the output is shorter than the product"));
    }
    if weights.len() < crate::quant::q8_matrix_bytes(rows, columns)? {
        return Err(Error::new("q8int: the weights are shorter than the matrix"));
    }
    Ok(())
}

/// The product of `rows` rows of a `Q8B32` matrix with every activation of
/// `acts`, on the best path of `path` the processor has.
///
/// `out[row * acts.len() + token]` is the dot product of the row with the
/// activation of the token. Every value has the bits of [`matmul_scalar`].
pub fn matmul_with(
    path: Path,
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    validate(weights, rows, columns, acts, out)?;
    #[cfg(target_arch = "x86_64")]
    if acts.len() >= AVX512_TOKENS
        && AVX512.load(Ordering::Relaxed)
        && crate::matvec::select(path) == Path::Avx2
    {
        // SAFETY: the features were just checked, and `validate` checked every length the
        // kernel reads and writes.
        unsafe { avx512::matmul(weights, rows, columns, acts, out, (acts.len(), 1)) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if crate::matvec::select(path) == Path::Avx2 && std::is_x86_feature_detected!("f16c") {
        // SAFETY: `select` only returns this path when the processor reports
        // `avx2` and `fma`, `f16c` was just checked, and `validate` checked
        // every length the kernel reads and writes.
        unsafe {
            if acts.len() >= BATCH_TOKENS {
                // Two rows by four tokens: with 16 vector registers, four rows
                // by four tokens spill on Zen 2, and two rows were 4% to 9%
                // faster there; a Xeon with 32 registers preferred four rows.
                match BATCH_SHAPE.load(Ordering::Relaxed) {
                    1 => x86::matmul_scaled::<2, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    2 => x86::matmul_scaled::<3, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    3 => x86::matmul_scaled::<1, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    4 => x86::matmul::<3, 2, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    5 => x86::matmul::<3, 4, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    6 => x86::matmul_panel::<2, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    7 => x86::matmul_panel::<3, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                    _ => x86::matmul::<2, 4, PREFETCH_BATCH>(weights, rows, columns, acts, out),
                }
            } else {
                x86::matmul::<1, 1, PREFETCH_ONE_ROW>(weights, rows, columns, acts, out)
            }
        };
        return Ok(());
    }
    let _ = path;
    matmul_scalar_unchecked(weights, rows, columns, acts, out);
    Ok(())
}

/// [`matmul`] with the shape of the AVX2 kernel chosen by the caller: rows and
/// tokens taken together and blocks to prefetch ahead. Every choice gives the
/// same bits; it is for the benchmark that picks them.
#[doc(hidden)]
pub fn matmul_variant(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
    shape: (usize, usize, usize),
) -> Result<()> {
    validate(weights, rows, columns, acts, out)?;
    #[cfg(target_arch = "x86_64")]
    if crate::matvec::active() == Path::Avx2 && std::is_x86_feature_detected!("f16c") {
        macro_rules! pick {
            ($(($r:literal, $t:literal, $p:literal)),* $(,)?) => {
                match shape {
                    $(($r, $t, $p) => {
                        // SAFETY: as in `matmul_with`.
                        unsafe { x86::matmul::<$r, $t, $p>(weights, rows, columns, acts, out) };
                        return Ok(());
                    })*
                    // Four rows with the scales of the four converted together
                    // (not one of the shapes above, which have four rows by
                    // four tokens or one token).
                    (4, 1, 16) | (4, 2, 16) | (4, 3, 16) => {
                        let tokens = shape.1;
                        // SAFETY: as in `matmul_with`.
                        unsafe {
                            match tokens {
                                1 => x86::matmul_scaled::<1, 16>(weights, rows, columns, acts, out),
                                2 => x86::matmul_scaled::<2, 16>(weights, rows, columns, acts, out),
                                _ => x86::matmul_scaled::<3, 16>(weights, rows, columns, acts, out),
                            }
                        };
                        return Ok(());
                    }
                    _ => {}
                }
            };
        }
        pick!(
            (4, 1, 0),
            (1, 1, 0),
            (1, 1, 16),
            (1, 1, 32),
            (1, 1, 64),
            (2, 1, 16),
            (1, 2, 16),
            (1, 4, 16),
            (1, 8, 16),
            (2, 2, 16),
            (2, 4, 8),
            (2, 4, 16),
            (2, 4, 32),
            (2, 8, 16),
            (4, 4, 16),
            (3, 2, 16),
            (3, 4, 16),
        );
        return Err(Error::new("q8int: no such kernel shape"));
    }
    let _ = shape;
    matmul_scalar_unchecked(weights, rows, columns, acts, out);
    Ok(())
}

/// [`matmul_with`] on the active path.
pub fn matmul(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    matmul_with(crate::matvec::active(), weights, rows, columns, acts, out)
}

/// The product with the results in the order the next layer reads them:
/// `out[token * rows + row]` is the dot product of the row with the activation of
/// the token (the [`matmul`] result transposed). Every value has the bits of
/// [`matmul_scalar`]. With the panel kernel (shape 6) the results are written
/// there directly; any other kernel makes the plain result and puts it in order.
pub fn matmul_transposed(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    validate(weights, rows, columns, acts, out)?;
    #[cfg(target_arch = "x86_64")]
    if acts.len() >= AVX512_TOKENS
        && BATCH_SHAPE.load(Ordering::Relaxed) == DEFAULT_BATCH_SHAPE
        && AVX512.load(Ordering::Relaxed)
        && crate::matvec::select(crate::matvec::active()) == Path::Avx2
    {
        // SAFETY: the features were just checked, `validate` checked the lengths, and `out`
        // holds `rows * tokens` values, which is every index of the steps.
        unsafe { avx512::matmul(weights, rows, columns, acts, out, (1, rows)) };
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if acts.len() >= BATCH_TOKENS
        && BATCH_SHAPE.load(Ordering::Relaxed) == 6
        && crate::matvec::select(crate::matvec::active()) == Path::Avx2
        && std::is_x86_feature_detected!("f16c")
    {
        // SAFETY: `select` only returns this path when the processor reports
        // `avx2` and `fma`, `f16c` was just checked, `validate` checked the
        // lengths, and `out` holds `rows * tokens` values, which is every index
        // of the strides.
        unsafe {
            x86::matmul_panel_strided::<2, PREFETCH_BATCH>(
                weights,
                rows,
                columns,
                acts,
                out,
                (1, rows),
            );
        }
        return Ok(());
    }
    let mut plain = vec![0.0f32; rows * acts.len()];
    matmul(weights, rows, columns, acts, &mut plain)?;
    for row in 0..rows {
        for token in 0..acts.len() {
            out[token * rows + row] = plain[row * acts.len() + token];
        }
    }
    Ok(())
}

/// The scalar kernel, which defines the order of the operations.
pub fn matmul_scalar(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
) -> Result<()> {
    validate(weights, rows, columns, acts, out)?;
    matmul_scalar_unchecked(weights, rows, columns, acts, out);
    Ok(())
}

fn matmul_scalar_unchecked(
    weights: &[u8],
    rows: usize,
    columns: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    let blocks = columns / BLOCK;
    for row in 0..rows {
        for (token, act) in acts.iter().enumerate() {
            let mut lane = [0.0f32; 8];
            for block in 0..blocks {
                let offset = (row * blocks + block) * Q8_BLOCK_BYTES;
                let weight_scale =
                    half_to_f32(u16::from_le_bytes([weights[offset], weights[offset + 1]]));
                let scale = weight_scale * act.scales[block];
                let bytes = &weights[offset + SCALE_BYTES..offset + Q8_BLOCK_BYTES];
                let other = &act.bytes()[block * BLOCK..(block + 1) * BLOCK];
                for (j, slot) in lane.iter_mut().enumerate() {
                    let group: i32 = (4 * j..4 * j + 4)
                        .map(|k| i32::from(bytes[k] as i8) * i32::from(other[k]))
                        .sum();
                    *slot = scale.mul_add(group as f32, *slot);
                }
            }
            out[row * acts.len() + token] = reduce8(lane);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{f32_to_half, half_to_f32, Activation, BLOCK, Q8_BLOCK_BYTES, SCALE_BYTES};
    use core::arch::x86_64::{
        __m128, _mm256_broadcast_ss, _mm256_broadcastss_ps, _mm256_storeu_ps, _mm_hadd_ps,
        _mm_shuffle_ps, _mm_storeu_ps,
    };
    use core::arch::x86_64::{
        __m256, __m256i, _mm256_andnot_ps, _mm256_castps128_ps256, _mm256_castps256_ps128,
        _mm256_cvtepi32_ps, _mm256_cvtps_epi32, _mm256_extractf128_ps, _mm256_fmadd_ps,
        _mm256_loadu_ps, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_max_ps, _mm256_mul_ps, _mm256_packs_epi16, _mm256_packs_epi32,
        _mm256_permute2f128_ps, _mm256_permutevar8x32_epi32, _mm256_round_ps, _mm256_set1_epi16,
        _mm256_set1_ps, _mm256_setr_epi32, _mm256_setzero_ps, _mm256_setzero_si256,
        _mm256_shuffle_ps, _mm256_sign_epi8, _mm256_storeu_si256, _mm_add_ps, _mm_add_ss,
        _mm_cvtph_ps, _mm_cvtsi32_si128, _mm_cvtss_f32, _mm_max_ps, _mm_max_ss, _mm_movehdup_ps,
        _mm_movehl_ps, _mm_mul_ps, _mm_prefetch, _mm_set1_ps, _mm_set_epi64x, _MM_FROUND_NO_EXC,
        _MM_FROUND_TO_NEAREST_INT, _MM_HINT_T0,
    };

    /// The quantizer of the AVX2 build of `llama.cpp`, for the blocks of `input`:
    /// the scale and the bytes of [`super::Activation::quantize_scalar`].
    ///
    /// # Safety
    ///
    /// The processor reports `avx2`, and `quants` and `scales` hold a whole
    /// number of blocks of `input`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize(input: &[f32], quants: &mut [i8], scales: &mut [f32]) {
        // SAFETY: every load and store is inside a block of the slices, whose
        // lengths the caller checked.
        unsafe {
            let sign_bit = _mm256_set1_ps(-0.0);
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            for (index, scale) in scales.iter_mut().enumerate() {
                let x = input.as_ptr().add(index * BLOCK);
                let v0 = _mm256_loadu_ps(x);
                let v1 = _mm256_loadu_ps(x.add(8));
                let v2 = _mm256_loadu_ps(x.add(16));
                let v3 = _mm256_loadu_ps(x.add(24));
                let mut largest = _mm256_andnot_ps(sign_bit, v0);
                largest = _mm256_max_ps(largest, _mm256_andnot_ps(sign_bit, v1));
                largest = _mm256_max_ps(largest, _mm256_andnot_ps(sign_bit, v2));
                largest = _mm256_max_ps(largest, _mm256_andnot_ps(sign_bit, v3));
                let mut four = _mm_max_ps(
                    _mm256_extractf128_ps(largest, 1),
                    _mm256_castps256_ps128(largest),
                );
                four = _mm_max_ps(four, _mm_movehl_ps(four, four));
                four = _mm_max_ss(four, _mm_movehdup_ps(four));
                let largest = _mm_cvtss_f32(four);
                *scale = half_to_f32(f32_to_half(largest / 127.0));
                let multiplier = _mm256_set1_ps(if largest != 0.0 { 127.0 / largest } else { 0.0 });
                let round = |v: __m256| {
                    _mm256_cvtps_epi32(_mm256_round_ps::<
                        { _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC },
                    >(_mm256_mul_ps(v, multiplier)))
                };
                let low = _mm256_packs_epi32(round(v0), round(v1));
                let high = _mm256_packs_epi32(round(v2), round(v3));
                let bytes = _mm256_packs_epi16(low, high);
                let bytes = _mm256_permutevar8x32_epi32(bytes, order);
                _mm256_storeu_si256(
                    quants.as_mut_ptr().add(index * BLOCK) as *mut __m256i,
                    bytes,
                );
            }
        }
    }

    /// The sum of the eight lanes, in the order of `reduce8`.
    #[inline(always)]
    unsafe fn hsum(lane: __m256) -> f32 {
        // SAFETY: only register operations; the caller has `avx2`.
        unsafe {
            let sum = _mm_add_ps(_mm256_extractf128_ps(lane, 1), _mm256_castps256_ps128(lane));
            let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)))
        }
    }

    /// The sums of four accumulators, in the order of `reduce8` for each (lanes
    /// `l0..l7`: `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`), as one
    /// vector: element `r` is the sum of `lane[r]`.
    #[inline(always)]
    unsafe fn hsum4(lane: &[__m256; 4]) -> __m128 {
        // SAFETY: only register operations; the caller has `avx2`.
        unsafe {
            let fold = |lane: __m256| {
                let sum = _mm_add_ps(_mm256_extractf128_ps(lane, 1), _mm256_castps256_ps128(lane));
                _mm_add_ps(sum, _mm_movehl_ps(sum, sum))
            };
            let low = _mm_hadd_ps(fold(lane[0]), fold(lane[1]));
            let high = _mm_hadd_ps(fold(lane[2]), fold(lane[3]));
            _mm_shuffle_ps::<0b10_00_10_00>(low, high)
        }
    }

    /// The scale at the start of the block at `block`, which is a binary16.
    #[inline(always)]
    unsafe fn weight_scale(block: *const u8) -> f32 {
        // SAFETY: the caller guarantees the two bytes; `f16c` is enabled.
        unsafe {
            let bits = u16::from_le_bytes([*block, *block.add(1)]);
            _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
        }
    }

    /// `ROWS` rows times `TOKENS` tokens: each weight block is read once and
    /// multiplied with the block of every token, and every (row, token) pair
    /// keeps its own eight lanes in the order of `matmul_scalar`.
    ///
    /// # Safety
    ///
    /// The lengths were validated, `avx2`, `fma` and `f16c` are present, the
    /// rows from `first` and the tokens from `first_token` exist.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const ROWS: usize, const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        first: usize,
        blocks: usize,
        acts: &[Activation],
        first_token: usize,
        out: &mut [f32],
        stride: usize,
    ) {
        // SAFETY: see above; every load is inside a block of the matrix or of
        // an activation.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut lane = [[_mm256_setzero_ps(); TOKENS]; ROWS];
            // The bytes and the scales of the tokens, found once and not by
            // indexing the slices on every block.
            let act_bytes: [*const i8; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].bytes().as_ptr());
            let act_scales: [*const f32; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].scales.as_ptr());
            for block in 0..blocks {
                let mut other = [_mm256_setzero_si256(); TOKENS];
                let mut other_scale = [0.0f32; TOKENS];
                for token in 0..TOKENS {
                    other[token] =
                        _mm256_loadu_si256(act_bytes[token].add(block * BLOCK) as *const __m256i);
                    other_scale[token] = *act_scales[token].add(block);
                }
                for (index, lane) in lane.iter_mut().enumerate() {
                    let start = weights
                        .as_ptr()
                        .add(((first + index) * blocks + block) * Q8_BLOCK_BYTES);
                    if PREFETCH > 0 {
                        // A hint: it does not fault, so a block past the end
                        // of the matrix is harmless.
                        _mm_prefetch::<_MM_HINT_T0>(
                            start.wrapping_add(PREFETCH * Q8_BLOCK_BYTES) as *const i8
                        );
                    }
                    let scale = weight_scale(start);
                    let bytes = _mm256_loadu_si256(start.add(SCALE_BYTES) as *const __m256i);
                    let magnitude = _mm256_sign_epi8(bytes, bytes);
                    for token in 0..TOKENS {
                        let signed = _mm256_sign_epi8(other[token], bytes);
                        let pairs = _mm256_maddubs_epi16(magnitude, signed);
                        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, pairs));
                        let both = _mm256_set1_ps(scale * other_scale[token]);
                        lane[token] = _mm256_fmadd_ps(both, sums, lane[token]);
                    }
                }
            }
            for (index, lane) in lane.iter().enumerate() {
                for (token, lane) in lane.iter().enumerate() {
                    out[(first + index) * stride + first_token + token] = hsum(*lane);
                }
            }
        }
    }

    /// Four rows times `TOKENS` tokens, with the scales of the four rows
    /// converted together and multiplied by the scale of the token in one
    /// vector, as the `gemm4xN` of `llamafile_sgemm` does. A scale product is
    /// the same `f32` product of the same two numbers as in [`tile`], so the
    /// bits do not change; what changes is how many instructions the scales
    /// take for each product.
    ///
    /// # Safety
    ///
    /// As [`tile`], with four rows from `first`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile_scaled<const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        first: usize,
        blocks: usize,
        acts: &[Activation],
        first_token: usize,
        out: &mut [f32],
        stride: usize,
    ) {
        // SAFETY: see above; every load is inside a block of the matrix or of
        // an activation.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut lane = [[_mm256_setzero_ps(); 4]; TOKENS];
            let act_bytes: [*const i8; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].bytes().as_ptr());
            let act_scales: [*const f32; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].scales.as_ptr());
            let base = weights.as_ptr().add(first * blocks * Q8_BLOCK_BYTES);
            let row_bytes = blocks * Q8_BLOCK_BYTES;
            for block in 0..blocks {
                let at = block * Q8_BLOCK_BYTES;
                let p = [
                    base.add(at),
                    base.add(row_bytes + at),
                    base.add(2 * row_bytes + at),
                    base.add(3 * row_bytes + at),
                ];
                if PREFETCH > 0 {
                    for row in p {
                        _mm_prefetch::<_MM_HINT_T0>(
                            row.wrapping_add(PREFETCH * Q8_BLOCK_BYTES) as *const i8
                        );
                    }
                }
                let half = |row: *const u8| u64::from(u16::from_le_bytes([*row, *row.add(1)]));
                let delta =
                    (half(p[3]) << 48) | (half(p[2]) << 32) | (half(p[1]) << 16) | half(p[0]);
                let scales = _mm_cvtph_ps(_mm_set_epi64x(0, delta as i64));
                let bytes = [
                    _mm256_loadu_si256(p[0].add(SCALE_BYTES) as *const __m256i),
                    _mm256_loadu_si256(p[1].add(SCALE_BYTES) as *const __m256i),
                    _mm256_loadu_si256(p[2].add(SCALE_BYTES) as *const __m256i),
                    _mm256_loadu_si256(p[3].add(SCALE_BYTES) as *const __m256i),
                ];
                let magnitude = [
                    _mm256_sign_epi8(bytes[0], bytes[0]),
                    _mm256_sign_epi8(bytes[1], bytes[1]),
                    _mm256_sign_epi8(bytes[2], bytes[2]),
                    _mm256_sign_epi8(bytes[3], bytes[3]),
                ];
                for token in 0..TOKENS {
                    let other =
                        _mm256_loadu_si256(act_bytes[token].add(block * BLOCK) as *const __m256i);
                    let product = _mm256_castps128_ps256(_mm_mul_ps(
                        scales,
                        _mm_set1_ps(*act_scales[token].add(block)),
                    ));
                    let product = _mm256_permute2f128_ps::<0>(product, product);
                    let both = [
                        _mm256_shuffle_ps::<0x00>(product, product),
                        _mm256_shuffle_ps::<0x55>(product, product),
                        _mm256_shuffle_ps::<0xaa>(product, product),
                        _mm256_shuffle_ps::<0xff>(product, product),
                    ];
                    for row in 0..4 {
                        let signed = _mm256_sign_epi8(other, bytes[row]);
                        let pairs = _mm256_maddubs_epi16(magnitude[row], signed);
                        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, pairs));
                        lane[token][row] = _mm256_fmadd_ps(both[row], sums, lane[token][row]);
                    }
                }
            }
            for (token, lanes) in lane.iter().enumerate() {
                for (row, lane) in lanes.iter().enumerate() {
                    out[(first + row) * stride + first_token + token] = hsum(*lane);
                }
            }
        }
    }

    /// Bytes of one block of a panel of four rows: the 32 bytes of each row, their
    /// magnitudes (`sign(a, a)`) and the scale of each row as `f32` in all eight
    /// lanes of a vector, on 32 byte boundaries.
    const PANEL_BLOCK: usize = 384;

    /// Most blocks of a row that a panel holds, so that it stays in the L1 cache
    /// (48 blocks of 384 bytes are 18 KiB).
    pub(super) const PANEL_MAX_BLOCKS: usize = 48;

    /// Put the four rows from `first` in the panel: what [`tile_scaled`] works out
    /// again for every tile (the scales of the four rows converted together and
    /// the magnitude of each row) is done once for all the tokens, and the bytes
    /// of the weights, whose blocks of 34 bytes straddle cache lines, are read
    /// from aligned memory by every tile after it.
    ///
    /// # Safety
    ///
    /// As [`tile_scaled`]; `panel` is 32 byte aligned with room for the blocks of
    /// `chunk` ([`PANEL_BLOCK`] bytes each), which lie inside the rows.
    #[inline(always)]
    unsafe fn pack_panel<const PREFETCH: usize>(
        weights: &[u8],
        first: usize,
        blocks: usize,
        chunk: core::ops::Range<usize>,
        panel: *mut u8,
    ) {
        // SAFETY: see above.
        unsafe {
            let row_bytes = blocks * Q8_BLOCK_BYTES;
            let base = weights.as_ptr().add(first * row_bytes);
            for (slot, block) in chunk.enumerate() {
                let at = block * Q8_BLOCK_BYTES;
                let p = [
                    base.add(at),
                    base.add(row_bytes + at),
                    base.add(2 * row_bytes + at),
                    base.add(3 * row_bytes + at),
                ];
                if PREFETCH > 0 {
                    for row in p {
                        _mm_prefetch::<_MM_HINT_T0>(
                            row.wrapping_add(PREFETCH * Q8_BLOCK_BYTES) as *const i8
                        );
                    }
                }
                let half = |row: *const u8| u64::from(u16::from_le_bytes([*row, *row.add(1)]));
                let delta =
                    (half(p[3]) << 48) | (half(p[2]) << 32) | (half(p[1]) << 16) | half(p[0]);
                let at = panel.add(slot * PANEL_BLOCK);
                let scales = _mm_cvtph_ps(_mm_set_epi64x(0, delta as i64));
                _mm256_storeu_ps(at.add(256) as *mut f32, _mm256_broadcastss_ps(scales));
                _mm256_storeu_ps(
                    at.add(288) as *mut f32,
                    _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(scales, scales)),
                );
                _mm256_storeu_ps(
                    at.add(320) as *mut f32,
                    _mm256_broadcastss_ps(_mm_shuffle_ps::<0xaa>(scales, scales)),
                );
                _mm256_storeu_ps(
                    at.add(352) as *mut f32,
                    _mm256_broadcastss_ps(_mm_shuffle_ps::<0xff>(scales, scales)),
                );
                for (row, p) in p.into_iter().enumerate() {
                    let bytes = _mm256_loadu_si256(p.add(SCALE_BYTES) as *const __m256i);
                    _mm256_storeu_si256(at.add(32 * row) as *mut __m256i, bytes);
                    _mm256_storeu_si256(
                        at.add(128 + 32 * row) as *mut __m256i,
                        _mm256_sign_epi8(bytes, bytes),
                    );
                }
            }
        }
    }

    /// [`tile_scaled`] over a panel made by [`pack_panel`]: the same arithmetic
    /// with the same bits.
    ///
    /// # Safety
    ///
    /// As [`tile_scaled`].
    #[inline(always)]
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    unsafe fn tile_panel<const TOKENS: usize>(
        panel: *const u8,
        chunk: core::ops::Range<usize>,
        total_blocks: usize,
        first: usize,
        acts: &[Activation],
        first_token: usize,
        carried: &mut [f32],
        out: &mut [f32],
        strides: (usize, usize),
    ) {
        // SAFETY: see above.
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut lane = [[_mm256_setzero_ps(); 4]; TOKENS];
            // The lanes of a row that is longer than a panel go on from where the
            // chunk before left them, in the same order of blocks as the scalar
            // kernel.
            let carry = |token: usize, row: usize| (first_token + token) * 32 + row * 8;
            if chunk.start != 0 {
                for (token, lanes) in lane.iter_mut().enumerate() {
                    for (row, lane) in lanes.iter_mut().enumerate() {
                        *lane = _mm256_loadu_ps(carried.as_ptr().add(carry(token, row)));
                    }
                }
            }
            let act_bytes: [*const i8; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].bytes().as_ptr());
            let act_scales: [*const f32; TOKENS] =
                core::array::from_fn(|token| acts[first_token + token].scales.as_ptr());
            for (slot, block) in chunk.clone().enumerate() {
                let at = panel.add(slot * PANEL_BLOCK);
                // The values of the panel are read where they are used and not
                // held across the tokens: with the eight accumulators, the
                // twelve vectors of four rows would not fit the sixteen
                // registers, and the compiler spilled the accumulators. The
                // volatile reads keep it from merging the loads of the tokens.
                for token in 0..TOKENS {
                    let other =
                        _mm256_loadu_si256(act_bytes[token].add(block * BLOCK) as *const __m256i);
                    let other_scale = _mm256_broadcast_ss(&*act_scales[token].add(block));
                    for row in 0..4 {
                        let bytes = core::ptr::read_volatile(at.add(32 * row) as *const __m256i);
                        let magnitude =
                            core::ptr::read_volatile(at.add(128 + 32 * row) as *const __m256i);
                        let scale =
                            core::ptr::read_volatile(at.add(256 + 32 * row) as *const __m256);
                        let signed = _mm256_sign_epi8(other, bytes);
                        let pairs = _mm256_maddubs_epi16(magnitude, signed);
                        let sums = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, pairs));
                        // The scale of the product is the `f32` product of the
                        // two scales, as in the scalar order.
                        let both = _mm256_mul_ps(scale, other_scale);
                        lane[token][row] = _mm256_fmadd_ps(both, sums, lane[token][row]);
                    }
                }
            }
            if chunk.end != total_blocks {
                for (token, lanes) in lane.iter().enumerate() {
                    for (row, lane) in lanes.iter().enumerate() {
                        _mm256_storeu_ps(carried.as_mut_ptr().add(carry(token, row)), *lane);
                    }
                }
                return;
            }
            for (token, lanes) in lane.iter().enumerate() {
                let sums = hsum4(lanes);
                let at = (first_token + token) * strides.1;
                if strides.0 == 1 {
                    // The four rows are next to each other: one store.
                    _mm_storeu_ps(out[at + first..at + first + 4].as_mut_ptr(), sums);
                } else {
                    let mut four = [0.0f32; 4];
                    _mm_storeu_ps(four.as_mut_ptr(), sums);
                    for (row, sum) in four.into_iter().enumerate() {
                        out[(first + row) * strides.0 + at] = sum;
                    }
                }
            }
        }
    }

    /// [`matmul_scaled`] with the panel of each group of four rows made once and
    /// read by every tile of tokens. A row longer than [`PANEL_MAX_BLOCKS`] blocks
    /// is done in chunks of that many, the lanes of each tile carried from one
    /// chunk to the next, so the bits are those of the scalar order for any length.
    ///
    /// # Safety
    ///
    /// As [`matmul`].
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul_panel<const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        rows_count: usize,
        columns: usize,
        acts: &[Activation],
        out: &mut [f32],
    ) {
        // SAFETY: the caller's promise.
        unsafe {
            matmul_panel_strided::<TOKENS, PREFETCH>(
                weights,
                rows_count,
                columns,
                acts,
                out,
                (acts.len(), 1),
            );
        }
    }

    /// [`matmul_panel`] with the place of every result chosen by the caller: the
    /// product of row `r` and token `t` goes to `out[r * strides.0 + t * strides.1]`.
    /// `(tokens, 1)` is `[row][token]` and `(1, rows)` is `[token][row]`, which is
    /// the order the next layer reads and saves the pass that put it there.
    ///
    /// # Safety
    ///
    /// As [`matmul_panel`], and `out` holds every index the strides give.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul_panel_strided<const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        rows_count: usize,
        columns: usize,
        acts: &[Activation],
        out: &mut [f32],
        strides: (usize, usize),
    ) {
        let blocks = columns / BLOCK;
        let tokens = acts.len();
        let mut storage = vec![0u8; PANEL_MAX_BLOCKS.min(blocks) * PANEL_BLOCK + 64];
        let panel = storage.as_mut_ptr();
        // SAFETY: the offset stays inside the allocation, which has 64 spare bytes.
        let panel = unsafe { panel.add(panel.align_offset(64)) };
        // The lanes of every tile between chunks, only for rows of several chunks.
        let mut carried = vec![
            0.0f32;
            if blocks > PANEL_MAX_BLOCKS {
                tokens * 32
            } else {
                0
            }
        ];
        let mut first = 0;
        // SAFETY: the tiles stay inside the rows and the tokens.
        unsafe {
            while first + 4 <= rows_count {
                let mut start = 0;
                while start < blocks {
                    let chunk = start..(start + PANEL_MAX_BLOCKS).min(blocks);
                    pack_panel::<PREFETCH>(weights, first, blocks, chunk.clone(), panel);
                    let mut token = 0;
                    // An odd count of tokens ends with a tile of three and not with
                    // a tile of two and one of a single token, which does half the
                    // products for the same loads (a prompt of 59 tokens).
                    let end = if TOKENS == 2 && tokens % 2 == 1 && tokens >= 3 {
                        tokens - 3
                    } else {
                        tokens
                    };
                    while token + TOKENS <= end {
                        tile_panel::<TOKENS>(
                            panel,
                            chunk.clone(),
                            blocks,
                            first,
                            acts,
                            token,
                            &mut carried,
                            out,
                            strides,
                        );
                        token += TOKENS;
                    }
                    if end != tokens && TOKENS == 2 {
                        tile_panel::<3>(
                            panel,
                            chunk.clone(),
                            blocks,
                            first,
                            acts,
                            token,
                            &mut carried,
                            out,
                            strides,
                        );
                        token += 3;
                    }
                    while token < tokens {
                        tile_panel::<1>(
                            panel,
                            chunk.clone(),
                            blocks,
                            first,
                            acts,
                            token,
                            &mut carried,
                            out,
                            strides,
                        );
                        token += 1;
                    }
                    start = chunk.end;
                }
                first += 4;
            }
            if first < rows_count {
                // Fewer than four rows are left: one at a time into a plain
                // buffer, and from there to where the strides say.
                let left = rows_count - first;
                let mut rest = vec![0.0f32; left * tokens];
                let tail = &weights[first * blocks * Q8_BLOCK_BYTES..];
                for row in 0..left {
                    rows::<1, TOKENS, PREFETCH>(tail, row, blocks, acts, &mut rest);
                }
                for row in 0..left {
                    for token in 0..tokens {
                        out[(first + row) * strides.0 + token * strides.1] =
                            rest[row * tokens + token];
                    }
                }
            }
        }
    }

    /// [`matmul`] with [`tile_scaled`] for the groups of four rows.
    ///
    /// # Safety
    ///
    /// As [`matmul`].
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul_scaled<const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        rows_count: usize,
        columns: usize,
        acts: &[Activation],
        out: &mut [f32],
    ) {
        let blocks = columns / BLOCK;
        let stride = acts.len();
        let mut first = 0;
        // SAFETY: the tiles stay inside the rows and the tokens.
        unsafe {
            while first + 4 <= rows_count {
                let mut token = 0;
                while token + TOKENS <= acts.len() {
                    tile_scaled::<TOKENS, PREFETCH>(
                        weights, first, blocks, acts, token, out, stride,
                    );
                    token += TOKENS;
                }
                while token < acts.len() {
                    tile_scaled::<1, PREFETCH>(weights, first, blocks, acts, token, out, stride);
                    token += 1;
                }
                first += 4;
            }
            while first < rows_count {
                rows::<1, TOKENS, PREFETCH>(weights, first, blocks, acts, out);
                first += 1;
            }
        }
    }

    /// The rows from `first`, `ROWS` at a time and the rest one by one, each
    /// with the tokens `TOKENS` at a time and the rest one by one.
    ///
    /// # Safety
    ///
    /// The lengths were validated and the processor reports `avx2`, `fma` and
    /// `f16c`.
    #[inline(always)]
    unsafe fn rows<const ROWS: usize, const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        first: usize,
        blocks: usize,
        acts: &[Activation],
        out: &mut [f32],
    ) {
        let stride = acts.len();
        let mut token = 0;
        // SAFETY: the tiles stay inside the rows and the tokens.
        unsafe {
            while token + TOKENS <= acts.len() {
                tile::<ROWS, TOKENS, PREFETCH>(weights, first, blocks, acts, token, out, stride);
                token += TOKENS;
            }
            while token < acts.len() {
                tile::<ROWS, 1, PREFETCH>(weights, first, blocks, acts, token, out, stride);
                token += 1;
            }
        }
    }

    /// # Safety
    ///
    /// The lengths were validated and the processor reports `avx2`, `fma` and
    /// `f16c`.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn matmul<const ROWS: usize, const TOKENS: usize, const PREFETCH: usize>(
        weights: &[u8],
        rows_count: usize,
        columns: usize,
        acts: &[Activation],
        out: &mut [f32],
    ) {
        let blocks = columns / BLOCK;
        let mut first = 0;
        // SAFETY: the tiles stay inside `rows_count`.
        unsafe {
            while first + ROWS <= rows_count {
                rows::<ROWS, TOKENS, PREFETCH>(weights, first, blocks, acts, out);
                first += ROWS;
            }
            while first < rows_count {
                rows::<1, TOKENS, PREFETCH>(weights, first, blocks, acts, out);
                first += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Weights of `rows` rows with scales and bytes that exercise the extremes.
    fn matrix(rows: usize, columns: usize) -> Vec<u8> {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        let mut bytes = Vec::new();
        for _ in 0..rows * columns / BLOCK {
            let scale = f32_to_half(0.001 + (next() % 1000) as f32 / 4000.0);
            bytes.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..BLOCK {
                // Include -128, which a quantizer never writes but a file can.
                bytes.push(match next() % 16 {
                    0 => 0x80,
                    1 => 0x7f,
                    _ => next() as u8,
                });
            }
        }
        bytes
    }

    fn activations(count: usize, columns: usize) -> Vec<Activation> {
        (0..count)
            .map(|token| {
                let values: Vec<f32> = (0..columns)
                    .map(|index| {
                        let x = ((index * 31 + token * 17) % 211) as f32 / 211.0 - 0.5;
                        if index % 29 == 0 {
                            x * 40.0
                        } else {
                            x
                        }
                    })
                    .collect();
                let mut act = Activation::new(columns).unwrap();
                act.quantize(&values).unwrap();
                act
            })
            .collect()
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx512_kernel_has_the_bits_of_the_scalar_one() {
        if !avx512_detected() {
            println!("AVX512 SKIPPED: the processor has none");
            return;
        }
        let columns = 96;
        for rows in [1usize, 2, 3, 4, 7, 8, 9, 11, 16] {
            for tokens in [1usize, 2, 7, 8, 9, 12, 17] {
                let weights = matrix(rows, columns);
                let acts = activations(tokens, columns);
                let mut fast = vec![0.0f32; rows * tokens];
                let mut slow = vec![0.0f32; rows * tokens];
                // SAFETY: detected above, and the lengths fit.
                unsafe { avx512::matmul(&weights, rows, columns, &acts, &mut fast, (tokens, 1)) };
                let mut turned = vec![0.0f32; rows * tokens];
                // SAFETY: as above.
                unsafe {
                    avx512::matmul(&weights, rows, columns, &acts, &mut turned, (1, rows));
                }
                for row in 0..rows {
                    for token in 0..tokens {
                        assert_eq!(
                            turned[token * rows + row].to_bits(),
                            fast[row * tokens + token].to_bits()
                        );
                    }
                }
                matmul_scalar(&weights, rows, columns, &acts, &mut slow).unwrap();
                let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&fast), bits(&slow), "rows={rows} tokens={tokens}");
            }
        }
        println!("AVX512 OK: the bits of the scalar kernel");
    }

    /// Not a check: the time of the two vector kernels on the same data, for the report.
    /// `cargo test --release --lib -- --ignored --nocapture avx512_time`.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "a measurement, run by name"]
    fn avx512_time_against_avx2() {
        if !avx512_detected() {
            println!("AVX512 SKIPPED: the processor has none");
            return;
        }
        // The shape of an intermediate layer of SmolLM2-135M.
        let (rows, columns) = (1536, 576);
        let weights = matrix(rows, columns);
        for tokens in [1usize, 8, 64] {
            let acts = activations(tokens, columns);
            let mut out = vec![0.0f32; rows * tokens];
            let rounds = 256 / tokens;
            let mut time = |avx512: bool| {
                // The best of five, so a pause of the machine does not count.
                (0..5)
                    .map(|_| {
                        let start = std::time::Instant::now();
                        for _ in 0..rounds {
                            if avx512 {
                                // SAFETY: detected above, and the lengths fit.
                                unsafe {
                                    avx512::matmul(
                                        &weights,
                                        rows,
                                        columns,
                                        &acts,
                                        &mut out,
                                        (tokens, 1),
                                    );
                                }
                            } else {
                                // SAFETY: a processor with AVX-512 has AVX2, FMA and F16C.
                                unsafe {
                                    if tokens >= BATCH_TOKENS {
                                        x86::matmul_panel::<2, PREFETCH_BATCH>(
                                            &weights, rows, columns, &acts, &mut out,
                                        );
                                    } else {
                                        x86::matmul::<1, 1, PREFETCH_ONE_ROW>(
                                            &weights, rows, columns, &acts, &mut out,
                                        );
                                    }
                                }
                            }
                            std::hint::black_box(&mut out);
                        }
                        start.elapsed().as_secs_f64()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let (avx2, avx512) = (time(false), time(true));
            println!(
                "AVX512 TIME rows={rows} columns={columns} tokens={tokens} avx2_s={avx2:.6} avx512_s={avx512:.6} avx2_over_avx512={:.2}",
                avx2 / avx512
            );
        }
    }

    #[test]
    fn the_quantizer_follows_llama_cpp() {
        let mut act = Activation::new(32).unwrap();
        // The largest value is 12.7: scale 0.1, multiplier 10.
        let mut values = [0.0f32; 32];
        values[0] = 12.7;
        values[1] = -12.7;
        values[2] = 0.25; // 2.5, a tie that goes to the even integer 2
        values[3] = 0.35; // 3.5 goes to 4
        values[4] = -0.25;
        act.quantize(&values).unwrap();
        assert_eq!(&act.bytes()[..5], &[127, -127, 2, 4, -2]);
        assert_eq!(act.scales[0], half_to_f32(f32_to_half(12.7 / 127.0)));
        // A block of zeros has the scale zero and zero bytes.
        act.quantize(&[0.0; 32]).unwrap();
        assert!(act.bytes().iter().all(|&q| q == 0));
        assert_eq!(act.scales[0], 0.0);
    }

    #[test]
    fn the_quantizer_has_the_bytes_and_scales_of_the_scalar_one() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32
        };
        for columns in [32usize, 96, 576, 1536] {
            for round in 0..40 {
                let values: Vec<f32> = (0..columns)
                    .map(|index| {
                        let unit = (next() % 20_001) as f32 / 10_000.0 - 1.0;
                        match (round, index % 7) {
                            // Ties: multiples of one half of a step.
                            (0..=9, _) => (next() % 255) as f32 - 127.0,
                            (10..=19, 0) => 0.0,
                            (10..=19, _) => unit * 1.0e-3,
                            (20..=29, 3) => unit * 4096.0,
                            _ => unit,
                        }
                    })
                    .collect();
                let mut fast = Activation::new(columns).unwrap();
                let mut slow = Activation::new(columns).unwrap();
                fast.quantize(&values).unwrap();
                slow.quantize_scalar(&values).unwrap();
                assert_eq!(
                    fast.bytes(),
                    slow.bytes(),
                    "columns={columns} round={round}"
                );
                let bits = |scales: &[f32]| scales.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&fast.scales), bits(&slow.scales));
            }
        }
    }

    #[test]
    fn the_scalar_kernel_is_the_sum_of_the_integer_blocks() {
        // One block, one row: 32 weights of 1 against 32 activations that
        // quantize to 1, with both scales 1.
        let mut weights = f32_to_half(1.0).to_le_bytes().to_vec();
        weights.extend(std::iter::repeat_n(1u8, BLOCK));
        let mut act = Activation::new(32).unwrap();
        act.quantize(&[1.0; 32]).unwrap();
        // 127 / 1 quantizes 1.0 to 127, and the scale is 1/127 in binary16.
        let mut out = [0.0f32; 1];
        matmul_scalar(&weights, 1, 32, std::slice::from_ref(&act), &mut out).unwrap();
        let expected = 32.0 * 127.0 * half_to_f32(f32_to_half(1.0 / 127.0));
        assert!((out[0] - expected).abs() < 1e-3, "{} {expected}", out[0]);
    }

    #[test]
    fn every_path_has_the_bits_of_the_scalar_kernel() {
        // Rows that leave a remainder after the tiles, several tokens.
        for (rows, columns, tokens) in [(1, 32, 1), (7, 96, 1), (13, 64, 3), (37, 256, 4)] {
            let weights = matrix(rows, columns);
            let acts = activations(tokens, columns);
            let mut expected = vec![0.0f32; rows * tokens];
            matmul_scalar(&weights, rows, columns, &acts, &mut expected).unwrap();
            for path in [Path::Scalar, crate::matvec::detected()] {
                let mut out = vec![0.0f32; rows * tokens];
                matmul_with(path, &weights, rows, columns, &acts, &mut out).unwrap();
                let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(
                    bits(&out),
                    bits(&expected),
                    "{path:?} {rows}x{columns}x{tokens}"
                );
            }
        }
    }

    #[test]
    fn every_shape_of_the_kernel_has_the_bits_of_the_scalar_one() {
        let (rows, columns, tokens) = (37, 256, 3);
        let weights = matrix(rows, columns);
        let acts = activations(tokens, columns);
        let mut expected = vec![0.0f32; rows * tokens];
        matmul_scalar(&weights, rows, columns, &acts, &mut expected).unwrap();
        for shape in [
            (4, 1, 0),
            (1, 1, 16),
            (2, 1, 16),
            (1, 2, 16),
            (1, 4, 16),
            (1, 8, 16),
            (1, 1, 64),
            (2, 4, 8),
            (2, 4, 16),
            (2, 4, 32),
            (4, 4, 16),
            (3, 2, 16),
            (3, 4, 16),
            (4, 1, 16),
            (4, 2, 16),
            (4, 3, 16),
        ] {
            let mut out = vec![0.0f32; rows * tokens];
            matmul_variant(&weights, rows, columns, &acts, &mut out, shape).unwrap();
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out), bits(&expected), "shape={shape:?}");
        }
    }

    #[test]
    fn every_batch_shape_by_code_has_the_bits_of_the_scalar_one() {
        // The shape is global, but every one of them has the same bits, so the
        // tests that run beside this one cannot tell.
        for (rows, columns, tokens) in [
            (37usize, 256usize, 5usize),
            (8, 64 * 32, 4),
            (9, 70 * 32, 6),
        ] {
            let weights = matrix(rows, columns);
            let acts = activations(tokens, columns);
            let mut expected = vec![0.0f32; rows * tokens];
            matmul_scalar(&weights, rows, columns, &acts, &mut expected).unwrap();
            for code in 0..=7 {
                set_batch_shape(code).unwrap();
                let mut out = vec![0.0f32; rows * tokens];
                matmul(&weights, rows, columns, &acts, &mut out).unwrap();
                let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&expected), "code {code}, {rows} rows");
            }
        }
        set_batch_shape(DEFAULT_BATCH_SHAPE).unwrap();
        assert!(set_batch_shape(8).is_err());
    }

    #[test]
    fn the_transposed_product_is_the_plain_one_in_token_order() {
        for (rows, columns, tokens) in [
            (37usize, 256usize, 5usize),
            (9, 70 * 32, 6),
            (8, 32, 4),
            (5, 64, 1),
        ] {
            let weights = matrix(rows, columns);
            let acts = activations(tokens, columns);
            let mut plain = vec![0.0f32; rows * tokens];
            matmul_scalar(&weights, rows, columns, &acts, &mut plain).unwrap();
            for code in [DEFAULT_BATCH_SHAPE, 6] {
                set_batch_shape(code).unwrap();
                let mut out = vec![f32::NAN; rows * tokens];
                matmul_transposed(&weights, rows, columns, &acts, &mut out).unwrap();
                for row in 0..rows {
                    for token in 0..tokens {
                        assert_eq!(
                            out[token * rows + row].to_bits(),
                            plain[row * tokens + token].to_bits(),
                            "code {code}, {rows} rows, {tokens} tokens"
                        );
                    }
                }
            }
        }
        set_batch_shape(DEFAULT_BATCH_SHAPE).unwrap();
    }

    #[test]
    fn a_token_has_the_same_bits_alone_and_in_a_batch() {
        let (rows, columns) = (21, 128);
        let weights = matrix(rows, columns);
        let acts = activations(5, columns);
        let mut together = vec![0.0f32; rows * 5];
        matmul(&weights, rows, columns, &acts, &mut together).unwrap();
        for (token, act) in acts.iter().enumerate() {
            let mut alone = vec![0.0f32; rows];
            matmul(
                &weights,
                rows,
                columns,
                std::slice::from_ref(act),
                &mut alone,
            )
            .unwrap();
            for row in 0..rows {
                assert_eq!(alone[row].to_bits(), together[row * 5 + token].to_bits());
            }
        }
    }

    #[test]
    fn a_shape_that_disagrees_is_refused() {
        let weights = matrix(2, 64);
        let acts = activations(1, 32);
        let mut out = [0.0f32; 2];
        assert!(matmul(&weights, 2, 64, &acts, &mut out).is_err());
        assert!(Activation::new(33).is_err());
    }
}
