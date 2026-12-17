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

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{Error, Result};
use crate::matvec::Path;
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
/// are three rows by two and by four tokens. Every shape has the bits of
/// [`matmul_scalar`], so the choice is a matter of speed on a processor.
///
/// The default is 1, four rows by two tokens: on the Ryzen 5 PRO 3600, with the
/// whole prompt in one batch, it read the prompt 5.4% faster than the shape 0 and
/// was the fastest of the six in a sweep of three batches (16, 32 and 64) by four
/// shapes (`bench/results/compare-kvm/`, sweep of 2026-12-17).
pub const DEFAULT_BATCH_SHAPE: usize = 1;

static BATCH_SHAPE: AtomicUsize = AtomicUsize::new(DEFAULT_BATCH_SHAPE);

/// Choose the shape of the batch kernel, see [`BATCH_SHAPE`]. Refuses a code
/// that is not one of them.
pub fn set_batch_shape(code: usize) -> Result<()> {
    if code > 5 {
        return Err(Error::new(format!(
            "q8int: kernel shape {code} is not one of 0 to 5"
        )));
    }
    BATCH_SHAPE.store(code, Ordering::Relaxed);
    Ok(())
}

/// An activation vector in blocks of 32 signed bytes with one scale each.
#[derive(Clone, Debug)]
pub struct Activation {
    quants: Vec<i8>,
    scales: Vec<f32>,
}

impl Activation {
    /// Room for an activation of `columns` values, a whole number of blocks.
    pub fn new(columns: usize) -> Result<Self> {
        if columns == 0 || !columns.is_multiple_of(BLOCK) {
            return Err(Error::new(format!(
                "q8int: {columns} columns is not a multiple of the {BLOCK} weight block"
            )));
        }
        Ok(Self {
            quants: vec![0; columns],
            scales: vec![0.0; columns / BLOCK],
        })
    }

    /// The number of values.
    pub fn columns(&self) -> usize {
        self.quants.len()
    }

    /// Quantize `input`, which has [`Self::columns`] values.
    pub fn quantize(&mut self, input: &[f32]) -> Result<()> {
        if input.len() != self.quants.len() {
            return Err(Error::new("q8int: the activation length disagrees"));
        }
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` was just detected and the lengths were checked.
            unsafe { x86::quantize(input, &mut self.quants, &mut self.scales) };
            return Ok(());
        }
        self.quantize_scalar(input)
    }

    /// [`Self::quantize`] one value at a time, which defines the result.
    pub fn quantize_scalar(&mut self, input: &[f32]) -> Result<()> {
        if input.len() != self.quants.len() {
            return Err(Error::new("q8int: the activation length disagrees"));
        }
        for ((block, quants), scale) in input
            .as_chunks::<BLOCK>()
            .0
            .iter()
            .zip(self.quants.as_chunks_mut::<BLOCK>().0.iter_mut())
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
                let other = &act.quants[block * BLOCK..(block + 1) * BLOCK];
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
            for block in 0..blocks {
                let mut other = [_mm256_setzero_si256(); TOKENS];
                let mut other_scale = [0.0f32; TOKENS];
                for token in 0..TOKENS {
                    let act = &acts[first_token + token];
                    other[token] = _mm256_loadu_si256(
                        act.quants.as_ptr().add(block * BLOCK) as *const __m256i
                    );
                    other_scale[token] = act.scales[block];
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
                    let act = &acts[first_token + token];
                    let other = _mm256_loadu_si256(
                        act.quants.as_ptr().add(block * BLOCK) as *const __m256i
                    );
                    let product =
                        _mm256_castps128_ps256(_mm_mul_ps(scales, _mm_set1_ps(act.scales[block])));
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
        assert_eq!(&act.quants[..5], &[127, -127, 2, 4, -2]);
        assert_eq!(act.scales[0], half_to_f32(f32_to_half(12.7 / 127.0)));
        // A block of zeros has the scale zero and zero bytes.
        act.quantize(&[0.0; 32]).unwrap();
        assert!(act.quants.iter().all(|&q| q == 0));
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
                assert_eq!(fast.quants, slow.quants, "columns={columns} round={round}");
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
