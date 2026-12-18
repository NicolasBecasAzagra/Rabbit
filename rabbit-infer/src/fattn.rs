// SPDX-License-Identifier: GPL-2.0-only
//! The attention of one head as `llama.cpp` computes it on the CPU: the flash
//! attention of ggml, the kernel that runs one row of the query at a time
//! (`ggml_compute_forward_flash_attn_ext_f16_one_chunk`).
//!
//! It is not the three loops of [`crate::attn`] (scores, softmax, weighted sum)
//! and it does not give their bits. What it does, for each position in order:
//!
//! * the keys and the values that the cache holds are binary16, which the
//!   caller keeps as the `f32` that each binary16 is (the conversion back is
//!   exact); the query stays `f32`;
//! * the score is the dot product of `ggml_vec_dot_f16_f32` with the AVX2 and
//!   F16C build: four vectors of eight lanes that take 32 elements at a time with
//!   a fused multiply add, added `(0 + 1) + (2 + 3)`, then the two halves of the
//!   vector, then the pairs of the four lanes; times the scale, plus the mask
//!   (zero for a position that is allowed);
//! * the softmax is one pass with the running maximum `M` and sum `S`: a score
//!   above `M` rescales what was added (`expf(M_old - M)`, a product of every
//!   element) and a score at or under it weighs the value by `expf(s - M)`
//!   (`expf` is the one of glibc, [`crate::glibc::expf`]); the value is added with
//!   a fused multiply add per element and the sum is `S * ms + vs`, fused;
//! * at the end the output is multiplied by `1 / S`.
//!
//! This is the path of `llama.cpp` for a batch of fewer than 64 rows (the tile of
//! its tiled kernel) and for the one row of a decode step, with fewer or more
//! than 512 positions (the split over the cache has one chunk with one thread).
//! A batch of 64 rows or more runs the tiled kernel, whose bits are those of
//! [`crate::fattn_tiled`]. The head size has to be a multiple of 32.

use crate::glibc::expf;
#[cfg(target_arch = "x86_64")]
use crate::glibc::expf_in_place;
use crate::quant::{f32_to_half, half_to_f32};

/// Whether this kernel has the bits of `llama.cpp` for a head of `head_dim`.
pub fn supports(head_dim: usize) -> bool {
    head_dim > 0 && head_dim.is_multiple_of(32)
}

/// The values rounded to binary16 (ties to even) and back to `f32`, in place.
pub fn round_f16(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
        // SAFETY: the processor reports `f16c` and `avx`.
        unsafe { x86::round_f16(values) };
        return;
    }
    round_f16_scalar(values);
}

/// [`round_f16`] one value at a time, which defines the result.
pub fn round_f16_scalar(values: &mut [f32]) {
    for value in values {
        *value = half_to_f32(f32_to_half(*value));
    }
}

/// The dot product of a vector of binary16 values (held as `f32`) and one of
/// `f32`, in the order of `ggml_vec_dot_f16_f32`. `x.len()` is a multiple of 32.
fn dot_scalar(x: &[f32], y: &[f32]) -> f32 {
    let mut lane = [[0.0f32; 8]; 4];
    for (xs, ys) in x.as_chunks::<32>().0.iter().zip(y.as_chunks::<32>().0) {
        for j in 0..4 {
            #[allow(clippy::needless_range_loop)]
            for e in 0..8 {
                lane[j][e] = xs[8 * j + e].mul_add(ys[8 * j + e], lane[j][e]);
            }
        }
    }
    let mut sum = [0.0f32; 8];
    for e in 0..8 {
        sum[e] = (lane[0][e] + lane[1][e]) + (lane[2][e] + lane[3][e]);
    }
    let half = [
        sum[0] + sum[4],
        sum[1] + sum[5],
        sum[2] + sum[6],
        sum[3] + sum[7],
    ];
    (half[0] + half[2]) + (half[1] + half[3])
}

/// `out[i] += value[i] * weight`, fused, as `ggml_vec_mad_f16_f32`.
fn mad_scalar(out: &mut [f32], value: &[f32], weight: f32) {
    for (slot, v) in out.iter_mut().zip(value) {
        *slot = v.mul_add(weight, *slot);
    }
}

fn scale_scalar(out: &mut [f32], factor: f32) {
    for slot in out {
        *slot *= factor;
    }
}

/// One row of the attention: `out` is the output of the head, `query` its query,
/// and the key and the value of
/// position `p` are the `query.len()` and `out.len()` elements that start at
/// `p * stride + start` of `keys` and `values`.
///
/// # Panics
///
/// When the cache is shorter than the positions, or the head size is not one
/// that [`supports`] says.
#[allow(clippy::too_many_arguments)]
pub fn row(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    positions: usize,
    scale: f32,
    out: &mut [f32],
) {
    assert!(supports(query.len()) && out.len().is_multiple_of(8));
    assert!(
        positions == 0
            || ((positions - 1) * stride + start + query.len() <= keys.len()
                && (positions - 1) * stride + start + out.len() <= values.len()),
        "fattn: the cache is shorter than the positions"
    );
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the processor reports `avx2` and `fma`, and the assertions
        // above checked every length the kernel reads.
        unsafe { x86::row(query, keys, values, start, stride, positions, scale, out) };
        return;
    }
    row_scalar(query, keys, values, start, stride, positions, scale, out);
}

/// [`row`] with plain loops, which define the bits.
#[allow(clippy::too_many_arguments)]
pub fn row_scalar(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    positions: usize,
    scale: f32,
    out: &mut [f32],
) {
    out.fill(0.0);
    let mut maximum = f32::NEG_INFINITY;
    let mut sum = 0.0f32;
    for position in 0..positions {
        let key = &keys[position * stride + start..][..query.len()];
        let score = dot_scalar(query, key) * scale + 0.0;
        let before = maximum;
        let mut ms = 1.0f32;
        let mut vs = 1.0f32;
        if score > maximum {
            maximum = score;
            ms = expf(before - maximum);
            scale_scalar(out, ms);
        } else {
            vs = expf(score - maximum);
        }
        mad_scalar(out, &values[position * stride + start..][..out.len()], vs);
        sum = sum.mul_add(ms, vs);
    }
    let inverse = if sum == 0.0 { 0.0 } else { 1.0 / sum };
    scale_scalar(out, inverse);
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::expf_in_place;
    use core::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_castps256_ps128, _mm256_cvtph_ps, _mm256_cvtps_ph,
        _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_setzero_ps, _mm256_storeu_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_fmadd_ss,
        _mm_movehdup_ps, _mm_movehl_ps, _mm_set_ss, _MM_FROUND_TO_NEAREST_INT,
    };

    /// The values rounded to binary16 and back, eight at a time, with the
    /// conversions of the processor (round to nearest even), as `llama.cpp` does
    /// when it writes the cache.
    ///
    /// # Safety
    ///
    /// The processor reports `avx` and `f16c`.
    #[target_feature(enable = "avx,f16c")]
    pub(super) unsafe fn round_f16(values: &mut [f32]) {
        let (eights, rest) = values.as_chunks_mut::<8>();
        // SAFETY: every load and store is of the eight elements of a chunk.
        unsafe {
            for chunk in eights {
                let half =
                    _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(chunk.as_ptr()));
                _mm256_storeu_ps(chunk.as_mut_ptr(), _mm256_cvtph_ps(half));
            }
        }
        super::round_f16_scalar(rest);
    }

    /// The dot product of `ggml_vec_dot_f16`.
    ///
    /// # Safety
    ///
    /// `avx2` and `fma`; both slices hold `n` elements, a multiple of 32.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot(x: *const f32, y: *const f32, n: usize) -> f32 {
        // SAFETY: the loads stay inside the `n` elements.
        unsafe {
            let mut acc: [__m256; 4] = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i < n {
                for (j, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm256_fmadd_ps(
                        _mm256_loadu_ps(x.add(i + 8 * j)),
                        _mm256_loadu_ps(y.add(i + 8 * j)),
                        *acc,
                    );
                }
                i += 32;
            }
            let both = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            let halves = _mm_add_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1));
            let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
            _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs)))
        }
    }

    /// The dot products of two keys with the same query, each with the order of
    /// [`dot`]: the two chains are independent, so the processor overlaps them.
    ///
    /// # Safety
    ///
    /// As [`dot`], for both keys.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot2(x0: *const f32, x1: *const f32, y: *const f32, n: usize) -> (f32, f32) {
        // SAFETY: the loads stay inside the `n` elements of each vector.
        unsafe {
            let mut a: [__m256; 4] = [_mm256_setzero_ps(); 4];
            let mut b: [__m256; 4] = [_mm256_setzero_ps(); 4];
            let mut i = 0;
            while i < n {
                for j in 0..4 {
                    let q = _mm256_loadu_ps(y.add(i + 8 * j));
                    a[j] = _mm256_fmadd_ps(_mm256_loadu_ps(x0.add(i + 8 * j)), q, a[j]);
                    b[j] = _mm256_fmadd_ps(_mm256_loadu_ps(x1.add(i + 8 * j)), q, b[j]);
                }
                i += 32;
            }
            (reduce(&a), reduce(&b))
        }
    }

    /// The sum of the four accumulators of a dot product, in the order of
    /// `ggml_vec_dot_f16_f32`.
    #[target_feature(enable = "avx2,fma")]
    fn reduce(acc: &[__m256; 4]) -> f32 {
        let both = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        let halves = _mm_add_ps(_mm256_castps256_ps128(both), _mm256_extractf128_ps(both, 1));
        let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs)))
    }

    /// Positions whose scores are worked out before the softmax runs over them.
    const BLOCK: usize = 64;

    /// # Safety
    ///
    /// As [`super::row`]: `avx2` and `fma`, and every length checked.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn row(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        start: usize,
        stride: usize,
        positions: usize,
        scale: f32,
        out: &mut [f32],
    ) {
        let width = out.len();
        out.fill(0.0);
        let mut maximum = f32::NEG_INFINITY;
        let mut sum = 0.0f32;
        let mut scores = [0.0f32; BLOCK];
        let mut first = 0;
        // SAFETY: the offsets stay inside the cache, which the caller checked.
        unsafe {
            while first < positions {
                let count = (positions - first).min(BLOCK);
                // The scores do not depend on each other, only the softmax
                // that follows does: two dot products at a time.
                let key = |position: usize| keys.as_ptr().add((first + position) * stride + start);
                let mut at = 0;
                while at + 2 <= count {
                    let (a, b) = dot2(key(at), key(at + 1), query.as_ptr(), query.len());
                    scores[at] = a * scale + 0.0;
                    scores[at + 1] = b * scale + 0.0;
                    at += 2;
                }
                if at < count {
                    scores[at] = dot(query.as_ptr(), key(at), query.len()) * scale + 0.0;
                }
                // The argument of the exponential of each position is known once
                // the running maximum is: `M_old - M` where a score is a new
                // maximum (which scales what was added), `score - M` where not.
                // So the exponentials are worked out together, four at a time.
                let mut arguments = [0.0f32; BLOCK];
                let mut raised = [false; BLOCK];
                let mut running = maximum;
                for offset in 0..count {
                    let score = scores[offset];
                    if score > running {
                        arguments[offset] = running - score;
                        raised[offset] = true;
                        running = score;
                    } else {
                        arguments[offset] = score - running;
                    }
                }
                maximum = running;
                expf_in_place(&mut arguments[..count]);
                for offset in 0..count {
                    let (ms, vs) = if raised[offset] {
                        let factor = _mm256_set1_ps(arguments[offset]);
                        for at in (0..width).step_by(8) {
                            let p = out.as_mut_ptr().add(at);
                            _mm256_storeu_ps(p, _mm256_mul_ps(factor, _mm256_loadu_ps(p)));
                        }
                        (arguments[offset], 1.0f32)
                    } else {
                        (1.0f32, arguments[offset])
                    };
                    let weight = _mm256_set1_ps(vs);
                    let value = values.as_ptr().add((first + offset) * stride + start);
                    for at in (0..width).step_by(8) {
                        let p = out.as_mut_ptr().add(at);
                        _mm256_storeu_ps(
                            p,
                            _mm256_fmadd_ps(
                                _mm256_loadu_ps(value.add(at)),
                                weight,
                                _mm256_loadu_ps(p),
                            ),
                        );
                    }
                    sum = _mm_cvtss_f32(_mm_fmadd_ss(
                        _mm_set_ss(sum),
                        _mm_set_ss(ms),
                        _mm_set_ss(vs),
                    ));
                }
                first += count;
            }
            let inverse = if sum == 0.0 { 0.0 } else { 1.0 / sum };
            let factor = _mm256_set1_ps(inverse);
            for at in (0..width).step_by(8) {
                let p = out.as_mut_ptr().add(at);
                _mm256_storeu_ps(p, _mm256_mul_ps(_mm256_loadu_ps(p), factor));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(count: usize, seed: usize) -> Vec<f32> {
        let mut values: Vec<f32> = (0..count)
            .map(|index| ((index * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0)
            .collect();
        round_f16(&mut values);
        values
    }

    #[test]
    fn rounding_to_binary16_is_idempotent_and_ties_to_even() {
        let mut values = [
            1.0f32,
            1.0 + 1.0 / 2048.0,
            1.0 + 3.0 / 2048.0,
            0.1,
            -65519.0,
        ];
        round_f16(&mut values);
        assert_eq!(values[0], 1.0);
        // Half way between 1 and 1 + 2^-10: ties to the even one, which is 1.
        assert_eq!(values[1], 1.0);
        assert_eq!(values[2], 1.0 + 2.0 / 1024.0);
        let again = values;
        round_f16(&mut values);
        assert_eq!(values, again);
    }

    #[test]
    fn the_rounding_of_the_processor_is_the_scalar_one() {
        let mut stream = 0x2545_f491u32;
        let mut values: Vec<f32> = (0..20_000)
            .map(|index| {
                stream = stream.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match index % 5 {
                    0 => f32::from_bits(stream),
                    1 => (stream >> 8) as f32 / 16_777_216.0 - 0.5,
                    2 => (stream >> 8) as f32 * 1.0e-9,
                    3 => (stream >> 8) as f32 * 1.0e3,
                    _ => f32::from_bits(stream & 0x387f_ffff),
                }
            })
            .filter(|value| value.is_finite())
            .collect();
        let mut slow = values.clone();
        round_f16(&mut values);
        round_f16_scalar(&mut slow);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&values), bits(&slow));
    }

    #[test]
    fn one_position_is_its_value() {
        let query = data(64, 1);
        let keys = data(64, 2);
        let values = data(64, 3);
        let mut out = vec![0.0f32; 64];
        row_scalar(&query, &keys, &values, 0, 64, 1, 0.125, &mut out);
        assert_eq!(out, values);
    }

    #[test]
    fn the_scalar_row_is_the_softmax_attention_within_rounding() {
        let (dk, positions) = (64usize, 37usize);
        let query = data(dk, 4);
        let keys = data(dk * positions, 5);
        let values = data(dk * positions, 6);
        let scale = 1.0 / (dk as f32).sqrt();
        let mut out = vec![0.0f32; dk];
        row_scalar(&query, &keys, &values, 0, dk, positions, scale, &mut out);
        let scores: Vec<f64> = (0..positions)
            .map(|p| {
                f64::from(scale)
                    * (0..dk)
                        .map(|i| f64::from(query[i]) * f64::from(keys[p * dk + i]))
                        .sum::<f64>()
            })
            .collect();
        let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        for i in 0..dk {
            let expected: f64 = (0..positions)
                .map(|p| weights[p] * f64::from(values[p * dk + i]))
                .sum::<f64>()
                / total;
            assert!((f64::from(out[i]) - expected).abs() < 1e-5, "{i}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_row_has_the_bits_of_the_scalar_one() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        for (dk, dv, positions) in [
            (64usize, 64usize, 1usize),
            (64, 64, 59),
            (128, 128, 123),
            (32, 32, 600),
        ] {
            let stride = dk * 3;
            let query = data(dk, 7);
            let keys = data(stride * positions, 8);
            let values = data(stride * positions, 9);
            let scale = 1.0 / (dk as f32).sqrt();
            let mut fast = vec![0.0f32; dv];
            let mut slow = vec![0.0f32; dv];
            row(
                &query, &keys, &values, dk, stride, positions, scale, &mut fast,
            );
            row_scalar(
                &query, &keys, &values, dk, stride, positions, scale, &mut slow,
            );
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&fast), bits(&slow), "dk {dk}, positions {positions}");
        }
    }

    /// The cases of `bench/gguf/ggml_flash_vectors.cpp`: the flash attention of
    /// ggml over the same inputs, which the scalar and the AVX2 rows reproduce.
    fn ggml_cases(text: &str) -> usize {
        let mut lines = text.lines();
        let mut cases = 0;
        while let Some(head) = lines.next() {
            let mut words = head.split_whitespace();
            assert_eq!(words.next(), Some("case"));
            let mut number = || words.next().unwrap().parse::<usize>().unwrap();
            let (n_q, n_kv, n_head, n_head_kv, dk) =
                (number(), number(), number(), number(), number());
            let scale: f32 = head.split_whitespace().nth(6).unwrap().parse().unwrap();
            let read = |line: &str| -> Vec<f32> {
                line.split_whitespace()
                    .map(|w| f32::from_bits(u32::from_str_radix(w, 16).unwrap()))
                    .collect()
            };
            let q = read(lines.next().unwrap());
            let k = read(lines.next().unwrap());
            let v = read(lines.next().unwrap());
            let out = read(lines.next().unwrap());
            let group = n_head / n_head_kv;
            for head_index in 0..n_head {
                let kv_head = head_index / group;
                for row_index in 0..n_q {
                    let positions = (n_kv - n_q) + row_index + 1;
                    let query = q[(head_index * n_q + row_index) * dk..][..dk].to_vec();
                    let keys = &k[kv_head * n_kv * dk..];
                    let values = &v[kv_head * n_kv * dk..];
                    for slow in [true, false] {
                        let mut got = vec![0.0f32; dk];
                        if slow {
                            row_scalar(&query, keys, values, 0, dk, positions, scale, &mut got);
                        } else {
                            row(&query, keys, values, 0, dk, positions, scale, &mut got);
                        }
                        let want = &out[(row_index * n_head + head_index) * dk..][..dk];
                        let same = got
                            .iter()
                            .zip(want)
                            .all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(
                            same,
                            "case {cases}, head {head_index}, row {row_index}, scalar {slow}: {:?} against {:?}",
                            &got[..4],
                            &want[..4]
                        );
                    }
                }
            }
            cases += 1;
        }
        cases
    }

    #[test]
    fn the_row_has_the_bits_of_the_flash_attention_of_ggml() {
        let cases = ggml_cases(include_str!("fattn_vectors.txt"));
        assert_eq!(cases, 8);
    }
}
