// SPDX-License-Identifier: GPL-2.0-only
//! The exponential and the SiLU of the AVX2 build of `llama.cpp`.
//!
//! `ggml_v_expf` and `ggml_v_silu` of `ggml/src/ggml-cpu/vec.h` (the `__m256`
//! versions, at the commit of `bench/gguf/provenance.json`) are what the
//! gate-up of the feed forward block runs on an x86 processor with AVX2 and
//! FMA: `silu(gate) * up` through `ggml_vec_swiglu_f32`. The function is the
//! exponential of the Arm Optimized Routines, with a maximum error of 1.45358
//! plus 0.5 ulps, which is not the `expf` of a C library, so the bits of the
//! activation are the ones of `llama.cpp` only when this is the code that runs.
//!
//! The softmax of the attention is `ggml_vec_soft_max_f32` followed by the
//! normalization of `ggml_compute_forward_soft_max_f32`: the exponential of
//! every score minus the maximum, the sum of the exponentials taken eight at a
//! time with the tree of [`reduce8`] and added in `f64`, and every element
//! multiplied by `(1 / sum) as f32`.
//!
//! [`expf`] is the scalar model of one lane, written with the fused
//! multiply-add of the instructions of the original, and [`silu_mul`] applies
//! the vector kernel when the processor has AVX2 and FMA and the model
//! otherwise. Both give the same bits, which the self-check of the guest
//! (`MATVEC silu`) verifies on the real instructions.

use crate::error::{Error, Result};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256, __m256i, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256,
    _mm256_andnot_ps, _mm256_castps256_ps128, _mm256_castps_si256, _mm256_castsi256_ps,
    _mm256_cmp_ps, _mm256_div_ps, _mm256_extractf128_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps,
    _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_set1_epi32,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_epi32,
    _mm256_sub_ps, _mm_add_ps, _mm_add_ss, _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps,
    _CMP_GT_OQ, _CMP_LE_OQ,
};

// The constants of `ggml_v_expf`, as the bits of the hexadecimal floats of the
// source (`0x1.8p23f` and so on), so no rounding of a decimal text can change
// them.
const R: u32 = 0x4b40_0000; // 0x1.8p23
const LOG2E: u32 = 0x3fb8_aa3b; // 0x1.715476p+0
const LN2_LO: u32 = 0x35bf_be8e; // 0x1.7f7d1cp-20
const LN2_HI: u32 = 0x3f31_7200; // 0x1.62e4p-1
const P5: u32 = 0x3c07_2010; // 0x1.0e4020p-7
const P4: u32 = 0x3d2b_9f17; // 0x1.573e2ep-5
const P3: u32 = 0x3e2a_af33; // 0x1.555e66p-3
const P2: u32 = 0x3eff_fedb; // 0x1.fffdb6p-2
const P1: u32 = 0x3f7f_fff6; // 0x1.ffffecp-1

fn constant(bits: u32) -> f32 {
    f32::from_bits(bits)
}

/// `ggml_v_expf` for one lane: the same operations in the same order, each
/// fused multiply-add fused.
pub fn expf(x: f32) -> f32 {
    let r = constant(R);
    let z = x.mul_add(constant(LOG2E), r);
    let n = z - r;
    // `fnmadd(n, LN2_LO, fnmadd(n, LN2_HI, x))`: `c - a * b`, fused.
    let b = (-n).mul_add(constant(LN2_LO), (-n).mul_add(constant(LN2_HI), x));
    let e = z.to_bits() << 23;
    let k = f32::from_bits(e.wrapping_add(1.0f32.to_bits()));
    let large = n.abs() > 126.0;
    let u = b * b;
    let j = constant(P5)
        .mul_add(b, constant(P4))
        .mul_add(u, constant(P3).mul_add(b, constant(P2)))
        .mul_add(u, constant(P1) * b);
    if !large {
        return j.mul_add(k, k);
    }
    let g: u32 = if n <= 0.0 { 0x8200_0000 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

/// `ggml_v_silu` for one lane: `x / (1 + exp(-x))` with [`expf`].
pub fn silu(x: f32) -> f32 {
    let negated = 0.0f32 - x;
    x / (1.0 + expf(negated))
}

/// The sum of eight lanes by the tree of the horizontal add of the AVX2 build:
/// `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`.
fn reduce8(lane: &[f32]) -> f32 {
    let t0 = lane[0] + lane[4];
    let t1 = lane[1] + lane[5];
    let t2 = lane[2] + lane[6];
    let t3 = lane[3] + lane[7];
    (t0 + t2) + (t1 + t3)
}

/// The softmax of the attention in place, with the bits of
/// `ggml_vec_soft_max_f32` and the normalization that follows it, except for the
/// elements after the last whole eight: `llama.cpp` takes them one at a time with
/// the `expf` of the C library, and here they are one more block of eight lanes
/// (so they have the exponential of the routine, which is the one of the rest).
/// An empty slice, or a sum that is not a positive finite number, is an error.
pub fn softmax(values: &mut [f32]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        let maximum = maximum(values)?;
        // SAFETY: the processor reports `avx2` and `fma`.
        let sum = unsafe { x86::exponentials(values, maximum) };
        return normalize(values, sum);
    }
    softmax_model(values)
}

fn maximum(values: &[f32]) -> Result<f32> {
    let Some(&first) = values.first() else {
        return Err(Error::new("vexp: softmax of an empty slice"));
    };
    Ok(values[1..].iter().fold(
        first,
        |maximum, &value| if value > maximum { value } else { maximum },
    ))
}

fn normalize(values: &mut [f32], sum: f64) -> Result<()> {
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::new("vexp: softmax has no finite mass"));
    }
    let scale = (1.0 / sum) as f32;
    for value in values.iter_mut() {
        *value *= scale;
    }
    Ok(())
}

/// [`softmax`] on the scalar model.
pub fn softmax_model(values: &mut [f32]) -> Result<()> {
    let maximum = maximum(values)?;
    let sum = exponentials_model(values, maximum);
    normalize(values, sum)
}

/// `exp(value - maximum)` for every element, in place, and their sum as
/// `ggml_vec_soft_max_f32` takes it (eight lanes at a time, each block added in
/// `f64`). It is the first half of [`softmax`], for a caller that keeps the
/// running maximum itself, as the tiled attention does.
pub fn exponentials(values: &mut [f32], maximum: f32) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the processor reports `avx2` and `fma`.
        return unsafe { x86::exponentials(values, maximum) };
    }
    exponentials_model(values, maximum)
}

/// [`exponentials`] one element at a time, which defines the result.
pub fn exponentials_model(values: &mut [f32], maximum: f32) -> f64 {
    let mut sum = 0.0f64;
    let eights = values.len() / 8 * 8;
    for chunk in values[..eights].as_chunks_mut::<8>().0 {
        for value in chunk.iter_mut() {
            *value = expf(*value - maximum);
        }
        sum += f64::from(reduce8(chunk));
    }
    let tail = values.len() - eights;
    if tail != 0 {
        // The elements that do not fill eight lanes are one more block, padded
        // with `-inf`, whose exponential is zero and adds nothing to the sum.
        let mut block = [f32::NEG_INFINITY; 8];
        for (slot, value) in block.iter_mut().zip(&values[eights..]) {
            *slot = *value - maximum;
        }
        for slot in block.iter_mut() {
            *slot = expf(*slot);
        }
        values[eights..].copy_from_slice(&block[..tail]);
        sum += f64::from(reduce8(&block));
    }
    sum
}

/// The AVX2 softmax alone, for the self-check of the guest.
///
/// # Safety
///
/// The processor has `avx2` and `fma`.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub unsafe fn softmax_avx2(values: &mut [f32]) -> Result<()> {
    let maximum = maximum(values)?;
    // SAFETY: the caller's promise.
    let sum = unsafe { x86::exponentials(values, maximum) };
    normalize(values, sum)
}

/// `gate[i] = silu(gate[i]) * up[i]` for every element, with the bits of
/// `ggml_vec_swiglu_f32`.
///
/// # Panics
///
/// When the two slices differ in length.
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "vexp: gate and up differ in length");
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the processor reports `avx2` and `fma`, and the two slices
        // have the same length.
        unsafe { x86::silu_mul(gate, up) };
        return;
    }
    silu_mul_model(gate, up);
}

/// [`silu_mul`] on the scalar model, for every element.
pub fn silu_mul_model(gate: &mut [f32], up: &[f32]) {
    for (gate, up) in gate.iter_mut().zip(up) {
        *gate = silu(*gate) * up;
    }
}

/// The AVX2 kernel alone, for the self-check of the guest.
///
/// # Safety
///
/// The processor has `avx2` and `fma`, and the slices have the same length.
#[cfg(target_arch = "x86_64")]
#[doc(hidden)]
pub unsafe fn silu_mul_avx2(gate: &mut [f32], up: &[f32]) {
    // SAFETY: the caller's promise.
    unsafe { x86::silu_mul(gate, up) }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    /// `ggml_v_expf` of the AVX2 build.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn expf8(x: __m256) -> __m256 {
        // Only register operations: with the features of the function they are
        // safe to call.
        {
            let r = _mm256_set1_ps(constant(R));
            let z = _mm256_fmadd_ps(x, _mm256_set1_ps(constant(LOG2E)), r);
            let n = _mm256_sub_ps(z, r);
            let b = _mm256_fnmadd_ps(
                n,
                _mm256_set1_ps(constant(LN2_LO)),
                _mm256_fnmadd_ps(n, _mm256_set1_ps(constant(LN2_HI)), x),
            );
            let e: __m256i = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
            let k = _mm256_castsi256_ps(_mm256_add_epi32(
                e,
                _mm256_castps_si256(_mm256_set1_ps(1.0)),
            ));
            let magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0), n);
            let c = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(
                magnitude,
                _mm256_set1_ps(126.0),
            ));
            let u = _mm256_mul_ps(b, b);
            let j = _mm256_fmadd_ps(
                _mm256_fmadd_ps(
                    _mm256_fmadd_ps(
                        _mm256_set1_ps(constant(P5)),
                        b,
                        _mm256_set1_ps(constant(P4)),
                    ),
                    u,
                    _mm256_fmadd_ps(
                        _mm256_set1_ps(constant(P3)),
                        b,
                        _mm256_set1_ps(constant(P2)),
                    ),
                ),
                u,
                _mm256_mul_ps(_mm256_set1_ps(constant(P1)), b),
            );
            if _mm256_movemask_ps(_mm256_castsi256_ps(c)) == 0 {
                return _mm256_fmadd_ps(j, k, k);
            }
            let g = _mm256_and_si256(
                _mm256_castps_si256(_mm256_cmp_ps::<_CMP_LE_OQ>(n, _mm256_setzero_ps())),
                _mm256_set1_epi32(0x8200_0000u32 as i32),
            );
            let s1 = _mm256_castsi256_ps(_mm256_add_epi32(
                g,
                _mm256_set1_epi32(0x7f00_0000u32 as i32),
            ));
            let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
            let d = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GT_OQ>(
                magnitude,
                _mm256_set1_ps(192.0),
            ));
            let c = _mm256_castsi256_ps(c);
            let d = _mm256_castsi256_ps(d);
            _mm256_or_ps(
                _mm256_and_ps(d, _mm256_mul_ps(s1, s1)),
                _mm256_andnot_ps(
                    d,
                    _mm256_or_ps(
                        _mm256_and_ps(c, _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                        _mm256_andnot_ps(c, _mm256_fmadd_ps(k, j, k)),
                    ),
                ),
            )
        }
    }

    /// `ggml_v_silu` of the AVX2 build.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn silu8(x: __m256) -> __m256 {
        // Only register operations: with the features of the function they are
        // safe to call.
        {
            let one = _mm256_set1_ps(1.0);
            let negated = _mm256_sub_ps(_mm256_setzero_ps(), x);
            let denominator = _mm256_add_ps(one, expf8(negated));
            _mm256_div_ps(x, denominator)
        }
    }

    /// `exp(value - maximum)` for every element, in place, and the sum of the
    /// exponentials as `ggml_vec_soft_max_f32` takes it: eight lanes at a time
    /// through the horizontal add, each added in `f64`, and the tail one by one.
    ///
    /// # Safety
    ///
    /// The processor has `avx2` and `fma`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn exponentials(values: &mut [f32], maximum: f32) -> f64 {
        let eights = values.len() / 8 * 8;
        let mut sum = 0.0f64;
        // SAFETY: every load and store is of eight elements inside the slice.
        unsafe {
            let shift = _mm256_set1_ps(maximum);
            for index in (0..eights).step_by(8) {
                let block = expf8(_mm256_sub_ps(
                    _mm256_loadu_ps(values.as_ptr().add(index)),
                    shift,
                ));
                _mm256_storeu_ps(values.as_mut_ptr().add(index), block);
                let pairs = _mm_add_ps(
                    _mm256_extractf128_ps::<1>(block),
                    _mm256_castps256_ps128(block),
                );
                let pairs = _mm_add_ps(pairs, _mm_movehl_ps(pairs, pairs));
                let total = _mm_add_ss(pairs, _mm_movehdup_ps(pairs));
                sum += f64::from(_mm_cvtss_f32(total));
            }
        }
        let tail = values.len() - eights;
        if tail != 0 {
            // The last block, padded with `-inf` (see `softmax_model`).
            let mut block = [f32::NEG_INFINITY; 8];
            for (slot, value) in block.iter_mut().zip(&values[eights..]) {
                *slot = *value - maximum;
            }
            // SAFETY: `block` holds eight floats.
            unsafe {
                let exponentials = expf8(_mm256_loadu_ps(block.as_ptr()));
                _mm256_storeu_ps(block.as_mut_ptr(), exponentials);
            }
            values[eights..].copy_from_slice(&block[..tail]);
            sum += f64::from(super::reduce8(&block));
        }
        sum
    }

    /// # Safety
    ///
    /// The processor has `avx2` and `fma`, and the slices have the same length.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn silu_mul(gate: &mut [f32], up: &[f32]) {
        let eights = gate.len() / 8 * 8;
        // SAFETY: every load and store is of eight elements inside both slices.
        unsafe {
            for index in (0..eights).step_by(8) {
                let value = silu8(_mm256_loadu_ps(gate.as_ptr().add(index)));
                let product = _mm256_mul_ps(value, _mm256_loadu_ps(up.as_ptr().add(index)));
                _mm256_storeu_ps(gate.as_mut_ptr().add(index), product);
            }
        }
        // The tail is the model, as in `ggml_vec_swiglu_f32`.
        for (gate, up) in gate[eights..].iter_mut().zip(&up[eights..]) {
            *gate = super::silu(*gate) * up;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        let (a, b) = (a.to_bits() as i32, b.to_bits() as i32);
        let (a, b) = (
            if a < 0 { i32::MIN - a } else { a },
            if b < 0 { i32::MIN - b } else { b },
        );
        a.abs_diff(b)
    }

    #[test]
    fn the_exponential_stays_within_its_published_error() {
        // The routine documents a maximum error of 1.45358 plus 0.5 ulps, so
        // two ulps against the exponential of the library hold, except for
        // the denormal range and past the limits where it flushes.
        let mut worst = 0;
        let mut x = -87.0f32;
        while x < 88.0 {
            let ours = expf(x);
            let exact = f64::from(x).exp() as f32;
            worst = worst.max(ulps(ours, exact));
            x += 0.0137;
        }
        assert!(worst <= 2, "worst error {worst} ulps");
    }

    #[test]
    fn the_exponential_has_the_values_of_the_routine_at_the_special_points() {
        assert_eq!(expf(0.0), 1.0);
        assert_eq!(expf(-0.0), 1.0);
        assert!(expf(f32::NAN).is_nan());
        // Above 88.38 it flushes to infinity, beneath -103.97 to zero.
        assert_eq!(expf(89.0), f32::INFINITY);
        assert_eq!(expf(200.0), f32::INFINITY);
        assert_eq!(expf(-104.5), 0.0);
        assert_eq!(expf(-200.0), 0.0);
        assert_eq!(expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(expf(f32::INFINITY), f32::INFINITY);
    }

    #[test]
    fn silu_follows_the_definition_where_it_matters() {
        assert_eq!(silu(0.0), 0.0);
        for x in [-8.0f32, -2.5, -0.3, 0.3, 1.0, 4.0, 12.0] {
            let exact = f64::from(x) / (1.0 + (-f64::from(x)).exp());
            assert!((f64::from(silu(x)) - exact).abs() <= exact.abs() * 4e-7 + 1e-12);
        }
        // A very negative input flushes to zero, a very positive one is itself.
        assert_eq!(silu(-120.0).to_bits() & 0x7fff_ffff, 0);
        assert_eq!(silu(30.0), 30.0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_kernel_has_the_bits_of_the_model() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        // Every region of the routine: the small values, the range where the
        // result is normal, the two flush regions and the special values.
        let mut gate = Vec::new();
        let mut x = -130.0f32;
        while x < 130.0 {
            gate.push(x);
            x += 0.0173;
        }
        gate.extend([
            0.0,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e-30,
            -1e-30,
        ]);
        while gate.len() % 8 != 3 {
            gate.push(1.5);
        }
        let up: Vec<f32> = (0..gate.len()).map(|i| 0.5 + (i % 7) as f32).collect();
        let mut expected = gate.clone();
        silu_mul_model(&mut expected, &up);
        // SAFETY: the features were just checked and the lengths are equal.
        unsafe { silu_mul_avx2(&mut gate, &up) };
        for (index, (got, want)) in gate.iter().zip(&expected).enumerate() {
            let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(same, "element {index}: {got:?} against {want:?}");
        }
    }

    #[test]
    fn the_softmax_sums_to_one_and_follows_the_definition() {
        for length in [1usize, 2, 7, 8, 9, 31, 59, 123] {
            let mut values: Vec<f32> = (0..length)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.3)
                .collect();
            let original = values.clone();
            softmax_model(&mut values).unwrap();
            let total: f64 = values.iter().map(|v| f64::from(*v)).sum();
            assert!((total - 1.0).abs() < 2e-6, "length {length}: {total}");
            let maximum = original.iter().cloned().fold(f32::MIN, f32::max);
            let denominator: f64 = original.iter().map(|v| f64::from(*v - maximum).exp()).sum();
            for (value, source) in values.iter().zip(&original) {
                let want = f64::from(*source - maximum).exp() / denominator;
                assert!(
                    (f64::from(*value) - want).abs() < 4e-6 * want + 1e-9,
                    "length {length}"
                );
            }
        }
    }

    #[test]
    fn the_softmax_refuses_what_has_no_mass() {
        assert!(softmax_model(&mut []).is_err());
        assert!(softmax_model(&mut [f32::NAN, 1.0]).is_err());
        assert!(softmax_model(&mut [f32::INFINITY, 1.0]).is_err());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_softmax_has_the_bits_of_the_model() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        for length in [1usize, 5, 8, 11, 16, 59, 64, 123, 1000] {
            for scale in [0.1f32, 1.0, 9.0, 60.0] {
                let source: Vec<f32> = (0..length)
                    .map(|i| (((i * 7919 + 13) % 211) as f32 - 100.0) * 0.07 * scale)
                    .collect();
                let mut model = source.clone();
                softmax_model(&mut model).unwrap();
                let mut vector = source;
                // SAFETY: the features were just checked.
                unsafe { softmax_avx2(&mut vector).unwrap() };
                for (a, b) in vector.iter().zip(&model) {
                    assert_eq!(a.to_bits(), b.to_bits(), "length {length}, scale {scale}");
                }
            }
        }
    }

    #[test]
    fn silu_mul_multiplies_by_up_and_leaves_no_element_behind() {
        for length in [0usize, 1, 7, 8, 9, 15, 16, 33] {
            let mut gate: Vec<f32> = (0..length).map(|i| (i as f32 - 10.0) * 0.7).collect();
            let up: Vec<f32> = (0..length).map(|i| 1.0 + i as f32 * 0.25).collect();
            let mut expected = gate.clone();
            silu_mul_model(&mut expected, &up);
            silu_mul(&mut gate, &up);
            for (got, want) in gate.iter().zip(&expected) {
                assert_eq!(got.to_bits(), want.to_bits(), "length {length}");
            }
        }
    }
}
