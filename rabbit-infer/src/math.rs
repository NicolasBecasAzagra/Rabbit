// SPDX-License-Identifier: GPL-2.0-only
//! The pure kernels of the forward pass.
//!
//! These functions have no I/O and no allocator, so they are host tested and
//! the model code only has to wire them together. Every length is checked and
//! returned as an error instead of indexing past a slice: the runtime path must
//! not panic on a model whose shapes disagree with the config.

use crate::error::{Error, Result};

/// RMSNorm without bias: `x * rsqrt(mean(x * x) + eps) * weight`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    if x.len() != weight.len() || x.len() != out.len() {
        return Err(Error::new("math: rms_norm length mismatch"));
    }
    let mut sum = 0.0f32;
    for &value in x {
        sum += value * value;
    }
    let scale = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    for ((slot, &value), &gain) in out.iter_mut().zip(x).zip(weight) {
        *slot = value * scale * gain;
    }
    Ok(())
}

/// SiLU: `z / (1 + exp(-z))`.
pub fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

/// Softmax in place, with the maximum subtracted for stability.
pub fn softmax(values: &mut [f32]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::new("math: softmax of an empty slice"));
    }
    let mut maximum = values[0];
    for &value in &values[1..] {
        if value > maximum {
            maximum = value;
        }
    }
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += *value;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::new("math: softmax has no finite mass"));
    }
    for value in values.iter_mut() {
        *value /= sum;
    }
    Ok(())
}

/// Index of the largest value; the first index wins a tie.
pub fn argmax(values: &[f32]) -> Option<usize> {
    let mut best = 0usize;
    let mut maximum = *values.first()?;
    for (index, &value) in values.iter().enumerate().skip(1) {
        if value > maximum {
            maximum = value;
            best = index;
        }
    }
    Some(best)
}

/// Apply RoPE to one head vector at `position`.
///
/// The pairs are `(2i, 2i + 1)` when `interleaved` is true and `(i, i + d/2)`
/// otherwise. The reference model uses the split in half form; both are
/// supported because the pair layout is a property of the checkpoint, not of
/// the architecture.
pub fn rope(vector: &mut [f32], position: usize, theta: f32, interleaved: bool) -> Result<()> {
    let dimension = vector.len();
    if dimension == 0 || dimension % 2 != 0 {
        return Err(Error::new(
            "math: RoPE needs an even, non-zero head dimension",
        ));
    }
    let half = dimension / 2;
    for index in 0..half {
        let (first, second) = if interleaved {
            (2 * index, 2 * index + 1)
        } else {
            (index, index + half)
        };
        let exponent = -2.0 * index as f32 / dimension as f32;
        let angle = position as f32 * theta.powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let a = vector[first];
        let b = vector[second];
        vector[first] = a * cos - b * sin;
        vector[second] = a * sin + b * cos;
    }
    Ok(())
}

/// The sine and cosine of the angles that [`rope`] uses at `position`, one
/// pair for each of the `sin.len()` frequencies of a head.
///
/// The angle is computed exactly as `rope` computes it, so [`rope_with`] gives
/// the same bits. Every head of a token, and every layer, shares one table.
pub fn rope_angles(
    position: usize,
    theta: f32,
    dimension: usize,
    sin: &mut [f32],
    cos: &mut [f32],
) {
    for (index, (sin, cos)) in sin.iter_mut().zip(cos.iter_mut()).enumerate() {
        let exponent = -2.0 * index as f32 / dimension as f32;
        let angle = position as f32 * theta.powf(exponent);
        (*sin, *cos) = angle.sin_cos();
    }
}

/// Apply RoPE to one head vector with the tables of [`rope_angles`].
///
/// The head dimension is even and `sin` and `cos` hold half of it.
pub fn rope_with(vector: &mut [f32], sin: &[f32], cos: &[f32], interleaved: bool) {
    #[cfg(target_arch = "x86_64")]
    if (vector.len() / 2).is_multiple_of(8)
        && sin.len() >= vector.len() / 2
        && cos.len() >= vector.len() / 2
        && std::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the processor reports `avx2`, the two halves of the vector are
        // a whole number of eight lanes and the tables hold one value for each
        // pair.
        unsafe {
            if interleaved {
                rope_avx2_interleaved(vector, sin, cos);
            } else {
                rope_avx2(vector, sin, cos);
            }
        }
        return;
    }
    rope_with_scalar(vector, sin, cos, interleaved);
}

/// The rotation of eight pairs at a time, with the separate multiplies, the
/// subtraction and the addition of the scalar loop, so the bits are the same.
///
/// # Safety
///
/// The processor has `avx2`, the length of `vector` is a multiple of sixteen and
/// `sin` and `cos` hold half of it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rope_avx2(vector: &mut [f32], sin: &[f32], cos: &[f32]) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_storeu_ps, _mm256_sub_ps,
    };
    let half = vector.len() / 2;
    // SAFETY: every load and store is of eight elements inside the slices.
    unsafe {
        for index in (0..half).step_by(8) {
            let a = _mm256_loadu_ps(vector.as_ptr().add(index));
            let b = _mm256_loadu_ps(vector.as_ptr().add(index + half));
            let s = _mm256_loadu_ps(sin.as_ptr().add(index));
            let c = _mm256_loadu_ps(cos.as_ptr().add(index));
            _mm256_storeu_ps(
                vector.as_mut_ptr().add(index),
                _mm256_sub_ps(_mm256_mul_ps(a, c), _mm256_mul_ps(b, s)),
            );
            _mm256_storeu_ps(
                vector.as_mut_ptr().add(index + half),
                _mm256_add_ps(_mm256_mul_ps(a, s), _mm256_mul_ps(b, c)),
            );
        }
    }
}

/// [`rope_avx2`] for the pairs of neighbours (`2i`, `2i + 1`), which the GGUF
/// `llama` models use: sixteen elements are taken apart into eight firsts and
/// eight seconds, rotated as in [`rope_avx2`] and put together again.
///
/// # Safety
///
/// As [`rope_avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rope_avx2_interleaved(vector: &mut [f32], sin: &[f32], cos: &[f32]) {
    use core::arch::x86_64::{
        _mm256_add_ps, _mm256_castpd_ps, _mm256_castps_pd, _mm256_loadu_ps, _mm256_mul_ps,
        _mm256_permute2f128_ps, _mm256_permute4x64_pd, _mm256_shuffle_ps, _mm256_storeu_ps,
        _mm256_sub_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };
    let half = vector.len() / 2;
    // SAFETY: every load and store is of eight elements inside the slices.
    unsafe {
        for index in (0..half).step_by(8) {
            let low = _mm256_loadu_ps(vector.as_ptr().add(2 * index));
            let high = _mm256_loadu_ps(vector.as_ptr().add(2 * index + 8));
            // The even elements and the odd ones, in the order of the pairs.
            let first = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                _mm256_shuffle_ps::<0x88>(low, high),
            )));
            let second = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(
                _mm256_shuffle_ps::<0xDD>(low, high),
            )));
            let s = _mm256_loadu_ps(sin.as_ptr().add(index));
            let c = _mm256_loadu_ps(cos.as_ptr().add(index));
            let x = _mm256_sub_ps(_mm256_mul_ps(first, c), _mm256_mul_ps(second, s));
            let y = _mm256_add_ps(_mm256_mul_ps(first, s), _mm256_mul_ps(second, c));
            let lo = _mm256_unpacklo_ps(x, y);
            let hi = _mm256_unpackhi_ps(x, y);
            _mm256_storeu_ps(
                vector.as_mut_ptr().add(2 * index),
                _mm256_permute2f128_ps::<0x20>(lo, hi),
            );
            _mm256_storeu_ps(
                vector.as_mut_ptr().add(2 * index + 8),
                _mm256_permute2f128_ps::<0x31>(lo, hi),
            );
        }
    }
}

/// [`rope_with`] one pair at a time, which defines the result.
pub fn rope_with_scalar(vector: &mut [f32], sin: &[f32], cos: &[f32], interleaved: bool) {
    let half = vector.len() / 2;
    for index in 0..half {
        let (first, second) = if interleaved {
            (2 * index, 2 * index + 1)
        } else {
            (index, index + half)
        };
        let a = vector[first];
        let b = vector[second];
        vector[first] = a * cos[index] - b * sin[index];
        vector[second] = a * sin[index] + b * cos[index];
    }
}

#[cfg(test)]
mod tests {
    use super::{argmax, rms_norm, rope, rope_angles, rope_with, rope_with_scalar, silu, softmax};

    #[test]
    fn the_rotation_by_eights_has_the_bits_of_the_scalar_one() {
        for dimension in [16usize, 64, 128] {
            for position in [0usize, 3, 58, 4096] {
                let source: Vec<f32> = (0..dimension)
                    .map(|i| (i as f32 * 0.37).cos() * 3.0)
                    .collect();
                let half = dimension / 2;
                let (mut sin, mut cos) = (vec![0.0; half], vec![0.0; half]);
                rope_angles(position, 10_000.0, dimension, &mut sin, &mut cos);
                let fast = source.clone();
                let slow = source;
                for interleaved in [false, true] {
                    let mut fast = fast.clone();
                    let mut slow = slow.clone();
                    rope_with(&mut fast, &sin, &cos, interleaved);
                    rope_with_scalar(&mut slow, &sin, &cos, interleaved);
                    for (a, b) in fast.iter().zip(&slow) {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "dimension {dimension}, interleaved {interleaved}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rope_with_the_tables_gives_the_bits_of_rope() {
        for interleaved in [false, true] {
            for position in [0usize, 1, 7, 58, 1023] {
                let original: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() - 0.2).collect();
                let mut direct = original.clone();
                rope(&mut direct, position, 10_000.0, interleaved).unwrap();
                let (mut sin, mut cos) = (vec![0.0; 32], vec![0.0; 32]);
                rope_angles(position, 10_000.0, 64, &mut sin, &mut cos);
                let mut tabled = original.clone();
                rope_with(&mut tabled, &sin, &cos, interleaved);
                let same = direct
                    .iter()
                    .zip(&tabled)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "position {position}, interleaved {interleaved}");
            }
        }
    }

    #[test]
    fn rms_norm_scales_by_the_root_mean_square() {
        let x = [3.0, 4.0];
        let weight = [1.0, 2.0];
        let mut out = [0.0; 2];
        rms_norm(&x, &weight, 0.0, &mut out).unwrap();
        let scale = 1.0 / (12.5f32).sqrt();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 8.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn rope_at_position_zero_is_the_identity() {
        let mut split = [1.0, 2.0, 3.0, 4.0];
        rope(&mut split, 0, 10_000.0, false).unwrap();
        assert_eq!(split, [1.0, 2.0, 3.0, 4.0]);
        let mut interleaved = [1.0, 2.0, 3.0, 4.0];
        rope(&mut interleaved, 0, 10_000.0, true).unwrap();
        assert_eq!(interleaved, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn rope_uses_the_pair_order_it_is_given() {
        let mut split = [1.0, 0.0, 0.0, 0.0];
        rope(&mut split, 1, 10_000.0, false).unwrap();
        let (sin, cos) = 1.0f32.sin_cos();
        assert!((split[0] - cos).abs() < 1e-6);
        assert!((split[2] - sin).abs() < 1e-6);
        assert_eq!(split[1], 0.0);
        assert_eq!(split[3], 0.0);

        let mut interleaved = [1.0, 0.0, 0.0, 0.0];
        rope(&mut interleaved, 1, 10_000.0, true).unwrap();
        assert!((interleaved[0] - cos).abs() < 1e-6);
        assert!((interleaved[1] - sin).abs() < 1e-6);
        assert_eq!(interleaved[2], 0.0);
    }

    #[test]
    fn softmax_has_unit_mass_and_argmax_takes_the_first_tie() {
        let mut values = [1.0, 1.0, 3.0];
        softmax(&mut values).unwrap();
        assert!((values.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(argmax(&[2.0, 2.0, 1.0]), Some(0));
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn silu_is_the_expected_ratio() {
        let z = 2.0f32;
        assert!((silu(z) - z / (1.0 + (-z).exp())).abs() < 1e-6);
    }
}
