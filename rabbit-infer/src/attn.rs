// SPDX-License-Identifier: GPL-2.0-only
//! The two loops of the attention of one head that the integer forward pass
//! runs on every token: the scores of a query against the keys, and the sum of
//! the values weighted by the softmax.
//!
//! The scalar functions define the order of the operations and the AVX2 ones
//! give the same bits. A score is the sum of the products of the query with a
//! key, kept in eight lanes (lane `j` takes the elements `j`, `j + 8`, ...), each
//! lane a separate multiply and add, and added by the tree of the integer
//! product (`t[j] = lane[j] + lane[j + 4]`, then `t[0] + t[2]` and `t[1] + t[3]`,
//! then their sum), times the scale. A head size that is not a multiple of eight
//! takes the plain sum from the first element to the last, on every path. The
//! output of the weighted values starts from what the caller put there and adds
//! `weight * value` for the positions in order, an element at a time.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m256, _mm256_add_ps, _mm256_castps256_ps128, _mm256_extractf128_ps, _mm256_loadu_ps,
    _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm_add_ps, _mm_add_ss,
    _mm_cvtss_f32, _mm_movehdup_ps, _mm_movehl_ps,
};

/// Positions whose scores the AVX2 kernel computes together, to hide the latency
/// of the additions of one position behind those of the others.
#[cfg(target_arch = "x86_64")]
const POSITIONS_TOGETHER: usize = 4;

/// Sum eight lanes with the fixed tree.
fn reduce8(lane: [f32; 8]) -> f32 {
    let t0 = lane[0] + lane[4];
    let t1 = lane[1] + lane[5];
    let t2 = lane[2] + lane[6];
    let t3 = lane[3] + lane[7];
    (t0 + t2) + (t1 + t3)
}

fn dot(query: &[f32], key: &[f32]) -> f32 {
    if !query.len().is_multiple_of(8) {
        return query
            .iter()
            .zip(key)
            .fold(0.0f32, |sum, (q, k)| sum + q * k);
    }
    let mut lane = [0.0f32; 8];
    for (q, k) in query.as_chunks::<8>().0.iter().zip(key.as_chunks::<8>().0) {
        for j in 0..8 {
            lane[j] += q[j] * k[j];
        }
    }
    reduce8(lane)
}

/// `out[p] = scale * (query . keys[p])` for the first `out.len()` positions.
/// The key of position `p` starts at `p * stride + start` of `keys`.
pub fn scores(
    query: &[f32],
    keys: &[f32],
    start: usize,
    stride: usize,
    scale: f32,
    out: &mut [f32],
) {
    check(query.len(), keys, start, stride, out.len());
    #[cfg(target_arch = "x86_64")]
    if query.len().is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` was detected and `check` made sure every key of the
        // positions lies inside `keys`.
        unsafe { x86::scores(query, keys, start, stride, scale, out) };
        return;
    }
    scores_scalar(query, keys, start, stride, scale, out);
}

/// [`scores`] with the scalar order.
pub fn scores_scalar(
    query: &[f32],
    keys: &[f32],
    start: usize,
    stride: usize,
    scale: f32,
    out: &mut [f32],
) {
    check(query.len(), keys, start, stride, out.len());
    for (position, score) in out.iter_mut().enumerate() {
        let key = &keys[position * stride + start..][..query.len()];
        *score = dot(query, key) * scale;
    }
}

/// `out[e] += weights[p] * values[p][e]` for the positions in order. The value
/// of position `p` starts at `p * stride + start` of `values`.
pub fn weighted(weights: &[f32], values: &[f32], start: usize, stride: usize, out: &mut [f32]) {
    check(out.len(), values, start, stride, weights.len());
    #[cfg(target_arch = "x86_64")]
    if out.len().is_multiple_of(8) && std::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` was detected and `check` made sure every value lies
        // inside `values`.
        unsafe { x86::weighted(weights, values, start, stride, out) };
        return;
    }
    weighted_scalar(weights, values, start, stride, out);
}

/// [`weighted`] with the scalar order.
pub fn weighted_scalar(
    weights: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    out: &mut [f32],
) {
    check(out.len(), values, start, stride, weights.len());
    for (position, weight) in weights.iter().enumerate() {
        let value = &values[position * stride + start..][..out.len()];
        for (slot, value) in out.iter_mut().zip(value) {
            *slot += weight * value;
        }
    }
}

/// Every vector of `positions` positions of `size` elements lies inside `data`.
fn check(size: usize, data: &[f32], start: usize, stride: usize, positions: usize) {
    assert!(
        positions == 0 || (positions - 1) * stride + start + size <= data.len(),
        "attn: the cache is shorter than the positions"
    );
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;

    /// The sum of the eight lanes, in the order of [`reduce8`].
    #[inline(always)]
    unsafe fn hsum(lane: __m256) -> f32 {
        // SAFETY: only register operations; the caller has `avx2`.
        unsafe {
            let sum = _mm_add_ps(_mm256_extractf128_ps(lane, 1), _mm256_castps256_ps128(lane));
            let sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
            _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)))
        }
    }

    /// # Safety
    ///
    /// The processor reports `avx2`, the size of the query is a multiple of
    /// eight and every key lies inside `keys`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn scores(
        query: &[f32],
        keys: &[f32],
        start: usize,
        stride: usize,
        scale: f32,
        out: &mut [f32],
    ) {
        let groups = query.len() / 8;
        let mut position = 0;
        // SAFETY: the loads are inside the query and inside the keys.
        unsafe {
            while position + POSITIONS_TOGETHER <= out.len() {
                let mut lane = [_mm256_setzero_ps(); POSITIONS_TOGETHER];
                for group in 0..groups {
                    let q = _mm256_loadu_ps(query.as_ptr().add(8 * group));
                    for (index, lane) in lane.iter_mut().enumerate() {
                        let key = keys
                            .as_ptr()
                            .add((position + index) * stride + start + 8 * group);
                        *lane = _mm256_add_ps(*lane, _mm256_mul_ps(q, _mm256_loadu_ps(key)));
                    }
                }
                for (index, lane) in lane.iter().enumerate() {
                    out[position + index] = hsum(*lane) * scale;
                }
                position += POSITIONS_TOGETHER;
            }
            while position < out.len() {
                let mut lane = _mm256_setzero_ps();
                for group in 0..groups {
                    let q = _mm256_loadu_ps(query.as_ptr().add(8 * group));
                    let key = keys.as_ptr().add(position * stride + start + 8 * group);
                    lane = _mm256_add_ps(lane, _mm256_mul_ps(q, _mm256_loadu_ps(key)));
                }
                out[position] = hsum(lane) * scale;
                position += 1;
            }
        }
    }

    /// # Safety
    ///
    /// The processor reports `avx2`, the size of the output is a multiple of
    /// eight and every value lies inside `values`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn weighted(
        weights: &[f32],
        values: &[f32],
        start: usize,
        stride: usize,
        out: &mut [f32],
    ) {
        /// Registers of eight elements held across the positions.
        const HELD: usize = 8;
        let groups = out.len() / 8;
        let mut first = 0;
        // SAFETY: the loads and stores are inside the output and the values.
        unsafe {
            while first < groups {
                let held = (groups - first).min(HELD);
                let mut sum = [_mm256_setzero_ps(); HELD];
                for (index, sum) in sum.iter_mut().enumerate().take(held) {
                    *sum = _mm256_loadu_ps(out.as_ptr().add(8 * (first + index)));
                }
                for (position, weight) in weights.iter().enumerate() {
                    let weight = _mm256_set1_ps(*weight);
                    let base = values.as_ptr().add(position * stride + start + 8 * first);
                    for (index, sum) in sum.iter_mut().enumerate().take(held) {
                        let value = _mm256_loadu_ps(base.add(8 * index));
                        *sum = _mm256_add_ps(*sum, _mm256_mul_ps(weight, value));
                    }
                }
                for (index, sum) in sum.iter().enumerate().take(held) {
                    _mm256_storeu_ps(out.as_mut_ptr().add(8 * (first + index)), *sum);
                }
                first += held;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|index| ((index * 7919 + seed * 104_729) % 2003) as f32 / 1001.5 - 1.0)
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn the_scores_have_the_bits_of_the_scalar_order() {
        for (size, positions, stride) in [
            (64, 1, 192),
            (64, 7, 192),
            (64, 123, 192),
            (128, 9, 256),
            (8, 5, 8),
            (12, 6, 20),
        ] {
            let query = data(size, 1);
            let keys = data(positions * stride + 40, 2);
            let mut fast = vec![0.0f32; positions];
            let mut slow = vec![0.0f32; positions];
            scores(&query, &keys, 16, stride, 0.125, &mut fast);
            scores_scalar(&query, &keys, 16, stride, 0.125, &mut slow);
            assert_eq!(
                bits(&fast),
                bits(&slow),
                "size={size} positions={positions}"
            );
        }
    }

    #[test]
    fn the_weighted_values_have_the_bits_of_the_scalar_order() {
        for (size, positions, stride) in [
            (64, 1, 192),
            (64, 33, 192),
            (128, 9, 256),
            (72, 4, 100),
            (12, 6, 20),
        ] {
            let weights = data(positions, 3);
            let values = data(positions * stride + 40, 4);
            let mut fast = data(size, 5);
            let mut slow = fast.clone();
            weighted(&weights, &values, 24, stride, &mut fast);
            weighted_scalar(&weights, &values, 24, stride, &mut slow);
            assert_eq!(
                bits(&fast),
                bits(&slow),
                "size={size} positions={positions}"
            );
        }
    }

    #[test]
    fn a_score_is_the_scaled_dot_product() {
        let query = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let key = [1.0f32; 8];
        let mut out = [0.0f32; 1];
        scores(&query, &key, 0, 8, 0.5, &mut out);
        assert_eq!(out[0], 18.0);
    }
}
