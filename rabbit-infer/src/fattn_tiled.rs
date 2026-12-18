// SPDX-License-Identifier: GPL-2.0-only
//! The attention of a batch of rows as `llama.cpp` computes it on the CPU when the
//! batch has 64 rows or more: the tiled flash attention of ggml
//! (`ggml_compute_forward_flash_attn_ext_tiled`).
//!
//! The kernel takes the query in tiles of 64 rows and the cache in tiles of 64
//! positions. For each pair of tiles:
//!
//! * the scores are a matrix product with a single fused multiply add per term,
//!   in order of the head dimension (`simd_gemm`), times the scale, plus the mask
//!   (minus infinity after the row's own position);
//! * a row whose tile is all masked is skipped; otherwise the running maximum `M`
//!   takes the maximum of the tile and, if it grew, the sum and the output are
//!   multiplied by `expf(M_old - M)` (the `expf` of glibc);
//! * the weights are `exp(score - M)` of `ggml_vec_soft_max_f32` (eight lanes at a
//!   time, [`crate::vexp::exponentials`]) and the tile adds their sum, as a
//!   `double`, to `S`;
//! * the output takes the weights times the values, again a matrix product with a
//!   fused multiply add per position, in order.
//!
//! At the end each row is multiplied by `1 / S`.
//!
//! Every output element is its own chain of fused multiply adds, so the bits do
//! not depend on how the rows are grouped: this works on any number of rows, and
//! the caller decides which rows `llama.cpp` would have put in a batch of 64 or
//! more (see [`USE_FROM`]). The keys and the values are the `f32` that each
//! binary16 of the cache is, as for [`crate::fattn`]. The head size is a multiple
//! of 32 (of 8 is what the kernel needs).

use crate::glibc::expf;
use crate::vexp;

/// The rows `llama.cpp` takes the tiled kernel for: a batch of this many rows or
/// more (`Q_TILE_SZ`).
pub const USE_FROM: usize = 64;

/// The rows `llama.cpp` takes at a time when it reads a prompt (`n_ubatch`, 512
/// by default): the batch whose size decides the kernel.
pub const BATCH: usize = 512;

/// The rows of a query tile and the positions of a cache tile.
const TILE: usize = 64;

/// The buffers of one call, kept between calls so that they are not allocated
/// again.
#[derive(Default)]
pub struct Work {
    keys: Vec<f32>,
    packed: Vec<f32>,
    scores: Vec<f32>,
    sums: Vec<f32>,
}

/// The attention of `rows` consecutive positions of one head.
///
/// Row `r` is the query at `query[r * query_stride..]` (`head_dim` elements) and
/// sits at position `first + r`, so it sees the positions `0..=first + r`. The
/// key and the value of position `p` are the `head_dim` elements that start at
/// `p * stride + start` of `keys` and `values`. The output of row `r` is written
/// at `out[r * out_stride..]`.
///
/// # Panics
///
/// When the head size is not a multiple of 8 or a buffer is shorter than the rows
/// and positions need.
#[allow(clippy::too_many_arguments)]
pub fn rows(
    query: &[f32],
    query_stride: usize,
    rows: usize,
    first: usize,
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
    work: &mut Work,
) {
    run(
        query,
        query_stride,
        rows,
        first,
        keys,
        values,
        start,
        stride,
        head_dim,
        scale,
        out,
        out_stride,
        work,
        fast(),
    );
}

/// [`rows`] with plain loops for the two matrix products, which define the bits.
#[allow(clippy::too_many_arguments)]
pub fn rows_scalar(
    query: &[f32],
    query_stride: usize,
    rows: usize,
    first: usize,
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
    work: &mut Work,
) {
    run(
        query,
        query_stride,
        rows,
        first,
        keys,
        values,
        start,
        stride,
        head_dim,
        scale,
        out,
        out_stride,
        work,
        false,
    );
}

fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    query: &[f32],
    query_stride: usize,
    rows: usize,
    first: usize,
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
    work: &mut Work,
    fast: bool,
) {
    assert!(head_dim > 0 && head_dim.is_multiple_of(8));
    if rows == 0 {
        return;
    }
    let positions = first + rows;
    assert!(
        (rows - 1) * query_stride + head_dim <= query.len()
            && (rows - 1) * out_stride + head_dim <= out.len()
            && (positions - 1) * stride + start + head_dim <= keys.len()
            && (positions - 1) * stride + start + head_dim <= values.len(),
        "fattn_tiled: a buffer is shorter than the rows and positions"
    );
    work.keys.resize(head_dim * TILE, 0.0);
    work.packed.resize(head_dim * TILE, 0.0);
    work.scores.resize(TILE * TILE, 0.0);
    work.sums.resize(TILE * head_dim, 0.0);
    let mut block = 0;
    while block < rows {
        let height = (rows - block).min(TILE);
        let queries = &query[block * query_stride..];
        let results = &mut out[block * out_stride..];
        tile(
            queries,
            query_stride,
            height,
            first + block,
            keys,
            values,
            start,
            stride,
            head_dim,
            scale,
            results,
            out_stride,
            work,
            fast,
        );
        block += height;
    }
}

/// One tile of up to 64 rows, whose first row is at `first`.
#[allow(clippy::too_many_arguments)]
fn tile(
    query: &[f32],
    query_stride: usize,
    height: usize,
    first: usize,
    keys: &[f32],
    values: &[f32],
    start: usize,
    stride: usize,
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
    out_stride: usize,
    work: &mut Work,
    fast: bool,
) {
    let mut maximum = [f32::NEG_INFINITY; TILE];
    let mut sum = [0.0f32; TILE];
    work.sums[..height * head_dim].fill(0.0);
    let last = first + height - 1;
    let mut begin = 0;
    while begin <= last {
        // The positions row `r` sees in this tile: `columns[r]` of them from
        // `begin`, none for a row that sits before it.
        let columns = |row: usize| -> usize {
            let position = first + row;
            if position < begin {
                0
            } else {
                (position + 1 - begin).min(TILE)
            }
        };
        let widest = columns(height - 1);
        let padded = widest.next_multiple_of(8);
        // The keys of the tile, transposed: `keys[d * TILE + j]`.
        let blocks = if fast { widest / 8 * 8 } else { 0 };
        #[cfg(target_arch = "x86_64")]
        if blocks > 0 {
            // SAFETY: `fast` says the processor has `avx2`; the blocks are whole
            // eights of the positions the assertion of `run` covered.
            unsafe {
                x86::transpose(
                    &keys[begin * stride + start..],
                    stride,
                    blocks,
                    head_dim,
                    &mut work.keys,
                );
            }
        }
        for j in blocks..widest {
            let key = &keys[(begin + j) * stride + start..][..head_dim];
            for (d, &value) in key.iter().enumerate() {
                work.keys[d * TILE + j] = value;
            }
        }
        for j in widest..padded {
            for d in 0..head_dim {
                work.keys[d * TILE + j] = 0.0;
            }
        }
        for row in 0..height {
            work.scores[row * TILE..row * TILE + padded].fill(0.0);
        }
        matrix(
            &mut work.scores,
            TILE,
            query,
            query_stride,
            &work.keys,
            TILE,
            height,
            head_dim,
            padded,
            fast,
        );
        for row in 0..height {
            let count = columns(row);
            let line = &mut work.scores[row * TILE..(row + 1) * TILE];
            if count == 0 {
                line.fill(0.0);
                continue;
            }
            for score in &mut line[..count] {
                *score = *score * scale + 0.0;
            }
            let tile_max =
                line[..count].iter().fold(
                    f32::NEG_INFINITY,
                    |best, &s| if s > best { s } else { best },
                );
            if tile_max == f32::NEG_INFINITY {
                line.fill(0.0);
                continue;
            }
            let old = maximum[row];
            let new = if old > tile_max { old } else { tile_max };
            if new > old {
                let ms = expf(old - new);
                for value in &mut work.sums[row * head_dim..(row + 1) * head_dim] {
                    *value *= ms;
                }
                sum[row] *= ms;
            }
            maximum[row] = new;
            let eights = count.next_multiple_of(8);
            line[count..eights].fill(f32::NEG_INFINITY);
            let total = vexp::exponentials(&mut line[..eights], new);
            sum[row] = (f64::from(sum[row]) + total) as f32;
            line[eights..].fill(0.0);
        }
        // The values of the tile, packed: a cache whose rows are a multiple of
        // 4 KiB apart would put the 64 of them in the same few sets of the L1.
        for j in 0..widest {
            let value = &values[(begin + j) * stride + start..][..head_dim];
            work.packed[j * head_dim..(j + 1) * head_dim].copy_from_slice(value);
        }
        matrix(
            &mut work.sums,
            head_dim,
            &work.scores,
            TILE,
            &work.packed,
            head_dim,
            height,
            widest,
            head_dim,
            fast,
        );
        begin += TILE;
    }
    for row in 0..height {
        let inverse = if sum[row] == 0.0 { 0.0 } else { 1.0 / sum[row] };
        let source = &work.sums[row * head_dim..(row + 1) * head_dim];
        for (slot, &value) in out[row * out_stride..][..head_dim].iter_mut().zip(source) {
            *slot = value * inverse;
        }
    }
}

/// `c[i][j] += a[i][k] * b[k][j]` for `i < m`, `j < n` and `k < depth` (the
/// accumulation over `k` in order, one fused multiply add per term), with the
/// rows of `c`, `a` and `b` `ldc`, `lda` and `ldb` apart. `n` is a multiple of 8.
#[allow(clippy::too_many_arguments)]
fn matrix(
    c: &mut [f32],
    ldc: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    m: usize,
    depth: usize,
    n: usize,
    fast: bool,
) {
    if m == 0 || n == 0 || depth == 0 {
        return;
    }
    assert!(n.is_multiple_of(8));
    assert!(
        (m - 1) * ldc + n <= c.len()
            && (m - 1) * lda + depth <= a.len()
            && (depth - 1) * ldb + n <= b.len()
    );
    #[cfg(target_arch = "x86_64")]
    if fast {
        // SAFETY: `fast` says the processor has `avx2` and `fma`, and the
        // assertion above checked every offset the kernel reads or writes.
        unsafe { x86::matrix(c, ldc, a, lda, b, ldb, m, depth, n) };
        return;
    }
    let _ = fast;
    for i in 0..m {
        for j in 0..n {
            let mut acc = c[i * ldc + j];
            for k in 0..depth {
                acc = b[k * ldb + j].mul_add(a[i * lda + k], acc);
            }
            c[i * ldc + j] = acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::{
        __m256, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_permute2f128_ps, _mm256_set1_ps,
        _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_unpackhi_ps, _mm256_unpacklo_ps,
    };

    /// `RM` rows by `8 * RN` columns of `c`, over `depth` terms.
    ///
    /// # Safety
    ///
    /// `avx2` and `fma`; every offset the loops reach is inside the slices.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn block<const RM: usize, const RN: usize>(
        c: *mut f32,
        ldc: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        depth: usize,
    ) {
        // SAFETY: the caller guarantees the offsets.
        unsafe {
            let mut acc = [[_mm256_loadu_ps(c); RN]; RM];
            for (i, row) in acc.iter_mut().enumerate() {
                for (r, lane) in row.iter_mut().enumerate() {
                    *lane = _mm256_loadu_ps(c.add(i * ldc + r * 8));
                }
            }
            for k in 0..depth {
                let mut wide = [_mm256_loadu_ps(b); RN];
                for (r, lane) in wide.iter_mut().enumerate() {
                    *lane = _mm256_loadu_ps(b.add(k * ldb + r * 8));
                }
                for (i, row) in acc.iter_mut().enumerate() {
                    let p: __m256 = _mm256_set1_ps(*a.add(i * lda + k));
                    for (r, lane) in row.iter_mut().enumerate() {
                        *lane = _mm256_fmadd_ps(wide[r], p, *lane);
                    }
                }
            }
            for (i, row) in acc.iter().enumerate() {
                for (r, lane) in row.iter().enumerate() {
                    _mm256_storeu_ps(c.add(i * ldc + r * 8), *lane);
                }
            }
        }
    }

    /// `out[d * 64 + j] = keys[j * stride + d]` for `j < count` (a multiple of 8) and
    /// `d < head_dim` (a multiple of 8), by blocks of 8 by 8 held in registers.
    ///
    /// # Safety
    ///
    /// `avx2`; `keys` covers `count` rows of `head_dim` at `stride`, `out` covers
    /// `head_dim * 64` and `count <= 64`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn transpose(
        keys: &[f32],
        stride: usize,
        count: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        assert!(count <= 64 && out.len() >= head_dim * 64);
        assert!(count == 0 || (count - 1) * stride + head_dim <= keys.len());
        let (source, target) = (keys.as_ptr(), out.as_mut_ptr());
        // SAFETY: every load is of eight elements of a row inside `keys` and every
        // store of eight elements of a row of `out`, by the assertions above.
        unsafe {
            for j in (0..count).step_by(8) {
                for d in (0..head_dim).step_by(8) {
                    let load = |r: usize| _mm256_loadu_ps(source.add((j + r) * stride + d));
                    let (r0, r1, r2, r3) = (load(0), load(1), load(2), load(3));
                    let (r4, r5, r6, r7) = (load(4), load(5), load(6), load(7));
                    let t0 = _mm256_unpacklo_ps(r0, r1);
                    let t1 = _mm256_unpackhi_ps(r0, r1);
                    let t2 = _mm256_unpacklo_ps(r2, r3);
                    let t3 = _mm256_unpackhi_ps(r2, r3);
                    let t4 = _mm256_unpacklo_ps(r4, r5);
                    let t5 = _mm256_unpackhi_ps(r4, r5);
                    let t6 = _mm256_unpacklo_ps(r6, r7);
                    let t7 = _mm256_unpackhi_ps(r6, r7);
                    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
                    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
                    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
                    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
                    let columns = [
                        _mm256_permute2f128_ps::<0x20>(s0, s4),
                        _mm256_permute2f128_ps::<0x20>(s1, s5),
                        _mm256_permute2f128_ps::<0x20>(s2, s6),
                        _mm256_permute2f128_ps::<0x20>(s3, s7),
                        _mm256_permute2f128_ps::<0x31>(s0, s4),
                        _mm256_permute2f128_ps::<0x31>(s1, s5),
                        _mm256_permute2f128_ps::<0x31>(s2, s6),
                        _mm256_permute2f128_ps::<0x31>(s3, s7),
                    ];
                    for (t, column) in columns.iter().enumerate() {
                        _mm256_storeu_ps(target.add((d + t) * 64 + j), *column);
                    }
                }
            }
        }
    }

    /// `simd_gemm` of ggml: the same sums, a strip of 16 columns (then 8) at a time
    /// and in it six rows at a time, then the rest in one block. Every element is
    /// its own chain of fused multiply adds, so the shape of the blocks does not
    /// change a bit.
    ///
    /// # Safety
    ///
    /// `avx2` and `fma`, and the slices cover every offset (see `super::matrix`).
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn matrix(
        c: &mut [f32],
        ldc: usize,
        a: &[f32],
        lda: usize,
        b: &[f32],
        ldb: usize,
        m: usize,
        depth: usize,
        n: usize,
    ) {
        let (c, a, b) = (c.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        let mut j = 0;
        // SAFETY: the caller guarantees the offsets.
        unsafe {
            while j < n {
                let wide = j + 16 <= n;
                let mut i = 0;
                while i + 6 <= m {
                    let (c, a) = (c.add(i * ldc + j), a.add(i * lda));
                    if wide {
                        block::<6, 2>(c, ldc, a, lda, b.add(j), ldb, depth);
                    } else {
                        block::<6, 1>(c, ldc, a, lda, b.add(j), ldb, depth);
                    }
                    i += 6;
                }
                // The rows that are left (up to five) go in one block: one at a
                // time each would be a chain of fused multiply adds that waits
                // for its own last result.
                let rest = m - i;
                let (c, a, b) = (c.add(i * ldc + j), a.add(i * lda), b.add(j));
                macro_rules! block_of {
                    ($($rows:literal),*) => {
                        match rest {
                            $($rows => if wide {
                                block::<$rows, 2>(c, ldc, a, lda, b, ldb, depth)
                            } else {
                                block::<$rows, 1>(c, ldc, a, lda, b, ldb, depth)
                            },)*
                            _ => {}
                        }
                    };
                }
                block_of!(1, 2, 3, 4, 5);
                j += if wide { 16 } else { 8 };
            }
        }
    }
}

/// The cases of `bench/gguf/ggml_flash_vectors.cpp tiled`: the flash attention of
/// ggml over batches of 64 rows or more (the tiled kernel) and over a decode step
/// of more than 512 positions, against [`rows`], [`rows_scalar`] and
/// [`crate::fattn::row`]. The number of cases, or what differed.
///
/// Every line of a case is a list of `f32` bits in hex; see the harness.
#[doc(hidden)]
pub fn check_vectors(text: &str) -> Result<usize, String> {
    let read = |line: &str| -> Result<Vec<f32>, String> {
        line.split_whitespace()
            .map(|w| {
                u32::from_str_radix(w, 16)
                    .map(f32::from_bits)
                    .map_err(|e| e.to_string())
            })
            .collect()
    };
    let mut lines = text.lines();
    let mut cases = 0;
    while let Some(head) = lines.next() {
        let words: Vec<&str> = head.split_whitespace().collect();
        if words.len() != 7 || words[0] != "case" {
            return Err(format!("bad header: {head}"));
        }
        let number = |at: usize| words[at].parse::<usize>().map_err(|e| e.to_string());
        let (n_q, n_kv, n_head, n_head_kv, dk) =
            (number(1)?, number(2)?, number(3)?, number(4)?, number(5)?);
        let scale: f32 = words[6].parse().map_err(|_| "bad scale".to_string())?;
        let mut next = || lines.next().ok_or_else(|| "missing line".to_string());
        let q = read(next()?)?;
        let k = read(next()?)?;
        let v = read(next()?)?;
        let out = read(next()?)?;
        let group = n_head / n_head_kv;
        for head_index in 0..n_head {
            let kv_head = head_index / group;
            let keys = &k[kv_head * n_kv * dk..][..n_kv * dk];
            let values = &v[kv_head * n_kv * dk..][..n_kv * dk];
            let queries = &q[head_index * n_q * dk..][..n_q * dk];
            let first = n_kv - n_q;
            let mut variants: Vec<Vec<f32>> = Vec::new();
            if n_q >= USE_FROM {
                for fast in [false, true] {
                    let mut got = vec![0.0f32; n_q * dk];
                    let mut work = Work::default();
                    let call = if fast { rows } else { rows_scalar };
                    call(
                        queries, dk, n_q, first, keys, values, 0, dk, dk, scale, &mut got, dk,
                        &mut work,
                    );
                    variants.push(got);
                }
            } else {
                let mut got = vec![0.0f32; n_q * dk];
                for (row_index, slot) in got.chunks_exact_mut(dk).enumerate() {
                    crate::fattn::row(
                        &queries[row_index * dk..][..dk],
                        keys,
                        values,
                        0,
                        dk,
                        first + row_index + 1,
                        scale,
                        slot,
                    );
                }
                variants.push(got);
            }
            for (variant, got) in variants.iter().enumerate() {
                for row in 0..n_q {
                    let want = &out[(row * n_head + head_index) * dk..][..dk];
                    let same = got[row * dk..][..dk]
                        .iter()
                        .zip(want)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    if !same {
                        return Err(format!(
                            "case {cases}, head {head_index}, row {row}, variant {variant}"
                        ));
                    }
                }
            }
        }
        cases += 1;
    }
    Ok(cases)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fattn::{round_f16_scalar, row_scalar};

    fn noise(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 3.0
            })
            .collect()
    }

    struct Case {
        query: Vec<f32>,
        keys: Vec<f32>,
        values: Vec<f32>,
    }

    fn case(rows: usize, first: usize, stride: usize, seed: u32) -> Case {
        let mut keys = noise((first + rows) * stride, seed);
        let mut values = noise((first + rows) * stride, seed + 1);
        round_f16_scalar(&mut keys);
        round_f16_scalar(&mut values);
        Case {
            query: noise(rows * 64, seed + 2),
            keys,
            values,
        }
    }

    fn compute(
        case: &Case,
        rows_count: usize,
        first: usize,
        stride: usize,
        fast: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0; rows_count * 64];
        let mut work = Work::default();
        run(
            &case.query,
            64,
            rows_count,
            first,
            &case.keys,
            &case.values,
            stride / 2,
            stride,
            64,
            0.125,
            &mut out,
            64,
            &mut work,
            fast,
        );
        out
    }

    #[test]
    fn it_matches_the_one_row_kernel_within_rounding() {
        for (rows_count, first) in [(1, 0), (5, 0), (70, 0), (130, 0), (64, 100), (9, 63)] {
            let stride = 128;
            let case = case(rows_count, first, stride, 7);
            let got = compute(&case, rows_count, first, stride, false);
            for r in 0..rows_count {
                let mut want = vec![0.0; 64];
                row_scalar(
                    &case.query[r * 64..(r + 1) * 64],
                    &case.keys,
                    &case.values,
                    stride / 2,
                    stride,
                    first + r + 1,
                    0.125,
                    &mut want,
                );
                for (g, w) in got[r * 64..(r + 1) * 64].iter().zip(&want) {
                    assert!((g - w).abs() <= 2e-5 * (1.0 + w.abs()), "{g} vs {w}");
                }
            }
        }
    }

    #[test]
    fn a_row_does_not_depend_on_the_rows_around_it() {
        let stride = 128;
        let (rows_count, first) = (150, 20);
        let case = case(rows_count, first, stride, 11);
        let whole = compute(&case, rows_count, first, stride, false);
        // The rows 70..90 alone.
        let part = Case {
            query: case.query[70 * 64..90 * 64].to_vec(),
            keys: case.keys.clone(),
            values: case.values.clone(),
        };
        let alone = compute(&part, 20, first + 70, stride, false);
        assert_eq!(alone, whole[70 * 64..90 * 64]);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_avx2_kernel_has_the_bits_of_the_plain_loops() {
        if !fast() {
            return;
        }
        for (rows_count, first) in [(1, 0), (7, 3), (64, 0), (70, 10), (200, 0), (65, 191)] {
            let stride = 128;
            let case = case(rows_count, first, stride, 3);
            let plain = compute(&case, rows_count, first, stride, false);
            let wide = compute(&case, rows_count, first, stride, true);
            assert_eq!(
                plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                wide.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn it_has_the_bits_of_the_tiled_flash_attention_of_ggml() {
        let cases = check_vectors(include_str!("fattn_tiled_vectors.txt")).unwrap();
        assert_eq!(cases, 5);
    }

    /// The vectors of a file named by `FATTN_VECTORS` (see the harness), for the
    /// shapes that are too big to commit.
    #[test]
    #[ignore = "needs FATTN_VECTORS"]
    fn the_vectors_of_a_file_have_the_bits_of_ggml() {
        let path = std::env::var("FATTN_VECTORS").unwrap();
        let text = std::fs::read_to_string(path).unwrap();
        println!("cases: {:?}", check_vectors(&text));
        check_vectors(&text).unwrap();
    }

    /// Time of the kernel for one head over a prompt of 512 rows, for the
    /// shapes of the models: `cargo test --release -- --ignored --nocapture
    /// times`.
    #[test]
    #[ignore = "a timing, not a test"]
    fn times_of_one_head_over_512_rows() {
        for (dk, groups) in [(64usize, 3usize), (128, 8)] {
            let stride = dk * groups;
            let rows_count = 512;
            let case = {
                let mut keys = noise(rows_count * stride, 5);
                let mut values = noise(rows_count * stride, 6);
                round_f16_scalar(&mut keys);
                round_f16_scalar(&mut values);
                (noise(rows_count * dk, 7), keys, values)
            };
            let mut out = vec![0.0f32; rows_count * dk];
            let mut work = Work::default();
            let mut best = f64::MAX;
            for _ in 0..30 {
                let begin = std::time::Instant::now();
                rows(
                    &case.0, dk, rows_count, 0, &case.1, &case.2, 0, stride, dk, 0.125, &mut out,
                    dk, &mut work,
                );
                best = best.min(begin.elapsed().as_secs_f64());
            }
            println!("dk {dk}: {:.3} ms per head", best * 1e3);
        }
    }
}
