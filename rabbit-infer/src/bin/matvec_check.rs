// SPDX-License-Identifier: GPL-2.0-only
//! Self-check of the vector kernels, for the guest.
//!
//! The check has two parts. For every path the processor offers, the first
//! runs the eight and four bit products over a set of shapes with
//! deterministic pseudo random data and compares the bits of the result with
//! the canonical scalar kernel. It prints one line per path:
//!
//! ```text
//! MATVEC q8 path=<name> shapes=<n> bit_exact=<true|false>
//! MATVEC q8int path=<name> shapes=<n> bit_exact=<true|false>
//! MATVEC attn shapes=<n> bit_exact=<true|false>
//! MATVEC silu shapes=<n> bit_exact=<true|false>
//! MATVEC softmax shapes=<n> bit_exact=<true|false>
//! MATVEC rope shapes=<n> bit_exact=<true|false>
//! MATVEC fattn shapes=<n> bit_exact=<true|false>
//! MATVEC fattn_tiled shapes=<n> bit_exact=<true|false>
//! MATVEC expf shapes=<n> bit_exact=<true|false>
//! MATVEC q4 path=<name> shapes=<n> bit_exact=<true|false>
//! ```
//!
//! The second decodes whole prompts with the model of the initramfs on every
//! path, for every weight format the initramfs carries (`/model.safetensors`
//! is bfloat16, `/model-q8.safetensors` and `/model-q4.safetensors` are its
//! quantized copies), through the same `Model` and `Session` the runtime uses.
//! The path of the products is set for the process with
//! `matvec::set_path_limit`, which this program may do because it has one
//! thread. Every path is compared with the scalar path:
//!
//! ```text
//! MATVEC model format=<bf16|q8|q4> path=<name> prompts=<n> steps=<n> tokens_equal=<true|false> max_abs_logit_diff=<f> undecided=<n>
//! ```
//!
//! `max_abs_logit_diff` is the largest difference of any logit of any step
//! against the scalar path, 0 when every logit is bit exact. A step is
//! undecided when the margin between the two best logits of the scalar run is
//! below twice the largest difference of that step: equal tokens say nothing
//! there. Both numbers are taken over the steps where the two runs have the
//! same input, that is up to and including the first step whose token differs.
//! A token that differs is printed on a `MATVEC model MISMATCH` line.
//!
//! For every format and prompt, the tokens of the run on the detected path, the
//! best one the processor offers on this boot, are printed whole:
//!
//! ```text
//! MATVEC tokens format=<bf16|q8|q4> prompt=<i> ids=<64 comma separated ids>
//! ```
//!
//! `make matvec-check` writes these lines to a file, so that two boots with
//! different processor flags can be compared with each other.
//!
//! The third part is the proof of the GGUF reader (`rabbit_infer::gguf_twin`).
//! `/model.safetensors` and `/model.gguf` hold the same synthetic weights, the
//! second as the `llama.cpp` converter writes them, with the rows of the query
//! and key projections permuted, and `/model-nopermute.gguf` is the same file
//! without the permutation. The checkpoint runs with the split half RoPE and the
//! GGUF file with adjacent pairs and no un-permutation; the two must decode the
//! same tokens. Two wrong readings must not, or the model is too insensitive to
//! prove anything:
//!
//! ```text
//! GGUF files format=<f32|q8> twin=<path> gguf=<path> unpermuted=<path>
//! GGUF twin format=<f32|q8> prompts=<n> steps=<n> tokens_equal=<true|false> max_abs_logit_diff=<f> undecided=<n> bit_exact=<true|false>
//! GGUF margin format=<f32|q8> min_top2=<f> prompts=<n> steps=<n>
//! GGUF negative_control format=<f32|q8> <split_half_rope|no_permutation> detected=<true|false> prompts_differing=<n> max_abs_logit_diff=<f>
//! ```
//!
//! The proof runs twice. `format=f32` is the one above. `format=q8` is the same
//! proof for a GGUF file whose matrices are `Q8_0` (`/model-q8.gguf` and
//! `/model-q8-nopermute.gguf`), against `/model-q8-twin.safetensors`, the
//! `Q8B32` checkpoint made of the very same quantized bytes with the rows of the
//! query and key projections in the order of the checkpoint. Both go through
//! the same `matvec_q8` kernel, so only the order of the sum of an attention
//! score differs.
//!
//! `GGUF OK` follows only when the twin lines hold and both controls were
//! detected, for both formats.
//!
//! The last lines are `MATVEC model OK`, only when every token is equal, and
//! `MATVEC OK checked=<paths> skipped=<paths>`, only when every part passed. The
//! exit status is nonzero otherwise. The binary is packed into an initramfs by
//! `make matvec-check`, so the x86 kernels run on the processor of the guest.

#![deny(unsafe_op_in_unsafe_fn)]

use rabbit_infer::matvec::{
    detected, matvec_q4_scalar, matvec_q4_with, matvec_q8_scalar, matvec_q8_with, select, Path,
    ROW_TILE,
};
use rabbit_infer::quant::{f32_to_half, BLOCK, BLOCK_BYTES, Q8_BLOCK_BYTES};

/// The paths with a kernel of their own for this format, lowest first.
const PATHS: &[Path] = &[
    Path::Scalar,
    #[cfg(target_arch = "x86_64")]
    Path::Sse2,
    #[cfg(target_arch = "x86_64")]
    Path::Avx2,
];

/// A small linear congruential generator.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 24
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() & 0xff_ffff) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

/// A matrix of `blocks` random blocks. The awkward form uses zero, negative,
/// subnormal and large scales and both ends of the `i8` range.
fn matrix(stream: &mut Stream, blocks: usize, awkward: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(blocks * Q8_BLOCK_BYTES);
    for _ in 0..blocks {
        let half = match (awkward, stream.next() % 6) {
            (true, 0) => 0x0000,
            (true, 1) => 0x8000,
            (true, 2) => 0x0001 + (stream.next() as u16 & 0x03ff),
            (true, 3) => 0x7bff,
            _ => f32_to_half(stream.unit() * 2.0),
        };
        bytes.extend_from_slice(&half.to_le_bytes());
        for _ in 0..BLOCK {
            bytes.push(match (awkward, stream.next() % 8) {
                (true, 0) => 0x80,
                (true, 1) => 0x7f,
                (true, 2) => 0x00,
                (true, 3) => 0xff,
                _ => stream.next() as u8,
            });
        }
    }
    bytes
}

/// A four bit matrix of `blocks` random blocks. The awkward form uses zero,
/// negative, subnormal and large scales and often the extreme nibbles.
fn matrix_q4(stream: &mut Stream, blocks: usize, awkward: bool) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(blocks * BLOCK_BYTES);
    for _ in 0..blocks {
        let half = match (awkward, stream.next() % 6) {
            (true, 0) => 0x0000,
            (true, 1) => 0x8000,
            (true, 2) => 0x0001 + (stream.next() as u16 & 0x03ff),
            (true, 3) => 0x7bff,
            _ => f32_to_half(stream.unit() * 2.0),
        };
        bytes.extend_from_slice(&half.to_le_bytes());
        for _ in 0..BLOCK / 2 {
            bytes.push(match (awkward, stream.next() % 8) {
                (true, 0) => 0x88,
                (true, 1) => 0x77,
                (true, 2) => 0x00,
                (true, 3) => 0xff,
                _ => stream.next() as u8,
            });
        }
    }
    bytes
}

/// An input of `columns` values. The awkward form has signed zeros,
/// subnormals and large and small magnitudes.
fn input(stream: &mut Stream, columns: usize, awkward: bool) -> Vec<f32> {
    (0..columns)
        .map(|index| match (awkward, stream.next() % 9) {
            (true, 0) => -0.0,
            (true, 1) => 0.0,
            (true, 2) => f32::from_bits(1 + (stream.next() as u32 & 0x3f_ffff)),
            (true, 3) => -f32::from_bits(1 + (stream.next() as u32 & 0x3f_ffff)),
            (true, 4) => stream.unit() * 1.0e18,
            (true, 5) => stream.unit() * 1.0e-30,
            (true, _) => stream.unit() * 4.0 + (index % 3) as f32,
            (false, _) => stream.unit() * 4.0,
        })
        .collect()
}

/// Run every eight bit shape on `path`; the number of shapes and whether all
/// were exact.
fn check_q8(path: Path) -> (usize, bool) {
    let mut stream = Stream(0x00c0_ffee_f00d_0001);
    let mut shapes = 0;
    let mut exact = select(path) == path;
    for rows in [1usize, 3, ROW_TILE, ROW_TILE + 1, 37] {
        for blocks in [1usize, 2, 3, 18, 48] {
            for awkward in [false, true] {
                let columns = blocks * BLOCK;
                let weights = matrix(&mut stream, rows * blocks, awkward);
                let input = input(&mut stream, columns, awkward);
                let mut expected = vec![0.0f32; rows];
                let mut actual = vec![0.0f32; rows];
                shapes += 1;
                let done = matvec_q8_scalar(&weights, rows, columns, &input, &mut expected)
                    .and_then(|()| {
                        matvec_q8_with(path, &weights, rows, columns, &input, &mut actual)
                    });
                if done.is_err()
                    || expected
                        .iter()
                        .zip(&actual)
                        .any(|(left, right)| left.to_bits() != right.to_bits())
                {
                    exact = false;
                }
            }
        }
    }
    // Every one of the 256 byte values as a weight, so the sign extension of
    // each kernel is checked for all of them and not by sampling.
    let sweep: Vec<u8> = (0..8)
        .flat_map(|block| {
            let scale = 0x3c00u16.to_le_bytes(); // 1.0
            let weights = (0..BLOCK).map(move |index| (block * BLOCK + index) as u8);
            scale.into_iter().chain(weights)
        })
        .collect();
    let columns = 8 * BLOCK;
    let input = input(&mut stream, columns, false);
    let mut expected = [0.0f32; 1];
    let mut actual = [0.0f32; 1];
    shapes += 1;
    let done = matvec_q8_scalar(&sweep, 1, columns, &input, &mut expected)
        .and_then(|()| matvec_q8_with(path, &sweep, 1, columns, &input, &mut actual));
    if done.is_err() || expected[0].to_bits() != actual[0].to_bits() {
        exact = false;
    }
    (shapes, exact)
}

/// Run every shape of the integer product on `path` against the scalar order of
/// `q8int`, with one to four tokens, the awkward weights and the awkward inputs.
fn check_q8int(path: Path) -> (usize, bool) {
    use rabbit_infer::q8int::{
        matmul_scalar, matmul_variant, matmul_with, set_batch_shape, Activation,
        DEFAULT_BATCH_SHAPE,
    };
    let mut stream = Stream(0x00c0_ffee_f00d_0003);
    let mut shapes = 0;
    let mut exact = select(path) == path;
    for rows in [1usize, 3, ROW_TILE, ROW_TILE + 1, 37] {
        for blocks in [1usize, 2, 18, 48, 49, 100] {
            for tokens in [1usize, 2, 4] {
                let columns = blocks * BLOCK;
                let weights = matrix(&mut stream, rows * blocks, true);
                let mut acts = Vec::new();
                for _ in 0..tokens {
                    let values = input(&mut stream, columns, false);
                    let Ok(mut act) = Activation::new(columns) else {
                        return (shapes, false);
                    };
                    exact &= act.quantize(&values).is_ok();
                    // The quantizer of the path has the bytes and the scales of
                    // the scalar one.
                    let Ok(mut slow) = Activation::new(columns) else {
                        return (shapes, false);
                    };
                    exact &= slow.quantize_scalar(&values).is_ok()
                        && format!("{act:?}") == format!("{slow:?}");
                    acts.push(act);
                }
                let mut expected = vec![0.0f32; rows * tokens];
                let mut actual = vec![0.0f32; rows * tokens];
                shapes += 1;
                let done = matmul_scalar(&weights, rows, columns, &acts, &mut expected)
                    .and_then(|()| matmul_with(path, &weights, rows, columns, &acts, &mut actual));
                if done.is_err()
                    || expected
                        .iter()
                        .zip(&actual)
                        .any(|(left, right)| left.to_bits() != right.to_bits())
                {
                    exact = false;
                }
                // The shapes of the same kernel that the benchmark tries, with
                // four rows and the scales converted together.
                if path == Path::Avx2 {
                    // The shape the runtime picks by config reaches the same
                    // kernels through `matmul_with`.
                    for code in 0..=7 {
                        let mut other = vec![0.0f32; rows * tokens];
                        shapes += 1;
                        exact &= set_batch_shape(code).is_ok()
                            && matmul_with(path, &weights, rows, columns, &acts, &mut other)
                                .is_ok()
                            && expected
                                .iter()
                                .zip(&other)
                                .all(|(left, right)| left.to_bits() == right.to_bits());
                    }
                    exact &= set_batch_shape(DEFAULT_BATCH_SHAPE).is_ok();
                    for shape in [(4, 1, 16), (4, 2, 16), (4, 3, 16)] {
                        let mut other = vec![0.0f32; rows * tokens];
                        shapes += 1;
                        if matmul_variant(&weights, rows, columns, &acts, &mut other, shape)
                            .is_err()
                            || expected
                                .iter()
                                .zip(&other)
                                .any(|(left, right)| left.to_bits() != right.to_bits())
                        {
                            exact = false;
                        }
                    }
                }
            }
        }
    }
    (shapes, exact)
}

/// The scores and the weighted values of the attention against the scalar order,
/// with the head sizes of the real models and some that are not a multiple of
/// eight; the number of shapes and whether all were exact.
fn check_attention() -> (usize, bool) {
    use rabbit_infer::attn::{scores, scores_scalar, weighted, weighted_scalar};
    let mut stream = Stream(0x00c0_ffee_f00d_0005);
    let mut shapes = 0;
    let mut exact = true;
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for size in [8usize, 12, 64, 72, 128] {
        for positions in [1usize, 3, 4, 5, 31, 123] {
            let stride = size * 3;
            let start = size;
            let query = input(&mut stream, size, false);
            let keys = input(&mut stream, positions * stride + 2 * size, true);
            let mut fast = vec![0.0f32; positions];
            let mut slow = vec![0.0f32; positions];
            scores(&query, &keys, start, stride, 0.125, &mut fast);
            scores_scalar(&query, &keys, start, stride, 0.125, &mut slow);
            let weights = input(&mut stream, positions, false);
            let mut sum_fast = input(&mut stream, size, false);
            let mut sum_slow = sum_fast.clone();
            weighted(&weights, &keys, start, stride, &mut sum_fast);
            weighted_scalar(&weights, &keys, start, stride, &mut sum_slow);
            shapes += 1;
            exact &= bits(&fast) == bits(&slow) && bits(&sum_fast) == bits(&sum_slow);
        }
    }
    (shapes, exact)
}

/// The SiLU of the feed forward block: the AVX2 kernel against the scalar model
/// of `ggml_v_expf`, over every region of the routine. The number of lengths
/// checked and whether the bits were equal.
fn check_silu() -> (usize, bool) {
    use rabbit_infer::vexp::{silu_mul, silu_mul_model};
    let mut stream = Stream(0x00c0_ffee_f00d_0006);
    let mut shapes = 0;
    let mut exact = true;
    for length in [1usize, 7, 8, 9, 64, 1536, 6147] {
        for scale in [0.5f32, 4.0, 60.0, 130.0] {
            let gate: Vec<f32> = input(&mut stream, length, true)
                .iter()
                .map(|value| value * scale)
                .collect();
            let up = input(&mut stream, length, false);
            let mut fast = gate.clone();
            let mut slow = gate;
            silu_mul(&mut fast, &up);
            silu_mul_model(&mut slow, &up);
            shapes += 1;
            exact &= fast
                .iter()
                .zip(&slow)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
        }
    }
    (shapes, exact)
}

/// The softmax of the attention: the AVX2 kernel against the scalar model of
/// `ggml_vec_soft_max_f32`. The number of lengths checked and whether the bits
/// were equal.
fn check_softmax() -> (usize, bool) {
    use rabbit_infer::vexp::{softmax, softmax_model};
    let mut stream = Stream(0x00c0_ffee_f00d_0007);
    let mut shapes = 0;
    let mut exact = true;
    for length in [1usize, 5, 8, 9, 16, 59, 64, 123, 1000] {
        for scale in [0.1f32, 1.0, 9.0, 60.0] {
            let source: Vec<f32> = input(&mut stream, length, false)
                .iter()
                .map(|value| value * scale)
                .collect();
            let mut fast = source.clone();
            let mut slow = source;
            shapes += 1;
            exact &= softmax(&mut fast).is_ok() == softmax_model(&mut slow).is_ok()
                && fast
                    .iter()
                    .zip(&slow)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
        }
    }
    (shapes, exact)
}

/// The rotation of a head: the AVX2 kernels, for neighbouring pairs and for the
/// two halves, against the scalar loop. The number of shapes and whether the
/// bits were equal.
fn check_rope() -> (usize, bool) {
    use rabbit_infer::math::{rope_angles, rope_with, rope_with_scalar};
    let mut stream = Stream(0x00c0_ffee_f00d_0008);
    let mut shapes = 0;
    let mut exact = true;
    for dimension in [16usize, 32, 64, 128] {
        for position in [0usize, 1, 17, 580, 4000] {
            let half = dimension / 2;
            let (mut sin, mut cos) = (vec![0.0f32; half], vec![0.0f32; half]);
            rope_angles(position, 10_000.0, dimension, &mut sin, &mut cos);
            for interleaved in [false, true] {
                let source = input(&mut stream, dimension, false);
                let mut fast = source.clone();
                let mut slow = source;
                shapes += 1;
                rope_with(&mut fast, &sin, &cos, interleaved);
                rope_with_scalar(&mut slow, &sin, &cos, interleaved);
                exact &= fast
                    .iter()
                    .zip(&slow)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            }
        }
    }
    (shapes, exact)
}

/// The exponential of glibc four at a time against one at a time, for arguments
/// in and out of the range of the polynomial. The number of lengths and whether
/// the bits were equal.
fn check_expf() -> (usize, bool) {
    use rabbit_infer::glibc::{expf, expf_in_place};
    let mut stream = Stream(0x00c0_ffee_f00d_000a);
    let mut shapes = 0;
    let mut exact = true;
    for length in [1usize, 3, 4, 5, 8, 63, 64, 257, 1000] {
        let mut values: Vec<f32> = input(&mut stream, length, false)
            .iter()
            .enumerate()
            .map(|(index, value)| match index % 11 {
                0 => -value * 30.0,
                1 => value * 40.0,
                2 => -value * 3.0,
                3 => f32::NEG_INFINITY,
                4 => -value * 120.0,
                _ => -value,
            })
            .collect();
        let expected: Vec<f32> = values.iter().map(|value| expf(*value)).collect();
        expf_in_place(&mut values);
        shapes += 1;
        exact &= values
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    }
    (shapes, exact)
}

/// One row of the flash attention of ggml: the AVX2 kernel against the scalar
/// one, for head sizes and positions that cross the vectors. The number of
/// shapes and whether the bits were equal.
fn check_fattn() -> (usize, bool) {
    use rabbit_infer::fattn::{round_f16, row, row_scalar};
    let mut stream = Stream(0x00c0_ffee_f00d_0009);
    let mut shapes = 0;
    let mut exact = true;
    for (dk, dv) in [(32usize, 32usize), (64, 64), (128, 128), (64, 32)] {
        for positions in [1usize, 2, 3, 7, 40, 123, 513] {
            let stride = dk.max(dv) + 32;
            let mut keys = input(&mut stream, stride * positions, false);
            let mut values = input(&mut stream, stride * positions, false);
            round_f16(&mut keys);
            round_f16(&mut values);
            let query = input(&mut stream, dk, false);
            let scale = 1.0 / (dk as f32).sqrt();
            let mut fast = vec![0.0f32; dv];
            let mut slow = vec![0.0f32; dv];
            row(
                &query, &keys, &values, 32, stride, positions, scale, &mut fast,
            );
            row_scalar(
                &query, &keys, &values, 32, stride, positions, scale, &mut slow,
            );
            shapes += 1;
            exact &= fast
                .iter()
                .zip(&slow)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        }
    }
    (shapes, exact)
}

/// The tiled flash attention of ggml: the AVX2 kernel against the scalar one for
/// shapes that cross the tiles, and both against the bits of ggml itself (the
/// vectors of `bench/gguf/ggml_flash_vectors.cpp tiled`).
fn check_fattn_tiled() -> (usize, bool) {
    use rabbit_infer::fattn::round_f16;
    use rabbit_infer::fattn_tiled::{check_vectors, rows, rows_scalar, Work};
    let mut stream = Stream(0x00c0_ffee_f00d_000a);
    let mut shapes = 0;
    let mut exact = true;
    let mut work = Work::default();
    for dk in [32usize, 64, 128] {
        for (count, first) in [
            (1usize, 0usize),
            (7, 60),
            (64, 0),
            (70, 5),
            (130, 200),
            (65, 191),
        ] {
            let stride = dk + 16;
            let positions = first + count;
            let mut keys = input(&mut stream, stride * positions, false);
            let mut values = input(&mut stream, stride * positions, false);
            round_f16(&mut keys);
            round_f16(&mut values);
            let query = input(&mut stream, count * dk, false);
            let scale = 1.0 / (dk as f32).sqrt();
            let mut fast = vec![0.0f32; count * dk];
            let mut slow = vec![0.0f32; count * dk];
            rows(
                &query, dk, count, first, &keys, &values, 8, stride, dk, scale, &mut fast, dk,
                &mut work,
            );
            rows_scalar(
                &query, dk, count, first, &keys, &values, 8, stride, dk, scale, &mut slow, dk,
                &mut work,
            );
            shapes += 1;
            exact &= fast
                .iter()
                .zip(&slow)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        }
    }
    match check_vectors(include_str!("../fattn_tiled_vectors.txt")) {
        Ok(cases) => shapes += cases,
        Err(why) => {
            println!("MATVEC fattn_tiled differs from ggml: {why}");
            exact = false;
        }
    }
    (shapes, exact)
}

/// Run every four bit shape on `path`; the number of shapes and whether all
/// were exact.
fn check_q4(path: Path) -> (usize, bool) {
    let mut stream = Stream(0x00c0_ffee_f00d_0004);
    let mut shapes = 0;
    let mut exact = select(path) == path;
    for rows in [1usize, 3, ROW_TILE, ROW_TILE + 1, 37] {
        for blocks in [1usize, 2, 3, 18, 48] {
            for awkward in [false, true] {
                let columns = blocks * BLOCK;
                let weights = matrix_q4(&mut stream, rows * blocks, awkward);
                let input = input(&mut stream, columns, awkward);
                let mut expected = vec![0.0f32; rows];
                let mut actual = vec![0.0f32; rows];
                shapes += 1;
                let done = matvec_q4_scalar(&weights, rows, columns, &input, &mut expected)
                    .and_then(|()| {
                        matvec_q4_with(path, &weights, rows, columns, &input, &mut actual)
                    });
                if done.is_err()
                    || expected
                        .iter()
                        .zip(&actual)
                        .any(|(left, right)| left.to_bits() != right.to_bits())
                {
                    exact = false;
                }
            }
        }
    }
    // 256 packed bytes over 16 blocks with every byte value once, so each of
    // the 16 nibble values is checked in the even and in the odd position and
    // the sign extension of each is covered exhaustively, not by sampling.
    let sweep: Vec<u8> = (0..16)
        .flat_map(|block| {
            let scale = 0x3c00u16.to_le_bytes(); // 1.0
            let packed = (0..BLOCK / 2).map(move |index| (block * (BLOCK / 2) + index) as u8);
            scale.into_iter().chain(packed)
        })
        .collect();
    let columns = 16 * BLOCK;
    let input = input(&mut stream, columns, false);
    let mut expected = [0.0f32; 1];
    let mut actual = [0.0f32; 1];
    shapes += 1;
    let done = matvec_q4_scalar(&sweep, 1, columns, &input, &mut expected)
        .and_then(|()| matvec_q4_with(path, &sweep, 1, columns, &input, &mut actual));
    if done.is_err() || expected[0].to_bits() != actual[0].to_bits() {
        exact = false;
    }
    (shapes, exact)
}

/// The decoding of whole prompts on every path, for every weight format.
#[cfg(target_os = "linux")]
mod model_check {
    use std::io::Read;

    use rabbit_infer::config::Config;
    use rabbit_infer::error::{Error, Result};
    use rabbit_infer::mapping::{open_readonly, open_readonly_optional};
    use rabbit_infer::math::argmax;
    use rabbit_infer::matvec::{self, detected, Path};
    use rabbit_infer::model::{Model, ModelFile};
    use rabbit_infer::{paths, reference};

    use super::{Stream, PATHS};

    /// The steps decoded per prompt, and the lengths of the prefix each summary
    /// line covers. The short summary is a prefix of the long one.
    const STEPS: usize = 64;
    const SUMMARIES: [usize; 2] = [8, STEPS];

    /// Lengths of the deterministic synthetic prompts.
    const SYNTHETIC_LENGTHS: [usize; 5] = [1, 3, 12, 30, 61];

    /// The weight formats and the file each one is read from.
    const FORMATS: [(&str, &str); 3] = [
        ("bf16", paths::MODEL_PATH),
        ("q8", "/model-q8.safetensors"),
        ("q4", "/model-q4.safetensors"),
    ];

    /// One greedy decoding: per step the token and the two best logits, and
    /// every logit the token was chosen from.
    struct Run {
        tokens: Vec<u32>,
        top: Vec<f32>,
        second: Vec<f32>,
        logits: Vec<f32>,
    }

    /// The best and the second best of `logits`.
    fn two_best(logits: &[f32]) -> (f32, f32) {
        let best = argmax(logits).unwrap_or(0);
        let second = logits
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != best)
            .map(|(_, value)| *value)
            .fold(f32::NEG_INFINITY, f32::max);
        (logits.get(best).copied().unwrap_or(f32::NAN), second)
    }

    /// Decode `STEPS` tokens after `prompt` on `path`, whatever the token is:
    /// the end of sequence token does not stop the run, so every path decodes
    /// the same number of steps.
    fn decode(model: &Model<'_>, prompt: &[u32], path: Path) -> Result<Run> {
        matvec::set_path_limit(Some(path));
        if matvec::active() != path {
            return Err(Error::new(format!(
                "the limit {} did not take effect, the products run on {}",
                path.name(),
                matvec::active().name()
            )));
        }
        let vocab = model.dims().vocab;
        let mut session = model.session(prompt.len() + STEPS)?;
        for &token in prompt {
            session.forward(token)?;
        }
        let mut run = Run {
            tokens: Vec::with_capacity(STEPS),
            top: Vec::with_capacity(STEPS),
            second: Vec::with_capacity(STEPS),
            logits: Vec::with_capacity(STEPS * vocab),
        };
        for step in 0..STEPS {
            let logits = session.logits();
            let (top, second) = two_best(logits);
            run.top.push(top);
            run.second.push(second);
            run.logits.extend_from_slice(logits);
            let token = session.sample()?;
            run.tokens.push(token);
            if step + 1 < STEPS {
                session.forward(token)?;
            }
        }
        Ok(run)
    }

    /// What one summary line reports.
    #[derive(Default)]
    struct Tally {
        prompts: usize,
        tokens_equal: bool,
        max_abs_logit_diff: f64,
        undecided: usize,
    }

    /// The difference of two logits; a NaN or an infinity on one side only is
    /// an infinite difference, so it can never pass as small.
    fn difference(left: f32, right: f32) -> f64 {
        if left.to_bits() == right.to_bits() {
            return 0.0;
        }
        let difference = (f64::from(left) - f64::from(right)).abs();
        if difference.is_nan() {
            f64::INFINITY
        } else {
            difference
        }
    }

    /// Where a comparison happens, for the lines it prints.
    struct Site<'a> {
        format: &'a str,
        path: &'a str,
        prompt: usize,
        length: usize,
    }

    /// Compare the first `steps` steps of `run` with those of the scalar run of
    /// the same prompt, up to and including the first step with another token.
    /// A different token is printed with where it happened and its margin; the
    /// longest summary covers every step, so only it prints.
    fn add(tally: &mut Tally, site: &Site<'_>, steps: usize, reference: &Run, run: &Run) {
        let vocab = reference.logits.len() / STEPS;
        tally.prompts += 1;
        for step in 0..steps {
            let expected = &reference.logits[step * vocab..(step + 1) * vocab];
            let actual = &run.logits[step * vocab..(step + 1) * vocab];
            let largest = expected
                .iter()
                .zip(actual)
                .map(|(left, right)| difference(*left, *right))
                .fold(0.0f64, f64::max);
            let margin = f64::from(reference.top[step]) - f64::from(reference.second[step]);
            tally.max_abs_logit_diff = tally.max_abs_logit_diff.max(largest);
            // A tie after the error can flip the first index that wins the
            // argmax, so the border counts as undecided.
            if largest > 0.0 && margin <= 2.0 * largest {
                tally.undecided += 1;
            }
            // A degenerate model can give the same NaN on every path and the
            // same token; that is not a pass.
            if expected
                .iter()
                .chain(actual)
                .any(|value| !value.is_finite())
            {
                tally.tokens_equal = false;
                if steps == STEPS {
                    println!(
                        "MATVEC model MISMATCH non_finite format={} path={} prompt={} step={step}",
                        site.format, site.path, site.prompt
                    );
                }
            }
            if reference.tokens[step] != run.tokens[step] {
                tally.tokens_equal = false;
                if steps == STEPS {
                    println!(
                        "MATVEC model MISMATCH format={} path={} prompt={} prompt_len={} step={step} scalar_token={} path_token={} scalar_top={} scalar_second={} path_top={} path_second={} margin={margin} step_logit_diff={largest}",
                        site.format,
                        site.path,
                        site.prompt,
                        site.length,
                        reference.tokens[step],
                        run.tokens[step],
                        reference.top[step],
                        reference.second[step],
                        run.top[step],
                        run.second[step],
                    );
                }
                break;
            }
        }
    }

    /// The prompts: the reference one, the one of the config when it has one,
    /// and deterministic sequences of different lengths over the vocabulary.
    fn prompts(config: &Config, vocab: usize) -> Vec<Vec<u32>> {
        let mut prompts = vec![reference::PROMPT_IDS.to_vec()];
        if let Some(ids) = config.prompt_ids.as_deref() {
            prompts.push(ids.to_vec());
        }
        let mut stream = Stream(0x00c0_ffee_0000_0029);
        for length in SYNTHETIC_LENGTHS {
            prompts.push(
                (0..length)
                    .map(|_| (stream.next() % vocab as u64) as u32)
                    .collect(),
            );
        }
        prompts
    }

    /// Decode every prompt on every path with the model of one format, and
    /// print the summary lines. `true` when the format passed.
    fn check_format(name: &str, model_path: &str, config: &Config) -> Result<bool> {
        let file = ModelFile::open(model_path)?;
        let model = Model::new(&file, config)?;
        let vocab = model.dims().vocab;
        let prompts = prompts(config, vocab);
        if prompts
            .iter()
            .any(|prompt| prompt.iter().any(|&token| token as usize >= vocab))
        {
            return Err(Error::new("a prompt token is outside the vocabulary"));
        }
        let mut tallies: Vec<Vec<Tally>> = PATHS
            .iter()
            .map(|_| {
                SUMMARIES
                    .iter()
                    .map(|_| Tally {
                        tokens_equal: true,
                        ..Tally::default()
                    })
                    .collect()
            })
            .collect();
        for (index, prompt) in prompts.iter().enumerate() {
            let reference = decode(&model, prompt, Path::Scalar)?;
            for (position, &path) in PATHS.iter().enumerate() {
                if path > detected() {
                    continue;
                }
                let run = if path == Path::Scalar {
                    None
                } else {
                    Some(decode(&model, prompt, path)?)
                };
                if path == detected() {
                    let ids: Vec<String> = run
                        .as_ref()
                        .unwrap_or(&reference)
                        .tokens
                        .iter()
                        .map(u32::to_string)
                        .collect();
                    println!(
                        "MATVEC tokens format={name} prompt={index} ids={}",
                        ids.join(",")
                    );
                }
                let site = Site {
                    format: name,
                    path: path.name(),
                    prompt: index,
                    length: prompt.len(),
                };
                for (tally, &steps) in tallies[position].iter_mut().zip(&SUMMARIES) {
                    add(
                        tally,
                        &site,
                        steps,
                        &reference,
                        run.as_ref().unwrap_or(&reference),
                    );
                }
            }
        }
        let mut passed = true;
        for (position, &path) in PATHS.iter().enumerate() {
            if path > detected() {
                println!("MATVEC model format={name} path={} skipped", path.name());
                continue;
            }
            for (tally, &steps) in tallies[position].iter().zip(&SUMMARIES) {
                println!(
                    "MATVEC model format={name} path={} prompts={} steps={steps} tokens_equal={} max_abs_logit_diff={} undecided={}",
                    path.name(),
                    tally.prompts,
                    tally.tokens_equal,
                    tally.max_abs_logit_diff,
                    tally.undecided,
                );
                passed &= tally.tokens_equal;
            }
        }
        Ok(passed)
    }

    /// Run the whole model check. `true` when every format and path passed.
    pub fn run() -> bool {
        let outcome = (|| -> Result<bool> {
            let mut bytes = Vec::new();
            open_readonly(paths::CONFIG_PATH)?.read_to_end(&mut bytes)?;
            let config = Config::parse(&bytes)?;
            let mut all = true;
            for (name, path) in FORMATS {
                if name != "bf16" && open_readonly_optional(path)?.is_none() {
                    println!("MATVEC model format={name} absent");
                    continue;
                }
                println!("MATVEC model format={name} file={path}");
                all &= check_format(name, path, &config)?;
            }
            Ok(all)
        })();
        // The limit is for this check only; the rest of the program and a
        // reader of the code see the products back on the detected path.
        matvec::set_path_limit(None);
        match outcome {
            Ok(true) => {
                println!("MATVEC model OK");
                true
            }
            Ok(false) => {
                println!("MATVEC model FAIL tokens differ");
                false
            }
            Err(error) => {
                println!("MATVEC model ERR {error}");
                false
            }
        }
    }
}

/// The proof of the GGUF reader, on the files of the initramfs.
#[cfg(target_os = "linux")]
mod gguf_check {
    use std::io::Read;

    use rabbit_infer::config::Config;
    use rabbit_infer::error::Result;
    use rabbit_infer::gguf_twin;
    use rabbit_infer::mapping::open_readonly;
    use rabbit_infer::model::ModelFile;
    use rabbit_infer::paths;

    /// The GGUF file written without the permutation of the converter.
    const UNPERMUTED_PATH: &str = "/model-nopermute.gguf";
    /// The same files with the matrices in `Q8_0`, and the `Q8B32` checkpoint of
    /// the same quantized bytes.
    const Q8_GGUF_PATH: &str = "/model-q8.gguf";
    const Q8_UNPERMUTED_PATH: &str = "/model-q8-nopermute.gguf";
    const Q8_TWIN_PATH: &str = "/model-q8-twin.safetensors";

    /// Run one proof and print its lines. `true` when it holds.
    fn prove(
        format: &'static str,
        twin_path: &str,
        gguf_path: &str,
        unpermuted_path: &str,
    ) -> bool {
        let outcome = (|| -> Result<gguf_twin::Report> {
            let mut bytes = Vec::new();
            open_readonly(paths::CONFIG_PATH)?.read_to_end(&mut bytes)?;
            let config = Config::parse(&bytes)?;
            let twin = ModelFile::open(twin_path)?;
            let gguf = ModelFile::open_gguf(gguf_path)?;
            let unpermuted = ModelFile::open_gguf(unpermuted_path)?;
            println!(
                "GGUF files format={format} twin={twin_path} gguf={gguf_path} unpermuted={unpermuted_path}"
            );
            let prompts = gguf_twin::prompts(&config);
            gguf_twin::prove(&twin, &config, &gguf, &unpermuted, &prompts, format)
        })();
        match outcome {
            Ok(report) => {
                for line in report.lines() {
                    println!("{line}");
                }
                report.ok()
            }
            Err(error) => {
                println!("GGUF ERR format={format} {error}");
                false
            }
        }
    }

    /// Run both proofs and print `GGUF OK` when both hold. `true` when they do.
    pub fn run() -> bool {
        let f32_holds = prove("f32", paths::MODEL_PATH, paths::GGUF_PATH, UNPERMUTED_PATH);
        let q8_holds = prove("q8", Q8_TWIN_PATH, Q8_GGUF_PATH, Q8_UNPERMUTED_PATH);
        if f32_holds && q8_holds {
            println!("GGUF OK");
            true
        } else {
            println!("GGUF FAIL");
            false
        }
    }
}

fn main() {
    let mut all = true;
    let mut checked = Vec::new();
    let mut skipped = Vec::new();
    for &path in PATHS {
        if path > detected() {
            skipped.push(path.name());
            // The guest does not offer this path. The line says so, and the
            // Makefile fails when it requires a path that was skipped.
            println!("MATVEC q8 path={} skipped", path.name());
            println!("MATVEC q4 path={} skipped", path.name());
            println!("MATVEC q8int path={} skipped", path.name());
            continue;
        }
        checked.push(path.name());
        let (shapes, exact) = check_q8(path);
        println!(
            "MATVEC q8 path={} shapes={shapes} bit_exact={exact}",
            path.name()
        );
        all &= exact;
        let (shapes, exact) = check_q8int(path);
        println!(
            "MATVEC q8int path={} shapes={shapes} bit_exact={exact}",
            path.name()
        );
        all &= exact;
        let (shapes, exact) = check_q4(path);
        println!(
            "MATVEC q4 path={} shapes={shapes} bit_exact={exact}",
            path.name()
        );
        all &= exact;
    }
    let (shapes, exact) = check_attention();
    println!("MATVEC attn shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_silu();
    println!("MATVEC silu shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_softmax();
    println!("MATVEC softmax shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_rope();
    println!("MATVEC rope shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_fattn();
    println!("MATVEC fattn shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_fattn_tiled();
    println!("MATVEC fattn_tiled shapes={shapes} bit_exact={exact}");
    all &= exact;
    let (shapes, exact) = check_expf();
    println!("MATVEC expf shapes={shapes} bit_exact={exact}");
    all &= exact;
    #[cfg(target_os = "linux")]
    {
        all &= model_check::run();
        all &= gguf_check::run();
    }
    if all {
        // The line names what was and was not checked, so an OK that skipped a
        // path cannot be mistaken for one that ran it.
        println!(
            "MATVEC OK checked={} skipped={}",
            checked.join(","),
            if skipped.is_empty() {
                "none".to_string()
            } else {
                skipped.join(",")
            }
        );
    } else {
        println!("MATVEC FAIL");
    }
    use std::io::Write;
    let _ = std::io::stdout().flush();
    rabbit_infer::power_off::power_off();
    std::process::exit(if all { 0 } else { 1 });
}
