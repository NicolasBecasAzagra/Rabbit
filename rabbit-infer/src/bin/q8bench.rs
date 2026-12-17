// SPDX-License-Identifier: GPL-2.0-only
//! Microbenchmark of the `Q8_0` product of the integer path, on the projection
//! shapes of SmolLM2-135M, one thread.
//!
//! Prints one line per shape and number of tokens:
//! `Q8BENCH impl=rabbit rows=<r> cols=<c> n=<n> us=<per call> quantize_us=<per call>`
//! where a call quantizes `n` activation vectors and multiplies the matrix with
//! all of them, which is what `mul_mat` of `llama.cpp` does for a `Q8_0` weight.
//! `bench/profile/ggml_q8_bench.cpp` prints the same lines for ggml.
//!
//! ```sh
//! cargo run --release --manifest-path rabbit-infer/Cargo.toml \
//!     --target "$(rustc -vV | sed -n 's/^host: //p')" --bin rabbit-infer-q8bench
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use rabbit_infer::q8int::{matmul, matmul_variant, Activation};
use rabbit_infer::quant::{f32_to_half, BLOCK, Q8_BLOCK_BYTES};

/// The shapes of one decoder layer and of the output projection: rows, columns.
const SHAPES: [(usize, usize); 5] = [
    (576, 576),
    (192, 576),
    (1536, 576),
    (576, 1536),
    (49152, 576),
];
const TOKENS: [usize; 2] = [1, 16];
/// How long each measurement runs.
const BUDGET: Duration = Duration::from_millis(300);

fn weights(rows: usize, columns: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut bytes = Vec::with_capacity(rows * columns / BLOCK * Q8_BLOCK_BYTES);
    for _ in 0..rows * columns / BLOCK {
        bytes.extend_from_slice(&f32_to_half(0.02).to_le_bytes());
        for _ in 0..BLOCK {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            bytes.push((state >> 56) as u8);
        }
    }
    bytes
}

/// Microseconds per call of `work`, from as many calls as fit in the budget.
fn time(mut work: impl FnMut()) -> f64 {
    work();
    let start = Instant::now();
    let mut calls = 0u32;
    while start.elapsed() < BUDGET {
        work();
        calls += 1;
    }
    start.elapsed().as_secs_f64() * 1.0e6 / f64::from(calls.max(1))
}

/// Matrices of the cold sweep: distinct copies of the gate projection, about
/// 1 GB in all, more than any cache holds, as the weights of a model are.
const COLD_COPIES: usize = 1024;

/// The shapes of the kernel that are tried: rows together, tokens together,
/// blocks prefetched ahead.
const VARIANTS: [(usize, usize, usize); 20] = [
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
    // Four rows with the scales of the four converted together, as the gemm4xN
    // of llamafile_sgemm does.
    (4, 1, 16),
    (4, 2, 16),
    (4, 3, 16),
];

fn name(shape: (usize, usize, usize)) -> String {
    format!("rabbit-r{}-t{}-p{}", shape.0, shape.1, shape.2)
}

/// Multiply every copy in turn, one token each, as a forward pass streams the
/// weights of its layers, with every shape of the kernel.
fn cold_sweep() {
    let (rows, columns) = (1536, 576);
    // One allocation for all the copies, as ggml makes one arena, so that the
    // two programs get the same kind of pages from the system.
    let one = weights(rows, columns);
    let arena: Vec<u8> = (0..COLD_COPIES).flat_map(|_| one.iter().copied()).collect();
    let matrices: Vec<&[u8]> = arena.chunks_exact(one.len()).collect();
    let input: Vec<f32> = (0..columns)
        .map(|index| (index % 211) as f32 / 211.0 - 0.5)
        .collect();
    let mut act = Activation::new(columns).expect("columns are a whole number of blocks");
    act.quantize(&input).expect("lengths agree");
    let acts = [act];
    let mut out = vec![0.0f32; rows];
    for shape in VARIANTS {
        let sweep = |out: &mut Vec<f32>| {
            for matrix in &matrices {
                matmul_variant(black_box(matrix), rows, columns, &acts, out, shape)
                    .expect("shapes agree");
            }
        };
        sweep(&mut out);
        let start = Instant::now();
        let mut sweeps = 0u32;
        while start.elapsed() < BUDGET * 2 {
            sweep(&mut out);
            sweeps += 1;
        }
        let us =
            start.elapsed().as_secs_f64() * 1.0e6 / f64::from(sweeps.max(1)) / COLD_COPIES as f64;
        println!(
            "Q8BENCH impl={} rows={rows} cols={columns} n=1 cold={COLD_COPIES} us={us:.2}",
            name(shape)
        );
    }
}

/// The product of 16 tokens, hot, with every shape of the kernel.
fn batch_shapes() {
    for (rows, columns) in [(576, 576), (1536, 576), (576, 1536)] {
        let matrix = weights(rows, columns);
        let tokens = 16;
        let mut acts: Vec<Activation> = (0..tokens)
            .map(|_| Activation::new(columns).expect("columns are a whole number of blocks"))
            .collect();
        for (token, act) in acts.iter_mut().enumerate() {
            let input: Vec<f32> = (0..columns)
                .map(|index| ((index * 31 + token * 17) % 211) as f32 / 211.0 - 0.5)
                .collect();
            act.quantize(&input).expect("lengths agree");
        }
        let mut out = vec![0.0f32; rows * tokens];
        for shape in VARIANTS {
            let us = time(|| {
                matmul_variant(black_box(&matrix), rows, columns, &acts, &mut out, shape)
                    .expect("shapes agree");
                black_box(&out);
            });
            println!(
                "Q8BENCH impl={} rows={rows} cols={columns} n={tokens} us={us:.2}",
                name(shape)
            );
        }
    }
}

fn main() {
    cold_sweep();
    batch_shapes();
    for (rows, columns) in SHAPES {
        let matrix = weights(rows, columns);
        for tokens in TOKENS {
            let inputs: Vec<Vec<f32>> = (0..tokens)
                .map(|token| {
                    (0..columns)
                        .map(|index| ((index * 31 + token * 17) % 211) as f32 / 211.0 - 0.5)
                        .collect()
                })
                .collect();
            let mut acts: Vec<Activation> = (0..tokens)
                .map(|_| Activation::new(columns).expect("columns are a whole number of blocks"))
                .collect();
            let mut out = vec![0.0f32; rows * tokens];
            let quantize_us = time(|| {
                for (act, input) in acts.iter_mut().zip(&inputs) {
                    act.quantize(black_box(input)).expect("lengths agree");
                }
            });
            let us = time(|| {
                for (act, input) in acts.iter_mut().zip(&inputs) {
                    act.quantize(black_box(input)).expect("lengths agree");
                }
                matmul(&matrix, rows, columns, &acts, &mut out).expect("shapes agree");
                black_box(&out);
            });
            println!(
                "Q8BENCH impl=rabbit rows={rows} cols={columns} n={tokens} us={us:.2} quantize_us={quantize_us:.2}"
            );
        }
    }
}
