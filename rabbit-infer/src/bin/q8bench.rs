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

/// Multiply every copy in turn, one token each, as a forward pass streams the
/// weights of its layers, and print the time per matrix and the rate of the
/// weights.
fn cold_sweep() {
    let (rows, columns) = (1536, 576);
    // Every shape of the kernel, hot (the first copy alone) and cold.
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
    for (tile, prefetch) in [
        (4, 0),
        (1, 0),
        (2, 0),
        (1, 4),
        (1, 8),
        (1, 16),
        (2, 8),
        (4, 4),
        (4, 8),
        (4, 16),
    ] {
        let sweep = |out: &mut Vec<f32>| {
            for matrix in &matrices {
                matmul_variant(black_box(matrix), rows, columns, &acts, out, tile, prefetch)
                    .expect("shapes agree");
            }
        };
        sweep(&mut out);
        let start = Instant::now();
        let mut sweeps = 0u32;
        while start.elapsed() < BUDGET * 3 {
            sweep(&mut out);
            sweeps += 1;
        }
        let us =
            start.elapsed().as_secs_f64() * 1.0e6 / f64::from(sweeps.max(1)) / COLD_COPIES as f64;
        // The default shape is the row that ggml is compared with.
        let name = if (tile, prefetch) == (4, 0) {
            "rabbit".to_string()
        } else {
            format!("rabbit-tile{tile}-prefetch{prefetch}")
        };
        println!(
            "Q8BENCH impl={name} rows={rows} cols={columns} n=1 cold={COLD_COPIES} us={us:.2}"
        );
    }
    let _ = matmul;
}

fn main() {
    cold_sweep();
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
