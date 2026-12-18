// SPDX-License-Identifier: GPL-2.0-only
//
// Inputs and outputs of the flash attention of ggml on the CPU, for the tests of
// `rabbit-infer/src/fattn.rs`: a graph with one FLASH_ATTN_EXT over f16 keys and
// values and a causal mask, run with one thread, as llama.cpp runs a batch of
// fewer than 64 rows.
//
// Usage: ggml_flash_vectors > flash_vectors.txt
//        ggml_flash_vectors tiled > flash_tiled_vectors.txt   (64 rows or more)
// Every case is four lines: `case N_Q N_KV N_HEAD N_HEAD_KV DK`, then the query,
// the keys and the values (f32 bits in hex, the keys and values being the f32
// that each f16 is, in the order of the tensors) and the output.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ggml-cpu.h"
#include "ggml.h"

static uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static uint32_t state = 20260101;
static float next() {
    state = state * 1664525u + 1013904223u;
    return ((state >> 8) / (float) (1 << 24)) * 2.0f - 1.0f;
}

static void run_case(int n_q, int n_kv, int n_head, int n_head_kv, int dk, float scale_value) {
    ggml_init_params params = {128u * 1024 * 1024, nullptr, false};
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, n_q, n_head, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_head_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_head_kv, 1);
    // ggml wants the rows of the mask padded to a multiple of 64.
    const int mask_rows = ((n_q + 63) / 64) * 64;
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, mask_rows, 1, 1);
    float * qd = (float *) q->data;
    for (int64_t i = 0; i < ggml_nelements(q); i++) {
        qd[i] = next() * 2.0f;
    }
    std::vector<float> kf(ggml_nelements(k)), vf(ggml_nelements(v));
    ggml_fp16_t * kd = (ggml_fp16_t *) k->data;
    ggml_fp16_t * vd = (ggml_fp16_t *) v->data;
    for (size_t i = 0; i < kf.size(); i++) {
        kd[i] = ggml_fp32_to_fp16(next() * 2.0f);
        kf[i] = ggml_fp16_to_fp32(kd[i]);
        vd[i] = ggml_fp32_to_fp16(next());
        vf[i] = ggml_fp16_to_fp32(vd[i]);
    }
    ggml_fp16_t * md = (ggml_fp16_t *) mask->data;
    for (int row = 0; row < mask_rows; row++) {
        for (int col = 0; col < n_kv; col++) {
            // The first n_kv - n_q positions are the context, then the batch.
            const bool allowed = row < n_q && col <= (n_kv - n_q) + row;
            md[row * n_kv + col] = ggml_fp32_to_fp16(allowed ? 0.0f : -INFINITY);
        }
    }
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale_value, 0.0f, 0.0f);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_graph_compute_with_ctx(ctx, graph, 1);

    std::printf("case %d %d %d %d %d %.9g\n", n_q, n_kv, n_head, n_head_kv, dk, scale_value);
    for (int64_t i = 0; i < ggml_nelements(q); i++) {
        std::printf("%08x%s", bits(qd[i]), i + 1 < ggml_nelements(q) ? " " : "\n");
    }
    for (size_t i = 0; i < kf.size(); i++) {
        std::printf("%08x%s", bits(kf[i]), i + 1 < kf.size() ? " " : "\n");
    }
    for (size_t i = 0; i < vf.size(); i++) {
        std::printf("%08x%s", bits(vf[i]), i + 1 < vf.size() ? " " : "\n");
    }
    const float * od = (const float *) out->data;
    for (int64_t i = 0; i < ggml_nelements(out); i++) {
        std::printf("%08x%s", bits(od[i]), i + 1 < ggml_nelements(out) ? " " : "\n");
    }
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::strcmp(argv[1], "tiled") == 0) {
        // The batches of 64 rows or more take the tiled kernel; a decode step over
        // 512 positions or more takes the split over the cache (one chunk here).
        state = 20261218;
        run_case(70, 100, 2, 1, 32, 0.17677669f);
        run_case(65, 200, 1, 1, 32, 0.17677669f);
        run_case(130, 130, 1, 1, 32, 0.17677669f);
        run_case(66, 70, 1, 1, 64, 0.125f);
        run_case(1, 520, 1, 1, 32, 0.17677669f);
        return 0;
    }
    // (rows, positions, heads, kv heads, head size, scale)
    run_case(1, 1, 1, 1, 64, 0.125f);
    run_case(1, 2, 1, 1, 64, 0.125f);
    run_case(1, 37, 3, 1, 64, 0.125f);
    run_case(5, 5, 3, 1, 64, 0.125f);
    run_case(4, 11, 4, 2, 64, 0.125f);
    run_case(3, 3, 2, 1, 128, 0.08838835f);
    run_case(1, 41, 2, 1, 128, 0.08838835f);
    run_case(2, 5, 2, 2, 32, 0.17677669f);
    return 0;
}
