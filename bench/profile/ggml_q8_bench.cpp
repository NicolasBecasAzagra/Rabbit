// SPDX-License-Identifier: GPL-2.0-only
//
// The same measurement as rabbit-infer-q8bench, with ggml: a Q8_0 matrix times
// n float vectors by ggml_mul_mat, on one thread. ggml quantizes the activation
// inside the product, so the time is that of a call that quantizes and
// multiplies. It is built against the ggml of the commit pinned in
// bench/gguf/provenance.json by bench/profile/run.sh.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "ggml.h"
#include "ggml-cpu.h"

namespace {

struct Shape { int rows; int cols; };
const Shape SHAPES[] = {{576, 576}, {192, 576}, {1536, 576}, {576, 1536}, {49152, 576}};
const int TOKENS[] = {1, 16};
const double BUDGET_MS = 300.0;

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

// Distinct copies of the gate projection, about 1 GB in all, each multiplied in
// turn by one token, as a forward pass streams the weights of its layers.
static int cold_sweep() {
    const int rows = 1536, cols = 576, copies = 1024;
    const size_t weight_bytes = (size_t) rows * (cols / 32) * 34;
    struct ggml_init_params params = {
        /*.mem_size   =*/ (size_t) copies * (weight_bytes + 4096) + (size_t) 256 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "ggml_init failed for the cold sweep\n");
        return 1;
    }
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, 1);
    float * x = (float *) b->data;
    for (int index = 0; index < cols; index++) {
        x[index] = (float) (index % 211) / 211.0f - 0.5f;
    }
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, 4096, false);
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int copy = 0; copy < copies; copy++) {
        struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, cols, rows);
        uint8_t * bytes = (uint8_t *) a->data;
        for (size_t block = 0; block < weight_bytes / 34; block++) {
            bytes[block * 34] = 0x1f;
            bytes[block * 34 + 1] = 0x25;
            for (int k = 0; k < 32; k++) {
                state = state * 6364136223846793005ULL + 1;
                bytes[block * 34 + 2 + k] = (uint8_t) (state >> 56);
            }
        }
        ggml_build_forward_expand(graph, ggml_mul_mat(ctx, a, b));
    }
    ggml_graph_compute_with_ctx(ctx, graph, 1);
    const double start = now_ms();
    int sweeps = 0;
    while (now_ms() - start < BUDGET_MS * 4) {
        ggml_graph_compute_with_ctx(ctx, graph, 1);
        sweeps++;
    }
    const double us = (now_ms() - start) * 1000.0 / (sweeps > 0 ? sweeps : 1) / copies;
    std::printf("Q8BENCH impl=ggml rows=%d cols=%d n=1 cold=%d us=%.2f\n", rows, cols, copies, us);
    ggml_free(ctx);
    return 0;
}

int main() {
    ggml_cpu_init();
    if (cold_sweep() != 0) {
        return 1;
    }
    for (const Shape & shape : SHAPES) {
        for (int n : TOKENS) {
            const size_t weight_bytes = (size_t) shape.rows * (shape.cols / 32) * 34;
            struct ggml_init_params params = {
                /*.mem_size   =*/ weight_bytes + (size_t) 96 * 1024 * 1024,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ false,
            };
            struct ggml_context * ctx = ggml_init(params);
            if (ctx == nullptr) {
                std::fprintf(stderr, "ggml_init failed\n");
                return 1;
            }
            struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, shape.cols, shape.rows);
            struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape.cols, n);
            // Blocks of a half scale and 32 signed bytes, as in the other benchmark.
            uint64_t state = 0x9e3779b97f4a7c15ULL;
            uint8_t * bytes = (uint8_t *) a->data;
            for (size_t block = 0; block < weight_bytes / 34; block++) {
                bytes[block * 34] = 0x1f;      // binary16 0x251f, about 0.02
                bytes[block * 34 + 1] = 0x25;
                for (int k = 0; k < 32; k++) {
                    state = state * 6364136223846793005ULL + 1;
                    bytes[block * 34 + 2 + k] = (uint8_t) (state >> 56);
                }
            }
            float * x = (float *) b->data;
            for (int token = 0; token < n; token++) {
                for (int index = 0; index < shape.cols; index++) {
                    x[(size_t) token * shape.cols + index] =
                        (float) ((index * 31 + token * 17) % 211) / 211.0f - 0.5f;
                }
            }
            struct ggml_tensor * c = ggml_mul_mat(ctx, a, b);
            struct ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, c);

            ggml_graph_compute_with_ctx(ctx, graph, 1);
            const double start = now_ms();
            int calls = 0;
            while (now_ms() - start < BUDGET_MS) {
                ggml_graph_compute_with_ctx(ctx, graph, 1);
                calls++;
            }
            const double us = (now_ms() - start) * 1000.0 / (calls > 0 ? calls : 1);
            std::printf("Q8BENCH impl=ggml rows=%d cols=%d n=%d us=%.2f\n",
                        shape.rows, shape.cols, n, us);
            ggml_free(ctx);
        }
    }
    return 0;
}
