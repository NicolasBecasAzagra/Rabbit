// SPDX-License-Identifier: GPL-2.0-only
//
// The tensors of the first layers of llama.cpp, hashed, for finding the first
// operation where a runtime stops having the bits of the oracle.
//
// It reads a GGUF file and one prompt of token ids, decodes the whole prompt in
// one batch on the CPU with one thread and the plain kernels, and prints for
// every tensor of the blocks 0 and 1 (and of the output) one line:
//   TRACE name=<n> op=<op> type=<t> ne=<a,b,c,d> hash=<fnv1a 64> v=<first values>
// the hash being over the rows of the tensor in order, as little endian bytes.
//
// Usage: llama_trace MODEL.gguf PROMPT.txt   (PROMPT.txt: the ids on one line)

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"

namespace {

bool wanted(const char * name) {
    // LLAMA_TRACE_ALL=1: every tensor, by name and operation only (the hash of the
    // tensors of the first blocks is printed either way).
    if (std::getenv("LLAMA_TRACE_ALL") != nullptr) {
        return true;
    }
    const size_t n = std::strlen(name);
    if (n >= 2 && (std::strcmp(name + n - 2, "-0") == 0 || std::strcmp(name + n - 2, "-1") == 0)) {
        return true;
    }
    return std::strcmp(name, "result_norm") == 0 || std::strcmp(name, "result_output") == 0 ||
           std::strcmp(name, "inp_embd") == 0;
}

bool wanted_hash(const char * name) {
    const size_t n = std::strlen(name);
    if (n >= 2 && (std::strcmp(name + n - 2, "-0") == 0 || std::strcmp(name + n - 2, "-1") == 0)) {
        return true;
    }
    return std::strcmp(name, "result_norm") == 0 || std::strcmp(name, "result_output") == 0 ||
           std::strcmp(name, "inp_embd") == 0;
}

bool callback(struct ggml_tensor * t, bool ask, void *) {
    if (ask) {
        return wanted(t->name);
    }
    if (std::getenv("LLAMA_TRACE_ALL") != nullptr && !wanted_hash(t->name)) {
        std::printf("OP name=%s op=%s type=%s ne=%lld,%lld,%lld,%lld\n", t->name, ggml_op_name(t->op),
                    ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                    (long long) t->ne[3]);
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) {
        std::printf("TRACE name=%s op=%s type=%s skipped\n", t->name, ggml_op_name(t->op), ggml_type_name(t->type));
        return true;
    }
    const size_t element = ggml_type_size(t->type);
    std::vector<uint8_t> row(t->ne[0] * element);
    uint64_t hash = 1469598103934665603ull;
    // The same hash for every token (the last axis that is not 1), for the first six.
    const bool three = t->ne[2] > 1;
    const int64_t tokens = three ? t->ne[2] : t->ne[1];
    std::vector<uint64_t> per_token(tokens > 0 ? tokens : 1, 1469598103934665603ull);
    float first[4] = {0, 0, 0, 0};
    bool have = false;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                const size_t offset = i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                // The tensor may be a view with strides: a row at a time.
                ggml_backend_tensor_get(t, row.data(), offset, row.size());
                uint64_t & mine = per_token[three ? i2 : i1];
                for (uint8_t byte : row) {
                    hash ^= byte;
                    hash *= 1099511628211ull;
                    mine ^= byte;
                    mine *= 1099511628211ull;
                }
                if (!have && t->type == GGML_TYPE_F32) {
                    std::memcpy(first, row.data(), sizeof(float) * (t->ne[0] < 4 ? t->ne[0] : 4));
                    have = true;
                }
            }
        }
    }
    std::printf("ROWS name=%s op=%s", t->name, ggml_op_name(t->op));
    for (int64_t i = 0; i < tokens && i < 6; i++) {
        std::printf(" %016llx", (unsigned long long) per_token[i]);
    }
    std::printf("\n");
    std::printf("TRACE name=%s op=%s type=%s ne=%lld,%lld,%lld,%lld hash=%016llx v=%.9g,%.9g,%.9g,%.9g\n", t->name,
                ggml_op_name(t->op), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                (long long) t->ne[2], (long long) t->ne[3], (unsigned long long) hash, first[0], first[1],
                first[2], first[3]);
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf PROMPT.txt\n", argv[0]);
        return 2;
    }
    std::vector<llama_token> prompt;
    {
        std::ifstream in(argv[2]);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream words(line);
            long id;
            while (words >> id) {
                prompt.push_back((llama_token) id);
            }
        }
    }
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.use_extra_bufts = false;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (model == nullptr) {
        return 1;
    }
    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = (uint32_t) (prompt.size() + 8);
    context_params.n_batch = (uint32_t) (prompt.size() + 8);
    context_params.n_ubatch = context_params.n_batch;
    context_params.n_threads = 1;
    context_params.n_threads_batch = 1;
    context_params.offload_kqv = false;
    context_params.op_offload = false;
    context_params.cb_eval = callback;
    llama_context * ctx = llama_init_from_model(model, context_params);
    if (ctx == nullptr) {
        return 1;
    }
    llama_batch batch = llama_batch_init((int32_t) prompt.size(), 0, 1);
    for (size_t i = 0; i < prompt.size(); i++) {
        batch.token[i] = prompt[i];
        batch.pos[i] = (llama_pos) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == prompt.size());
    }
    batch.n_tokens = (int32_t) prompt.size();
    if (llama_decode(ctx, batch) != 0) {
        return 1;
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
