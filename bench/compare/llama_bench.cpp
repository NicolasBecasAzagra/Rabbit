// SPDX-License-Identifier: GPL-2.0-only
//
// One timed greedy decode with llama.cpp, the other side of the comparison of
// issue 32. It runs as PID 1 of a mainline Linux guest and prints the same
// quantities that rabbit-infer prints for its run.
//
// Usage: llama-bench THREADS MODE [CONFIG]
//   THREADS  threads of llama.cpp for the prompt and for each token
//   MODE     load mode of llama.cpp: auto, mmap or mmap+mlock
//   CONFIG   default /bench.conf: the model path, the tokens to generate and
//            the prompt as token ids, one per line
//
// The prompt goes in as one batch, which is what llama.cpp does. It is built
// against the llama.h of the commit pinned in bench/gguf/provenance.json.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <sys/reboot.h>
#include <sys/resource.h>
#include <unistd.h>

#include "ggml-cpu.h"
#include "llama.h"

namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

// Mainline panics when PID 1 exits, so the guest is powered off instead.
int leave(int status) {
    std::fflush(stdout);
    std::fflush(stderr);
    if (getpid() == 1) {
        sync();
        reboot(RB_POWER_OFF);
    }
    return status;
}

llama_token argmax(const float * logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

// llama.cpp logs every tensor group while it loads. In the guest that goes to
// the serial port, inside the time that is measured, so only errors are kept.
void errors_only(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

bool decode(llama_context * ctx, const std::vector<llama_token> & tokens, int position) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.token[i] = tokens[i];
        batch.pos[i] = (llama_pos) (position + (int) i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == tokens.size()) ? 1 : 0;
    }
    const int32_t status = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return status == 0;
}

int run(int argc, char ** argv) {
    const Clock::time_point entered = Clock::now();
    // The host times the boot up to this line (issue 33).
    std::printf("LLAMA start\n");
    std::fflush(stdout);
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "usage: %s THREADS MODE [CONFIG]\n", argv[0]);
        return 2;
    }
    const int threads = std::atoi(argv[1]);
    const std::string mode = argv[2];
    llama_load_mode load_mode;
    if (mode == "auto") {
        load_mode = LLAMA_LOAD_MODE_AUTO;
    } else if (mode == "mmap") {
        load_mode = LLAMA_LOAD_MODE_MMAP;
    } else if (mode == "mmap+mlock") {
        load_mode = LLAMA_LOAD_MODE_MMAP_MLOCK;
    } else {
        std::fprintf(stderr, "unknown load mode %s\n", mode.c_str());
        return 2;
    }
    if (threads <= 0) {
        std::fprintf(stderr, "THREADS must be positive\n");
        return 2;
    }

    std::ifstream config(argc == 4 ? argv[3] : "/bench.conf");
    std::string model_path;
    std::string line;
    int steps = 0;
    std::vector<llama_token> prompt;
    if (!std::getline(config, model_path) || !std::getline(config, line)) {
        std::fprintf(stderr, "cannot read the config\n");
        return 2;
    }
    steps = std::atoi(line.c_str());
    while (std::getline(config, line)) {
        if (!line.empty()) {
            prompt.push_back((llama_token) std::atoi(line.c_str()));
        }
    }
    if (steps <= 0 || prompt.empty()) {
        std::fprintf(stderr, "the config needs a token count and a prompt\n");
        return 2;
    }

    llama_log_set(errors_only, nullptr);
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = load_mode;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    for (llama_token id : prompt) {
        if (id < 0 || id >= n_vocab) {
            std::fprintf(stderr, "token %d is outside the vocabulary of %d\n", id, n_vocab);
            return 1;
        }
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = (uint32_t) (prompt.size() + (size_t) steps + 8);
    context_params.n_batch = (uint32_t) prompt.size();
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, context_params);
    if (ctx == nullptr) {
        std::fprintf(stderr, "cannot create a context\n");
        return 1;
    }

    // Without a pool of its own, every decode starts and joins its threads.
    ggml_threadpool_params pool_params = ggml_threadpool_params_default(threads);
    ggml_threadpool * pool = ggml_threadpool_new(&pool_params);
    if (pool == nullptr) {
        std::fprintf(stderr, "cannot create the thread pool\n");
        return 1;
    }
    llama_attach_threadpool(ctx, pool, pool);

    const Clock::time_point start = Clock::now();
    Clock::time_point first = start;
    std::vector<llama_token> tokens;
    std::vector<llama_token> pending = prompt;
    int position = 0;
    // The time of each token after the first, as rabbit-infer reports it (issue 33).
    std::vector<double> step_ms;
    step_ms.reserve((size_t) steps);
    while ((int) tokens.size() < steps) {
        const Clock::time_point step_start = Clock::now();
        if (!decode(ctx, pending, position)) {
            std::fprintf(stderr, "llama_decode failed at token %zu\n", tokens.size());
            return 1;
        }
        position += (int) pending.size();
        const float * logits = llama_get_logits_ith(ctx, (int32_t) pending.size() - 1);
        const llama_token next = argmax(logits, n_vocab);
        tokens.push_back(next);
        if (tokens.size() == 1) {
            first = Clock::now();
        } else {
            step_ms.push_back(milliseconds(step_start, Clock::now()));
        }
        // The end of sequence id alone, which is where Rabbit stops too.
        if (next == llama_vocab_eos(vocab)) {
            break;
        }
        pending = {next};
    }
    const Clock::time_point end = Clock::now();

    const double decode_ms = milliseconds(first, end);
    const double rate = tokens.size() > 1 && decode_ms > 0.0
        ? 1000.0 * (double) (tokens.size() - 1) / decode_ms
        : 0.0;
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);

    std::printf("LLAMA prompt=%zu threads=%d mode=%s\n", prompt.size(), threads, mode.c_str());
    std::printf("LLAMA load_ms %.3f\n", milliseconds(entered, start));
    std::printf("LLAMA ttft_ms %.3f\n", milliseconds(start, first));
    std::printf("LLAMA tok_per_s %.3f\n", rate);
    if (!step_ms.empty()) {
        std::sort(step_ms.begin(), step_ms.end());
        const auto rank = [&](size_t percent) {
            const size_t at = (percent * step_ms.size() + 99) / 100;
            return step_ms[(at > 0 ? at : 1) - 1];
        };
        std::printf("LLAMA decode_steps n=%zu min_ms=%.3f p50_ms=%.3f p99_ms=%.3f max_ms=%.3f\n",
                    step_ms.size(), step_ms.front(), rank(50), rank(99), step_ms.back());
    }
    std::printf("LLAMA maxrss_kb %ld\n", usage.ru_maxrss);
    std::printf("LLAMA tokens");
    for (llama_token id : tokens) {
        std::printf(" %d", id);
    }
    std::printf("\nLLAMA OK\n");

    llama_free(ctx);
    ggml_threadpool_free(pool);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    return leave(run(argc, argv));
}
