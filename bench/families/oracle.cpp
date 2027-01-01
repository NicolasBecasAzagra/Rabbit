// SPDX-License-Identifier: GPL-2.0-only
//
// The token ids llama.cpp gives, the oracle of `rabbit-infer-golden --encode`
// and `--chat`. It prints one line of ids for every text or conversation.
//
// Usage: oracle encode MODEL.gguf TEXTS.txt
//          one text per line, with \n, \t, \r and \\ written as escapes. The
//          text is content: a control token spelled in it is ordinary text, and
//          no token is added.
//        oracle chat MODEL.gguf CHATS.txt
//          one message per line, `role<TAB>text` with the same escapes, a
//          conversation ends at an empty line. The prompt is the chat template
//          of the file with its generation prompt, as llama_chat_apply_template
//          writes it, tokenized as llama-server does.
//
// Only the vocabulary of the file is loaded.

#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "llama.h"

namespace {

std::string unescape(const std::string & text) {
    std::string out;
    for (size_t i = 0; i < text.size(); i++) {
        if (text[i] == '\\' && i + 1 < text.size()) {
            const char next = text[++i];
            out += next == 'n' ? '\n' : next == 't' ? '\t' : next == 'r' ? '\r' : next;
        } else {
            out += text[i];
        }
    }
    return out;
}

bool print_ids(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special) {
    std::vector<llama_token> ids(text.size() + 16);
    const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(),
                                     (int32_t) ids.size(), add_special, parse_special);
    if (n < 0) {
        std::fprintf(stderr, "tokenize failed\n");
        return false;
    }
    for (int32_t i = 0; i < n; i++) {
        std::printf("%s%d", i ? " " : "", ids[i]);
    }
    std::printf("\n");
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string mode = argc == 4 ? argv[1] : "";
    if (mode != "encode" && mode != "chat") {
        std::fprintf(stderr, "usage: %s encode|chat MODEL.gguf FILE\n", argv[0]);
        return 2;
    }
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[2], params);
    if (model == nullptr) {
        std::fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::ifstream file(argv[3]);
    if (!file) {
        std::fprintf(stderr, "cannot read %s\n", argv[3]);
        return 2;
    }

    std::string line;
    if (mode == "encode") {
        while (std::getline(file, line)) {
            if (!print_ids(vocab, unescape(line), false, false)) {
                return 1;
            }
        }
        return 0;
    }

    const char * pattern = llama_model_chat_template(model, nullptr);
    std::vector<std::pair<std::string, std::string>> turns;
    const auto render = [&]() {
        std::vector<llama_chat_message> messages;
        for (const auto & turn : turns) {
            messages.push_back({turn.first.c_str(), turn.second.c_str()});
        }
        std::vector<char> out(1 << 20);
        const int32_t n = llama_chat_apply_template(pattern, messages.data(), messages.size(), true,
                                                    out.data(), (int32_t) out.size());
        if (n < 0 || n > (int32_t) out.size()) {
            std::fprintf(stderr, "llama.cpp cannot apply the chat template\n");
            return false;
        }
        turns.clear();
        // The whole prompt at once: its markers are parsed, and the vocabulary
        // adds what it says it adds.
        return print_ids(vocab, std::string(out.data(), (size_t) n), true, true);
    };
    while (std::getline(file, line)) {
        if (line.empty()) {
            if (!turns.empty() && !render()) {
                return 1;
            }
            continue;
        }
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            std::fprintf(stderr, "a message is role<TAB>text\n");
            return 2;
        }
        turns.push_back({line.substr(0, tab), unescape(line.substr(tab + 1))});
    }
    return turns.empty() || render() ? 0 : 1;
}
