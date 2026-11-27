// Burst-3 parity harness (llama.cpp side).
//
// Pinned llama.cpp C API probe. Loads a real GGUF, tokenizes a fixed prompt file
// with the model's own tokenizer, decodes each prompt in a FRESH context (no KV
// carry-over between prompts), and dumps final-position logits with %.9e.
//
// Outputs:
//   tokens_out  : one line per prompt, space-separated token ids
//   logits_out  : one line per prompt, space-separated f32 logits (vocab_size each)
//
// Build against the pinned checkout (see blog/benchmark.md for the exact commands):
//   g++ -O2 -std=c++17 -I<llama.cpp>/include -I<llama.cpp>/ggml/include \
//       parity_llama.cpp -L<llama.cpp>/build-min -lllama -lggml -lggml-base \
//       -lggml-cpu -lm -Wl,-rpath,<llama.cpp>/build-min -o parity_llama
//
// Usage:
//   parity_llama <model.gguf> <prompts.txt> <tokens_out> <logits_out> <threads> <ctx>

#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<std::string> read_lines(const char *path) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open prompts file: " << path << "\n";
        std::exit(2);
    }
    std::vector<std::string> out;
    std::string line;
    // Normalize identically to verify_tokenizer.py and examples/tokenizer_dump.rs:
    // trim leading/trailing ASCII whitespace before the empty-line filter, so a
    // future rebuild of this oracle cannot reintroduce a whitespace asymmetry.
    // (The generator today passes an already-normalized temp prompt file, so the
    // prebuilt binary behaves the same without a rebuild.)
    static const char *kWhitespace = " \t\n\r\f\v";
    while (std::getline(in, line)) {
        const size_t first = line.find_first_not_of(kWhitespace);
        if (first == std::string::npos) continue;  // blank / whitespace-only line
        const size_t last = line.find_last_not_of(kWhitespace);
        line = line.substr(first, last - first + 1);
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        std::cerr << "usage: parity_llama <model> <prompts> <tokens_out> <logits_out> <threads> <ctx> [decode_tokens]\n";
        return 2;
    }
    const char *model_path = argv[1];
    const char *prompts_path = argv[2];
    const char *tokens_path = argv[3];
    const char *logits_path = argv[4];
    const int threads = std::atoi(argv[5]);
    const int ctx = std::atoi(argv[6]);
    const int decode_tokens = argc == 8 ? std::atoi(argv[7]) : 0;
    if (threads <= 0 || ctx <= 0) {
        std::cerr << "threads and ctx must be positive\n";
        return 2;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;  // CPU-only: parity of the CPU path is the claim.
    llama_model *model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::cerr << "failed to load model: " << model_path << "\n";
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<std::string> prompts = read_lines(prompts_path);
    std::ofstream tok_out(tokens_path);
    std::ofstream log_out(logits_path);
    if (!tok_out || !log_out) {
        std::cerr << "cannot open output files\n";
        llama_model_free(model);
        return 1;
    }

    for (size_t p = 0; p < prompts.size(); ++p) {
        // Fresh context per prompt: no KV-cache carry-over, matching tiny-infer.
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(ctx);
        cparams.n_batch = static_cast<uint32_t>(ctx);
        cparams.n_threads = threads;
        cparams.n_threads_batch = threads;
        llama_context *context = llama_init_from_model(model, cparams);
        if (!context) {
            std::cerr << "failed to create context for prompt " << p << "\n";
            llama_model_free(model);
            return 1;
        }

        std::vector<llama_token> tokens(static_cast<size_t>(ctx));
        const int n_tok = llama_tokenize(
            vocab, prompts[p].c_str(), static_cast<int32_t>(prompts[p].size()),
            tokens.data(), static_cast<int32_t>(tokens.size()),
            /* add_special = */ true, /* parse_special = */ false);
        if (n_tok <= 0 || n_tok > ctx) {
            std::cerr << "tokenization failed for prompt " << p << ": " << n_tok << "\n";
            llama_free(context);
            llama_model_free(model);
            return 1;
        }
        tokens.resize(static_cast<size_t>(n_tok));

        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i) tok_out << ' ';
            tok_out << tokens[i];
        }
        tok_out << '\n';

        llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
        if (llama_decode(context, batch) != 0) {
            std::cerr << "llama_decode failed for prompt " << p << "\n";
            llama_free(context);
            llama_model_free(model);
            return 1;
        }
        const float *logits = llama_get_logits(context);
        if (!logits) {
            std::cerr << "llama_get_logits returned null for prompt " << p << "\n";
            llama_free(context);
            llama_model_free(model);
            return 1;
        }
        // Copy before any further decode: llama_get_logits may point into a
        // reused output buffer once another batch is submitted.
        const std::vector<float> logits_copy(logits, logits + n_vocab);
        if (decode_tokens > 0 && p == 0) {
            // Greedy decode throughput at the SAME threads/ctx/quant as the parity run.
            const auto started = std::chrono::steady_clock::now();
            for (int k = 0; k < decode_tokens; ++k) {
                const float *cur = llama_get_logits(context);
                int best = 0;
                for (int i = 1; i < n_vocab; ++i) {
                    if (cur[i] > cur[best]) best = i;
                }
                llama_token next = static_cast<llama_token>(best);
                llama_batch one = llama_batch_get_one(&next, 1);
                if (llama_decode(context, one) != 0) {
                    std::cerr << "greedy decode failed at step " << k << "\n";
                    break;
                }
            }
            const double secs = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            if (secs > 0.0) {
                std::cerr << "llama.cpp: greedy decode throughput: "
                          << (decode_tokens / secs) << " tok/s ("
                          << decode_tokens << " tokens, " << secs << "s)\n";
            }
        }
        char buf[64];
        for (int i = 0; i < n_vocab; ++i) {
            if (i) log_out << ' ';
            std::snprintf(buf, sizeof(buf), "%.9e", static_cast<double>(logits_copy[i]));
            log_out << buf;
        }
        log_out << '\n';

        llama_free(context);
    }

    std::cerr << "llama.cpp: dumped " << prompts.size() << " prompts, vocab=" << n_vocab
              << ", threads=" << threads << ", ctx=" << ctx << "\n";
    llama_model_free(model);
    return 0;
}
