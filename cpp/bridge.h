// The klein bridge: the decision model's own prompt states -> the conditioning FLUX.2 klein reads (its text encoder's
// output), so a cascade built on Teveration does not need klein's 1.94 GB text encoder. The bridge file
// (Teveration-4K's distill/bridge/export_bridge.py) holds the network, its statistics and the Qwen3 vocabulary that lays
// out klein's conditioning rows.
#pragma once

#include "llama.h"

#include <map>
#include <string>
#include <vector>

struct gguf_context;
struct ggml_context;

namespace tev {

struct Bridge {
    struct Mat { int rows = 0, cols = 0; std::vector<float> w; };   // row-major [rows][cols] (PyTorch [out, in])

    std::map<std::string, Mat> m;
    int d = 0, layers = 0, heads = 0, n_in = 0, width = 0, out = 0, rows = 0, t2_head = 8;
    int tok_k = 0;                   // > 0: rows also read their Qwen3 token's embedding features (tok_feats)
    std::vector<int> t2_layers;      // the decision model's layers the bridge reads
    llama_model * vocab_model = nullptr;
    int threads = 1;

    void load(const std::string & path, int n_threads);
    ~Bridge();

    // states: per t2_layers entry, [n_tokens * width] of the decision model's prompt (head + prompt + tail) tokens;
    // prompt: the decision model's prompt; flow: klein's prompt (the prompt, plus any sentence the cascade adds);
    // t2: the decision model's vocabulary -> [rows * out] in klein's units
    std::vector<float> condition(const std::vector<std::vector<float>> & states, int n_tokens, const std::string & prompt,
                                 const std::string & flow, const llama_vocab * t2) const;

  private:
    const Mat & get(const std::string & name) const;
};

}  // namespace tev
