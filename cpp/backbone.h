// The language model of Teveration on llama.cpp (PrismML fork): the ternary Qwen3.5-4B backbone with the low-rank path
// loaded as a LoRA adapter, driven for ONE forward pass: a causal prefix, then a block of decision tokens that see the
// prefix and each other.
#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tev {

// one stretch of the prefix: token ids, or ready embeddings (visual tokens); pos holds (t, h, w) per item
struct Segment {
    std::vector<llama_token> tokens;
    std::vector<float>       embd;      // [n * n_embd] when tokens is empty
    std::vector<int32_t>     pos;       // [n * 3]
    size_t size(int n_embd) const { return tokens.empty() ? embd.size() / n_embd : tokens.size(); }
};

struct Backbone {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_adapter_lora * lora = nullptr;
    int n_embd = 0;

    // n_gpu_layers: -1 = everything on the GPU when there is one, 0 = CPU only
    void load(const std::string & model_path, const std::string & adapter_path, int n_gpu_layers, int n_threads, bool one_file = false);
    ~Backbone();

    std::vector<llama_token> tokenize(const std::string & text) const;

    // prefix (causal) + block of n embeddings [n * n_embd] with positions [n * 3] -> the block's final hidden states [n * n_embd]
    std::vector<float> forward(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos);

    // text positions 0 .. n-1 as (t, h, w) triples starting at `first`
    static std::vector<int32_t> text_pos(int first, int n);

    // Keep the hidden states of the prefix's text tokens at these layers on every forward() (for the klein bridge):
    // the context is made again with an evaluation callback. kept[i]: [n_kept * n_embd] for keep_layers[i].
    void keep_prefix(const std::vector<int> & layers);
    std::vector<int> keep_layers;
    std::vector<std::vector<float>> kept;
    int n_kept = 0;
    bool keeping = false;           // true while the prefix decodes

  private:
    int n_threads_ = 0;
    void make_context(bool callback);
};

}  // namespace tev
