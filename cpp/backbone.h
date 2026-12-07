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
    int n_seq = 1;                          // how many sequences one pass can hold (forward_multi)
    // fast mode (patch 0010): the prefix and the decision block in ONE pass of the weights, the block's tokens marked as
    // seeing each other (llama_set_free_attn_from) instead of a second, non-causal pass. Same model, other rounding.
    bool one_pass = false;

    // n_gpu_layers: -1 = everything on the GPU when there is one, 0 = CPU only
    // n_seq > 1: room for that many sequences in one pass (fast mode), see forward_multi
    // mapped (fast mode on CUDA, patch 0009): a buffer type in host memory the GPU reads directly; the ternary matrices and
    // the adapter go there, as they are read only to make the GPU's 16-bit copies and the fold; the unused output table
    // stays on the host
    void load(const std::string & model_path, const std::string & adapter_path, int n_gpu_layers, int n_threads, bool one_file = false,
              int n_seq = 1, ggml_backend_buffer_type_t mapped = nullptr);
    ~Backbone();
    Backbone() = default;
    Backbone(const Backbone &) = delete;
    Backbone & operator=(const Backbone &) = delete;

    std::vector<llama_token> tokenize(const std::string & text) const;

    // fast mode on CUDA: add each adapter product (in the basis of its Hadamard-folded weight) to the GPU's 16-bit copy of
    // that weight (patch 0008), then drop it from the adapter: one product per layer instead of three. Needs the copies,
    // so run one forward pass first. Returns how many weights were folded (the rest keep the adapter path).
    int fold_adapter();

    // prefix (causal) + block of n embeddings [n * n_embd] with positions [n * 3] -> the block's final hidden states [n * n_embd]
    std::vector<float> forward(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos);

    // several pictures in one pass over the weights: per sequence a token prefix and a block (as in forward); the prefixes
    // go through as one batch, then all blocks as one physical batch (each block sees its own prefix and itself only)
    std::vector<std::vector<float>> forward_multi(const std::vector<Segment> & prefixes, const std::vector<std::vector<float>> & blocks,
                                                  const std::vector<std::vector<int32_t>> & block_pos);

    // text positions 0 .. n-1 as (t, h, w) triples starting at `first`
    static std::vector<int32_t> text_pos(int first, int n);

private:
    llama_batch_ext * batch = nullptr;      // one_pass: the mixed batch (token ids and embeddings)
    // forward in one pass; false when this prefix and block do not fit one (then the two passes run)
    bool forward_one_pass(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos,
                          std::vector<float> & out);
};

}  // namespace tev
