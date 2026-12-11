#include "backbone.h"
#include "util.h"

#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama-adapter.h"          // internal header of llama.cpp: the adapter's tensors

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace tev {

// The adapter factors stay quantized in GPU memory, as they are in the file. The fork's tensor-core kernels for Q4_0 and
// Q8_0 weights (MMQ) do not repeat on these matrices: measured on an RTX 4070 (teveration probe --repeat 100), the same
// input gave different hidden states in 29 (Q4_0), 61 (Q8_0 + Q4_0) and 40 (Q8_0) of 100 runs, correlation 0.9996 to
// 0.9999 between runs. On the dequantize + cuBLAS route the same factors gave 0 differing runs of 100 in all three
// qualities, so Teveration::load selects that route (GGML_CUDA_Q_MMQ_MAX_BATCH, cpp/patches/0003).
// The older workaround is still here for debugging: TEVERATION_ADAPTER_F16 = ab | a | b unpacks the named factors to half
// precision when they are loaded (2 GB of GPU memory for both instead of 0.5 to 1 GB). Default: none.
static void adapter_to_f16(llama_adapter_lora * ad) {
    struct Job { ggml_tensor ** slot; ggml_tensor * dst; };
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctxs;
    std::vector<Job> jobs;
    const size_t n = ad->ab_map.size() * 2;
    const char * only = getenv("TEVERATION_ADAPTER_F16");
    const std::string which = only ? only : "none";
    for (auto & it : ad->ab_map) {
        for (ggml_tensor ** slot : {&it.second.a, &it.second.b}) {
            ggml_tensor * t = *slot;
            if (which.find(slot == &it.second.a ? 'a' : 'b') == std::string::npos) continue;
            if (!ggml_is_quantized(t->type) || ggml_backend_buffer_is_host(t->buffer)) continue;
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
            if (!ctxs.count(buft)) {
                ggml_init_params ip = {n * ggml_tensor_overhead(), nullptr, true};
                ctxs[buft] = ggml_init(ip);
            }
            ggml_tensor * dst = ggml_new_tensor(ctxs[buft], GGML_TYPE_F16, ggml_n_dims(t), t->ne);
            ggml_set_name(dst, t->name);
            jobs.push_back({slot, dst});
        }
    }
    if (jobs.empty()) return;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_context_ptr> owned;
    for (auto & c : ctxs) {
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(c.second, c.first);
        if (!b) fail("cannot allocate the adapter on the GPU");
        bufs.emplace_back(b);
        owned.emplace_back(c.second);
    }
    std::vector<uint8_t> raw;
    std::vector<float> f32;
    std::vector<ggml_fp16_t> f16;
    for (const Job & j : jobs) {
        ggml_tensor * src = *j.slot;
        const int64_t ne = ggml_nelements(src);
        raw.resize(ggml_nbytes(src));
        f32.resize((size_t) ne);
        f16.resize((size_t) ne);
        ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
        ggml_get_type_traits(src->type)->to_float(raw.data(), f32.data(), ne);
        ggml_fp32_to_fp16_row(f32.data(), f16.data(), ne);
        ggml_backend_tensor_set(j.dst, f16.data(), 0, ggml_nbytes(j.dst));
        *j.slot = j.dst;
    }
    // a tensor that was not converted (already float, or on the host) keeps living in the old buffers
    bool all = jobs.size() == n;
    if (all) {
        ad->ctxs = std::move(owned);
        ad->bufs = std::move(bufs);
    } else {
        for (auto & c : owned) ad->ctxs.emplace_back(std::move(c));
        for (auto & b : bufs) ad->bufs.emplace_back(std::move(b));
    }
}

// a hidden state the klein bridge wants: copy its prefix rows out (l_out-<layer>, [n_embd, n_tokens])
static bool keep_callback(struct ggml_tensor * t, bool ask, void * user) {
    Backbone * b = static_cast<Backbone *>(user);
    if (!b->keeping || std::strncmp(t->name, "l_out-", 6) != 0) return ask ? false : true;
    const int il = std::atoi(t->name + 6);
    int slot = -1;
    for (size_t i = 0; i < b->keep_layers.size(); i++) if (b->keep_layers[i] == il) slot = (int) i;
    if (ask) return slot >= 0;
    if (slot < 0 || t->type != GGML_TYPE_F32 || t->ne[0] != b->n_embd) return true;
    const int64_t rows = ggml_nrows(t);
    std::vector<float> & dst = b->kept[slot];
    const size_t at = dst.size();
    dst.resize(at + (size_t) rows * b->n_embd);
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t, dst.data() + at, 0, (size_t) rows * b->n_embd * sizeof(float));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        for (int64_t j = 0; j < rows; j++) memcpy(dst.data() + at + j * b->n_embd, raw.data() + j * t->nb[1], (size_t) b->n_embd * sizeof(float));
    }
    return true;
}

void Backbone::make_context(bool callback) {
    if (ctx) llama_free(ctx);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;                        // prompt (at most 128 tokens + template) or image prefix + 128 / 432 decision tokens
    cp.n_batch = 512;
    cp.n_ubatch = 512;                      // the decision block must be one physical batch: its tokens see each other
    cp.n_outputs_max = 432;                 // no more outputs than spatial queries: keeps the reserved output buffers small
    cp.n_seq_max = 1;
    cp.n_threads = n_threads_;
    cp.n_threads_batch = n_threads_;
    cp.embeddings = true;                   // the output is the final hidden state, not a next-token distribution
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.no_perf = true;
    // Plain attention (matrix products and a softmax) instead of the fused flash-attention kernels. On CUDA the fork's
    // flash-attention kernel for this model's 256-wide heads read outside its buffers with batches of our sizes: results
    // that changed between identical runs, and now and then an illegal memory access. TEVERATION_FLASH_ATTN=1 turns it back on.
    const char * fa = getenv("TEVERATION_FLASH_ATTN");
    cp.flash_attn_type = fa && atoi(fa) != 0 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;

    if (callback) {
        cp.cb_eval = keep_callback;
        cp.cb_eval_user_data = this;
    }
    ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("cannot create the backbone context");
    if (lora) {
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) fail("cannot apply the adapter");
    }
}

void Backbone::keep_prefix(const std::vector<int> & layers) {
    keep_layers = layers;
    kept.assign(layers.size(), {});
    make_context(!layers.empty());
}

void Backbone::load(const std::string & model_path, const std::string & adapter_path, int n_gpu_layers, int n_threads, bool one_file) {
    gguf_set_part(one_file ? "backbone" : "");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers < 0 ? 999 : n_gpu_layers;
    model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) fail("cannot load the backbone " + model_path);
    n_embd = llama_model_n_embd(model);

    n_threads_ = n_threads;
    make_context(false);

    if (!adapter_path.empty()) {
        gguf_set_part(one_file ? "adapter" : "");
        lora = llama_adapter_lora_init(model, adapter_path.c_str());
        gguf_set_part("");
        if (!lora) fail("cannot load the adapter " + adapter_path);
        adapter_to_f16(lora);
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &lora, 1, &scale) != 0) fail("cannot apply the adapter");
    }
}

Backbone::~Backbone() {
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);     // frees the adapter with it
}

std::vector<llama_token> Backbone::tokenize(const std::string & text) const {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> out(text.size() + 8);
    int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, false);
    if (n < 0) {
        out.resize((size_t) -n);
        n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), false, false);
    }
    out.resize((size_t) std::max(n, 0));
    return out;
}

std::vector<int32_t> Backbone::text_pos(int first, int n) {
    std::vector<int32_t> p((size_t) n * 3);
    for (int i = 0; i < n; i++) p[i * 3] = p[i * 3 + 1] = p[i * 3 + 2] = first + i;
    return p;
}

// an embedding batch: llama.cpp wants the positions section-major, [t..., h..., w..., 0...]
static int decode_embd(llama_context * ctx, const float * embd, const int32_t * pos3, int n, bool outputs) {
    std::vector<llama_pos> pos((size_t) n * 4, 0);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq0(1, 0);
    std::vector<llama_seq_id *> seq(n, seq0.data());
    std::vector<int8_t> out(n, outputs ? 1 : 0);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) pos[(size_t) j * n + i] = pos3[i * 3 + j];
    llama_batch b = {};
    b.n_tokens = n;
    b.token = nullptr;
    b.embd = const_cast<float *>(embd);
    b.pos = pos.data();
    b.n_seq_id = n_seq.data();
    b.seq_id = seq.data();
    b.logits = out.data();
    return llama_decode(ctx, b);
}

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, const int32_t * pos3, bool outputs = false) {
    const int n = (int) tokens.size();
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq0(1, 0);
    std::vector<llama_seq_id *> seq(n, seq0.data());
    std::vector<int8_t> out(n, outputs ? 1 : 0);                        // outputs: the last layer keeps every row
    for (int i = 0; i < n; i++) pos[i] = pos3[i * 3];                   // a text token has t = h = w
    llama_batch b = {};
    b.n_tokens = n;
    b.token = const_cast<llama_token *>(tokens.data());
    b.embd = nullptr;
    b.pos = pos.data();
    b.n_seq_id = n_seq.data();
    b.seq_id = seq.data();
    b.logits = out.data();
    return llama_decode(ctx, b);
}

std::vector<float> Backbone::forward(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_causal_attn(ctx, true);
    const bool keep = !keep_layers.empty();
    if (keep) { kept.assign(keep_layers.size(), {}); n_kept = 0; }
    for (const Segment & s : prefix) {
        const int n = (int) s.size(n_embd);
        if (n == 0) continue;
        keeping = keep && !s.tokens.empty();
        const int rc = s.tokens.empty() ? decode_embd(ctx, s.embd.data(), s.pos.data(), n, false) : decode_tokens(ctx, s.tokens, s.pos.data(), keeping);
        keeping = false;
        if (rc != 0) fail("backbone: the prefix failed to decode (" + std::to_string(rc) + ")");
        if (keep && !s.tokens.empty()) n_kept += n;
    }
    if (keep)
        for (const auto & k : kept)
            if (k.size() != (size_t) n_kept * n_embd) fail("backbone: a kept layer has " + std::to_string(k.size() / n_embd) + " rows, not " + std::to_string(n_kept));
    // the decision tokens: one physical batch without the causal mask, so every one sees the prefix and all the others
    const int n = (int) (block.size() / n_embd);
    llama_set_causal_attn(ctx, false);
    const int rc = decode_embd(ctx, block.data(), block_pos.data(), n, true);
    llama_set_causal_attn(ctx, true);
    if (rc != 0) fail("backbone: the decision tokens failed to decode (" + std::to_string(rc) + ")");
    std::vector<float> out((size_t) n * n_embd);
    for (int i = 0; i < n; i++) {
        const float * e = llama_get_embeddings_ith(ctx, i);
        if (!e) fail("backbone: no hidden state for decision token " + std::to_string(i));
        memcpy(out.data() + (size_t) i * n_embd, e, (size_t) n_embd * sizeof(float));
    }
    return out;
}

}  // namespace tev
