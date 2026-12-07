#include "backbone.h"
#include "util.h"

#include "gguf.h"
#include "llama-adapter.h"          // internal header of llama.cpp: the adapter's tensors
#include "llama-model.h"            // internal header of llama.cpp: the Hadamard transforms of folded weights
#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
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

void Backbone::load(const std::string & model_path, const std::string & adapter_path, int n_gpu_layers, int n_threads, bool one_file,
                    int n_seq_max, ggml_backend_buffer_type_t mapped) {
    n_seq = std::max(1, n_seq_max);
    gguf_set_part(one_file ? "backbone" : "");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers < 0 ? 999 : n_gpu_layers;
    // the matrices of the layers (the 16-bit copies take their place) and the vocabulary table (the input lookup runs on the
    // host; the tied output head is never computed, see build_logits)
    const llama_model_tensor_buft_override overrides[] = {
        {"^blk\\.[0-9]+\\.(attn_qkv|attn_gate|attn_q|attn_k|attn_v|attn_output|ssm_out|ffn_up|ffn_gate|ffn_down)\\.weight$", mapped},
        {"^token_embd\\.weight$", ggml_backend_cpu_buffer_type()},
        {nullptr, nullptr},
    };
    if (mapped) mp.tensor_buft_overrides = overrides;
    model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) fail("cannot load the backbone " + model_path);
    n_embd = llama_model_n_embd(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024 * n_seq;                // per sequence: prompt (at most 128 tokens + template) or image prefix + 128 / 432 decision tokens
    cp.n_batch = std::max(512, 128 * n_seq);
    cp.n_ubatch = cp.n_batch;               // the decision block must be one physical batch: its tokens see each other
    cp.n_outputs_max = std::max(432, 128 * n_seq);   // no more outputs than needed: keeps the reserved output buffers small
    cp.n_seq_max = n_seq;                   // with n_seq > 1 every sequence has its own 1024 cells (kv_unified stays off)
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.embeddings = true;                   // the output is the final hidden state, not a next-token distribution
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.no_perf = true;
    // Plain attention (matrix products and a softmax) instead of the fused flash-attention kernels. On CUDA the fork's
    // flash-attention kernel for this model's 256-wide heads read outside its buffers with batches of our sizes: results
    // that changed between identical runs, and now and then an illegal memory access. TEVERATION_FLASH_ATTN=1 turns it back on.
    const char * fa = getenv("TEVERATION_FLASH_ATTN");
    cp.flash_attn_type = fa && atoi(fa) != 0 ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("cannot create the backbone context");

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
    if (batch) llama_batch_ext_free(batch);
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
static int decode_embd(llama_context * ctx, const float * embd, const int32_t * pos3, int n, bool outputs, const llama_seq_id * seq_of = nullptr) {
    std::vector<llama_pos> pos((size_t) n * 4, 0);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> ids(n, 0);
    if (seq_of) ids.assign(seq_of, seq_of + n);
    std::vector<llama_seq_id *> seq(n);
    for (int i = 0; i < n; i++) seq[i] = &ids[i];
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

static int decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, const int32_t * pos3, const llama_seq_id * seq_of = nullptr) {
    const int n = (int) tokens.size();
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> ids(n, 0);
    if (seq_of) ids.assign(seq_of, seq_of + n);
    std::vector<llama_seq_id *> seq(n);
    for (int i = 0; i < n; i++) seq[i] = &ids[i];
    std::vector<int8_t> out(n, 0);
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

bool Backbone::forward_one_pass(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos,
                                std::vector<float> & out) {
    const int n = (int) (block.size() / n_embd);
    if (n == 0) return false;
    int n_prefix = 0;
    llama_pos last = -1;                                    // the prefix's highest position
    for (const Segment & s : prefix) {
        const int k = (int) s.size(n_embd);
        n_prefix += k;
        for (int i = 0; i < k; i++) last = std::max<llama_pos>(last, s.pos[(size_t) i * 3]);
    }
    llama_pos first = block_pos[0];                         // the block's lowest position
    for (int i = 0; i < n; i++) first = std::min<llama_pos>(first, block_pos[(size_t) i * 3]);
    // the block must follow the prefix, and all of it must be one physical batch with room for every hidden state
    if (first <= last || n_prefix + n > (int) llama_n_ubatch(ctx) || n_prefix + n > std::max(432, 128 * n_seq)) return false;
    if (!batch) batch = llama_batch_ext_init(ctx);
    if (!batch) return false;
    llama_batch_ext_clear(batch);
    auto add = [&](int idx, const int32_t * p3, bool is_token, bool output) {
        if (idx < 0) fail("backbone: the one-pass batch is full (" + std::to_string(idx) + ")");
        const llama_pos p[4] = {p3[0], p3[1], p3[2], 0};    // M-RoPE: t, h, w (a token id takes t only)
        llama_batch_ext_set_pos(batch, idx, is_token ? &p[0] : p);
        llama_batch_ext_set_output_embd(batch, idx, output);
    };
    for (const Segment & s : prefix) {
        const int k = (int) s.size(n_embd);
        for (int i = 0; i < k; i++) {
            const bool tok = !s.tokens.empty();
            const int idx = tok ? llama_batch_ext_add_token(batch, 0, s.tokens[i])
                                : llama_batch_ext_add_embd(batch, 0, llama_embd{s.embd.data() + (size_t) i * n_embd, 1, (size_t) n_embd});
            add(idx, s.pos.data() + (size_t) i * 3, tok, false);
        }
    }
    for (int i = 0; i < n; i++) {
        const int idx = llama_batch_ext_add_embd(batch, 0, llama_embd{block.data() + (size_t) i * n_embd, 1, (size_t) n_embd});
        add(idx, block_pos.data() + (size_t) i * 3, false, true);
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_causal_attn(ctx, true);
    llama_set_free_attn_from(first);
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    llama_set_free_attn_from(-1);
    if (rc != 0) fail("backbone: the one-pass batch failed to decode (" + std::to_string(rc) + ")");
    out.resize((size_t) n * n_embd);
    for (int i = 0; i < n; i++) {
        const float * e = llama_get_embeddings_ith(ctx, n_prefix + i);
        if (!e) fail("backbone: no hidden state for decision token " + std::to_string(i));
        memcpy(out.data() + (size_t) i * n_embd, e, (size_t) n_embd * sizeof(float));
    }
    return true;
}

std::vector<float> Backbone::forward(const std::vector<Segment> & prefix, const std::vector<float> & block, const std::vector<int32_t> & block_pos) {
    if (one_pass) {
        std::vector<float> out;
        if (forward_one_pass(prefix, block, block_pos, out)) return out;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_causal_attn(ctx, true);
    for (const Segment & s : prefix) {
        const int n = (int) s.size(n_embd);
        if (n == 0) continue;
        const int rc = s.tokens.empty() ? decode_embd(ctx, s.embd.data(), s.pos.data(), n, false) : decode_tokens(ctx, s.tokens, s.pos.data());
        if (rc != 0) fail("backbone: the prefix failed to decode (" + std::to_string(rc) + ")");
    }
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

std::vector<std::vector<float>> Backbone::forward_multi(const std::vector<Segment> & prefixes, const std::vector<std::vector<float>> & blocks,
                                                        const std::vector<std::vector<int32_t>> & block_pos) {
    const int S = (int) prefixes.size();
    if (S == 0 || S > n_seq || (int) blocks.size() != S || (int) block_pos.size() != S) fail("backbone: wrong number of sequences");
    const int nb = (int) (blocks[0].size() / n_embd);
    for (const auto & b : blocks)
        if ((int) (b.size() / n_embd) != nb) fail("backbone: the blocks of one pass must have the same length");
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_causal_attn(ctx, true);
    std::vector<llama_token> tok;
    std::vector<int32_t> pos;
    std::vector<llama_seq_id> sid;
    for (int s = 0; s < S; s++) {
        const Segment & p = prefixes[s];
        if (p.tokens.empty()) fail("backbone: forward_multi takes token prefixes only");
        tok.insert(tok.end(), p.tokens.begin(), p.tokens.end());
        pos.insert(pos.end(), p.pos.begin(), p.pos.end());
        sid.insert(sid.end(), p.tokens.size(), (llama_seq_id) s);
    }
    int rc = decode_tokens(ctx, tok, pos.data(), sid.data());
    if (rc != 0) fail("backbone: the prefixes failed to decode (" + std::to_string(rc) + ")");
    std::vector<float> emb;
    pos.clear();
    sid.clear();
    for (int s = 0; s < S; s++) {
        emb.insert(emb.end(), blocks[s].begin(), blocks[s].end());
        pos.insert(pos.end(), block_pos[s].begin(), block_pos[s].end());
        sid.insert(sid.end(), (size_t) nb, (llama_seq_id) s);
    }
    llama_set_causal_attn(ctx, false);
    rc = decode_embd(ctx, emb.data(), pos.data(), nb * S, true, sid.data());
    llama_set_causal_attn(ctx, true);
    if (rc != 0) fail("backbone: the decision tokens failed to decode (" + std::to_string(rc) + ")");
    std::vector<std::vector<float>> out((size_t) S, std::vector<float>((size_t) nb * n_embd));
    for (int s = 0; s < S; s++)
        for (int i = 0; i < nb; i++) {
            const float * e = llama_get_embeddings_ith(ctx, s * nb + i);
            if (!e) fail("backbone: no hidden state for decision token " + std::to_string(i));
            memcpy(out[s].data() + (size_t) i * n_embd, e, (size_t) n_embd * sizeof(float));
        }
    return out;
}

// the activation-side transform of a Hadamard-folded weight (as llm_graph_context::build_hadamard_input), applied to the
// columns of x [n_in, n]
static ggml_tensor * hadamard_columns(ggml_context * c, ggml_tensor * x, const llama_hadamard_transform & t) {
    if (t.perm_rep > 1) {
        const int64_t n = x->ne[1];
        x = ggml_reshape_4d(c, x, t.perm_hd, t.perm_nk, t.perm_rep, n);
        x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        x = ggml_reshape_2d(c, x, t.perm_hd * t.perm_nk * t.perm_rep, n);
    }
    if (t.signs) x = ggml_mul(c, x, t.signs);
    const int64_t bs = t.rot->ne[0];
    ggml_tensor * r = ggml_reshape_4d(c, x, bs, x->ne[0] / bs, x->ne[1], 1);
    r = ggml_mul_mat(c, t.rot, r);
    ggml_mul_mat_set_hint(r, GGML_HINT_SRC0_IS_HADAMARD);
    return ggml_reshape_2d(c, r, x->ne[0], x->ne[1]);
}

int Backbone::fold_adapter() {
    if (!lora || lora->ab_map.empty() || !model) return 0;
    typedef bool (*fold_fn)(const ggml_tensor *, const ggml_tensor *, float);
    std::map<std::string, ggml_tensor *> by_name;
    for (auto & p : model->tensors_by_name) by_name[p.first] = p.second;
    ggml_backend_t gpu = nullptr, cpu = nullptr;
    ggml_backend_sched_t sched = nullptr;
    fold_fn fold = nullptr;
    std::vector<std::string> done;
    double worst = 0;
    for (auto & it : lora->ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & lw = it.second;
        auto w_it = by_name.find(name);
        if (w_it == by_name.end() || !w_it->second->buffer) continue;
        ggml_tensor * w = w_it->second;
        const std::string base = name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0 ? name.substr(0, name.size() - 7) : name;
        if (by_name.count(base + ".scale")) continue;                      // a scaled weight: keep the adapter path
        if (!gpu) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) break;
            fold = (fold_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_weight_cache_fold");
            if (!fold) break;
            gpu = ggml_backend_dev_init(dev, nullptr);
            cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            if (!gpu || !cpu) break;
            ggml_backend_t bk[2] = {gpu, cpu};
            sched = ggml_backend_sched_new(bk, nullptr, 2, 1024, false, true);
        }
        ggml_init_params ip = {256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
        ggml_context * c = ggml_init(ip);
        ggml_tensor * a = lw.a->type == GGML_TYPE_F32 ? lw.a : ggml_cast(c, lw.a, GGML_TYPE_F32);       // [n_in, rank]
        ggml_tensor * b = lw.b->type == GGML_TYPE_F32 ? lw.b : ggml_cast(c, lw.b, GGML_TYPE_F32);       // [rank, n_out]
        ggml_tensor * d = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, a)), b);                         // [n_in, n_out] = B A
        d = ggml_scale(c, d, lw.get_scale(lora->alpha, 1.0f));
        ggml_tensor * x = d;
        auto rt = model->hdmd.rot.find(w);
        if (rt != model->hdmd.rot.end()) x = hadamard_columns(c, d, rt->second);
        if (x == d) x = ggml_cont(c, d);
        ggml_tensor * nd = ggml_sum(c, ggml_sqr(c, d));
        ggml_tensor * nx = ggml_sum(c, ggml_sqr(c, x));
        ggml_set_output(x); ggml_set_output(nd); ggml_set_output(nx);
        ggml_cgraph * gf = ggml_new_graph(c);
        ggml_build_forward_expand(gf, x);
        ggml_build_forward_expand(gf, nd);
        ggml_build_forward_expand(gf, nx);
        ggml_backend_sched_reset(sched);
        bool ok = ggml_backend_sched_alloc_graph(sched, gf) && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
        if (ok) {
            float n2d = 0, n2x = 0;
            ggml_backend_tensor_get(nd, &n2d, 0, sizeof(float));
            ggml_backend_tensor_get(nx, &n2x, 0, sizeof(float));
            // the transform is orthogonal up to a constant c (H with or without 1/sqrt(n)): x = c Q d, and the folded weight
            // needs Q d / c = x / c^2
            const double r2 = n2d > 0 ? (double) n2x / n2d : 1.0;
            worst = std::max(worst, std::fabs(r2 - 1.0));
            ok = std::isfinite(r2) && r2 > 0 && fold(w, x, (float) (1.0 / r2));
        }
        ggml_free(c);
        if (ok) done.push_back(name);
    }
    if (sched) ggml_backend_sched_free(sched);
    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
    if (done.empty()) return 0;
    for (const std::string & n : done) lora->ab_map.erase(n);
    llama_set_adapters_lora(ctx, nullptr, 0, nullptr);                  // rebuild the graphs without the folded products
    if (!lora->ab_map.empty()) {
        float scale = 1.0f;
        llama_set_adapters_lora(ctx, &lora, 1, &scale);
    }
    if (getenv("TEVERATION_TIMING")) fprintf(stderr, "fold: %zu weights folded, %zu kept; transform norm ratio off by %.2e\n", done.size(), lora->ab_map.size(), worst);
    return (int) done.size();
}

}  // namespace tev
