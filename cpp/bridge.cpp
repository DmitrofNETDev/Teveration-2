#include <cstdlib>
#include "bridge.h"
#include "util.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace tev {

namespace {

enum { K_PREFIX = 0, K_PROMPT = 1, K_SUFFIX = 2, K_TAIL = 3, K_PAD = 4 };
struct Row { int kind, idx; std::vector<int> cover; int token; int a = -1, b = -1; };   // a, b: bytes of the flow prompt

// a . b with eight independent sums, so the compiler can vectorize it without reassociating one sum
inline float dot(const float * a, const float * b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int k = 0;
    for (; k + 8 <= n; k += 8)
        for (int j = 0; j < 8; j++) s[j] += a[k + j] * b[k + j];
    float t = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; k < n; k++) t += a[k] * b[k];
    return t;
}

// f(i) for i in [0, n) on `threads` threads
template <typename F>
void parallel_for(int n, int threads, F && f) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) { for (int i = 0; i < n; i++) f(i); return; }
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] { for (int i = t; i < n; i += threads) f(i); });
    for (auto & th : pool) th.join();
}

std::vector<int> token_lengths(const llama_vocab * v, const std::string & text, bool special, std::vector<int> * id_out = nullptr) {
    std::vector<llama_token> ids(text.size() + 16);
    int n = llama_tokenize(v, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, special);
    if (n < 0) {
        ids.resize((size_t) -n);
        n = llama_tokenize(v, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, special);
    }
    std::vector<int> len((size_t) std::max(n, 0));
    if (id_out) id_out->insert(id_out->end(), ids.begin(), ids.begin() + std::max(n, 0));
    char piece[512];
    for (int i = 0; i < n; i++) {
        const int l = llama_token_to_piece(v, ids[i], piece, sizeof(piece), 0, true);
        len[i] = l < 0 ? 0 : l;
    }
    return len;
}

// klein's rows: "<|im_start|>user\n", the flow prompt and the assistant tail, tokenized apart by Qwen3, then pads; a
// row of the prompt covers the decision-model prompt tokens whose bytes overlap its own
std::vector<Row> layout(const llama_vocab * q3, const llama_vocab * t2, const std::string & prompt, const std::string & flow, int rows, int & n_t2) {
    std::vector<int> ids;
    const std::vector<int> pre = token_lengths(q3, "<|im_start|>user\n", true, &ids);
    const std::vector<int> mid = token_lengths(q3, flow, false, &ids);
    const std::vector<int> tail = token_lengths(q3, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true, &ids);
    const std::vector<int> t2len = token_lengths(t2, prompt, false);
    n_t2 = (int) t2len.size();
    std::vector<std::pair<int, int>> spans;
    int at = 0;
    for (int l : t2len) { spans.push_back({at, at + l}); at += l; }
    const int raw = (int) prompt.size();
    std::vector<Row> out;
    for (size_t j = 0; j < pre.size(); j++) out.push_back({K_PREFIX, (int) j, {}, 0});
    at = 0;
    int suffix = 0;
    for (size_t j = 0; j < mid.size(); j++) {
        const int a = at, b = at + mid[j];
        at = b;
        std::vector<int> cover;
        if (a < raw)
            for (size_t i = 0; i < spans.size(); i++)
                if (spans[i].first < std::min(b, raw) && spans[i].second > a) cover.push_back((int) i);
        if (!cover.empty()) out.push_back({K_PROMPT, (int) j, cover, 0, a, b});
        else out.push_back({K_SUFFIX, suffix++, {}, 0, a, b});
    }
    for (size_t j = 0; j < tail.size(); j++) out.push_back({K_TAIL, (int) j, {}, 0});
    for (int j = 0, n0 = (int) out.size(); n0 + j < rows; j++) out.push_back({K_PAD, n0 + j, {}, 0});
    out.resize(std::min<size_t>(out.size(), (size_t) rows));
    for (size_t r = 0; r < out.size(); r++) out[r].token = r < ids.size() ? ids[r] : 151643;     // pads: <|endoftext|>
    return out;
}

}  // namespace

const Bridge::Mat & Bridge::get(const std::string & name) const {
    auto it = m.find(name);
    if (it == m.end()) fail("the bridge file has no tensor " + name);
    return it->second;
}

void Bridge::load(const std::string & path, int n_threads) {
    threads = n_threads > 0 ? n_threads : (int) std::max(1u, std::thread::hardware_concurrency() / 2);
    ggml_context * c = nullptr;
    gguf_context * g = gguf_init_from_file(path.c_str(), {false, &c});
    if (!g) fail("cannot read the bridge " + path);
    auto u32 = [&](const char * k) {
        const int64_t id = gguf_find_key(g, k);
        if (id < 0) fail(std::string("the bridge file has no key ") + k);
        return (int) gguf_get_val_u32(g, id);
    };
    {
        const int64_t id = gguf_find_key(g, "bridge.tok_k");
        tok_k = id < 0 ? 0 : (int) gguf_get_val_u32(g, id);
    }
    {
        const int64_t id = gguf_find_key(g, "quote.d");
        q_d = 0;
        if (id >= 0) {
            q_d = u32("quote.d"); q_layers = u32("quote.layers"); q_heads = u32("quote.heads"); q_tok_k = u32("quote.tok_k");
            q_db = u32("quote.db"); q_maxb = u32("quote.maxb"); q_maxt = u32("quote.maxt");
        }
    }
    d = u32("bridge.d"); layers = u32("bridge.layers"); heads = u32("bridge.heads"); n_in = u32("bridge.n_in");
    width = u32("bridge.width"); out = u32("bridge.out"); rows = u32("bridge.rows"); t2_head = u32("bridge.t2_head");
    const int64_t lid = gguf_find_key(g, "bridge.t2_layers");
    if (lid < 0) fail("the bridge file has no bridge.t2_layers");
    t2_layers.clear();
    for (size_t i = 0; i < gguf_get_arr_n(g, lid); i++) t2_layers.push_back(((const int32_t *) gguf_get_arr_data(g, lid))[i]);
    m.clear();
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const char * name = gguf_get_tensor_name(g, i);
        ggml_tensor * t = ggml_get_tensor(c, name);
        Mat & x = m[name];
        x.cols = (int) t->ne[0];
        x.rows = (int) (ggml_nelements(t) / t->ne[0]);
        x.w.resize((size_t) ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) memcpy(x.w.data(), t->data, x.w.size() * sizeof(float));
        else ggml_get_type_traits(t->type)->to_float(t->data, x.w.data(), (int64_t) x.w.size());
    }
    gguf_free(g);
    ggml_free(c);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    vocab_model = llama_model_load_from_file(path.c_str(), mp);
    if (!vocab_model) fail("cannot read the Qwen3 vocabulary of the bridge " + path);
}

Bridge::~Bridge() {
    if (vocab_model) llama_model_free(vocab_model);
}

std::vector<float> Bridge::condition(const std::vector<std::vector<float>> & states, int N, const std::string & prompt,
                                     const std::string & flow, const llama_vocab * t2) const {
    if (states.size() != t2_layers.size()) fail("bridge: wrong number of decision-model layers");
    const int L = (int) t2_layers.size(), R = rows;
    // y[n][W.rows] = x[n][W.cols] W^T + b
    auto lin = [&](const std::vector<float> & x, int n, const std::string & name) {
        const Mat & W = get(name + ".weight"), & b = get(name + ".bias");
        std::vector<float> y((size_t) n * W.rows);
        parallel_for(W.rows, threads, [&](int o) {
            const float * w = W.w.data() + (size_t) o * W.cols;
            for (int i = 0; i < n; i++) {
                y[(size_t) i * W.rows + o] = dot(x.data() + (size_t) i * W.cols, w, W.cols) + b.w[o];
            }
        });
        return y;
    };
    auto norm = [&](const std::vector<float> & x, int n, const std::string & name) {
        const Mat & g = get(name + ".weight"), & b = get(name + ".bias");
        std::vector<float> y((size_t) n * d);
        for (int i = 0; i < n; i++) {
            const float * a = x.data() + (size_t) i * d;
            double mu = 0, var = 0;
            for (int k = 0; k < d; k++) mu += a[k];
            mu /= d;
            for (int k = 0; k < d; k++) var += (a[k] - mu) * (a[k] - mu);
            const float r = (float) (1.0 / std::sqrt(var / d + 1e-5));
            for (int k = 0; k < d; k++) y[(size_t) i * d + k] = (float) (a[k] - mu) * r * g.w[k] + b.w[k];
        }
        return y;
    };
    // softmax attention, heads of d / heads; k and v rows have strides ks and vs
    auto attend = [&](const float * q, int nq, const float * k, const float * v, int nk, int ks, int vs) {
        const int dh = d / heads;
        const float scale = 1.0f / std::sqrt((float) dh);
        std::vector<float> o((size_t) nq * d);
        parallel_for(heads * nq, threads, [&](int hi) {
            const int h = hi / nq, i = hi % nq;
            std::vector<float> s((size_t) nk);
            float mx = -1e30f;
            for (int j = 0; j < nk; j++) {
                float a = 0.f;
                for (int t = 0; t < dh; t++) a += q[(size_t) i * d + h * dh + t] * k[(size_t) j * ks + h * dh + t];
                s[j] = a * scale;
                mx = std::max(mx, s[j]);
            }
            float sum = 0.f;
            for (int j = 0; j < nk; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
            for (int t = 0; t < dh; t++) {
                float a = 0.f;
                for (int j = 0; j < nk; j++) a += s[j] * v[(size_t) j * vs + h * dh + t];
                o[(size_t) i * d + h * dh + t] = a / sum;
            }
        });
        return o;
    };

    // memory: the decision model's tokens, each layer at unit RMS, side by side
    std::vector<float> feats((size_t) N * L * width);
    for (int l = 0; l < L; l++) {
        if (states[l].size() != (size_t) N * width) fail("bridge: a decision-model layer has the wrong size");
        for (int i = 0; i < N; i++) {
            const float * a = states[l].data() + (size_t) i * width;
            double ms = 0;
            for (int k = 0; k < width; k++) ms += (double) a[k] * a[k];
            const float r = (float) (1.0 / std::sqrt(ms / width + 1e-6));
            float * dst = feats.data() + ((size_t) i * L + l) * width;
            for (int k = 0; k < width; k++) dst[k] = a[k] * r;
        }
    }
    int n_t2 = 0;
    const std::vector<Row> rws = layout(llama_model_get_vocab(vocab_model), t2, prompt, flow, R, n_t2);
    const int n_prompt = std::min(n_t2, N - t2_head);
    const int plan = flow != prompt ? 1 : 0;
    std::vector<float> mem = lin(feats, N, "inp");
    {
        const Mat & mp_ = get("mem_pos.weight"), & mk = get("mem_kind.weight");
        for (int i = 0; i < N; i++) {
            const int kind = i < t2_head ? 0 : (i < t2_head + n_prompt ? 1 : 2);
            for (int k = 0; k < d; k++) mem[(size_t) i * d + k] += mp_.w[(size_t) i * d + k] + mk.w[(size_t) kind * d + k];
        }
        mem = norm(mem, N, "mem_norm");
    }
    // queries: row kind, index, position, text plan, and the mean of the decision tokens the row covers
    std::vector<float> x((size_t) R * d, 0.f), pooled((size_t) R * d, 0.f);
    {
        const Mat & qk = get("q_kind.weight"), & qi = get("q_idx.weight"), & qp = get("q_pos.weight"), & ql = get("q_plan.weight");
        for (int r = 0; r < (int) rws.size(); r++) {
            const Row & row = rws[r];
            const int idx = std::min(row.idx, R - 1);
            for (int k = 0; k < d; k++)
                x[(size_t) r * d + k] = qk.w[(size_t) row.kind * d + k] + qi.w[(size_t) idx * d + k] + qp.w[(size_t) r * d + k] + ql.w[(size_t) plan * d + k];
            for (int c : row.cover)
                if (t2_head + c < N)
                    for (int k = 0; k < d; k++) pooled[(size_t) r * d + k] += mem[(size_t) (t2_head + c) * d + k] / (float) row.cover.size();
        }
        const std::vector<float> sp = lin(pooled, R, "span");
        for (size_t i = 0; i < x.size(); i++) x[i] += sp[i];
        if (tok_k > 0) {                   // each row's own Qwen3 token, as fixed embedding features
            const Mat & tf = get("tok_feats");
            std::vector<float> f((size_t) R * tok_k, 0.f);
            for (int r = 0; r < (int) rws.size(); r++)
                if (rws[r].token >= 0 && rws[r].token < tf.rows)
                    memcpy(f.data() + (size_t) r * tok_k, tf.w.data() + (size_t) rws[r].token * tf.cols, tok_k * sizeof(float));
            const std::vector<float> tq = lin(f, R, "q_tok");
            for (size_t i = 0; i < x.size(); i++) x[i] += tq[i];
        }
    }
    for (int l = 0; l < layers; l++) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        const std::vector<float> qkv = lin(norm(x, R, p + "n1"), R, p + "qkv");      // [R][3d]
        std::vector<float> q((size_t) R * d);
        for (int r = 0; r < R; r++) memcpy(q.data() + (size_t) r * d, qkv.data() + (size_t) r * 3 * d, d * sizeof(float));
        std::vector<float> t = lin(attend(q.data(), R, qkv.data() + d, qkv.data() + 2 * d, R, 3 * d, 3 * d), R, p + "o1");
        for (size_t i = 0; i < x.size(); i++) x[i] += t[i];
        const std::vector<float> kv = lin(mem, N, p + "kv2");                         // [N][2d]
        const std::vector<float> q2 = lin(norm(x, R, p + "n2"), R, p + "q2");
        t = lin(attend(q2.data(), R, kv.data(), kv.data() + d, N, 2 * d, 2 * d), R, p + "o2");
        for (size_t i = 0; i < x.size(); i++) x[i] += t[i];
        std::vector<float> f = lin(norm(x, R, p + "n3"), R, p + "ff.0");
        for (float & v : f) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
        t = lin(f, R, p + "ff.2");
        for (size_t i = 0; i < x.size(); i++) x[i] += t[i];
    }
    std::vector<float> y = lin(norm(x, R, "out_norm"), R, "head");
    const Mat & mean = get("mean"), & sd = get("std"), & prefix = get("prefix");
    for (int r = 0; r < R; r++)
        for (int k = 0; k < out; k++) {
            float & v = y[(size_t) r * out + k];
            v = r < 3 ? prefix.w[(size_t) r * out + k] : v * sd.w[k] + mean.w[k];
        }
    if (q_d > 0) {
        // quoted spans of the prompt ("..." first, then curly quotes), quotes included; each prompt row whose bytes
        // overlap one belongs to it
        std::vector<std::pair<int, int>> spans;
        const std::pair<const char *, const char *> marks[2] = {{"\"", "\""}, {"\xe2\x80\x9c", "\xe2\x80\x9d"}};
        for (const auto & mk : marks) {
            size_t at = 0;
            while (true) {
                const size_t o = prompt.find(mk.first, at);
                if (o == std::string::npos) break;
                const size_t c = prompt.find(mk.second, o + std::strlen(mk.first));
                if (c == std::string::npos) break;
                spans.push_back({(int) o, (int) (c + std::strlen(mk.second))});
                at = c + std::strlen(mk.second);
            }
        }
        for (const auto & sp : spans) {
            std::vector<int> rr, ids;
            std::vector<std::string> pieces;
            for (int r = 0; r < (int) rws.size(); r++) {
                const Row & row = rws[r];
                if ((row.kind == K_PROMPT || row.kind == K_SUFFIX) && row.a < sp.second && row.b > sp.first) {
                    rr.push_back(r); ids.push_back(row.token); pieces.push_back(flow.substr((size_t) row.a, (size_t) (row.b - row.a)));
                }
            }
            if (rr.empty() || (int) rr.size() > q_maxt) continue;
            const std::vector<float> q = quote_rows(ids, pieces);
            for (size_t i = 0; i < rr.size(); i++)
                memcpy(y.data() + (size_t) rr[i] * out, q.data() + i * (size_t) out, (size_t) out * sizeof(float));
        }
    }
    // TEV_BRIDGE_PADS=0 (research): leave out the pad rows (they come last), so the flow model reads only the template,
    // the prompt and the tail
    if (const char * e = std::getenv("TEV_BRIDGE_PADS"); e && *e && std::atoi(e) == 0) {
        size_t keep = 0;
        for (const Row & row : rws) keep += row.kind != K_PAD;
        y.resize(keep * (size_t) out);
    }
    return y;
}

// The quote encoder (Teveration-4K distill/bridge/train_quote.py): each token is its bytes (embedded per position,
// zero past its end) and its token code, a pre-norm causal transformer (PyTorch TransformerEncoderLayer, GELU) runs
// over the span, and the head writes klein's raw rows (trained in txt_in's space, exported through its pseudo-inverse).
std::vector<float> Bridge::quote_rows(const std::vector<int> & ids, const std::vector<std::string> & pieces) const {
    const int T = (int) ids.size(), D = q_d, H = q_heads, dh = D / H;
    auto W = [&](const std::string & n) -> const Mat & { return get("quote." + n); };
    auto lin = [&](const std::vector<float> & x, int n, const Mat & w, const Mat & b) {
        std::vector<float> y2((size_t) n * w.rows);
        parallel_for(w.rows, threads, [&](int o) {
            const float * wr = w.w.data() + (size_t) o * w.cols;
            for (int i = 0; i < n; i++) y2[(size_t) i * w.rows + o] = dot(x.data() + (size_t) i * w.cols, wr, w.cols) + b.w[o];
        });
        return y2;
    };
    auto lnorm = [&](const std::vector<float> & x, int n, const std::string & name) {
        const Mat & g = W(name + ".weight"), & b = W(name + ".bias");
        std::vector<float> y2((size_t) n * D);
        for (int i = 0; i < n; i++) {
            const float * a = x.data() + (size_t) i * D;
            double mu = 0, var = 0;
            for (int k = 0; k < D; k++) mu += a[k];
            mu /= D;
            for (int k = 0; k < D; k++) var += (a[k] - mu) * (a[k] - mu);
            const float r = (float) (1.0 / std::sqrt(var / D + 1e-5));
            for (int k = 0; k < D; k++) y2[(size_t) i * D + k] = (float) (a[k] - mu) * r * g.w[k] + b.w[k];
        }
        return y2;
    };
    // input: bytes and token codes
    const Mat & be = W("byte.weight"), & bp = W("bpos"), & tf = get("tok_feats");
    const int nin = q_maxb * q_db + q_tok_k;
    std::vector<float> e((size_t) T * nin, 0.f);
    for (int t = 0; t < T; t++) {
        float * et = e.data() + (size_t) t * nin;
        const std::string & pc = pieces[t];
        for (int j = 0; j < q_maxb && j < (int) pc.size(); j++) {
            const int b = (unsigned char) pc[j] + 1;
            for (int k = 0; k < q_db; k++) et[j * q_db + k] = be.w[(size_t) b * q_db + k] + bp.w[(size_t) j * q_db + k];
        }
        if (ids[t] >= 0 && ids[t] < tf.rows)
            for (int k = 0; k < q_tok_k; k++) et[q_maxb * q_db + k] = tf.w[(size_t) ids[t] * tf.cols + k];
    }
    std::vector<float> x = lin(e, T, W("inp.weight"), W("inp.bias"));
    const Mat & pos = W("pos");
    for (int t = 0; t < T; t++)
        for (int k = 0; k < D; k++) x[(size_t) t * D + k] += pos.w[(size_t) t * D + k];
    const float scale = 1.0f / std::sqrt((float) dh);
    for (int l = 0; l < q_layers; l++) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        const std::vector<float> qkv = lin(lnorm(x, T, p + "norm1"), T, W(p + "self_attn.in_proj_weight"), W(p + "self_attn.in_proj_bias"));
        std::vector<float> o((size_t) T * D, 0.f);
        for (int h = 0; h < H; h++)
            for (int i = 0; i < T; i++) {               // causal: token i sees tokens 0..i
                std::vector<float> s((size_t) i + 1);
                float mx = -1e30f;
                for (int j = 0; j <= i; j++) {
                    float a = 0.f;
                    for (int k = 0; k < dh; k++) a += qkv[(size_t) i * 3 * D + h * dh + k] * qkv[(size_t) j * 3 * D + D + h * dh + k];
                    s[j] = a * scale; mx = std::max(mx, s[j]);
                }
                float sum = 0.f;
                for (int j = 0; j <= i; j++) { s[j] = std::exp(s[j] - mx); sum += s[j]; }
                for (int k = 0; k < dh; k++) {
                    float a = 0.f;
                    for (int j = 0; j <= i; j++) a += s[j] * qkv[(size_t) j * 3 * D + 2 * D + h * dh + k];
                    o[(size_t) i * D + h * dh + k] = a / sum;
                }
            }
        std::vector<float> t2 = lin(o, T, W(p + "self_attn.out_proj.weight"), W(p + "self_attn.out_proj.bias"));
        for (size_t i = 0; i < x.size(); i++) x[i] += t2[i];
        std::vector<float> f = lin(lnorm(x, T, p + "norm2"), T, W(p + "linear1.weight"), W(p + "linear1.bias"));
        for (float & v : f) v = 0.5f * v * (1.0f + std::erf(v * 0.70710678f));
        t2 = lin(f, T, W(p + "linear2.weight"), W(p + "linear2.bias"));
        for (size_t i = 0; i < x.size(); i++) x[i] += t2[i];
    }
    return lin(lnorm(x, T, "norm"), T, W("head.weight"), W("head.bias"));
}

}  // namespace tev
