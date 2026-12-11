#include "runtime.h"
#include "single.h"
#include <chrono>
#include <cstdio>
#include "util.h"

#include "gguf.h"
#include "clip.h"
#include "clip-impl.h"
#include "mtmd.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <thread>

namespace tev {

// ---- random numbers ---------------------------------------------------------------------------------------------------------
Rng::Rng(uint64_t seed) {
    for (auto & v : s) {                       // splitmix64 fills the state
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        v = z ^ (z >> 31);
    }
}

uint64_t Rng::next() {
    auto rotl = [](uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
    const uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
}

double Rng::uniform() { return (double) (next() >> 11) * (1.0 / 9007199254740992.0); }

double Rng::normal() {
    const double u1 = 1.0 - uniform(), u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// ---- pictures ---------------------------------------------------------------------------------------------------------------
Image to_image(const std::vector<float> & chw, int size) {
    Image im;
    im.width = im.height = size;
    im.rgb.resize((size_t) size * size * 3);
    for (int c = 0; c < 3; c++)
        for (size_t i = 0; i < (size_t) size * size; i++) {
            const float v = std::min(1.0f, std::max(0.0f, chw[(size_t) c * size * size + i]));
            im.rgb[i * 3 + c] = (uint8_t) std::lround(v * 255.0f);
        }
    return im;
}

// bilinear with half-pixel centres on float planes [C, H, W] (PyTorch's F.interpolate, align_corners = False)
static std::vector<float> interp(const std::vector<float> & src, int C, int H, int W, int oh, int ow) {
    std::vector<float> out((size_t) C * oh * ow);
    for (int y = 0; y < oh; y++) {
        const float fy = std::max(0.0f, (y + 0.5f) * H / oh - 0.5f);
        const int y0 = std::min((int) fy, H - 1), y1 = std::min(y0 + 1, H - 1);
        const float wy = fy - y0;
        for (int x = 0; x < ow; x++) {
            const float fx = std::max(0.0f, (x + 0.5f) * W / ow - 0.5f);
            const int x0 = std::min((int) fx, W - 1), x1 = std::min(x0 + 1, W - 1);
            const float wx = fx - x0;
            for (int c = 0; c < C; c++) {
                const float * p = src.data() + (size_t) c * H * W;
                out[((size_t) c * oh + y) * ow + x] = (1 - wy) * ((1 - wx) * p[(size_t) y0 * W + x0] + wx * p[(size_t) y0 * W + x1])
                                                    + wy * ((1 - wx) * p[(size_t) y1 * W + x0] + wx * p[(size_t) y1 * W + x1]);
            }
        }
    }
    return out;
}

static std::vector<float> to_planes(const Image & im) {
    std::vector<float> p((size_t) 3 * im.width * im.height);
    for (size_t i = 0; i < (size_t) im.width * im.height; i++)
        for (int c = 0; c < 3; c++) p[(size_t) c * im.width * im.height + i] = im.rgb[i * 3 + c];
    return p;
}

Image resize_bilinear(const Image & src, int width, int height) {
    const std::vector<float> p = interp(to_planes(src), 3, src.height, src.width, height, width);
    Image im;
    im.width = width;
    im.height = height;
    im.rgb.resize((size_t) width * height * 3);
    for (size_t i = 0; i < (size_t) width * height; i++)
        for (int c = 0; c < 3; c++) im.rgb[i * 3 + c] = (uint8_t) std::min(255L, std::max(0L, std::lround(p[(size_t) c * width * height + i])));
    return im;
}

Image center_square(const Image & src, int size) {
    if (src.width == size && src.height == size) return src;
    // shrink by whole factors first (box filter), so that the final bilinear step never skips pixels
    Image cur = src;
    while (std::min(cur.width, cur.height) >= 2 * size) {
        Image h;
        h.width = cur.width / 2;
        h.height = cur.height / 2;
        h.rgb.resize((size_t) h.width * h.height * 3);
        for (int y = 0; y < h.height; y++)
            for (int x = 0; x < h.width; x++)
                for (int c = 0; c < 3; c++) {
                    const int a = cur.rgb[((size_t) (2 * y) * cur.width + 2 * x) * 3 + c], b = cur.rgb[((size_t) (2 * y) * cur.width + 2 * x + 1) * 3 + c];
                    const int d = cur.rgb[((size_t) (2 * y + 1) * cur.width + 2 * x) * 3 + c], e = cur.rgb[((size_t) (2 * y + 1) * cur.width + 2 * x + 1) * 3 + c];
                    h.rgb[((size_t) y * h.width + x) * 3 + c] = (uint8_t) ((a + b + d + e + 2) / 4);
                }
        cur = h;
    }
    const double s = (double) size / std::min(cur.width, cur.height);
    const int w = std::max(size, (int) std::lround(cur.width * s)), hh = std::max(size, (int) std::lround(cur.height * s));
    const Image r = resize_bilinear(cur, w, hh);
    Image out;
    out.width = out.height = size;
    out.rgb.resize((size_t) size * size * 3);
    const int l = (w - size) / 2, t = (hh - size) / 2;
    for (int y = 0; y < size; y++)
        memcpy(&out.rgb[(size_t) y * size * 3], &r.rgb[((size_t) (y + t) * w + l) * 3], (size_t) size * 3);
    return out;
}

Image to_gray(const Image & src) {
    Image g = src;
    for (size_t i = 0; i < (size_t) src.width * src.height; i++) {
        const double y = 0.299 * src.rgb[i * 3] + 0.587 * src.rgb[i * 3 + 1] + 0.114 * src.rgb[i * 3 + 2];
        const uint8_t v = (uint8_t) std::min(255.0, std::max(0.0, std::nearbyint(y)));
        g.rgb[i * 3] = g.rgb[i * 3 + 1] = g.rgb[i * 3 + 2] = v;
    }
    return g;
}

// ---- model ------------------------------------------------------------------------------------------------------------------
static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// After loading on a GPU the weights live in its memory. What the loaders touched on the host (pages of the model file,
// read buffers) is handed back to the system here, so the process does not keep a second copy of the model in RAM.
#ifdef _WIN32
extern "C" __declspec(dllimport) void * __stdcall GetCurrentProcess(void);
extern "C" __declspec(dllimport) int __stdcall SetProcessWorkingSetSize(void * process, size_t min_size, size_t max_size);
#elif defined(__GLIBC__)
#include <malloc.h>
#endif
static void release_host_memory() {
#ifdef _WIN32
    SetProcessWorkingSetSize(GetCurrentProcess(), (size_t) -1, (size_t) -1);
#elif defined(__GLIBC__)
    malloc_trim(0);
#endif
}

void Teveration::load(const Options & o) {
    opt = o;
    if (!opt.verbose) {
        llama_log_set(quiet_log, nullptr);
        mtmd_log_set(quiet_log, nullptr);
    }
    if (opt.threads <= 0) opt.threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    // CUDA: quantized weights take the dequantize + cuBLAS route; the fork's MMQ kernels are not repeatable (Q4_0 and Q8_0
    // on the adapter's matrices, see cpp/backbone.cpp; Q5_0 and Q6_K gave NaN rows; patches 0003 and 0004). The variable
    // is read once, when the first such product runs.
    if (!getenv("GGML_CUDA_Q_MMQ_MAX_BATCH")) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_Q_MMQ_MAX_BATCH", "0");
#else
        setenv("GGML_CUDA_Q_MMQ_MAX_BATCH", "0", 0);
#endif
    }
    // CUDA: the fork's PTQ1_0 MMQ tiles are not repeatable either: about one dense prediction in ten came back with NaN
    // normals or wrong rows (40-run stress test on the T1 files: 3 to 7 bad runs with MMQ, 0 with this route). The
    // ternary backbone takes the dequantize + cuBLAS route unless the variable is set.
    if (!getenv("GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH")) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH", "0");
#else
        setenv("GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH", "0", 0);
#endif
    }
    // CPU with AMX (patch 0007): this model's matrix products have 37-128 rows, and the tile kernels pay off from 32
    // rows (one 512 px picture on 4 threads: 14.2 s on the stock paths, 10.7 s from 256 rows, 4.2 s from 32). The
    // variable is read once, when the first product runs; a value already set wins.
    if (!getenv("GGML_AMX_EXT_MM_MIN")) {
#ifdef _WIN32
        _putenv_s("GGML_AMX_EXT_MM_MIN", "32");
#else
        setenv("GGML_AMX_EXT_MM_MIN", "32", 0);
#endif
    }
    llama_backend_init();
    // a one-file model: every loader reads its own part of the same file (gguf_set_part, cpp/patches)
    gguf_set_part(opt.one_file ? "image" : "");
    net.load(opt.image, opt.gpu, opt.threads);
    gguf_set_part("");
    bpe.init(net.clip_vocab, net.clip_merges);
    bb.load(opt.backbone, opt.adapter, opt.gpu ? -1 : 0, opt.threads, opt.one_file);
    if (bb.n_embd != net.hidden) fail("the backbone and the image file do not belong together");
    // a text-to-image-only one-file model has no vision part: load it without the vision tower
    if (!opt.mmproj.empty() && !(opt.one_file && !single_has_part(opt.mmproj, "mmproj"))) {
        clip_context_params cp = {};
        cp.use_gpu = opt.gpu;
        const char * fa = getenv("TEVERATION_FLASH_ATTN");                  // plain attention, see Backbone::load
        cp.flash_attn_type = fa && atoi(fa) != 0 ? CLIP_FLASH_ATTN_TYPE_AUTO : CLIP_FLASH_ATTN_TYPE_DISABLED;
        cp.warmup = false;
        cp.image_max_tokens = 432;              // 576 x 768 at most (dense prediction): no buffers for larger pictures
        gguf_set_part(opt.one_file ? "mmproj" : "");
        vision = clip_init(opt.mmproj.c_str(), cp).ctx_v;
        gguf_set_part("");
        if (!vision) fail("cannot load the vision tower " + opt.mmproj);
    }
    // fast mode (TEVERATION_FAST=1, or a file whose metadata says teveration.fast): the GPU keeps a 16-bit copy of every
    // quantized weight after its first product (patch 0006), so later products skip the conversion. Same pictures, bit
    // for bit; costs GPU memory: what is free after loading, less a working margin.
    {
        bool fast = false;
        if (const char * e = getenv("TEVERATION_FAST")) {
            fast = atoi(e) != 0;
        } else if (opt.one_file) {
            gguf_init_params gp = {true, nullptr};
            if (gguf_context * g = gguf_init_from_file(opt.backbone.c_str(), gp)) {
                const int64_t k = gguf_find_key(g, "teveration.fast");
                fast = k >= 0 && gguf_get_kv_type(g, k) == GGUF_TYPE_BOOL && gguf_get_val_bool(g, k);
                gguf_free(g);
            }
        }
        ggml_backend_dev_t dev = net.backend_name() != "CPU" ? ggml_backend_get_device(net.gpu_backend()) : nullptr;
        if (fast && dev && !getenv("GGML_CUDA_WEIGHT_CACHE_MB")) {
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            const size_t margin = std::max<size_t>((size_t) 1536 << 20, total_b / 8);
            const size_t mb = free_b > margin ? (free_b - margin) >> 20 : 0;
            const std::string v = std::to_string(mb);
#ifdef _WIN32
            _putenv_s("GGML_CUDA_WEIGHT_CACHE_MB", v.c_str());
#else
            setenv("GGML_CUDA_WEIGHT_CACHE_MB", v.c_str(), 1);
#endif
            fast_cache_mb = (int) mb;
        }
    }
    if (opt.gpu && net.backend_name() != "CPU") release_host_memory();
}

Teveration::~Teveration() {
    if (vision) clip_free(vision);
}

// TEVERATION_TIMING=1: stage times of each picture on stderr (wall clock; every stage returns host data, so it is synchronous)
static double tev_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool tev_timing() { static const bool on = getenv("TEVERATION_TIMING") && atoi(getenv("TEVERATION_TIMING")) != 0; return on; }

void Teveration::sample_state(Rng & rng, std::vector<float> & state, int & k_masked) const {
    const int n = net.n_codes, d = net.code_dim;
    std::vector<uint8_t> masked(n);
    std::vector<int> code(n);
    k_masked = 0;
    for (int i = 0; i < n; i++) k_masked += (masked[i] = rng.uniform() < net.mask_prob);
    for (int i = 0; i < n; i++) code[i] = (int) (rng.next() % (uint64_t) net.codebook_size);
    state.resize((size_t) n * d);
    const float keep = std::sqrt(1.0f - net.state_noise * net.state_noise);
    for (int i = 0; i < n; i++) {
        const float * src = masked[i] ? net.mask_emb.data() : net.codebook_std.data() + (size_t) code[i] * d;
        for (int j = 0; j < d; j++) state[(size_t) i * d + j] = keep * src[j] + net.state_noise * (float) rng.normal();
    }
}

std::vector<int32_t> Teveration::sample_codes(const std::vector<float> & logits, Rng & rng, const std::vector<float> * u) const {
    const int n = net.n_codes, K = net.codebook_size;
    std::vector<int32_t> codes(n);
    std::vector<double> draw(n);                                         // the draws in position order, as before
    for (int i = 0; i < n; i++) draw[i] = u ? (double) (*u)[i] : rng.uniform();
    parallel_for(n, [&](int i) {
        std::vector<double> p(K);
        const float * l = logits.data() + (size_t) i * K;
        const float mx = *std::max_element(l, l + K);
        double sum = 0;
        for (int k = 0; k < K; k++) sum += (p[k] = std::exp((double) l[k] - mx));
        const double target = draw[i] * sum;
        double acc = 0;
        int pick = K - 1;
        for (int k = 0; k < K; k++) {
            acc += p[k];
            if (acc >= target) { pick = k; break; }
        }
        codes[i] = pick;
    });
    return codes;
}

std::vector<llama_token> Teveration::t2i_tokens(const std::string & prompt) const {
    std::vector<llama_token> ids(net.t2i_head.begin(), net.t2i_head.end());
    std::vector<llama_token> p = bb.tokenize(prompt);
    if ((int) p.size() > net.max_prompt_tokens) p.resize(net.max_prompt_tokens);
    ids.insert(ids.end(), p.begin(), p.end());
    ids.insert(ids.end(), net.t2i_tail.begin(), net.t2i_tail.end());
    return ids;
}

Image Teveration::decode_codes(const std::vector<int32_t> & codes, const std::string & text, const Image * source, int task) {
    const std::vector<float> tg = net.text_guidance(bpe.encode(text));
    if (!source) return to_image(net.decode(codes, tg), 512);
    std::vector<float> src = to_planes(*source);
    for (auto & v : src) v /= 255.0f;
    return to_image(net.decode(codes, tg, &src, task), 512);
}

Image Teveration::text_to_image(const std::string & prompt, uint64_t seed, std::vector<float> * logits_out, std::vector<int32_t> * codes_out,
                                const std::vector<float> * state_in, const std::vector<float> * u_in, bool decode) {
    Rng rng(seed);
    std::vector<float> state;
    int k = 0;
    sample_state(rng, state, k);
    if (state_in) {                              // a state from outside carries its masked count as the last element
        state.assign(state_in->begin(), state_in->end() - 1);
        k = (int) std::lround(state_in->back());
    }
    Segment seg;
    seg.tokens = t2i_tokens(prompt);
    const int n = (int) seg.tokens.size();
    seg.pos = Backbone::text_pos(0, n);
    const double t0 = tev_now();
    const std::vector<float> din = net.decision_inputs(state, k);
    const double t1 = tev_now();
    const std::vector<float> hq = bb.forward({seg}, din, Backbone::text_pos(n, net.n_codes));
    kept_prompt = has_bridge ? prompt : std::string();
    const double t2 = tev_now();
    const std::vector<float> logits = net.code_logits(hq, state, k);
    const double t3 = tev_now();
    const std::vector<int32_t> codes = sample_codes(logits, rng, u_in);
    const double t4 = tev_now();
    if (logits_out) *logits_out = logits;
    if (codes_out) *codes_out = codes;
    Image out = decode ? decode_codes(codes, prompt) : Image();
    if (tev_timing()) fprintf(stderr, "timing t2i tokens %d: inputs %.1f ms, backbone %.1f ms, head %.1f ms, sample %.1f ms, decode %.1f ms\n", n, t1 - t0, t2 - t1, t3 - t2, t4 - t3, tev_now() - t4);
    return out;
}

std::vector<float> Teveration::vision_tokens(const Image & im, int & gh, int & gw) {
    if (!vision) fail(opt.one_file ? "this file is text-to-image only (it has no vision tower): image-to-image and dense prediction need Teveration-2.gguf or Teveration-2-fast.gguf"
                               : "this task needs the vision tower: pass --mmproj");
    clip_image_f32 img;
    img.set_size({im.width, im.height}, false, false);
    std::vector<float> buf((size_t) im.width * im.height * 3);
    for (size_t i = 0; i < buf.size(); i++) buf[i] = im.rgb[i] / 127.5f - 1.0f;
    img.cpy_buf(buf);
    gw = clip_n_output_tokens_x(vision, &img);
    gh = clip_n_output_tokens_y(vision, &img);
    if (clip_n_mmproj_embd(vision) != net.hidden) fail("the vision tower does not belong to this backbone");
    std::vector<float> out((size_t) clip_n_output_tokens(vision, &img) * net.hidden);       // the encoder fills a buffer of this size
    if (out.size() != (size_t) gh * gw * net.hidden) fail("unexpected number of visual tokens");
    if (!clip_image_encode(vision, opt.threads, &img, out)) fail("the vision tower failed");
    return out;
}

// the prefix of a request with a picture: [chat head] [visual tokens] [end of vision] instruction [chat tail]
static std::vector<Segment> image_prefix(const Teveration & m, const std::vector<float> & vis, int gh, int gw, const std::vector<llama_token> & instr, int & last_pos) {
    const ImageNet & net = m.net;
    const int s = (int) net.src_head.size();
    Segment head, img, rest;
    head.tokens.assign(net.src_head.begin(), net.src_head.end());
    head.pos = Backbone::text_pos(0, s);
    img.embd = vis;
    img.pos.resize((size_t) gh * gw * 3);
    for (int r = 0; r < gh; r++)
        for (int c = 0; c < gw; c++) {
            int32_t * p = &img.pos[(size_t) (r * gw + c) * 3];
            p[0] = s;
            p[1] = s + r;
            p[2] = s + c;
        }
    rest.tokens.assign(net.src_mid.begin(), net.src_mid.end());
    rest.tokens.insert(rest.tokens.end(), instr.begin(), instr.end());
    rest.tokens.insert(rest.tokens.end(), net.src_tail.begin(), net.src_tail.end());
    const int after = s + std::max(gh, gw);
    rest.pos = Backbone::text_pos(after, (int) rest.tokens.size());
    last_pos = after + (int) rest.tokens.size() - 1;
    return {head, img, rest};
}

static std::string with_caption(std::string text, const std::string & caption) {
    const size_t p = text.find("{cap}");
    if (p != std::string::npos) text.replace(p, 5, caption);
    return text;
}

Image Teveration::image_to_image(const Image & source_in, const std::string & task, const std::string & caption, uint64_t seed,
                                 std::vector<float> * logits_out, std::vector<int32_t> * codes_out,
                                 const std::vector<float> * state_in, const std::vector<float> * u_in, bool decode) {
    const auto it = std::find(net.i2i_tasks.begin(), net.i2i_tasks.end(), task);
    if (it == net.i2i_tasks.end()) fail("unknown image-to-image task " + task);
    const size_t ti = (size_t) (it - net.i2i_tasks.begin());
    Image source = center_square(source_in, 512);
    if (task == "colorize") source = to_gray(source);
    Rng rng(seed);
    std::vector<float> state;
    int k = 0;
    sample_state(rng, state, k);
    if (state_in) {
        state.assign(state_in->begin(), state_in->end() - 1);
        k = (int) std::lround(state_in->back());
    }
    int gh = 0, gw = 0, last = 0;
    const std::vector<float> vis = vision_tokens(source, gh, gw);
    std::vector<llama_token> instr = bb.tokenize(with_caption(net.i2i_instruction[ti], caption));
    if ((int) instr.size() > net.max_prompt_tokens) instr.resize(net.max_prompt_tokens);
    const std::vector<Segment> prefix = image_prefix(*this, vis, gh, gw, instr, last);
    kept_prompt.clear();                               // the backbone keeps this call's prefix states
    const std::vector<float> hq = bb.forward(prefix, net.decision_inputs(state, k), Backbone::text_pos(last + 1, net.n_codes));
    const std::vector<float> logits = net.code_logits(hq, state, k);
    const std::vector<int32_t> codes = sample_codes(logits, rng, u_in);
    if (logits_out) *logits_out = logits;
    if (codes_out) *codes_out = codes;
    if (!decode) return Image();
    return decode_codes(codes, with_caption(net.i2i_decoder_text[ti], caption), &source, net.i2i_decoder_task[ti]);
}

Image Teveration::decode_i2i(const std::vector<int32_t> & codes, const uint8_t * source_rgb, const std::string & task, const std::string & caption) {
    const auto it = std::find(net.i2i_tasks.begin(), net.i2i_tasks.end(), task);
    if (it == net.i2i_tasks.end()) fail("unknown image-to-image task " + task);
    const size_t ti = (size_t) (it - net.i2i_tasks.begin());
    Image source;
    source.width = source.height = 512;
    source.rgb.assign(source_rgb, source_rgb + (size_t) 512 * 512 * 3);
    return decode_codes(codes, with_caption(net.i2i_decoder_text[ti], caption), &source, net.i2i_decoder_task[ti]);
}

DenseResult Teveration::dense_predict(const Image & picture) {
    const int H = picture.height, W = picture.width;
    const Image x = resize_bilinear(picture, net.dense_input_hw[1], net.dense_input_hw[0]);
    int gh = 0, gw = 0;
    const std::vector<float> vis = vision_tokens(x, gh, gw);
    const int n = gh * gw, s = (int) net.src_head.size();
    const std::vector<float> queries = net.dense_inputs(vis, n);
    DenseResult res;
    res.width = W;
    res.height = H;
    for (size_t t = 0; t < net.dense_tasks.size(); t++) {
        int last = 0, C = 0;
        const std::vector<Segment> prefix = image_prefix(*this, vis, gh, gw, bb.tokenize(net.dense_instruction[t]), last);
        std::vector<int32_t> pos((size_t) n * 3);                   // the queries share one time step and sit on the picture's grid
        for (int r = 0; r < gh; r++)
            for (int c = 0; c < gw; c++) {
                int32_t * p = &pos[(size_t) (r * gw + c) * 3];
                p[0] = last + 1;
                p[1] = s + r;
                p[2] = s + c;
            }
        kept_prompt.clear();                               // the backbone keeps this call's prefix states
        const std::vector<float> hq = bb.forward(prefix, queries, pos);
        const std::vector<float> raw = net.dense_readout(net.dense_tasks[t], hq, gh, gw, C);
        const std::vector<float> full = interp(raw, C, gh * net.dense_sub, gw * net.dense_sub, H, W);
        const size_t px = (size_t) H * W;
        if (net.dense_tasks[t] == "seg") {
            res.seg.resize(px);
            for (size_t i = 0; i < px; i++) {
                int best = 0;
                for (int c = 1; c < C; c++)
                    if (full[(size_t) c * px + i] > full[(size_t) best * px + i]) best = c;
                res.seg[i] = (uint8_t) best;
            }
        } else if (net.dense_tasks[t] == "depth") {
            res.depth.resize(px);
            for (size_t i = 0; i < px; i++) res.depth[i] = std::exp(std::min(5.0f, std::max(-5.0f, full[i])));
        } else {
            res.normal.resize(px * 3);
            for (size_t i = 0; i < px; i++) {
                const float a = full[i], b = full[px + i], c = full[2 * px + i];
                const float len = std::max(1e-12f, std::sqrt(a * a + b * b + c * c));
                res.normal[i * 3] = a / len;
                res.normal[i * 3 + 1] = b / len;
                res.normal[i * 3 + 2] = c / len;
            }
        }
    }
    return res;
}

void Teveration::load_bridge(const std::string & path) {
    bridge.load(path, opt.threads);
    if (bridge.width != bb.n_embd) fail("the bridge reads states " + std::to_string(bridge.width) + " wide, the backbone's are " + std::to_string(bb.n_embd));
    bb.keep_prefix(bridge.t2_layers);
    has_bridge = true;
    kept_prompt.clear();
}

std::vector<float> Teveration::klein_condition(const std::string & prompt, const std::string & flow) {
    if (!has_bridge) fail("no bridge is loaded");
    if (kept_prompt != prompt) {                       // the states of another prompt: run the prefix on its own
        Segment seg;
        seg.tokens = t2i_tokens(prompt);
        seg.pos = Backbone::text_pos(0, (int) seg.tokens.size());
        std::vector<float> one((size_t) bb.n_embd, 0.0f);
        bb.forward({seg}, one, Backbone::text_pos((int) seg.tokens.size(), 1));
        kept_prompt = prompt;
    }
    return bridge.condition(bb.kept, bb.n_kept, prompt, flow, llama_model_get_vocab(bb.model));
}

}  // namespace tev
