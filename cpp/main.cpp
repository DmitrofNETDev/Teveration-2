// teveration: command line of the C++ runtime.
//
//   teveration t2i   --model DIR --prompt "..." [--prompt "..."] [--seed 0] [--out out]
//   teveration i2i   --model DIR --task depth --source map.png [--caption "..."] [--seed 0] [--out out]
//   teveration dense --model DIR --image room.png [--out out]
//   teveration serve --model DIR [--host 127.0.0.1] [--port 8188]      (HTTP: OpenAI images API, see server.cpp)
//   teveration selftest --model DIR [--expect tests/selftest_codes.txt] [--out DIR]     (one fixed request, checked)
//   teveration probe --model DIR --ref DIR [--repeat N [--alternate]]     (parity against tensors dumped from the PyTorch
//                                                  model, and whether repeated runs give the same bits)
//
// --model is a one-file model (Teveration-2.gguf, -t2i, -fast, -t2i-fast) or a folder that holds one; --variant
// full|t2i|fast|t2i-fast picks the file in a folder (default full; --quality is the old name and also takes Teveration 1's
// small|balanced|high). --fast keeps 16-bit copies of the weights on the GPU (more GPU memory, same pictures, faster). A folder with the four parts (backbone, adapter, image,
// mmproj) works too, and each part can be given on its own with --backbone / --adapter / --image-gguf / --mmproj.
// --cpu keeps everything off the GPU, --threads N sets the CPU threads, --verbose shows the loaders' log.
#include "png.h"
#include "runtime.h"
#include "single.h"
#include "util.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include "stb/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>

using namespace tev;
namespace tev { int serve(Teveration & m, const std::string & host, int port); }
namespace fs = std::filesystem;

static void save_png(const std::string & path, const uint8_t * rgb, int w, int h) {
    const std::vector<uint8_t> png = png_encode(rgb, w, h);
    FILE * fp = fopen(path.c_str(), "wb");
    if (!fp) fail("cannot write " + path);
    fwrite(png.data(), 1, png.size(), fp);
    fclose(fp);
}

static Image load_image(const std::string & path) {
    int w, h, c;
    unsigned char * d = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!d) fail("cannot read image " + path);
    Image im;
    im.width = w;
    im.height = h;
    im.rgb.assign(d, d + (size_t) w * h * 3);
    stbi_image_free(d);
    return im;
}

// ---- views of the dense maps, as in the paper's figures --------------------------------------------------------------------------
static const uint8_t PALETTE[13][3] = {{230, 159, 0}, {204, 121, 167}, {240, 228, 186}, {213, 94, 0}, {166, 118, 82}, {86, 180, 233}, {0, 158, 115},
                                       {240, 200, 60}, {180, 70, 110}, {120, 90, 200}, {40, 40, 40}, {200, 205, 215}, {110, 200, 230}};

static void save_dense(const std::string & stem, const DenseResult & r, const Image & pic) {
    const size_t px = (size_t) r.width * r.height;
    std::vector<uint8_t> v(px * 3);
    for (size_t i = 0; i < px; i++)
        for (int c = 0; c < 3; c++) v[i * 3 + c] = (uint8_t) (0.85f * PALETTE[r.seg[i] % 13][c] + 0.15f * pic.rgb[i * 3 + c]);
    save_png(stem + "_seg.png", v.data(), r.width, r.height);
    std::vector<float> sorted(r.depth);
    std::sort(sorted.begin(), sorted.end());
    const float lo = sorted[(size_t) (0.02 * (px - 1))], hi = sorted[(size_t) (0.98 * (px - 1))];
    static const float RAMP[5][3] = {{252, 253, 191}, {252, 137, 97}, {183, 55, 121}, {81, 18, 124}, {0, 0, 4}};      // near to far
    for (size_t i = 0; i < px; i++) {
        const float t = std::min(1.0f, std::max(0.0f, (r.depth[i] - lo) / std::max(hi - lo, 1e-3f))) * 4;
        const int k = std::min((int) t, 3);
        for (int c = 0; c < 3; c++) v[i * 3 + c] = (uint8_t) (RAMP[k][c] * (1 - (t - k)) + RAMP[k + 1][c] * (t - k));
    }
    save_png(stem + "_depth.png", v.data(), r.width, r.height);
    for (size_t i = 0; i < px * 3; i++) v[i] = (uint8_t) ((std::min(1.0f, std::max(-1.0f, r.normal[i])) + 1) * 127.5f);
    save_png(stem + "_normal.png", v.data(), r.width, r.height);
    std::vector<int32_t> seg(r.seg.begin(), r.seg.end());
    npy_save(stem + "_seg.npy", seg, {r.height, r.width});
    npy_save(stem + "_depth.npy", r.depth, {r.height, r.width});
    npy_save(stem + "_normal.npy", r.normal, {r.height, r.width, 3});
}

// ---- arguments ---------------------------------------------------------------------------------------------------------------
struct Args {
    std::string cmd;
    std::map<std::string, std::vector<std::string>> kv;
    bool has(const std::string & k) const { return kv.count(k) > 0; }
    std::string get(const std::string & k, const std::string & def = "") const {
        auto it = kv.find(k);
        return it == kv.end() || it->second.empty() ? def : it->second.back();
    }
    std::vector<std::string> all(const std::string & k) const {
        auto it = kv.find(k);
        return it == kv.end() ? std::vector<std::string>() : it->second;
    }
};

static std::string find_gguf(const std::string & dir, const std::string & part) {
    std::string best;
    if (dir.empty() || !fs::is_directory(dir)) return best;
    for (auto & e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf" && n.find(part) != std::string::npos && (best.empty() || n < fs::path(best).filename().string()))
            best = e.path().string();
    }
    return best;
}

static Options options(const Args & a, bool need_vision) {
    Options o;
    std::string dir = a.get("model");
    // a one-file model: --model FILE, or a folder that holds Teveration-1-<quality>.gguf and not the four parts
    std::string one = fs::is_regular_file(dir) ? dir : "";
    if (one.empty() && find_gguf(dir, "backbone").empty() && !a.has("backbone")) one = find_single(dir, a.get("variant", a.get("quality", "full")));
    if (!one.empty()) {
        if (!is_single(one)) fail(one + " is not a one-file Teveration model");
        o.backbone = o.adapter = o.image = one;                  // each loader reads its own part of the file, nothing is unpacked
        o.mmproj = need_vision ? one : "";
        o.one_file = true;
        o.verbose = a.has("verbose");
        o.gpu = !a.has("cpu");
        o.threads = atoi(a.get("threads", "0").c_str());
        return o;
    }
    o.backbone = a.get("backbone", find_gguf(dir, "backbone"));
    // three adapter files: small (Q4_0), balanced (Q6_mix, the default) and high (Q8_0); --quality picks one
    static const std::map<std::string, std::string> quality = {{"small", "adapter-Q4_0"}, {"balanced", "adapter-Q6_mix"}, {"high", "adapter-Q8_0"}};
    const auto q = quality.find(a.get("quality", "balanced"));
    if (q == quality.end()) fail("--quality must be small, balanced or high");
    o.adapter = a.get("adapter", find_gguf(dir, q->second));
    if (o.adapter.empty() && !a.has("quality")) o.adapter = find_gguf(dir, "adapter");
    o.verbose = a.has("verbose");
    o.image = a.get("image-gguf", find_gguf(dir, "image"));
    o.mmproj = need_vision ? a.get("mmproj", find_gguf(dir, "mmproj")) : "";
    o.gpu = !a.has("cpu");
    o.threads = atoi(a.get("threads", "0").c_str());
    if (o.backbone.empty() || o.adapter.empty() || o.image.empty()) fail("give --model: a Teveration-1-<quality>.gguf file, or a folder with one");
    if (need_vision && o.mmproj.empty()) fail("this task needs the vision tower: no mmproj GGUF in --model");
    return o;
}

static double corr(const std::vector<float> & a, const std::vector<float> & b) {
    double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; i++) { sa += a[i]; sb += b[i]; saa += (double) a[i] * a[i]; sbb += (double) b[i] * b[i]; sab += (double) a[i] * b[i]; }
    return (sab - sa * sb / n) / std::sqrt((saa - sa * sa / n) * (sbb - sb * sb / n) + 1e-30);
}

// parity against the PyTorch model: reads <ref>/ids.npy, state.npy, t.npy, tail.npy, hidden.npy, logits.npy and reports
// how well each stage of this runtime reproduces them; writes its own tensors next to them as cpp_*.npy
static int probe(const Args & a) {
    const std::string ref = a.get("ref");
    Teveration m;
    m.load(options(a, false));
    const ImageNet & net = m.net;
    const Npy ids = npy_load(ref + "/ids.npy"), state = npy_load(ref + "/state.npy"), t = npy_load(ref + "/t.npy");
    const Npy tail = npy_load(ref + "/tail.npy"), hidden = npy_load(ref + "/hidden.npy"), logits = npy_load(ref + "/logits.npy");
    const int k = (int) std::lround(t.f[0] * net.n_codes), n = (int) ids.i.size(), N = net.n_codes, H = net.hidden;
    const std::vector<float> ref_hq(hidden.f.end() - (size_t) N * H, hidden.f.end());

    const std::vector<float> my_tail = net.decision_inputs(state.f, k);
    printf("decision inputs      corr %.6f\n", corr(my_tail, tail.f));
    Segment seg;
    seg.tokens.assign(ids.i.begin(), ids.i.end());
    seg.pos = Backbone::text_pos(0, n);
    double t0 = now_s();
    const std::vector<float> hq = m.bb.forward({seg}, tail.f, Backbone::text_pos(n, N));
    printf("backbone hidden      corr %.6f   (%.2f s, %d prompt tokens)\n", corr(hq, ref_hq), now_s() - t0, n);
    npy_save(ref + "/cpp_hidden.npy", hq, {N, H});
    if (a.has("repeat")) {
        // repeatability: the same inputs again and again must give the same bits, for each half on its own
        const int reps = atoi(a.get("repeat", "30").c_str());
        auto maxdiff = [](const std::vector<float> & x, const std::vector<float> & y) {
            float d = 0;
            for (size_t i = 0; i < x.size(); i++) d = std::max(d, std::fabs(x[i] - y[i]));
            return d;
        };
        std::string pat;
        for (int r = 0; r < reps; r++) {
            const std::vector<float> h2 = m.bb.forward({seg}, tail.f, Backbone::text_pos(n, N));
            const float d = maxdiff(h2, hq);
            pat += d == 0 ? '.' : 'X';
            if (d != 0) {                          // where and how much: rounding noise or garbage
                int tokens = 0, first = -1, dims = 0;
                for (int i = 0; i < N; i++) {
                    int nd = 0;
                    for (int j = 0; j < H; j++) nd += h2[(size_t) i * H + j] != hq[(size_t) i * H + j];
                    if (nd) { tokens++; dims += nd; if (first < 0) first = i; }
                }
                fprintf(stderr, "repeat %d differs: max |d| %.3g, corr %.8f, %d of %d tokens (first %d), %d values\n", r, d, corr(h2, hq), tokens, N, first, dims);
            }
        }
        printf("backbone repeats     %s\n", pat.c_str());
        if (a.has("alternate")) {
            // requests of different lengths in turn: each must still equal its own first run
            const int V = 3;
            std::vector<Segment> segs(V);
            std::vector<std::vector<float>> first(V);
            for (int v = 0; v < V; v++) {
                segs[v].tokens.assign(ids.i.begin(), ids.i.end() - 3 * v);
                segs[v].pos = Backbone::text_pos(0, (int) segs[v].tokens.size());
            }
            pat.clear();
            for (int r = 0; r < reps * V; r++) {
                const int v = r % V, nv = (int) segs[v].tokens.size();
                const std::vector<float> h2 = m.bb.forward({segs[v]}, tail.f, Backbone::text_pos(nv, N));
                if (first[v].empty()) { first[v] = h2; continue; }
                const float d = maxdiff(h2, first[v]);
                pat += d == 0 ? '.' : 'X';
                if (d != 0) {
                    int tokens = 0, firstt = -1, dims = 0;
                    for (int i = 0; i < N; i++) {
                        int nd = 0;
                        for (int j = 0; j < H; j++) nd += h2[(size_t) i * H + j] != first[v][(size_t) i * H + j];
                        if (nd) { tokens++; dims += nd; if (firstt < 0) firstt = i; }
                    }
                    fprintf(stderr, "alternate repeat %d (variant %d) differs: max |d| %.3g, corr %.8f, %d of %d tokens (first %d), %d values\n", r, v, d, corr(h2, first[v]), tokens, N, firstt, dims);
                }
            }
            printf("alternating repeats  %s\n", pat.c_str());
        }
        {
            std::vector<int32_t> codes(N);
            for (int i = 0; i < N; i++) codes[i] = (i * 2654435761u) % (uint32_t) net.codebook_size;
            const std::vector<float> tg0 = m.net.text_guidance(m.bpe.encode("A lighthouse on a rocky cliff under a stormy sky."));
            const std::vector<float> im0 = m.net.decode(codes, tg0);
            std::string p1, p2;
            for (int r = 0; r < reps; r++) {
                p1 += maxdiff(m.net.text_guidance(m.bpe.encode("A lighthouse on a rocky cliff under a stormy sky.")), tg0) == 0 ? '.' : 'X';
                p2 += maxdiff(m.net.decode(codes, tg0), im0) == 0 ? '.' : 'X';
            }
            printf("text tower repeats   %s\ndecoder repeats      %s\n", p1.c_str(), p2.c_str());
        }
        const std::vector<float> l0 = m.net.code_logits(ref_hq, state.f, k);
        pat.clear();
        for (int r = 0; r < reps; r++) pat += maxdiff(m.net.code_logits(ref_hq, state.f, k), l0) == 0 ? '.' : 'X';
        printf("head repeats         %s\n", pat.c_str());
    }
    t0 = now_s();
    const std::vector<float> lg_ref_h = m.net.code_logits(ref_hq, state.f, k);
    printf("head on ref hidden   corr %.6f   (%.2f s)\n", corr(lg_ref_h, logits.f), now_s() - t0);
    const std::vector<float> lg = m.net.code_logits(hq, state.f, k);
    int same = 0;
    for (int i = 0; i < N; i++) {
        const float * x = lg.data() + (size_t) i * net.codebook_size, * y = logits.f.data() + (size_t) i * net.codebook_size;
        same += (std::max_element(x, x + net.codebook_size) - x) == (std::max_element(y, y + net.codebook_size) - y);
    }
    printf("end-to-end logits    corr %.6f   same top code %d / %d\n", corr(lg, logits.f), same, N);
    npy_save(ref + "/cpp_logits.npy", lg, {N, net.codebook_size});
    if (fs::exists(ref + "/prompt.txt")) {
        FILE * fp = fopen((ref + "/prompt.txt").c_str(), "rb");
        std::string prompt(4096, 0);
        prompt.resize(fread(&prompt[0], 1, prompt.size(), fp));
        fclose(fp);
        const std::vector<llama_token> mine = m.t2i_tokens(prompt);
        printf("prompt tokens        %s\n", std::vector<int32_t>(mine.begin(), mine.end()) == ids.i ? "identical" : "DIFFERENT");
        if (fs::exists(ref + "/clip_ids.npy")) {
            const std::vector<int32_t> c = m.bpe.encode(prompt);
            printf("CLIP tokens          %s\n", c == npy_load(ref + "/clip_ids.npy").i ? "identical" : "DIFFERENT");
            t0 = now_s();
            const std::vector<float> tg = m.net.text_guidance(c);
            printf("CLIP text features   corr %.6f   (%.2f s)\n", corr(tg, npy_load(ref + "/text_guidance.npy").f), now_s() - t0);
            const Npy codes = npy_load(ref + "/codes.npy");
            t0 = now_s();
            const std::vector<float> img = m.net.decode(codes.i, tg);
            const std::vector<float> want = npy_load(ref + "/image.npy").f;
            double mse = 0;
            for (size_t i = 0; i < img.size(); i++) {
                const double d = std::min(1.0f, std::max(0.0f, img[i])) - std::min(1.0f, std::max(0.0f, want[i]));
                mse += d * d;
            }
            printf("decoded image        PSNR %.1f dB   (%.2f s)\n", 10 * std::log10(1.0 / (mse / img.size() + 1e-12)), now_s() - t0);
            const Image im = to_image(img, 512);
            save_png(ref + "/cpp_image.png", im.rgb.data(), 512, 512);
        }
    }
    return 0;
}

// the same for the picture-input tasks: <ref> is an i2i_* or dense_* folder written by the PyTorch side
static int probe_vision(const Args & a) {
    const std::string ref = a.get("ref");
    Teveration m;
    m.load(options(a, true));
    const ImageNet & net = m.net;
    if (fs::exists(ref + "/meta.txt")) {
        FILE * fp = fopen((ref + "/meta.txt").c_str(), "rb");
        std::string meta(4096, 0);
        meta.resize(fread(&meta[0], 1, meta.size(), fp));
        fclose(fp);
        meta.erase(std::remove(meta.begin(), meta.end(), '\r'), meta.end());
        const std::string task = meta.substr(0, meta.find('\n')), caption = meta.substr(meta.find('\n') + 1);
        const Image src = load_image(ref + "/source.png");
        int gh = 0, gw = 0;
        double t0 = now_s();
        const std::vector<float> vis = m.vision_tokens(src, gh, gw);
        printf("vision tokens        corr %.6f   (%d x %d, %.2f s)\n", corr(vis, npy_load(ref + "/vis.npy").f), gh, gw, now_s() - t0);
        std::vector<float> st = npy_load(ref + "/state.npy").f, lg;
        st.push_back(std::round(npy_load(ref + "/t.npy").f[0] * net.n_codes));
        std::vector<int32_t> codes;
        t0 = now_s();
        const Image out = m.image_to_image(src, task, caption, 0, &lg, &codes, &st);
        const std::vector<float> want = npy_load(ref + "/logits.npy").f;
        int same = 0;
        for (int i = 0; i < net.n_codes; i++) {
            const float * x = lg.data() + (size_t) i * net.codebook_size, * y = want.data() + (size_t) i * net.codebook_size;
            same += (std::max_element(x, x + net.codebook_size) - x) == (std::max_element(y, y + net.codebook_size) - y);
        }
        printf("%-10s logits    corr %.6f   same top code %d / %d   (%.2f s with decoding)\n", task.c_str(), corr(lg, want), same, net.n_codes, now_s() - t0);
        save_png(ref + "/cpp_image.png", out.rgb.data(), out.width, out.height);
    } else {
        const Image pic = load_image(ref + "/picture.png");
        int gh = 0, gw = 0;
        const std::vector<float> vis = m.vision_tokens(load_image(ref + "/resized.png"), gh, gw);
        printf("vision tokens        corr %.6f   (%d x %d)\n", corr(vis, npy_load(ref + "/vis.npy").f), gh, gw);
        double t0 = now_s();
        const DenseResult r = m.dense_predict(pic);
        const Npy seg = npy_load(ref + "/seg.npy"), depth = npy_load(ref + "/depth.npy"), normal = npy_load(ref + "/normal.npy");
        const size_t px = (size_t) r.width * r.height;
        double agree = 0, rel = 0, ang = 0;
        for (size_t i = 0; i < px; i++) {
            agree += r.seg[i] == seg.i[i];
            rel += std::fabs(r.depth[i] - depth.f[i]) / depth.f[i];
            const double dot = (double) r.normal[i * 3] * normal.f[i * 3] + (double) r.normal[i * 3 + 1] * normal.f[i * 3 + 1] + (double) r.normal[i * 3 + 2] * normal.f[i * 3 + 2];
            ang += std::acos(std::min(1.0, std::max(-1.0, dot))) * 57.29577951308232;
        }
        printf("dense prediction     segmentation agreement %.2f%%   depth differs %.2f%%   normals differ %.2f deg   (%.2f s)\n",
               100 * agree / px, 100 * rel / px, ang / px, now_s() - t0);
        save_dense(ref + "/cpp", r, pic);
    }
    return 0;
}

int main(int argc, char ** argv) {
    Args a;
    if (argc < 2) {
        fprintf(stderr, "usage: teveration t2i|i2i|dense|serve|selftest|probe --model DIR ...   (see the top of cpp/main.cpp or the README)\n");
        return 2;
    }
    a.cmd = argv[1];
    for (int i = 2; i < argc; i++) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) { fprintf(stderr, "unexpected argument %s\n", argv[i]); return 2; }
        k = k.substr(2);
        if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a.kv[k].push_back(argv[++i]);
        else a.kv[k];
    }
    try {
        const std::string out = a.get("out", "out");
        const uint64_t seed = strtoull(a.get("seed", "0").c_str(), nullptr, 10);
        if (a.cmd == "probe") return probe(a);
        if (a.cmd == "probe-vision") return probe_vision(a);
        double t0 = now_s();
        Teveration m;
        if (a.cmd == "serve") {
            Options o = options(a, false);
            o.mmproj = a.get("mmproj", find_gguf(a.get("model"), "mmproj"));      // optional: without it only text-to-image is served
            if (o.mmproj.empty()) {
                try { o.mmproj = options(a, true).mmproj; } catch (const std::exception &) {}
            }
            m.load(o);
            fprintf(stderr, "loaded in %.1f s (image part on %s)\n", now_s() - t0, m.net.backend_name().c_str());
            return serve(m, a.get("host", "127.0.0.1"), atoi(a.get("port", "8188").c_str()));
        }
        if (a.has("fast")) {                                    // read by Teveration::load
#ifdef _WIN32
        _putenv_s("TEVERATION_FAST", "1");
#else
        setenv("TEVERATION_FAST", "1", 1);
#endif
    }
    if (a.cmd == "selftest") {
            // one fixed request; with --expect FILE (128 code indices, tests/selftest_codes.txt) the codes are compared with
            // the ones the reference build (CPU, Windows) chose. Other backends round differently and a code is a draw from
            // a distribution, so agreement is partial: about half on another backend, near zero for a broken build.
            m.load(options(a, false));
            const double t_load = now_s() - t0;
            std::vector<int32_t> codes;
            t0 = now_s();
            const Image im = m.text_to_image("A lighthouse on a rocky cliff under a stormy sky.", 0, nullptr, &codes);
            const double t_run = now_s() - t0;
            double mean = 0, var = 0;
            for (uint8_t v : im.rgb) mean += v;
            mean /= im.rgb.size();
            for (uint8_t v : im.rgb) var += (v - mean) * (v - mean);
            const double sd = std::sqrt(var / im.rgb.size());
            printf("backend %s | load %.1f s | picture %.2f s | pixel mean %.1f, deviation %.1f\ncodes", m.net.backend_name().c_str(), t_load, t_run, mean, sd);
            for (int32_t c : codes) printf(" %d", c);
            printf("\n");
            if (a.has("out")) {
                fs::create_directories(out);
                save_png(out + "/selftest.png", im.rgb.data(), im.width, im.height);
            }
            bool ok = sd > 20;                                   // a blank or flat picture is a failure on its own
            if (a.has("expect")) {
                FILE * fp = fopen(a.get("expect").c_str(), "rb");
                if (!fp) fail("cannot read " + a.get("expect"));
                int same = 0, n = 0, v = 0;
                while (n < (int) codes.size() && fscanf(fp, "%d", &v) == 1) same += v == codes[n++];
                fclose(fp);
                const double share = n ? (double) same / n : 0;
                printf("agreement with the reference codes: %d of %d (%.0f%%)\n", same, n, 100 * share);
                ok = ok && n == (int) codes.size() && share >= atof(a.get("min-agreement", "0.3").c_str());
            }
            printf(ok ? "selftest passed\n" : "selftest FAILED\n");
            return ok ? 0 : 1;
        }
        fs::create_directories(out);
        m.load(options(a, a.cmd != "t2i"));
        fprintf(stderr, "loaded in %.1f s (image part on %s)\n", now_s() - t0, m.net.backend_name().c_str());
        if (a.cmd == "t2i") {
            const auto prompts = a.all("prompt");
            if (prompts.empty()) fail("give --prompt");
            for (size_t i = 0; i < prompts.size(); i++) {
                t0 = now_s();
                const Image im = m.text_to_image(prompts[i], seed + i);
                char name[64];
                snprintf(name, sizeof(name), "/t2i_%03zu.png", i);
                save_png(out + name, im.rgb.data(), im.width, im.height);
                printf("%s%s  (%.2f s)  %s\n", out.c_str(), name, now_s() - t0, prompts[i].c_str());
            }
        } else if (a.cmd == "i2i") {
            const auto sources = a.all("source");
            if (sources.empty() || !a.has("task")) fail("give --task and --source");
            for (size_t i = 0; i < sources.size(); i++) {
                t0 = now_s();
                const Image im = m.image_to_image(load_image(sources[i]), a.get("task"), a.get("caption"), seed + i);
                const std::string path = out + "/" + a.get("task") + "_" + fs::path(sources[i]).stem().string() + ".png";
                save_png(path, im.rgb.data(), im.width, im.height);
                printf("%s  (%.2f s)\n", path.c_str(), now_s() - t0);
            }
        } else if (a.cmd == "dense") {
            for (const std::string & f : a.all("image")) {
                t0 = now_s();
                const Image pic = load_image(f);
                const DenseResult r = m.dense_predict(pic);
                const std::string stem = out + "/" + fs::path(f).stem().string();
                save_dense(stem, r, pic);
                printf("%s_{seg,depth,normal}.png  (%.2f s)\n", stem.c_str(), now_s() - t0);
            }
        } else {
            fail("unknown command " + a.cmd);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
