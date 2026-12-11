#define TEVERATION_BUILD
#include "teveration.h"

#include "runtime.h"
#include "single.h"
#include "util.h"

#include <cstring>
#include <string>

using namespace tev;

struct tev_model {
    Teveration m;
    std::string backend, classes;
    std::string cond_prompt, cond_flow;   // the last klein conditioning, so the size query and the fill agree
    std::vector<float> cond;
};

static thread_local std::string g_error;

template <typename F>
static int guarded(F && f) {
    try {
        f();
        return 0;
    } catch (const std::exception & e) {
        g_error = e.what();
        return 1;
    }
}

extern "C" {

const char * tev_last_error(void) { return g_error.c_str(); }
const char * tev_version(void) { return "2.0.0"; }

tev_model * tev_load(const char * backbone, const char * adapter, const char * image, const char * mmproj, int use_gpu, int threads) {
    tev_model * h = nullptr;
    const int rc = guarded([&] {
        h = new tev_model();
        Options o;
        o.backbone = backbone ? backbone : "";
        o.adapter = adapter ? adapter : "";
        o.image = image ? image : "";
        o.mmproj = mmproj ? mmproj : "";
        o.gpu = use_gpu != 0;
        o.threads = threads;
        h->m.load(o);
        h->backend = h->m.net.backend_name();
        for (size_t i = 0; i < h->m.net.dense_classes.size(); i++) h->classes += (i ? "\n" : "") + h->m.net.dense_classes[i];
    });
    if (rc != 0) {
        delete h;
        return nullptr;
    }
    return h;
}

tev_model * tev_load_file(const char * model, int vision, int use_gpu, int threads) {
    tev_model * h = nullptr;
    const int rc = guarded([&] {
        const std::string path = model ? model : "";
        if (!is_single(path)) fail(path + " is not a one-file Teveration model");
        h = new tev_model();
        Options o;
        o.backbone = o.adapter = o.image = path;
        o.mmproj = vision ? path : "";
        o.one_file = true;
        o.gpu = use_gpu != 0;
        o.threads = threads;
        h->m.load(o);
        h->backend = h->m.net.backend_name();
        for (size_t i = 0; i < h->m.net.dense_classes.size(); i++) h->classes += (i ? "\n" : "") + h->m.net.dense_classes[i];
    });
    if (rc != 0) {
        delete h;
        return nullptr;
    }
    return h;
}

void tev_free(tev_model * m) { delete m; }
const char * tev_backend(const tev_model * m) { return m->backend.c_str(); }
const char * tev_dense_classes(const tev_model * m) { return m->classes.c_str(); }

int tev_text_to_image(tev_model * m, const char * prompt, uint64_t seed, uint8_t * out_rgb, int32_t * out_codes) {
    return guarded([&] {
        std::vector<int32_t> codes;
        const Image im = m->m.text_to_image(prompt, seed, nullptr, &codes);
        memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_codes) memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
    });
}

int tev_image_to_image(tev_model * m, const uint8_t * source, int width, int height, const char * task, const char * caption,
                       uint64_t seed, uint8_t * out_rgb, int32_t * out_codes) {
    return guarded([&] {
        Image src;
        src.width = width;
        src.height = height;
        src.rgb.assign(source, source + (size_t) width * height * 3);
        std::vector<int32_t> codes;
        const Image im = m->m.image_to_image(src, task, caption ? caption : "", seed, nullptr, &codes);
        memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_codes) memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
    });
}

int tev_dense_predict(tev_model * m, const uint8_t * picture, int width, int height, uint8_t * out_seg, float * out_depth, float * out_normal) {
    return guarded([&] {
        Image pic;
        pic.width = width;
        pic.height = height;
        pic.rgb.assign(picture, picture + (size_t) width * height * 3);
        const DenseResult r = m->m.dense_predict(pic);
        if (out_seg) memcpy(out_seg, r.seg.data(), r.seg.size());
        if (out_depth) memcpy(out_depth, r.depth.data(), r.depth.size() * sizeof(float));
        if (out_normal) memcpy(out_normal, r.normal.data(), r.normal.size() * sizeof(float));
    });
}

int tev_decode(tev_model * m, const int32_t * codes, const char * text, uint8_t * out_rgb) {
    return guarded([&] {
        const Image im = m->m.decode_codes(std::vector<int32_t>(codes, codes + m->m.net.n_codes), text ? text : "");
        memcpy(out_rgb, im.rgb.data(), im.rgb.size());
    });
}

static std::vector<float> state_arg(const tev_model * m, const float * state, int k) {
    std::vector<float> s;
    if (state) {
        s.assign(state, state + (size_t) m->m.net.n_codes * m->m.net.code_dim);
        s.push_back((float) k);
    }
    return s;
}

int tev_text_to_image_ex(tev_model * m, const char * prompt, uint64_t seed, const float * state, int k_masked, const float * u,
                         uint8_t * out_rgb, int32_t * out_codes, float * out_logits) {
    return guarded([&] {
        const std::vector<float> st = state_arg(m, state, k_masked);
        std::vector<float> uu, logits;
        if (u) uu.assign(u, u + m->m.net.n_codes);
        std::vector<int32_t> codes;
        const Image im = m->m.text_to_image(prompt, seed, &logits, &codes, state ? &st : nullptr, u ? &uu : nullptr, out_rgb != nullptr);
        if (out_rgb) memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_codes) memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
        if (out_logits) memcpy(out_logits, logits.data(), logits.size() * sizeof(float));
    });
}

int tev_image_to_image_ex(tev_model * m, const uint8_t * source, int width, int height, const char * task, const char * caption,
                          uint64_t seed, const float * state, int k_masked, const float * u,
                          uint8_t * out_rgb, int32_t * out_codes, float * out_logits) {
    return guarded([&] {
        Image src;
        src.width = width;
        src.height = height;
        src.rgb.assign(source, source + (size_t) width * height * 3);
        const std::vector<float> st = state_arg(m, state, k_masked);
        std::vector<float> uu, logits;
        if (u) uu.assign(u, u + m->m.net.n_codes);
        std::vector<int32_t> codes;
        const Image im = m->m.image_to_image(src, task, caption ? caption : "", seed, &logits, &codes, state ? &st : nullptr, u ? &uu : nullptr, out_rgb != nullptr);
        if (out_rgb) memcpy(out_rgb, im.rgb.data(), im.rgb.size());
        if (out_codes) memcpy(out_codes, codes.data(), codes.size() * sizeof(int32_t));
        if (out_logits) memcpy(out_logits, logits.data(), logits.size() * sizeof(float));
    });
}

int tev_decode_source(tev_model * m, const int32_t * codes, const uint8_t * source, const char * task, const char * caption, uint8_t * out_rgb) {
    return guarded([&] {
        const Image im = m->m.decode_i2i(std::vector<int32_t>(codes, codes + m->m.net.n_codes), source, task, caption ? caption : "");
        memcpy(out_rgb, im.rgb.data(), im.rgb.size());
    });
}

int tev_load_bridge(tev_model * m, const char * path) {
    return guarded([&] { m->cond.clear(); m->m.load_bridge(path ? path : ""); });
}

int tev_klein_condition(tev_model * m, const char * prompt, const char * flow, float * out, int32_t * rows, int32_t * width) {
    return guarded([&] {
        if (!m->m.has_bridge) fail("no bridge is loaded (tev_load_bridge)");
        const std::string p = prompt ? prompt : "", f = flow ? flow : p;
        if (m->cond.empty() || m->cond_prompt != p || m->cond_flow != f) {   // the row count can depend on the prompt
            m->cond = m->m.klein_condition(p, f);
            m->cond_prompt = p, m->cond_flow = f;
        }
        if (rows) *rows = (int32_t) (m->cond.size() / (size_t) m->m.bridge.out);
        if (width) *width = m->m.bridge.out;
        if (out) memcpy(out, m->cond.data(), m->cond.size() * sizeof(float));
    });
}

}  // extern "C"
