// One-file models. Teveration-1-<quality>.gguf holds the four parts in one GGUF: the backbone's metadata and tensors under
// their own names, the other parts under a prefix (metadata "part.<part>.", tensors "img." / "adp." / "mmp."), and
// "single.<part>.offset" / ".size" say where each part's tensor data is. The loaders read one model per file, so the parts
// are written once to the cache ($TEVERATION_HOME or ~/.cache/teveration, folder "parts") and loaded from there.
// teveration/engine.py does the same in Python; build/gguf_single.py writes the file.
#pragma once

#include "util.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>

namespace tev {

struct SingleParts {
    std::string backbone, adapter, image, mmproj, quality;
};

namespace single_detail {

struct Entry { std::string name, raw; uint64_t offset = 0; };

struct Head {
    std::string buf;
    uint32_t version = 0;
    uint64_t align = 32, data = 0;
    std::vector<Entry> kv, tensors;
};

inline uint64_t rd(const std::string & b, size_t p, int n) {
    if (p + n > b.size()) throw std::out_of_range("gguf");
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (uint64_t) (unsigned char) b[p + i] << (8 * i);
    return v;
}

inline size_t skip(const std::string & b, size_t p, uint32_t t) {
    static const int scalar[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12) fail("unknown GGUF value type");
    if (scalar[t]) return p + scalar[t];
    if (t == 8) return p + 8 + rd(b, p, 8);
    const uint32_t et = (uint32_t) rd(b, p, 4);
    const uint64_t n = rd(b, p + 4, 8);
    p += 12;
    if (et <= 12 && scalar[et]) return p + scalar[et] * n;
    for (uint64_t i = 0; i < n; i++) p = skip(b, p, et);
    return p;
}

inline bool parse(Head & h) {                                    // false: the buffer holds less than the header
    const std::string & b = h.buf;
    try {
        if (b.compare(0, 4, "GGUF") != 0) fail("not a GGUF file");
        h.version = (uint32_t) rd(b, 4, 4);
        const uint64_t nt = rd(b, 8, 8), nkv = rd(b, 16, 8);
        size_t p = 24;
        h.kv.clear();
        h.tensors.clear();
        for (uint64_t i = 0; i < nkv; i++) {
            const uint64_t n = rd(b, p, 8);
            Entry e;
            e.name = b.substr(p + 8, n);
            p += 8 + n;
            const size_t end = skip(b, p + 4, (uint32_t) rd(b, p, 4));
            if (end > b.size()) return false;
            e.raw = b.substr(p, end - p);
            if (e.name == "general.alignment") h.align = rd(b, p + 4, 4);
            h.kv.push_back(std::move(e));
            p = end;
        }
        for (uint64_t i = 0; i < nt; i++) {
            const uint64_t n = rd(b, p, 8);
            Entry e;
            e.name = b.substr(p + 8, n);
            p += 8 + n;
            const size_t end = p + 4 + 8 * rd(b, p, 4) + 4 + 8;
            e.offset = rd(b, end - 8, 8);
            e.raw = b.substr(p, end - 8 - p);
            h.tensors.push_back(std::move(e));
            p = end;
        }
        h.data = (p + h.align - 1) / h.align * h.align;
        return true;
    } catch (const std::out_of_range &) {
        return false;
    }
}

inline Head read_head(const std::string & path) {
    Head h;
    const uint64_t size = std::filesystem::file_size(path);
    for (uint64_t want = 1 << 24;; want *= 8) {
        std::ifstream f(path, std::ios::binary);
        if (!f) fail("cannot open " + path);
        h.buf.resize((size_t) std::min<uint64_t>(want, size));
        f.read(&h.buf[0], (std::streamsize) h.buf.size());
        if (parse(h)) break;
        if (want >= size) fail(path + " is not a complete GGUF file");
    }
    h.buf.clear();
    h.buf.shrink_to_fit();
    return h;
}

inline const Entry * find(const Head & h, const std::string & key) {
    for (auto & e : h.kv)
        if (e.name == key) return &e;
    return nullptr;
}

inline std::string le(uint64_t v, int n) {
    std::string s(n, '\0');
    for (int i = 0; i < n; i++) s[i] = (char) (v >> (8 * i));
    return s;
}

inline bool starts(const std::string & s, const std::string & p) { return s.compare(0, p.size(), p) == 0; }

}  // namespace single_detail

inline std::string cache_dir() {
    if (const char * e = getenv("TEVERATION_HOME")) return e;
    const char * home = getenv("USERPROFILE");
    if (!home) home = getenv("HOME");
    return (std::filesystem::path(home ? home : ".") / ".cache" / "teveration").string();
}

// true when the file is a one-file model
inline bool is_single(const std::string & path) {
    namespace fs = std::filesystem;
    if (path.empty() || !fs::is_regular_file(path)) return false;
    try {
        return single_detail::find(single_detail::read_head(path), "single.version") != nullptr;
    } catch (const std::exception &) {
        return false;
    }
}

// true when the one-file model carries the named part (a text-to-image-only file has no "mmproj")
inline bool single_has_part(const std::string & path, const std::string & part) {
    try {
        return single_detail::find(single_detail::read_head(path), "single." + part + ".offset") != nullptr;
    } catch (const std::exception &) {
        return false;
    }
}

// the parts of a one-file model as files the loaders read; they are written on first use
inline SingleParts unpack_single(const std::string & path, bool vision) {
    using namespace single_detail;
    namespace fs = std::filesystem;
    const Head h = read_head(path);
    if (!find(h, "single.version")) fail(path + " is not a one-file Teveration model");
    auto num = [&](const std::string & key) {
        const Entry * e = find(h, key);
        if (!e) fail(path + ": no " + key);
        return rd(e->raw, 4, 8);
    };
    auto str = [&](const std::string & key) {
        const Entry * e = find(h, key);
        if (!e) fail(path + ": no " + key);
        return e->raw.substr(12);
    };
    const uint64_t size = fs::file_size(path);
    const auto stamp = (unsigned long long) fs::last_write_time(path).time_since_epoch().count();
    char tag[64];
    snprintf(tag, sizeof(tag), "-%llx-c%llx", (unsigned long long) size, stamp);
    const std::string stem = fs::path(path).stem().string();
    const fs::path root = fs::path(cache_dir()) / "parts", folder = root / (stem + tag);
    static const char * names[4] = {"backbone", "image", "adapter", "mmproj"};
    static const char * prefix[4] = {"", "img.", "adp.", "mmp."};
    SingleParts out;
    out.quality = str("single.quality");
    bool announced = false;
    for (int k = 0; k < 4; k++) {
        const std::string part = names[k], pre = prefix[k], kpre = "part." + part + ".";
        if (part == "mmproj" && !vision) continue;
        const fs::path file = folder / str("single." + part + ".file");
        (k == 0 ? out.backbone : k == 1 ? out.image : k == 2 ? out.adapter : out.mmproj) = file.string();
        if (fs::exists(file)) continue;
        if (!announced) {
            std::error_code ec;
            if (fs::is_directory(root))                          // parts of an older copy of the same file
                for (auto & e : fs::directory_iterator(root))
                    if (starts(e.path().filename().string(), stem + "-") && e.path() != folder && e.path().filename().string().find("-c") != std::string::npos)
                        fs::remove_all(e.path(), ec);
            fs::create_directories(folder);
            fprintf(stderr, "teveration: unpacking %s (once)\n", fs::path(path).filename().string().c_str());
            announced = true;
        }
        const uint64_t start = num("single." + part + ".offset"), bytes = num("single." + part + ".size");
        std::vector<const Entry *> kv, tensors;
        for (auto & e : h.kv) {
            const bool own = starts(e.name, "part.") || starts(e.name, "single.");
            if (k == 0 ? !own : starts(e.name, kpre)) kv.push_back(&e);
        }
        for (auto & e : h.tensors) {
            const bool other = starts(e.name, "img.") || starts(e.name, "adp.") || starts(e.name, "mmp.");
            if (k == 0 ? !other : starts(e.name, pre)) tensors.push_back(&e);
        }
        const fs::path tmp = fs::path(file.string() + ".part");
        {
            std::ofstream f(tmp, std::ios::binary);
            std::ifstream src(path, std::ios::binary);
            if (!f || !src) fail("cannot write " + tmp.string());
            std::string head = "GGUF" + le(h.version, 4) + le(tensors.size(), 8) + le(kv.size(), 8);
            for (auto e : kv) {
                const std::string key = k == 0 ? e->name : e->name.substr(kpre.size());
                head += le(key.size(), 8) + key + e->raw;
            }
            for (auto e : tensors) {
                const std::string name = e->name.substr(pre.size());
                head += le(name.size(), 8) + name + e->raw + le(e->offset - start, 8);
            }
            head.append((h.align - head.size() % h.align) % h.align, '\0');
            f.write(head.data(), (std::streamsize) head.size());
            src.seekg((std::streamoff) (h.data + start));
            std::vector<char> chunk(1 << 24);
            for (uint64_t left = bytes; left > 0;) {
                const size_t n = (size_t) std::min<uint64_t>(left, chunk.size());
                src.read(chunk.data(), (std::streamsize) n);
                if ((size_t) src.gcount() != n) fail(path + " is shorter than its header says");
                f.write(chunk.data(), (std::streamsize) n);
                left -= n;
            }
            if (!f) fail("cannot write " + tmp.string() + " (disk full?)");
        }
        fs::rename(tmp, file);
    }
    return out;
}

// the one-file model of a variant in a folder ("" when there is none): full -> Teveration-2.gguf, t2i / fast / t2i-fast ->
// Teveration-2-<variant>.gguf; a Teveration 1 name (Teveration-1-<quality>.gguf) is found too
inline std::string find_single(const std::string & dir, const std::string & variant) {
    namespace fs = std::filesystem;
    if (dir.empty() || !fs::is_directory(dir)) return "";
    for (const std::string & n : {variant == "full" ? std::string("Teveration-2.gguf") : "Teveration-2-" + variant + ".gguf",
                                  "Teveration-1-" + variant + ".gguf"}) {
        const fs::path p = fs::path(dir) / n;
        if (fs::exists(p)) return p.string();
    }
    return "";
}

}  // namespace tev
