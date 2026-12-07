// Teveration: the whole model behind three calls. One forward pass of the backbone per image.
#pragma once

#include "backbone.h"
#include "clip_bpe.h"
#include "image_net.h"

#include <cstdint>
#include <string>
#include <vector>

struct clip_ctx;

namespace tev {

// xoshiro256**: the same stream on every platform and compiler
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed);
    uint64_t next();
    double uniform();          // [0, 1)
    double normal();           // Box-Muller
};

struct Image {                 // 8-bit RGB, row-major, interleaved
    int width = 0, height = 0;
    std::vector<uint8_t> rgb;
};

struct DenseResult {
    int width = 0, height = 0;
    std::vector<uint8_t> seg;       // class index per pixel (classes: ImageNet::dense_classes)
    std::vector<float>   depth;     // meters
    std::vector<float>   normal;    // unit vectors, [H * W * 3]
};

struct Options {
    std::string backbone, adapter, image, mmproj;      // the four GGUF files; mmproj only for image-to-image and dense
    bool one_file = false;                             // the four paths are one file that holds all the parts (cpp/single.h)
    bool gpu = true;
    bool verbose = false;                              // show the loaders' log
    int  threads = 0;                                  // 0 = all physical cores
};

struct Teveration {
    Backbone bb;
    ImageNet net;
    ClipBpe  bpe;
    clip_ctx * vision = nullptr;
    Options opt;
    int fast_cache_mb = 0;                             // fast mode: GPU memory (MiB) allowed for 16-bit weight copies
    bool pipeline = false;                             // fast mode on CUDA: batches decode picture i while picture i + 1 is generated

    void load(const Options & o);
    ~Teveration();

    // the random state of one image: [n_codes * code_dim] and how many positions are masked
    void sample_state(Rng & rng, std::vector<float> & state, int & k_masked) const;
    // one code per position from the logits [n_codes * codebook_size]; u (optional): one fixed uniform number per position
    std::vector<int32_t> sample_codes(const std::vector<float> & logits, Rng & rng, const std::vector<float> * u = nullptr) const;

    // text-to-image; state / u (optional) replace the random draws (tests and comparisons against the PyTorch model)
    Image text_to_image(const std::string & prompt, uint64_t seed, std::vector<float> * logits_out = nullptr,
                        std::vector<int32_t> * codes_out = nullptr, const std::vector<float> * state_in = nullptr,
                        const std::vector<float> * u_in = nullptr, bool decode = true);
    // many prompts, picture i with seed + i: the same pictures as text_to_image one by one; in fast mode the decoder of one
    // picture runs on its own thread and GPU stream while the next picture is generated
    std::vector<Image> text_to_image_batch(const std::vector<std::string> & prompts, uint64_t seed,
                                           std::vector<std::vector<int32_t>> * codes_out = nullptr);
    // image-to-image: source 512 x 512 RGB; task: hed, depth, colorize, anime, ghibli, watercolor; caption for hed / depth
    Image image_to_image(const Image & source, const std::string & task, const std::string & caption, uint64_t seed,
                         std::vector<float> * logits_out = nullptr, std::vector<int32_t> * codes_out = nullptr,
                         const std::vector<float> * state_in = nullptr, const std::vector<float> * u_in = nullptr, bool decode = true);
    // the decoder half of image_to_image: codes + the 512 x 512 source (already grey for colorize)
    Image decode_i2i(const std::vector<int32_t> & codes, const uint8_t * source_rgb, const std::string & task, const std::string & caption);
    // segmentation, depth and surface normals of a picture of any size
    DenseResult dense_predict(const Image & picture);

    // pieces, public for the tests
    std::vector<llama_token> t2i_tokens(const std::string & prompt) const;
    Image decode_codes(const std::vector<int32_t> & codes, const std::string & text, const Image * source = nullptr, int task = 0);
    // the decoder with the text features already made (fast mode makes them while the backbone runs)
    Image decode_features(const std::vector<int32_t> & codes, const std::vector<float> & tg, const Image * source = nullptr, int task = 0);
    std::vector<float> vision_tokens(const Image & im, int & gh, int & gw);
};

Image to_image(const std::vector<float> & chw, int size);
Image resize_bilinear(const Image & src, int width, int height);
Image center_square(const Image & src, int size);            // shorter side to `size` (bicubic), centre crop
Image to_gray(const Image & src);

}  // namespace tev
