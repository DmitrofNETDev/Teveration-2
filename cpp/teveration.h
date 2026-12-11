/* Teveration: C interface of the runtime (shared library "teveration"). Every other binding (Python, diffusers,
 * transformers, ComfyUI) goes through these calls.
 *
 * A call returns 0 on success; on failure tev_last_error() holds the reason. Images are 8-bit RGB, row-major, interleaved.
 */
#ifndef TEVERATION_H
#define TEVERATION_H

#include <stdint.h>

#ifdef _WIN32
#  ifdef TEVERATION_BUILD
#    define TEV_API __declspec(dllexport)
#  else
#    define TEV_API __declspec(dllimport)
#  endif
#else
#  define TEV_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct tev_model tev_model;

/* The four GGUF files; mmproj may be NULL (text-to-image only). use_gpu 0 keeps everything on the CPU; threads 0 = auto. */
TEV_API tev_model * tev_load(const char * backbone, const char * adapter, const char * image, const char * mmproj, int use_gpu, int threads);
/* A one-file model (Teveration-2.gguf, -t2i, -fast, -t2i-fast; Teveration 1 files too), read in place: nothing is unpacked.
   A fast file (or TEVERATION_FAST=1) keeps 16-bit copies of the weights on the GPU: more GPU memory, the same pictures.
   vision 0 leaves the vision tower out (text-to-image only). */
TEV_API tev_model * tev_load_file(const char * model, int vision, int use_gpu, int threads);
TEV_API void        tev_free(tev_model * m);
TEV_API const char * tev_last_error(void);
TEV_API const char * tev_version(void);
TEV_API const char * tev_backend(const tev_model * m);              /* where the weights live: "CUDA0", "Vulkan0", "CPU" ... */

/* out_rgb: 512 * 512 * 3 bytes. out_codes (optional): 128 int32. */
TEV_API int tev_text_to_image(tev_model * m, const char * prompt, uint64_t seed, uint8_t * out_rgb, int32_t * out_codes);

/* source: width * height * 3 bytes of any size (resized and centre-cropped to 512). task: hed, depth, colorize, anime,
 * ghibli or watercolor. caption: of the wanted picture, used by hed and depth (may be ""). */
TEV_API int tev_image_to_image(tev_model * m, const uint8_t * source, int width, int height, const char * task, const char * caption,
                               uint64_t seed, uint8_t * out_rgb, int32_t * out_codes);

/* picture of any size -> per pixel: class index (out_seg, width * height bytes), depth in meters (out_depth, width * height
 * floats), surface normal (out_normal, width * height * 3 floats). Any output may be NULL. */
TEV_API int tev_dense_predict(tev_model * m, const uint8_t * picture, int width, int height, uint8_t * out_seg, float * out_depth, float * out_normal);

/* names of the segmentation classes, separated by '\n' */
TEV_API const char * tev_dense_classes(const tev_model * m);

/* codes (128) + text -> picture; the decoder half on its own */
TEV_API int tev_decode(tev_model * m, const int32_t * codes, const char * text, uint8_t * out_rgb);

/* ---- for evaluation: the same calls with the random draws given from outside -------------------------------------------
 * state: 128 * 64 floats, the random state of the picture (NULL: drawn from the seed); k_masked: how many of its 128
 * positions are masked; u: 128 uniform numbers in [0, 1), one per position, that pick the codes (NULL: drawn from the seed).
 * out_logits (optional): 128 * 8192 floats. out_rgb may be NULL to skip the decoder. */
TEV_API int tev_text_to_image_ex(tev_model * m, const char * prompt, uint64_t seed, const float * state, int k_masked, const float * u,
                                 uint8_t * out_rgb, int32_t * out_codes, float * out_logits);
TEV_API int tev_image_to_image_ex(tev_model * m, const uint8_t * source, int width, int height, const char * task, const char * caption,
                                  uint64_t seed, const float * state, int k_masked, const float * u,
                                  uint8_t * out_rgb, int32_t * out_codes, float * out_logits);
/* the source decoder on given codes: source 512 * 512 * 3 bytes, task as in tev_image_to_image */
TEV_API int tev_decode_source(tev_model * m, const int32_t * codes, const uint8_t * source, const char * task, const char * caption, uint8_t * out_rgb);

/* ---- the klein bridge (Teveration 4K) -----------------------------------------------------------------------------------
 * A bridge file maps the backbone's prompt states to the conditioning of FLUX.2 klein (its text encoder's output), so a
 * cascade needs no text encoder of its own. After tev_load_bridge every text-to-image call keeps its prompt's states, and
 * tev_klein_condition on the same prompt reads them (another prompt costs one prefix pass). flow: klein's prompt (NULL: the
 * prompt). out: rows * width floats, row-major (NULL: only rows and width are written; the rows are computed then and
 * the next call on the same prompt copies them). */
TEV_API int tev_load_bridge(tev_model * m, const char * path);
TEV_API int tev_klein_condition(tev_model * m, const char * prompt, const char * flow, float * out, int32_t * rows, int32_t * width);

#ifdef __cplusplus
}
#endif
#endif
