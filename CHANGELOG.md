# Changelog

## Unreleased (engine for Teveration 2)

- **Repeatable on CUDA.** The fork's MMQ kernels are not repeatable for any quantized type: about one dense prediction in
  ten came back with NaN normals or wrong rows (40-run stress test on the 1.0.1 files: 3 to 7 bad runs). The ternary
  backbone (`GGML_CUDA_PTQ1_0_MMQ_MAX_BATCH`, set to 0 by the runtime) and every other quantized type
  (`cpp/patches/0004`, extends 0003) take the dequantize + cuBLAS route: 0 bad runs in 40.
- **Smaller files, same math.** Position tables may be stored in F16: the vision tower casts its table to F32 before
  interpolating (`cpp/patches/0005`), and the image net widens 1-D and position tensors stored in F16 to F32 on load.
- The patch step treats every patch up to the last one that reverse-applies as applied (0004 changes 0003's lines).

## 1.0.1 (2026-12-03)

- **One file, read in place.** The engine loads `Teveration-1-<quality>.gguf` directly: a patch to the fork's GGUF reader
  lets each loader take its own part of the file (`cpp/patches/0002`), so nothing is unpacked or copied.
- **GPU memory.** The low-rank path stays quantized in GPU memory instead of being unpacked to half precision. Its
  products run on the dequantize + cuBLAS route, which is repeatable where the fork's MMQ kernels were not
  (`cpp/patches/0003`). Balanced with every feature: 3.7 GB instead of 4.9 GB; text-to-image alone 2.9 GB. Host memory
  that loading touched is released: process RAM 1.0 GB instead of 2.3 GB. Load 3 s. One picture 0.20 s (was 0.18 s).
- **One file per model.** `Teveration-1-small.gguf`, `Teveration-1-balanced.gguf` and `Teveration-1-high.gguf` each hold
  the whole model (`build/gguf_single.py`, layout in `docs/FORMAT.md`). Hugging Face carries these three files in place
  of the six part files. The Python package, the `diffusers` and `transformers` classes and the ComfyUI nodes download
  and load them; the package downloads the 1.0.1 engine archive for the machine on first use. A macOS (Metal) archive
  is attached to this release.
- **Engine.** `teveration --model FILE.gguf` and the C function `tev_load_file` read the one-file models.

## 1.0.0 (2026-12-03)

First release.

- **Model.** Four GGUF files: the ternary Bonsai 2 4B backbone with Qwen3.5-4B's own small tensors (0.95 GB), the
  re-fitted rank-512 low-rank path as a llama.cpp LoRA adapter in three precisions (0.55, 0.75 and 1.04 GB), the image
  file with head, dense heads, decoder and CLIP text tower (0.72 GB), and the vision tower (0.37 GB). 2.59 to 3.08 GB
  against 19.1 GB for the original stack. No training.
- **Engine.** A C++ runtime (`cpp/`) on the PrismML fork of llama.cpp that keeps the weights packed at run time: command
  line, C library, HTTP server with the OpenAI images API. Backends: CUDA, Vulkan, Metal, CPU.
- **Bindings.** Python (`teveration`), a `diffusers` pipeline, a `transformers` model class, ComfyUI nodes.
- **Tools.** Export scripts that rebuild every file from the public sources, tests, the benchmark harness and its
  results, CI that builds the engine for Windows, Linux and macOS and runs its self-test.
