# Changelog

## Unreleased

- C interface: `tev_load_bridge` and `tev_klein_condition`. A bridge file (Teveration 4K) maps the backbone's prompt
  states to FLUX.2 klein's conditioning, so a cascade on Teveration needs no text encoder of its own. With a bridge loaded
  the backbone keeps its prompt's hidden states at the bridge's layers on every text-to-image call (an evaluation
  callback on a context made again; the prompt tokens become outputs so the last layer keeps them), and the condition
  is ready 0.46 s after the picture on two CPU threads; another prompt costs one prefix pass. Matches the PyTorch bridge
  to 1.4e-4 relative per row.
  A bridge with `bridge.tok_k` also reads each row's Qwen3 token through its stored token features. A bridge with
  `quote.*` tensors also writes the rows of each quoted span (straight or curly quotes) from the span's own Qwen3 tokens,
  their bytes and token codes, with a small causal transformer, in place of the bridge's rows (matches PyTorch to 3e-4
  relative error with 8-bit weights), so the flow model can spell the quote. `TEV_BRIDGE_PADS=0` (research) leaves
  out the pad rows; `tev_klein_condition` reports the rows it writes (a size query computes them and the next call on
  the same prompt copies them).
- CPU kernels for Intel AMX (`cpp/patches/0007-cpu-amx-kernels.patch`): int8 and bf16 tile matrix products, flash
  attention and direct convolutions, used when the CPU backend is built with AMX (`GGML_NATIVE` on a Sapphire Rapids or
  newer Xeon) and skipped otherwise. One 512 px picture on 4 threads: 14.2 s on the stock paths, 4.2 s with the
  kernels (backbone 9.1 -> 3.0 s, decoder 4.7 -> 1.0 s). The runtime turns them on from 32 rows
  (`GGML_AMX_EXT_MM_MIN`, set it to override); `GGML_AMX_EXT=0` turns them off. Each path repeats bit for bit, but the
  int8 products round differently from the stock ones, so the same seed draws a different picture.
- CPU kernels for AVX-512 CPUs without AMX (`cpp/patches/0008-cpu-avx512-vnni-bf16-kernels.patch`, on top of
  0007): the backbone's ternary (`ptq1_0`) matrix products in int8 on AVX-512 VNNI (each thread decodes a 32-column
  panel of weights to bytes and multiplies 8-bit activations, 0.9 TOPS on 4 threads against 0.14 on the stock path),
  flash attention in bf16 on AVX-512 BF16 (the AMX kernel's packed tiles read with VDPBF16PS), and the exact-erf GELU
  16 lanes at a time (8 on AVX2; it was a scalar `erff` loop, 0.38 s of the decoder). One 512 px picture on 4 threads
  of a 2.1 GHz Xeon, with AMX left out of the build: 13.1-13.5 s on the stock paths, 6.0 s with the kernels; with AMX
  6.4 -> 5.8 s (the GELU). `GGML_AMX_EXT_AVX_MM` picks the matrix path without AMX (1, the default: ternary weights in
  int8; 3: ternary in bf16; 2: also every other type in bf16; 0: stock); `GGML_AMX_EXT_PTQ1=8` runs the ternary
  products in int8 on AMX CPUs as well (4.9 s). The int8 products round like the stock path's 8-bit activations, so
  a seed draws another picture of the same quality; the GELU moves the decoder's pixels by 0.12 grey levels on average.
- Decoder self-attention runs as one fused flash-attention node instead of matrix product, softmax and matrix product
  (bf16 tiles on CPUs with AMX). Pictures stay within 56.9 dB PSNR of the exact path (mean absolute difference 0.08
  grey levels). The image head keeps the exact path: it samples the decision codes, and a rounding difference there
  changes the draws.

## 2.0.0 (2026-12-06)

Teveration 2, the successor of Teveration 1. Same Jeveration model, same features, same interfaces.

Model

- One file instead of three qualities: `Teveration-2.gguf`, 1,828,939,744 bytes (1.83 GB). Teveration 1 balanced was
  2,786,772,032 bytes; Teveration 2 is 34% smaller (958 MB less).
- New `Teveration-2-t2i.gguf` (1.61 GB): text-to-image only, without the vision tower, the dense heads and the
  image conditioning of the decoder. Its text-to-image output is bit-identical to the full file's. Image-to-image and
  dense prediction stop with a clear error.
- New fast files, `Teveration-2-fast.gguf` (1.83 GB) and `Teveration-2-t2i-fast.gguf` (1.61 GB):
  the same weights with the engine's fast mode on, which keeps 16-bit copies of the quantized weights on the GPU: 14% more pictures per second for 8.0 GB more GPU memory, and the same pictures, bit for bit.
- Backbone quantized here to ternary `PTQ1_0` (1.75 bits per weight) in a Hadamard-512 rotated basis, token table
  included, instead of PrismML's Ternary Bonsai 2 4B. Vocabulary culled to the tokens the tokenizer can still produce for
  the supported languages; template token ids remapped.
- Image head in `Q2_0` (2.25 bits per weight) with GPTQ, attention qkv in 4 bits. Decoder and CLIP text tower in 4 bits
  with GPTQ. Position tables and 1-D tensors in F16.
- LoRA adapter at rank 256 in `Q4_0` (Teveration 1: rank 512, 4 to 8 bits). Vision tower in `Q4_0` (Teveration 1: `Q8_0`).
- Closer to the original than Teveration 1 balanced: text-to-image similarity 0.964 (worst 0.914) against 0.963
  (0.894), KL 0.362 against 0.555; image-to-image similarity 0.975 (0.955) against 0.967 (0.912), KL 1.447 against
  2.010; segmentation 97.3% against 96.6%, depth 2.0% against 2.4%, normals 4.6° against 7.8°. CLIP text score 0.3206
  against 0.3223.
- Speed and memory on an RTX 4070:

| | Load | GPU memory in use | Text-to-image, one picture | Image-to-image | Dense prediction (three maps) |
|---|---|---|---|---|---|
| Teveration 1 balanced (2.79 GB) | 3.4 s | 3.7 GB | 0.208 s | 0.343 s | 1.16 s |
| `Teveration-2.gguf` | 3.3 s | 2.8 GB | 0.202 s | 0.323 s | 1.10 s |
| `Teveration-2-t2i.gguf` | 2.3 s | 2.1 GB | 0.200 s | - | - |
| `Teveration-2-fast.gguf` | 2.6 s | 10.8 GB | 0.176 s | 0.303 s | 0.99 s |
| `Teveration-2-t2i-fast.gguf` | 2.4 s | 10.3 GB | 0.184 s | - | - |

Engine

- Quantized products on CUDA take the dequantize + cuBLAS route for these weights; the tensor-core kernels (MMQ) gave
  run-to-run differences. 40 identical runs: 0 differing results, 0 NaN.
- Fast mode: resident 16-bit copies of the quantized weights on the GPU (`cpp/patches/0006`), same bits. On with the
  GGUF entry `teveration.fast` (the `-fast` files), `--fast`, `TEVERATION_FAST=1` or `Teveration(fast=True)`.
- Input projection, sampling and the final convolution on up to 8 threads: same bits, about 25 ms less per picture.
- F16 storage of position tables.
- Loads text-to-image-only files.

Known regressions

- HPSv2.1 27.80 against Teveration 1 balanced's 27.91 (request by request -0.12, standard error 0.03). GenEval 0.722
  (0.715) and DPG-Bench 77.48 (77.71, within the noise).
- Korean and Arabic prompts are weaker: CLIP text score 0.102 (0.137) and 0.052 (0.106). English, Chinese, Japanese
  and Russian are on par.
- The decoder alone is less exact: 33.0 dB PSNR to the original's decoder (Teveration 1: 42.8 dB). Finished pictures
  are still closer to the original.

Removed

- The three quality files of Teveration 1 (`small`, `balanced`, `high`). They stay available in the Teveration 1
  repository.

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
