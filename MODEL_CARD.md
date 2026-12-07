---
license: cc-by-4.0
base_model: linlinlinlinsdada/Jeveration
base_model_relation: quantized
pipeline_tag: text-to-image
library_name: diffusers
language:
- en
tags:
- text-to-image
- image-to-image
- depth-estimation
- image-segmentation
- gguf
- ternary
- quantized
- jeveration
- qwen3.5
- comfyui
---

# Teveration 2

**The Jeveration image model in 1.83 GB of GGUF instead of 19 GB, with its own engine.** The successor of
[Teveration 1](https://huggingface.co/DmitrofNET/Teveration-1), 34% smaller (958 MB less than Teveration 1 balanced). A
ternary-backbone quantization of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) that keeps every
feature of the original: text-to-image, image-to-image (the same control tasks as Teveration 1: edge map or depth map to
image, colorization, anime / Ghibli / watercolor styles) and dense prediction (13-class segmentation, depth, surface
normals).

- Engine, bindings, ComfyUI nodes, build scripts, tests and benchmarks: https://github.com/DmitrofNETDev/Teveration-2
- Original model: [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), paper https://arxiv.org/abs/2611.24738

![Text-to-image: original, Teveration 1, Teveration 2](images/t2i_1.jpg)

Columns, left to right: the original Jeveration, Teveration 1 balanced and Teveration 2, same prompt, same random state,
same sampling draw. The pictures are the benchmark's own requests in order, not a selection.

## Files

`Teveration-2.gguf` is the whole model, every feature included. The text-to-image-only files are smaller and give the
same text-to-image output as the full file, bit for bit.

| File | Download | GPU memory in use | Pictures per second | |
|---|---|---|---|---|
| [**Teveration-2.gguf**](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2.gguf?download=true) | 1.83 GB | 2.8 GB | 4.96 | every feature, least GPU memory (default) |
| [Teveration-2-t2i.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-t2i.gguf?download=true) | 1.61 GB | 2.1 GB | 5.00 | text-to-image only, least GPU memory |
| [Teveration-2-fast.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-fast.gguf?download=true) | 1.83 GB | 10.8 GB | 11.9 | every feature, fastest |
| [Teveration-2-t2i-fast.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-t2i-fast.gguf?download=true) | 1.61 GB | 9.5 GB | 11.7 | text-to-image only, fastest |

Quickest way to a picture (downloads the file and the engine for your machine; no PyTorch needed):

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-2
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky."     # writes out/t2i_000.png
python -m teveration webui                                                         # a web page for every task: http://127.0.0.1:7860
python -m teveration serve                                                         # keeps the model loaded: OpenAI images API on port 8188
```

- The file is read straight into GPU memory once, in about 3 seconds. The rest of the GPU memory in the table is
  working memory.
- It stays loaded for as long as the program runs (`serve`, a Python object, a ComfyUI session). A one-shot command
  loads, writes its pictures and frees the GPU again.
- About 0.20 s per 512 px picture on an RTX 4070 (5 pictures per second); 0.084 s with a fast file (11.9 pictures per second, each prompt on its own, in 10.8 GB of GPU memory). Without a GPU: `--device cpu`, about 11 s per picture.

The full file holds the ternary language model (1.75 bits per weight), the low-rank adapter, the image head, dense heads,
decoder and CLIP text tower, and the vision tower. The original stack (Qwen3.5-4B, `jeveration.pt`, two decoders, CLIP,
TA-TiTok) is 19.08 GB.

You do not have to download by hand: every route below fetches the file it needs.

These GGUF files need the **Teveration engine**. The backbone uses PrismML's ternary tensor type and the image part is
an architecture of its own, so stock llama.cpp, Ollama and LM Studio cannot load them (and, being text-chat runtimes,
could not return a picture from any model). For a chat front end, run `teveration serve` and use it as the image
backend (OpenAI images API).

## Use

The model runs in the Teveration engine, which keeps the weights packed in memory. No PyTorch is needed to run it. The
engine build for your machine (Windows, Linux, macOS; CUDA, Vulkan, Metal or CPU) is downloaded on first use. The
interfaces are the same as Teveration 1's; only the file names changed.

### diffusers

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("DmitrofNET/Teveration-2", custom_pipeline="DmitrofNET/Teveration-2", trust_remote_code=True)
image = pipe("A lighthouse on a rocky cliff under a stormy sky.", seed=0).images[0]
image = pipe(image=photo, task="ghibli").images[0]        # hed, depth, colorize, anime, ghibli, watercolor
maps = pipe.dense_predict(photo)                          # {"seg", "depth", "normal"}
```

### transformers

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("DmitrofNET/Teveration-2", trust_remote_code=True)
images = model.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)     # uint8 [B, 512, 512, 3]
images = model.image_to_image(photos, task="colorize")
maps = model.dense_predict(photos)
```

### Python, without either

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-2
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky." --seed 0
```

```python
from teveration import Teveration

tev = Teveration()                    # device="auto" | "cuda" | "vulkan" | "cpu"
images = tev.text_to_image(["An oil painting of sunflowers in a blue ceramic vase."], seed=0)
```

### ComfyUI

Four nodes (loader, text to image, image to image, dense prediction):
[comfyui/](https://github.com/DmitrofNETDev/Teveration-2/tree/main/comfyui).

### Command line and server

Engine archives are on the [GitHub release](https://github.com/DmitrofNETDev/Teveration-2/releases).

```bash
hf download DmitrofNET/Teveration-2 Teveration-2.gguf --local-dir models
python -m teveration --model models/Teveration-2.gguf t2i "A lighthouse on a rocky cliff under a stormy sky."
python -m teveration --model models/Teveration-2.gguf serve --port 8188     # OpenAI images API and the AUTOMATIC1111 txt2img call
```

The engine's own executable reads the same file: `teveration t2i --model models/Teveration-2.gguf --prompt "..."`.

The other files are one switch away, downloaded on first use like the default: `python -m teveration --variant t2i-fast
t2i "..."` (`full`, `t2i`, `fast`, `t2i-fast`), or `Teveration(variant="t2i-fast")` in Python. `--fast` turns the fast
mode on with any file.

With `Teveration-2-t2i.gguf` or `Teveration-2-t2i-fast.gguf`, image-to-image and dense prediction stop with a clear
error that says the file holds text-to-image only.

## Where it runs

| | Status |
|---|---|
| NVIDIA GPUs (CUDA 12), Windows and Linux | measured on an RTX 4070, every feature |
| CPU only | built for Windows, Linux and macOS; about 11 s per picture |
| AMD and Intel GPUs (Vulkan) | built in CI and self-tested there on a software Vulkan driver. Not yet run on an AMD card |
| Apple Silicon (Metal) | self-test passes in CI on a virtual Metal GPU; not yet run on a real Mac |

## Evaluation

Measured from these files on an RTX 4070 with
[benchmarks/run.py](https://github.com/DmitrofNETDev/Teveration-2/blob/main/benchmarks/run.py). The models answer the
same requests with the same random states and sampling draws; each number compares Teveration's output with the
original's output for the same request. Both Teveration columns were measured with the Teveration 2 engine, so
Teveration 1's numbers here differ a little from those on its own card.

| | Jeveration (original) | Teveration 1 balanced | **Teveration 2** |
|---|---|---|---|
| Download and disk size | 19.08 GB | 2.79 GB | **1.83 GB** |
| Text-to-image, CLIP text score | 0.3213 | 0.3223 | **0.3206** |
| Text-to-image, similarity to the original's picture (worst case) | 1 | 0.963 (0.894) | **0.964 (0.914)** |
| Text-to-image, KL to the original's code distribution ↓ | 0 | 0.555 | **0.362** |
| Image-to-image, similarity to the original's picture (worst case) | 1 | 0.967 (0.912) | **0.975 (0.955)** |
| Image-to-image, KL to the original's code distribution ↓ | 0 | 2.010 | **1.447** |
| Segmentation, pixels agreeing with the original | 100% | 96.6% | **97.3%** |
| Depth, difference from the original | 0% | 2.4% | **2.0%** |
| Surface normals, difference from the original | 0° | 7.8° | **4.6°** |
| Decoder alone, PSNR to the original's decoder | | 42.8 dB | **33.0 dB** |

The text-to-image-only file gives the full file's text-to-image output bit for bit, so it has the same text-to-image
numbers. 40 identical runs on CUDA gave 0 differing results and 0 NaN.

The pictures match their prompts as well as Teveration 1's do, and they are closer to the original's than Teveration 1's
in every similarity, KL and dense row above. They are still not the same pictures as the original's: compositions and
colours shift. This is a small-sample fidelity check against the original. The public benchmarks follow.

Prompts in other languages, CLIP text score:

| | English | Chinese | Japanese | Korean | Russian | Arabic |
|---|---|---|---|---|---|---|
| Teveration 1 balanced | 0.295 | 0.262 | 0.178 | 0.137 | 0.141 | 0.106 |
| **Teveration 2** | 0.292 | 0.256 | 0.181 | 0.102 | 0.152 | 0.052 |

### The four files: speed and memory

| | Load | GPU memory in use | Text-to-image, one picture | Image-to-image | Dense prediction (three maps) |
|---|---|---|---|---|---|
| Teveration 1 balanced (2.79 GB) | 3.4 s | 3.7 GB | 0.208 s | 0.343 s | 1.16 s |
| `Teveration-2.gguf` | 3.3 s | 2.8 GB | 0.202 s | 0.323 s | 1.10 s |
| `Teveration-2-t2i.gguf` | 2.3 s | 2.1 GB | 0.200 s | - | - |
| `Teveration-2-fast.gguf` | 3.5 s | 10.8 GB | 0.084 s | 0.181 s | 0.86 s |
| `Teveration-2-t2i-fast.gguf` | 3.1 s | 9.5 GB | 0.085 s | - | - |

Why four files and not two: here, speed costs GPU memory. The small files keep the weights packed on the GPU and unpack each matrix for every product. The fast files keep unpacked 16-bit copies of the weights on the GPU with the adapter added into them, so a layer's matrix is one product instead of three and nothing is unpacked; the packed originals stay in host memory, which the GPU reads once, to make the copies. The prompt and the 128 decision tokens go through the backbone in one pass instead of two, and the decoder and the CLIP text tower use fused attention. That is 11.9 pictures per second for separate prompts (0.084 s each, 90% within 0.089 s), in 10.8 GB of GPU memory with every feature in use and 9.5 GB for text-to-image only: a 12 GB card holds all of it. The arithmetic is rounded differently, so a seed gives another picture than with the small files, from the same distribution: KL to the original's codes 0.361 (small files 0.362), GenEval 0.715 (0.722), HPSv2.1 27.81 (27.80). Repeat runs give the same bits. The fast mode needs the GPU memory in the table free when the model loads; on a card with less room it caches what fits and the rest runs as in the small files. The other way to go faster, the tensor-core kernels that read packed weights directly, changes results from run to run (and gave NaN normals in Teveration 1's dense maps), so no file uses it.

![Image-to-image: input, original, Teveration 1, Teveration 2](images/i2i.jpg)

![Segmentation, depth and surface normals: original, Teveration 1, Teveration 2](images/dense.jpg)

![Text-to-image, Teveration-2-t2i.gguf](images/t2i_only.jpg)

More comparison sheets: `images/t2i_2.jpg` to `images/t2i_4.jpg`.

## Standard benchmarks

<!-- standard-benchmarks:begin -->
Measured on one RTX 4070 with [`benchmarks/standard.py`](https://github.com/DmitrofNETDev/Teveration-2/blob/main/benchmarks/standard.py). Teveration and the original
answer every request with the same random state and sampling draw and are scored by the same harness; the paper's
own numbers are shown as a check of the harness. The Teveration 1 rows are from its release.

Against Teveration 1 balanced, request by request: GenEval +0.006 (standard error 0.007), DPG-Bench -0.23 (0.31), HPSv2.1 -0.12 (0.03). GenEval and DPG-Bench are level within the noise; **HPSv2.1 is lower**, the one score where Teveration 2 is behind Teveration 1.

**Text-to-image** (GenEval: 553 prompts, 4 pictures each; DPG-Bench: 1,065 prompts, 4 pictures each; HPSv2.1: 3,200 prompts)

| | GenEval ↑ | DPG-Bench ↑ | HPSv2.1 ↑ |
|---|---|---|---|
| Jeveration, as published | 0.740 | 78.24 | 28.06 |
| Jeveration (original), this harness | 0.733 | 77.76 | 28.05 |
| Teveration 1 balanced | 0.715 | 77.71 | 27.91 |
| Teveration 1 high | 0.721 | 77.85 | 27.97 |
| **Teveration 2** | 0.722 | 77.48 | 27.80 |

**Dense prediction**, the 654 NYUv2 test pictures against ground truth

| | Segmentation mIoU ↑ | Depth abs. error (m) ↓ | Depth δ1 ↑ | Normals mean error (°) ↓ |
|---|---|---|---|---|
| Jeveration, as published | 67.7 | 0.267 | 0.898 | 24.2 |
| Jeveration (original), this harness | 67.6 | 0.267 | 0.898 | 24.2 |
| Teveration 1 balanced | 66.8 | 0.278 | 0.888 | 25.0 |
| Teveration 1 high | 67.0 | 0.275 | 0.890 | 24.9 |
| **Teveration 2** | 67.0 | 0.273 | 0.892 | 24.5 |

**Image-to-image**, structure kept from the input, 341 COCO val2017 photos. The paper's own test set is not published, so
its numbers (0.880, 0.802, 0.937) are from other pictures and are not comparable; compare the rows with each other.

| | Edges to image, HED F1 ↑ | Depth to image, δ1 ↑ | Colorize, Canny F1 ↑ |
|---|---|---|---|
| Jeveration (original), this harness | 0.758 | 0.769 | 0.749 |
| Teveration 1 balanced | 0.746 | 0.764 | 0.745 |
| Teveration 1 high | 0.750 | 0.755 | 0.746 |
| **Teveration 2** | 0.758 | 0.760 | 0.746 |

What differs from the papers' protocols: the GenEval detector is the Mask2Former Swin-S COCO checkpoint of its authors
(run through transformers) instead of mmdet's retraining of the same network, and the image-to-image set is described above.
Full protocol, per-task scores and request-by-request differences: [STANDARD.md](https://github.com/DmitrofNETDev/Teveration-2/blob/main/benchmarks/results/standard/STANDARD.md).

![geneval benchmark pictures, one row per model](images/standard_geneval.jpg)

![hps benchmark pictures, one row per model](images/standard_hps.jpg)

Rows from the top: original, Teveration 1 balanced, Teveration 1 high, Teveration 2. Columns are requests spread evenly over the benchmark, not chosen.
<!-- standard-benchmarks:end -->

## How it was made

1. The Qwen3.5-4B backbone (Gated DeltaNet layers, full attention in every 4th layer) is quantized here to ternary, in
   PrismML's `PTQ1_0` type (1.75 bits per weight), in a Hadamard-512 rotated basis. Teveration 1 used PrismML's Ternary
   Bonsai 2 4B instead. The token table is ternary in the same basis; the engine applies the inverse rotation after the
   row lookup. 918.2 MB.
2. The vocabulary is culled to the tokens the tokenizer can still produce for the supported languages, and the template
   token ids are remapped.
3. The image head (8 blocks, width 2048) goes to `Q2_0` (2.25 bits per weight) with GPTQ, its attention qkv to 4 bits.
   The TA-TiTok decoder and the CLIP-L text tower go to 4 bits with GPTQ: second-order error compensation on
   calibration activations. Position tables and 1-D tensors are F16. 430.1 MB in all.
4. The LoRA (rank 256) and the vision tower are `Q4_0`, the vision tower's patch embedding kept at its own precision.
   274.3 MB and 194.4 MB.
5. The engine computes the quantized products on CUDA by dequantize + cuBLAS: the tensor-core kernels (MMQ) for these
   weights gave run-to-run differences.

Tried and rejected, with numbers: dropping any one of the 32 layers raised the text-to-image KL above Teveration 1's
0.555 (best: layer 3, 0.61; the first layer: 4.58). A 1-bit token table (46.5 MB less) gave a KL of 0.645. A 2-bit
vision tower MLP gave 94.5% dense agreement and an image-to-image KL of 2.32. A 2-bit decoder MLP gave 24.9 dB. A 2-bit
CLIP MLP (16 MB less) gave 31.4 dB, so CLIP stays at 4 bits.

The full analysis and every measurement:
[research/t2/README.md](https://github.com/DmitrofNETDev/Teveration-2/blob/main/research/t2/README.md). The files in detail:
[docs/FORMAT.md](https://github.com/DmitrofNETDev/Teveration-2/blob/main/docs/FORMAT.md).

## Limits

- GPU memory is the file plus working memory (CUDA context and compute buffers): 2.8 GB with every feature,
  2.1 GB for the text-to-image-only file. The weights are in GPU memory once, packed as in the file.
- Korean and Arabic prompts got weaker: CLIP text score 0.102 against Teveration 1's 0.137 for Korean, 0.052 against
  0.106 for Arabic, because of the culled vocabulary and the ternary token table. English, Chinese, Japanese and Russian
  are on par.
- **HPSv2.1 is lower than Teveration 1's**: 27.80 against 27.91 (balanced) and 27.97 (high), request by request -0.12 with a standard error of 0.03. GenEval (0.722) and DPG-Bench (77.48) are level with Teveration 1.
- The decoder alone is less exact than Teveration 1's (33.0 dB PSNR against 42.8 dB). The finished pictures still match
  the original better.
- The text-to-image-only files cannot do image-to-image or dense prediction, and say so with a clear error. Use
  `Teveration-2.gguf` for those.
- The fast files need an NVIDIA GPU with about 10.8 GB free (9.5 GB for text-to-image only). For a given seed their pictures differ from the small files' (other rounding, same quality).
- On CUDA, 40 identical runs gave 0 differing results and 0 NaN.
- Outputs drift from the original's; dense maps differ by a few percent. Public benchmark scores are under Standard benchmarks.
- AMD, Intel and Apple GPUs are built and self-tested in CI but not measured on hardware.
- Inherits Jeveration's limits: 512 px output, prompts best in English, 13 indoor classes for segmentation.

## License and credit

Model files and figures: CC BY 4.0. Code: Apache 2.0. **Credit is required** when you use, redistribute or build on
this model:

> Teveration 2 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-2

Teveration 2 is a derivative of [Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration) (The Jeveration
Authors), [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba Cloud),
[TA-TiTok](https://huggingface.co/turkeyju/tokenizer_tatitok_bl128_vq) (Bytedance) and CLIP ViT-L/14-336 (OpenAI), all
under Apache 2.0, and follows [Teveration 1](https://huggingface.co/DmitrofNET/Teveration-1), which was built on
[Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) (created using Bonsai by Prism ML).
The backbone uses PrismML's ternary tensor type. Their notices are in `NOTICE` and `THIRD_PARTY_NOTICES.md`; what was
changed is listed in `LICENSE-WEIGHTS.md`.

Research that informed the work: [arXiv 2611.01909](https://arxiv.org/abs/2611.01909) on the layers of Qwen3.5's Gated
DeltaNet hybrid, and Gromov et al., [arXiv 2403.17887](https://arxiv.org/abs/2403.17887), on removing layers.

```bibtex
@software{teveration2,
  title  = {Teveration 2: a ternary-backbone GGUF build of the Jeveration image model},
  author = {DmitrofNET},
  year   = {2026},
  url    = {https://github.com/DmitrofNETDev/Teveration-2}
}
```
