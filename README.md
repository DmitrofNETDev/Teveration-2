# Teveration 2

**The Jeveration image model in 1.83 GB of GGUF instead of 19 GB, with its own engine.** The successor of
[Teveration 1](https://github.com/DmitrofNETDev/Teveration-1), 34% smaller (958 MB less than Teveration 1 balanced),
with every feature kept: text-to-image, image-to-image (the same control tasks as Teveration 1: edges, depth,
colorization, styles) and dense prediction (segmentation, depth, surface normals). The backbone is quantized to ternary
here, not taken from a published ternary checkpoint.

- Model: one GGUF file, on [Hugging Face, DmitrofNET/Teveration-2](https://huggingface.co/DmitrofNET/Teveration-2). Start at [Quick start](#quick-start)
- Engine builds for Windows, Linux and macOS: [Releases](https://github.com/DmitrofNETDev/Teveration-2/releases)
- Original model: [linlinlinlinsdada/Jeveration](https://huggingface.co/linlinlinlinsdada/Jeveration), [paper](https://arxiv.org/abs/2611.24738)

![Text-to-image: original, Teveration 1, Teveration 2](benchmarks/results/t2i_1.jpg)

Columns, left to right: the original Jeveration (19.1 GB, PyTorch), Teveration 1 balanced (2.79 GB) and Teveration 2
(1.83 GB), same prompt, same random state, same sampling draw. The pictures are the benchmark's own requests in order,
not a selection; the rest are in [`benchmarks/results/`](benchmarks/results).

## Quick start

The whole model is **one GGUF file**. `Teveration-2.gguf` does everything (text-to-image, image-to-image,
segmentation, depth, normals). `Teveration-2-t2i.gguf` does text-to-image only and gives the same pictures as the full
file, bit for bit. Both also come as fast versions for NVIDIA GPUs: 11.9 pictures per second for separate prompts, in 10.8 GB of GPU memory, so they fit a 12 GB card.

| File | Download | GPU memory in use | Pictures per second | |
|---|---|---|---|---|
| [**Teveration-2.gguf**](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2.gguf?download=true) | 1.83 GB | 2.8 GB | 4.96 | every feature, least GPU memory (default) |
| [Teveration-2-t2i.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-t2i.gguf?download=true) | 1.61 GB | 2.1 GB | 5.00 | text-to-image only, least GPU memory |
| [Teveration-2-fast.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-fast.gguf?download=true) | 1.83 GB | 10.8 GB | 11.9 | every feature, fastest |
| [Teveration-2-t2i-fast.gguf](https://huggingface.co/DmitrofNET/Teveration-2/resolve/main/Teveration-2-t2i-fast.gguf?download=true) | 1.61 GB | 9.5 GB | 11.7 | text-to-image only, fastest |

**With Python** (the file and the engine for your machine are downloaded on first use; no PyTorch needed):

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-2
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky."     # writes out/t2i_000.png
python -m teveration webui                                                         # a web page for every task: http://127.0.0.1:7860
python -m teveration serve                                                         # keeps the model loaded, see below
```

**Without Python:** take the engine archive for your machine from the
[release](https://github.com/DmitrofNETDev/Teveration-2/releases), download one file from the table, then:

```bash
teveration t2i --model Teveration-2.gguf --prompt "A lighthouse on a rocky cliff under a stormy sky."
teveration serve --model Teveration-2.gguf
```

What to expect:

- **Loading.** The file is read straight into GPU memory once, in about 3 seconds. Nothing is unpacked or converted.
  The rest of the GPU memory in the table is working memory.
- **It stays loaded** for as long as the program runs: `serve`, a `Teveration()` object in Python, a ComfyUI session.
  A one-shot command such as `t2i` loads, writes its pictures and frees the GPU again.
- **Speed.** About 0.20 s per 512 px picture on an RTX 4070 (5 pictures per second); 0.084 s with a fast file (11.9 pictures per second, each prompt on its own).
- **No GPU?** Add `--device cpu` (Python) or `--cpu` (executable): about 11 s per picture and 2.6 GB of RAM.
- **Another file?** Name it with `--variant` (`full`, `t2i`, `fast`, `t2i-fast`) and it is downloaded like the default:
  `python -m teveration --variant t2i-fast t2i "..."`, or `Teveration(variant="t2i-fast")` in Python. A file you already
  have goes to `--model`, with Python or with the executable.
- **Faster on a GPU with room to spare?** `--fast` (or `Teveration(fast=True)`) turns on the fast mode with any file; the
  `-fast` files have it on by default.
- **A picture server?** `serve` speaks the OpenAI images API on `http://127.0.0.1:8188`, so Open WebUI and similar front
  ends can use it. Ollama and LM Studio cannot run this model: they are text-chat programs.

More ways to run it (diffusers, transformers, ComfyUI, C) are under [Use it](#use-it).

## Numbers

Measured with [`benchmarks/run.py`](benchmarks/run.py) on an RTX 4070, from the released files (32 text-to-image requests, 8 image-to-image requests (6 tasks) and 4 rooms). Full
tables: [`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md). Both Teveration columns were measured with the
Teveration 2 engine on the same requests, so Teveration 1's numbers here differ a little from those in its own README.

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

`Teveration-2-t2i.gguf` gives the same text-to-image output as `Teveration-2.gguf`, bit for bit, so its text-to-image
numbers are the full file's.

How to read this:

- The pictures match their prompts as well as Teveration 1's do (CLIP text score 0.3206 against 0.3223).
- Teveration 2's pictures are closer to the original's than Teveration 1's: higher similarity, a better worst case
  (0.914 against 0.894) and a lower KL to the original's code distribution (0.362 against 0.555). The same holds for
  image-to-image and for all three dense maps.
- The decoder alone is further from the original than Teveration 1's (33.0 dB against 42.8 dB PSNR; CLIP image
  similarity 0.998, worst case 0.993). End to end the pictures still match the original better, as the rows above show.
- Similarity is the CLIP image similarity between the two models' pictures for the same request. This is a fidelity
  check against the original on a small set. The public benchmarks are in [Standard benchmarks](#standard-benchmarks).
- Repeatability: 40 identical runs on CUDA gave 0 differing results and 0 NaN.

### Prompts in other languages

CLIP text score of the same prompts written in six languages:

| | English | Chinese | Japanese | Korean | Russian | Arabic |
|---|---|---|---|---|---|---|
| Teveration 1 balanced | 0.295 | 0.262 | 0.178 | 0.137 | 0.141 | 0.106 |
| **Teveration 2** | 0.292 | 0.256 | 0.181 | 0.102 | 0.152 | 0.052 |

English, Chinese, Japanese and Russian are on par with Teveration 1. Korean and Arabic got weaker (see [Limits](#limits)).

### The four files: speed and memory

| | Load | GPU memory in use | Text-to-image, one picture | Image-to-image | Dense prediction (three maps) |
|---|---|---|---|---|---|
| Teveration 1 balanced (2.79 GB) | 3.4 s | 3.7 GB | 0.208 s | 0.343 s | 1.16 s |
| `Teveration-2.gguf` | 3.3 s | 2.8 GB | 0.202 s | 0.323 s | 1.10 s |
| `Teveration-2-t2i.gguf` | 2.3 s | 2.1 GB | 0.200 s | - | - |
| `Teveration-2-fast.gguf` | 3.5 s | 10.8 GB | 0.084 s | 0.181 s | 0.86 s |
| `Teveration-2-t2i-fast.gguf` | 3.1 s | 9.5 GB | 0.085 s | - | - |

Why four files and not two: here, speed costs GPU memory. The small files keep the weights packed on the GPU and unpack each matrix for every product. The fast files keep unpacked 16-bit copies of the weights on the GPU with the adapter added into them, so a layer's matrix is one product instead of three and nothing is unpacked; the packed originals stay in host memory, which the GPU reads once, to make the copies. The prompt and the 128 decision tokens go through the backbone in one pass instead of two, and the decoder and the CLIP text tower use fused attention. That is 11.9 pictures per second for separate prompts (0.084 s each, 90% within 0.089 s), in 10.8 GB of GPU memory with every feature in use and 9.5 GB for text-to-image only: a 12 GB card holds all of it. The arithmetic is rounded differently, so a seed gives another picture than with the small files, from the same distribution: KL to the original's codes 0.361 (small files 0.362), GenEval 0.715 (0.722), HPSv2.1 27.81 (27.80). Repeat runs give the same bits. The fast mode needs the GPU memory in the table free when the model loads; on a card with less room it caches what fits and the rest runs as in the small files. The other way to go faster, the tensor-core kernels that read packed weights directly, changes results from run to run (and gave NaN normals in Teveration 1's dense maps), so no file uses it.

### Image-to-image

![Image-to-image: input, original, Teveration 1, Teveration 2](benchmarks/results/i2i.jpg)

### Dense prediction

![Segmentation, depth and surface normals: original, Teveration 1, Teveration 2](benchmarks/results/dense.jpg)

### Text-to-image only file

![Text-to-image, Teveration-2-t2i.gguf](benchmarks/results/t2i_only.jpg)

Pictures from `Teveration-2-t2i.gguf`. They are bit-identical to the full file's for the same request.

## Standard benchmarks

<!-- standard-benchmarks:begin -->
Measured on one RTX 4070 with [`benchmarks/standard.py`](benchmarks/standard.py). Teveration and the original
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
Full protocol, per-task scores and request-by-request differences: [STANDARD.md](benchmarks/results/standard/STANDARD.md).

![geneval benchmark pictures, one row per model](benchmarks/results/standard/standard_geneval.jpg)

![hps benchmark pictures, one row per model](benchmarks/results/standard/standard_hps.jpg)

Rows from the top: original, Teveration 1 balanced, Teveration 1 high, Teveration 2. Columns are requests spread evenly over the benchmark, not chosen.
<!-- standard-benchmarks:end -->

## Where it runs

| | Status |
|---|---|
| NVIDIA GPUs (CUDA 12), Windows and Linux | measured here on an RTX 4070, every feature |
| CPU only, Windows, Linux, macOS | built for all three; about 11 s per picture |
| AMD and Intel GPUs (Vulkan), Windows and Linux | built in CI; the Vulkan code path runs the self-test in CI on a software driver. **Not yet run on an AMD card**: reports welcome |
| Apple Silicon (Metal) | self-test passes in CI on a virtual Metal GPU; not yet run on a real Mac |
| Python, `diffusers`, `transformers`, ComfyUI, HTTP (OpenAI images API) | same interfaces as Teveration 1, see [Use it](#use-it) |
| Ollama, LM Studio | **no.** They are text-chat runtimes: they cannot return a picture from any model, and they cannot load the ternary tensor type. Point their front ends, or Open WebUI, at `teveration serve` instead |
| Stock llama.cpp | no: the backbone uses PrismML's ternary tensor type. The engine here is built on PrismML's fork |

## Use it

The model does not run in PyTorch. It runs in the Teveration engine (C++, in [`cpp/`](cpp)), which keeps the weights
packed in memory. Every route below drives the same engine, and each one downloads the model file (1.83 GB) and the
engine build for the machine on first use. The interfaces are the same as Teveration 1's; only the file names changed.

### Python

```bash
pip install git+https://github.com/DmitrofNETDev/Teveration-2
```

The object below keeps the model on the GPU until `tev.close()` or the end of the program.

```python
from teveration import Teveration

tev = Teveration()                    # device="auto" | "cuda" | "vulkan" | "cpu"
images = tev.text_to_image(["An oil painting of sunflowers in a blue ceramic vase."], seed=0)   # uint8 [B, 512, 512, 3]
images = tev.image_to_image(pictures, "colorize", seed=0)     # tasks: hed, depth, colorize, anime, ghibli, watercolor
maps = tev.dense_predict(pictures)                            # {"seg", "depth", "normal"}
```

```bash
python -m teveration t2i "A lighthouse on a rocky cliff under a stormy sky." "Two cats sitting on a green sofa." --seed 0
python -m teveration i2i depth assets/inputs/depth_pancakes.png --caption "A stack of fluffy pancakes with blueberries."
python -m teveration i2i colorize assets/inputs/gray_burger.jpg
python -m teveration dense assets/inputs/room_1.png
```

<img src="assets/sample_lighthouse.png" width="256"> <img src="assets/sample_cats.png" width="256">

Only NumPy and Pillow are needed. No PyTorch.

### diffusers

```python
from diffusers import DiffusionPipeline

pipe = DiffusionPipeline.from_pretrained("DmitrofNET/Teveration-2", custom_pipeline="DmitrofNET/Teveration-2", trust_remote_code=True)
image = pipe("A lighthouse on a rocky cliff under a stormy sky.", seed=0).images[0]
image = pipe(image=photo, task="ghibli").images[0]
```

### transformers

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("DmitrofNET/Teveration-2", trust_remote_code=True)
images = model.text_to_image(["A lighthouse on a rocky cliff under a stormy sky."], seed=0)
```

Both wrappers hold no PyTorch weights; they pass arrays to the engine.

### ComfyUI

Four nodes (loader, text to image, image to image, dense prediction). Install and example workflow:
[`comfyui/`](comfyui).

### Command line and server, without Python

Download the engine archive for your machine from the
[release](https://github.com/DmitrofNETDev/Teveration-2/releases) and one model file from
[Hugging Face](https://huggingface.co/DmitrofNET/Teveration-2): `Teveration-2.gguf` (1.83 GB),
`Teveration-2-t2i.gguf` (1.61 GB), `Teveration-2-fast.gguf` (1.83 GB) or `Teveration-2-t2i-fast.gguf`
(1.61 GB).

```bash
teveration t2i --model Teveration-2.gguf --prompt "A lighthouse on a rocky cliff under a stormy sky." --seed 0
teveration i2i --model Teveration-2.gguf --task ghibli --source photo.jpg
teveration dense --model Teveration-2.gguf --image room.png
teveration serve --model Teveration-2.gguf --port 8188
```

The engine reads the file in place: every loader takes its own part of the one file and puts it on the GPU, nothing is
unpacked or copied.

`teveration serve` speaks the OpenAI images API (`POST /v1/images/generations`, `/v1/images/edits`) and the
AUTOMATIC1111 `txt2img` call, so Open WebUI and other front ends can use it as their image backend. `--cpu` keeps it off
the GPU.

With a text-to-image-only file, `i2i`, `dense` and the edits call stop with a clear error that says the file
holds text-to-image only. Use `Teveration-2.gguf` for those tasks.

### From C or any other language

`libteveration` has a plain C interface, [`cpp/teveration.h`](cpp/teveration.h): load, text to image, image to
image, dense prediction.

## What is inside

The model is one GGUF file: `Teveration-2.gguf`, 1,828,939,744 bytes. Teveration 1 balanced was 2,786,772,032 bytes.
The engine reads every part of the file in place ([docs/FORMAT.md](docs/FORMAT.md)). Byte ledger (MB = 10^6 bytes):

| Part | Size | Content |
|---|---|---|
| Backbone | 918.2 MB | Qwen3.5-4B, a hybrid of Gated DeltaNet layers with full attention in every 4th layer. Ternary, quantized here into PrismML's `PTQ1_0` type (1.75 bits per weight) in a Hadamard-512 rotated basis. The token table is ternary in the same basis; the engine applies the inverse rotation after the row lookup. The vocabulary is culled to the tokens the tokenizer can still produce for the supported languages, with the template token ids remapped |
| Image network | 430.1 MB | image head (8 blocks, width 2048) in `Q2_0` (2.25 bits per weight) with GPTQ, its attention qkv in 4 bits; TA-TiTok decoder (ViT-L) in 4 bits with GPTQ; CLIP-L text tower in 4 bits with GPTQ; position tables and 1-D tensors in F16 |
| Adapter | 274.3 MB | the LoRA, rank 256, in `Q4_0` |
| Vision tower | 194.4 MB | Qwen's vision tower (mmproj) in `Q4_0`, the patch embedding kept at its own precision; only image-to-image and dense prediction need it |
| Header and tokenizer | 12.0 MB | |

`Teveration-2-t2i.gguf` leaves out the vision tower, the dense heads and the image conditioning of the decoder. Its
text-to-image output is bit-identical to the full file's. The fast files: the same weights with the engine's fast mode on (NVIDIA GPUs): 11.9 pictures per second, one prompt at a time, in 10.8 GB of GPU memory, so a 12 GB card holds them. Same quality; for a given seed the picture differs from the small files' (see [The four files](#the-four-files-speed-and-memory)).

One picture is one forward pass of the backbone: the prompt, then a block of 128 decision tokens that are decided
together, not one after another. The image head turns them into codes and the TA-TiTok decoder turns the codes into a
512 x 512 picture.

How it was made:

1. **Ternary backbone, quantized here.** Teveration 1 used PrismML's Ternary Bonsai 2 4B. Teveration 2 quantizes
   Qwen3.5-4B itself into the same `PTQ1_0` type, in a Hadamard-512 rotated basis, token table included.
2. **A smaller vocabulary.** Tokens the tokenizer can no longer produce for the supported languages are removed and the
   template token ids remapped.
3. **GPTQ for the image network.** The image head, the decoder and the CLIP text tower are rounded with second-order
   error compensation on calibration activations. The head's MLP goes to 2 bits (`Q2_0`).
4. **4-bit adapter and vision tower** (`Q4_0`), F16 position tables and 1-D tensors.
5. **Tried and rejected, with numbers.** Dropping any one of the 32 layers raised the text-to-image KL above Teveration
   1's 0.555 (best: layer 3, 0.61; the first layer: 4.58), so no layer was pruned. A 1-bit token table would save
   46.5 MB but gave a KL of 0.645. A 2-bit vision tower MLP cut dense agreement to 94.5% and raised the image-to-image KL
   to 2.32. A 2-bit decoder MLP gave 24.9 dB. A 2-bit CLIP MLP would save 16 MB at 31.4 dB, so CLIP stays at 4 bits.

The full analysis with every measurement is in [`research/t2/README.md`](research/t2/README.md) and [`build/t2/README.md`](build/t2/README.md), the files in
[`docs/FORMAT.md`](docs/FORMAT.md).

## Repository

| Path | |
|---|---|
| [`cpp/`](cpp) | the engine: backbone on llama.cpp (PrismML fork), image head, decoder, CLIP text tower and dense heads as ggml graphs, command line, HTTP server, C interface |
| [`teveration/`](teveration) | the Python binding and command line, the `diffusers` pipeline and the `transformers` model class |
| [`comfyui/`](comfyui) | the ComfyUI nodes and an example workflow |
| [`build/`](build) | rebuild every file from the public sources: download, ternary quantization, GPTQ, GGUF export, text-to-image-only and fast files, Hugging Face layout |
| [`benchmarks/`](benchmarks) | `run.py`, `system.py` and their results: tables, metrics, comparison sheets |
| [`tests/`](tests) | export tests, engine tests for every feature, the integration run (command line, server, Python, diffusers, transformers) and the ComfyUI run |
| [`research/`](research), [`docs/`](docs) | the scripts the analysis was done with; analysis, file format, roadmap |
| [`third_party/Jeveration`](third_party/Jeveration) | the original inference code, unmodified; the benchmark runs the original with it |

### Build the engine

```bash
git clone https://github.com/PrismML-Eng/llama.cpp
git -C llama.cpp checkout 43f31f400c66dd44ce52a044119db77c271fed06
cmake -S cpp -B build -DLLAMA_DIR=$PWD/llama.cpp -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON     # or -DGGML_VULKAN=ON, -DGGML_METAL=ON, or nothing for CPU
cmake --build build --target teveration teveration_shared
build/teveration selftest --model models --expect tests/selftest_codes.txt
```

CMake applies the changes in [`cpp/patches`](cpp/patches) to the llama.cpp checkout. CI
([`engine.yml`](.github/workflows/engine.yml)) builds all seven variants and attaches them to each release.

What changed in the engine since Teveration 1: quantized products on CUDA take the dequantize + cuBLAS route, because
the tensor-core kernels (MMQ) for these weights gave run-to-run differences; the fast mode keeps 16-bit copies of the
quantized weights on the GPU with the adapter added in, the packed originals in host memory the GPU reads directly, and
runs the prompt and the decision tokens in one pass ([`cpp/patches/0006` to `0010`](cpp/patches)); the CPU stages (input projection, sampling, final convolution) run on up to 8 threads; position tables are stored
in F16; and the loader accepts text-to-image-only files.

### Rebuild the model

The quantization pipeline, in order: download the public sources, quantize the backbone to ternary in the rotated basis,
cull the vocabulary, round the image network with GPTQ, export the full file, then derive the text-to-image-only and the
fast files.

```bash
python build/fastdl.py build/sources.txt --conns 16      # the public models into sources/
# then steps 1 to 8 of build/t2/README.md: ternary base and adapter, small matrices, vocabulary cull,
# image network by GPTQ, template ids, the text-to-image-only image file, packing
python build/gguf_set_kv.py Teveration-2.gguf Teveration-2-fast.gguf teveration.fast=true
python build/gguf_set_kv.py Teveration-2-t2i.gguf Teveration-2-t2i-fast.gguf teveration.fast=true
python build/hf_repo.py --gguf gguf --single . --out hf_repo                  # the Hugging Face folder
```

### Test and benchmark

```bash
pip install -e .[dev]
TEVERATION_MODEL=gguf TEVERATION_LIB=build/libteveration.so pytest          # 15 tests; the engine ones skip without the files
python tests/integrations_run.py --hf-repo hf_repo --exe build/teveration
python benchmarks/run.py --sources sources --model gguf                     # needs the original models too
```

## Limits

- **GPU memory is the file plus working memory**: 2.8 GB in all with every feature, 2.1 GB for
  `Teveration-2-t2i.gguf`. The weights are in GPU memory once, packed as in the file.
- **Korean and Arabic prompts got weaker.** CLIP text score 0.102 against Teveration 1's 0.137 for Korean, 0.052
  against 0.106 for Arabic. The cause is the culled vocabulary and the ternary token table. English, Chinese, Japanese
  and Russian are on par. Prompts work best in English, as with Jeveration itself.
- **HPSv2.1 is lower than Teveration 1's**: 27.80 against 27.91 (balanced) and 27.97 (high), request by request -0.12 with a standard error of 0.03. GenEval (0.722) and DPG-Bench (77.48) are level with Teveration 1.
- **The decoder alone is less exact than Teveration 1's**: 33.0 dB PSNR to the original's decoder, against 42.8 dB.
  The finished pictures still match the original better than Teveration 1's (see [Numbers](#numbers)).
- **The text-to-image-only files cannot do image-to-image or dense prediction.** They have no vision tower, no dense
  heads and no image conditioning in the decoder. Asking them for either stops with a clear error; use
  `Teveration-2.gguf` for those tasks.
- **The fast files need an NVIDIA GPU** with about 10.8 GB free (9.5 GB for text-to-image only); with less they cache what fits and run slower. For a given seed their pictures differ from the small files' (other rounding, same quality).
- **Repeat runs on CUDA**: 40 identical runs gave 0 differing results and 0 NaN. Quantized weights take the dequantize +
  cuBLAS route, because the faster tensor-core kernels gave run-to-run differences. Numbers:
  [`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).
- **Not the same pictures as the original.** Quality holds on the small benchmark, but outputs drift, and dense maps
  differ by a few percent. Public benchmark scores: [Standard benchmarks](#standard-benchmarks).
- **AMD, Intel and Apple GPUs are built but not measured on hardware.** See [Where it runs](#where-it-runs).
- Inherits the limits of Jeveration itself: 512 px output, 13 indoor classes for segmentation.

## License and credit

- Code: [Apache 2.0](LICENSE). Model files, figures and documentation: [CC BY 4.0](LICENSE-WEIGHTS.md).
- **Credit is required** when you use, redistribute or build on Teveration 2:
  `Teveration 2 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-2`. Keep [`NOTICE`](NOTICE) with every copy.
  For papers see [`CITATION.cff`](CITATION.cff).
- Built on [Jeveration](https://github.com/Carol-lyh/Jeveration) (The Jeveration Authors),
  [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Alibaba Cloud),
  [TA-TiTok](https://github.com/bytedance/1d-tokenizer) (Bytedance) and CLIP (OpenAI), all Apache 2.0, and on
  [llama.cpp](https://github.com/PrismML-Eng/llama.cpp) (MIT), PrismML's fork, whose ternary tensor type the backbone
  uses. [Teveration 1](https://github.com/DmitrofNETDev/Teveration-1), which this follows, was built on
  [Ternary Bonsai 2 4B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf) (created using Bonsai by Prism ML).
  Details: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Research that informed the work: [arXiv 2611.01909](https://arxiv.org/abs/2611.01909) on the layers of Qwen3.5's
  Gated DeltaNet hybrid, and Gromov et al., [arXiv 2403.17887](https://arxiv.org/abs/2403.17887), on removing layers.
  Both agree with the layer-pruning result above.
