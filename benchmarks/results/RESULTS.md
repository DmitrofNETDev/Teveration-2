# Benchmark results

Measured on NVIDIA GeForce RTX 4070 with `benchmarks/run.py`: 32 text-to-image requests, 8 image-to-image requests (6 tasks) and 4 rooms. Teveration runs in its engine from the released GGUF files; the original runs in PyTorch. Both Teveration rows were measured with the Teveration 2 engine on the same requests. Every number compares against the original model's own output for the same request, random state and sampling draw. This is a small-sample fidelity check, not GenEval, DPG or NYUv2 ground truth.

## Quality

| | Size | CLIP text score | T2I similarity to original (worst) | I2I similarity to original (worst) | Segmentation agreement | Depth difference | Normal difference |
|---|---|---|---|---|---|---|---|
| Jeveration (original) | 19.08 GB | 0.3213 | 1.000 (1.000) | 1.000 (1.000) | 100.0% | 0.0% | 0.0 deg |
| Teveration 1 balanced | 2.79 GB | 0.3223 | 0.963 (0.894) | 0.967 (0.912) | 96.6% | 2.4% | 7.8 deg |
| Teveration 2 | 1.83 GB | 0.3206 | 0.964 (0.914) | 0.975 (0.955) | 97.3% | 2.0% | 4.6 deg |
| Teveration 2, text-to-image only | 1.61 GB | 0.3206 | 0.964 (0.914) | - | - | - | - |

The text-to-image-only file gives the same output as the full file, bit for bit, so its text-to-image numbers are the full file's. The fast files round differently, so their pictures for a given seed differ from the small files'; on this set: CLIP text score 0.3197, similarity 0.963 (0.886), KL 0.361, image-to-image KL 1.447, dense maps as the small files' (97.3% / 2.0% / 4.6 deg).

Code-level and decoder detail:

| | T2I code KL | I2I code KL | Decoder alone, PSNR to original | Decoder alone, similarity (worst) |
|---|---|---|---|---|
| Jeveration (original) | 0.000 | 0.000 | - | - |
| Teveration 1 balanced | 0.555 | 2.010 | 42.8 dB | - |
| Teveration 2 | 0.362 | 1.447 | 33.0 dB | 0.998 (0.993) |

"Decoder alone" decodes the original's codes with Teveration's decoder and compares the picture with the original decoder's. Teveration 2's decoder is further from the original than Teveration 1's, but its finished pictures are closer (lower code KL, higher similarity).

## Prompts in other languages

CLIP text score of the same prompts written in six languages.

| | English | Chinese | Japanese | Korean | Russian | Arabic |
|---|---|---|---|---|---|---|
| Teveration 1 balanced | 0.295 | 0.262 | 0.178 | 0.137 | 0.141 | 0.106 |
| Teveration 2 | 0.292 | 0.256 | 0.181 | 0.102 | 0.152 | 0.052 |

Korean and Arabic are weaker in Teveration 2 (culled vocabulary, ternary token table). The other four are on par.

## Repeatability

| | Runs | Differing results | NaN |
|---|---|---|---|
| Teveration 2, one request repeated, CUDA | 40 | 0 | 0 |

Quantized products on CUDA take the dequantize + cuBLAS route; the tensor-core kernels (MMQ) for these weights gave run-to-run differences.

## Speed and memory

| | Load | GPU memory in use | Text-to-image, one picture | Image-to-image | Dense prediction (three maps) |
|---|---|---|---|---|---|
| Teveration 1 balanced (2.79 GB) | 3.4 s | 3.7 GB | 0.208 s | 0.343 s | 1.16 s |
| `Teveration-2.gguf` | 3.3 s | 2.8 GB | 0.202 s | 0.323 s | 1.10 s |
| `Teveration-2-t2i.gguf` | 2.3 s | 2.1 GB | 0.200 s | - | - |
| `Teveration-2-fast.gguf` | 3.5 s | 10.8 GB | 0.084 s | 0.181 s | 0.86 s |
| `Teveration-2-t2i-fast.gguf` | 3.1 s | 9.5 GB | 0.085 s | - | - |

One 512 x 512 picture each, the full picture (backbone, head and decoder), on an RTX 4070 with nothing else running. Dense prediction is three backbone passes (segmentation, depth, normals). GPU memory is the peak in use by the process. CPU only: about 11 s per picture and 2.6 GB of RAM.

Why four files and not two: here, speed costs GPU memory. The small files keep the weights packed on the GPU and unpack each matrix for every product. The fast files keep unpacked 16-bit copies of the weights on the GPU with the adapter added into them, so a layer's matrix is one product instead of three and nothing is unpacked; the packed originals stay in host memory, which the GPU reads once, to make the copies. The prompt and the 128 decision tokens go through the backbone in one pass instead of two, and the decoder and the CLIP text tower use fused attention. That is 11.9 pictures per second for separate prompts (0.084 s each, 90% within 0.089 s), in 10.8 GB of GPU memory with every feature in use and 9.5 GB for text-to-image only: a 12 GB card holds all of it. The arithmetic is rounded differently, so a seed gives another picture than with the small files, from the same distribution: KL to the original's codes 0.361 (small files 0.362), GenEval 0.715 (0.722), HPSv2.1 27.81 (27.80). Repeat runs give the same bits. The fast mode needs the GPU memory in the table free when the model loads; on a card with less room it caches what fits and the rest runs as in the small files. The other way to go faster, the tensor-core kernels that read packed weights directly, changes results from run to run (and gave NaN normals in Teveration 1's dense maps), so no file uses it.

## Size

| Original stack | GB | | Teveration 2 part | MB |
|---|---|---|---|---|
| Qwen3.5-4B | 9.32 | | backbone, ternary `PTQ1_0` | 918.2 |
| jeveration.pt | 4.01 | | image network: head `Q2_0` + GPTQ, decoder and CLIP text tower 4-bit GPTQ | 430.1 |
| decoder512.pt | 1.22 | | adapter, LoRA rank 256, `Q4_0` | 274.3 |
| source_decoder512.pt | 1.25 | | vision tower, `Q4_0` | 194.4 |
| CLIP ViT-L/14-336 | 1.71 | | header and tokenizer | 12.0 |
| TA-TiTok VQ-128 | 1.56 | | | |
| **total** | **19.08** | | **Teveration-2.gguf** (1,828,939,744 bytes) | **1,828.9** |

Teveration 1 balanced was 2,786,772,032 bytes. Teveration 2 is 34% smaller (958 MB less). The parts are rounded to 0.1 MB.
