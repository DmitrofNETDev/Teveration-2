# Building Teveration 2

These scripts made the four Teveration 2 files from the original Jeveration checkpoint and Qwen3.5-4B. They were run on
one RTX 4070 (12 GB) and 16 GB of RAM. Paths at the top of each script point at the machine they ran on (`D:/AI/jeveration`):
change them to yours. Each script's first lines document its arguments.

| Step | Script | What it does |
|---|---|---|
| 1 | `t2_build.py cov` | Input second moments of every adapted module of the reference model (text-to-image, image-to-image and dense prompts). |
| 2 | `t2_build.py fit` | Own ternary base: Qwen3.5-4B quantized to PTQ1_0 (1.75 bits per weight) by GPTQ in PrismML's Hadamard-rotated basis, fitted jointly with the rank-256 low-rank path (`t2lib.py`, `ptq1.py`). Writes the backbone and the Q4_0 adapter. |
| 3 | `bb_q8small.py`, `gguf_f16.py` | Small backbone matrices (`ssm_alpha`, `ssm_beta`) as Q8_0; float tables as F16. |
| 4 | `cull_vocab.py --drop hangul,arabic` | Removes the tokens that contain Hangul or Arabic characters (and their merges) from the vocabulary and renumbers the rest. Text without those scripts tokenizes exactly as before; Korean and Arabic fall back to shorter tokens. |
| 5 | `img_gptq.py cov`, `img_gptq.py write` | Image network and vision tower by GPTQ: head MLPs Q2_0 (attention qkv Q4_0), decoder and CLIP text tower Q4_0, position tables and 1-D tensors F16; vision tower Q4_0. |
| 6 | `remap_img.py` | Rewrites the prompt-template token ids in the image file for the culled vocabulary. |
| 7 | `gguf_strip.py` | The text-to-image-only image file: without `dense_q_vis`, `dense_heads`, `gen.dense_queries`, `decoder.cond_in`, `decoder.cond_gates`, `decoder.cond_task`. |
| 8 | `mkpack.py`, `final_pack.py` | The four parts into one GGUF (`build/gguf_single.py`): `Teveration-2.gguf`; without the vision tower: `Teveration-2-t2i.gguf`. |
| 9 | `build/gguf_set_kv.py IN OUT teveration.fast=true` | The fast files: the same file with one metadata entry that turns on the engine's resident 16-bit weight copies. |

`ledger.py` lists every tensor of a file with its bytes and bits per weight. `build_tiny.py` holds the error-minimising
quantizers (Q2_0, Q4_0, Q5_0) that the image scripts call.

Experiments that were tried and not used are in `research/t2/` with their numbers in the README (layer removal, a 1-bit
token table, 2-bit vision and decoder MLPs, quantization-aware training of the head and the decoder).
