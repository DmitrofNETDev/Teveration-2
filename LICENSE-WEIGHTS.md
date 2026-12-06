# License of the model files, figures and documentation

The Teveration 2 model files (the `Teveration-2-*.gguf` files), the figures in `assets/` and `benchmarks/results/`, and
the documentation are Copyright 2026 DmitrofNET and licensed under the
[Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/legalcode) (CC BY 4.0).

You may copy, redistribute, convert, quantize, fine-tune and build on them, also commercially, as long as you give
credit, link to the license and say what you changed. A sufficient credit line is:

> Teveration 2 by DmitrofNET, https://github.com/DmitrofNETDev/Teveration-2

In a paper, cite it as given in `CITATION.cff`.

## What the model files are derived from

The model files are a compressed derivative of the works below. Each is licensed under the Apache License, Version 2.0,
which permits derivative works under other terms provided its own conditions are met; this section and `NOTICE` are the
required statement of origin and of changes.

| Part (in each file) | Derived from | Change |
|---|---|---|
| Backbone: ternary matrices and token table | Qwen3.5-4B (Alibaba Cloud), with the Jeveration LoRA (The Jeveration Authors) as the target | quantized here to ternary (PrismML's PTQ1_0 type, 1.75 bits per weight) by GPTQ in PrismML's Hadamard-rotated basis, fitted jointly with the low-rank path; tokens that contain Hangul or Arabic characters removed from the vocabulary |
| Backbone: small tensors (norms, linear-attention state) | Qwen3.5-4B | reordered to the GGUF layout; two small matrices rounded to 8 bits |
| Adapter (low-rank path) | Jeveration LoRA, Qwen3.5-4B | re-fitted to the ternary base at rank 256, factors rounded to 4 bits by GPTQ |
| Image head and dense heads | Jeveration checkpoint `jeveration.pt` | head MLPs rounded to 2 bits, the rest to 4 bits (GPTQ); everything that depends only on the masked share folded into tables |
| Decoder | Jeveration `source_decoder512.pt` | rounded to 4 bits (GPTQ); position tables 16 bits |
| Text tower and codebook | CLIP ViT-L/14-336 text tower (OpenAI), TA-TiTok VQ-128 codebook (Bytedance) | text tower rounded to 4 bits (GPTQ), CLIP's vision tower removed, codebook 16 bits |
| Vision tower (`Teveration-2.gguf`, `Teveration-2-fast.gguf` only) | the Qwen3.5-4B vision tower | rounded to 4 bits |

The `-t2i` files leave out the vision tower, the dense heads and the decoder's image-conditioning layers. The `-fast`
files are the same as the others with one metadata entry added (`teveration.fast`).

The example inputs in `assets/inputs/` are from the Jeveration repository (Apache 2.0).

The source code of this repository is not covered by this file: it is licensed under the Apache License, Version 2.0
(`LICENSE`), with the attribution notice in `NOTICE`.
