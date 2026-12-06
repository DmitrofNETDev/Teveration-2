# Third-party notices

Teveration 2 is built from the works below. All are licensed under the Apache License, Version 2.0 (the text is in
`LICENSE`). What was changed is listed in `LICENSE-WEIGHTS.md`.

## Jeveration

- Paper: "Jeveration: System One Models Now Generate", https://arxiv.org/abs/2611.24738
- Code: https://github.com/Carol-lyh/Jeveration, commit `cf74be36efe522bdf49adc3326fe233190731812`. Its inference package
  is included unmodified in `third_party/Jeveration/` (the benchmark runs the original model with it), with its own `LICENSE`, `NOTICE` and
  `THIRD_PARTY_NOTICES.md` (which cover the TA-TiTok file it vendors).
- Weights: https://huggingface.co/linlinlinlinsdada/Jeveration (`jeveration.pt`, `source_decoder512.pt`), license
  apache-2.0. Copyright 2026 The Jeveration Authors.
- The example inputs in `assets/inputs/` are from the `examples/` folder of the Jeveration repository.

Upstream NOTICE:

> Jeveration
> Copyright 2026 The Jeveration Authors
>
> This product includes software developed by Bytedance Ltd. and/or its affiliates (TA-TiTok,
> https://github.com/bytedance/1d-tokenizer), licensed under the Apache License, Version 2.0.

## Qwen3.5-4B

- https://huggingface.co/Qwen/Qwen3.5-4B, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Copyright 2026 Alibaba Cloud.
- Used: the small full-precision tensors of the language model, and the full weights as the reference the low-rank
  path is fitted to.

## Ternary Bonsai 2 4B

- https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf and https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-mlx-2bit.
  Copyright 2026-present Prism ML, Inc.
- Used: the ternary matrices, their scales and sign patterns, the ternary token embedding and the tokenizer
  (`Ternary-Bonsai-2-4B-PTQ1_0.gguf`), and the vision tower (`Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf`).

Upstream NOTICE:

> This software is copyright 2026-present Prism ML, Inc. It is available under the Apache 2.0 license.
> If you publicly deploy or redistribute this software, we would appreciate attribution such as: "Created using Bonsai by
> Prism ML."
>
> This software is built from Qwen3.5-4B, Copyright 2026 Alibaba Cloud, which is available under the Apache 2.0 License:
> https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/LICENSE

Created using Bonsai by Prism ML.

## TA-TiTok (1d-tokenizer)

- https://github.com/bytedance/1d-tokenizer; tokenizer weights https://huggingface.co/turkeyju/tokenizer_tatitok_bl128_vq,
  revision `7650d466a955c754265d20e57513518a4e049f00`. Copyright 2024 Bytedance Ltd. and/or its affiliates.
- Used: the VQ-128 codebook. Jeveration's decoders are fine-tuned from this tokenizer's decoder.

## CLIP ViT-L/14-336

- https://huggingface.co/timm/vit_large_patch14_clip_336.openai, revision `81e38efc4637de5023b10e75a7f9bd1c6fa6b010`
  (OpenAI CLIP weights in open_clip format; model card license apache-2.0).
- Used: the text tower, as the text input of the decoder. The benchmark also uses the full model as a judge; it is not
  part of the released files.

## llama.cpp (PrismML fork)

- https://github.com/PrismML-Eng/llama.cpp, commit `43f31f400c66dd44ce52a044119db77c271fed06`, MIT license. Copyright (c)
  2023-2026 The ggml authors; the fork's additions (ternary tensor types, Hadamard-rotated weights, Qwen3.5) are by Prism ML.
- The engine in `cpp/` links it statically and applies the changes in `cpp/patches/`. The engine archives of a release
  therefore contain it, together with the libraries it vendors: cpp-httplib (MIT), nlohmann/json (MIT) and stb (MIT or
  public domain). Their license texts are in that repository.
- The CUDA archives for Windows come with NVIDIA's CUDA runtime libraries in a separate archive, redistributed under the
  NVIDIA CUDA Toolkit end user license agreement.

## Python packages

The binding needs NumPy and Pillow. The export scripts and the benchmark also use PyTorch, Transformers, Accelerate,
open_clip, OmegaConf, einops, safetensors and gguf. All are installed separately under their own licenses.
