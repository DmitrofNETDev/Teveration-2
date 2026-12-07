# Teveration 2 experiments

What was tried to make the files smaller, with the measurement that decided it. The quality bar: no number worse than
Teveration 1 balanced on the same benchmark (`research/t2/bench_t2.py`: 32 text-to-image requests, 8 image-to-image, 4
rooms, against the original model's outputs). Teveration 1 balanced there: text-to-image KL 0.555, image-to-image KL 2.010,
dense 96.6% / 2.4% / 7.8°.

| Idea | Bytes saved | Result | Kept |
|---|---|---|---|
| Own ternary base fitted jointly with the low-rank path (instead of a ready ternary checkpoint) | | text-to-image KL 0.362, image-to-image KL 1.447 | yes |
| Remove one of the 32 backbone layers (`drop_layers.py`, `layersweep.py`) | 33.7 MB per layer | every single layer raised text-to-image KL above 0.555: best layer 3 (0.61), first layer 4.58, layer 2 3.55 | no |
| Token table as Q1_0 (1 bit) instead of ternary (`emb_q1.py`) | 46.5 MB | KL 0.645, CLIP 0.3173, worst similarity 0.868 | no |
| Vision tower MLP (fc1) as Q2_0 | | dense 94.5% / 5.6% / 9.7°, image-to-image KL 2.32 | no |
| Decoder MLPs as Q2_0 after GPTQ | | decoder alone 24.9 dB (0.974) | no |
| CLIP text tower MLPs as Q2_0 | 16 MB | decoder alone 31.4 dB (0.996 / 0.988) against 33.0 dB | no |
| Image head MLPs as Q2_0 with GPTQ (qkv Q4_0) | | within the bar (see the README's numbers) | yes |
| Vocabulary without Hangul and Arabic tokens (`build/t2/cull_vocab.py`) | | identical tokenization for other text; Korean CLIP 0.137 -> 0.102, Arabic 0.106 -> 0.052 (`mling.py`) | yes |
| Quantization-aware training of the head and decoder (`qat_head.py`, `qat_dec.py`) | | not finished; GPTQ alone met the bar | no |

Engine experiments (RTX 4070):

| Idea | Result | Kept |
|---|---|---|
| MMQ tensor-core kernels for all quantized weights | about 30% faster, but repeated runs differ (2 of 20 text-to-image, 5 of 5 dense) and Teveration 1 saw NaN normals in 3 to 7 of 40 dense runs | no |
| MMQ with one CUDA block per output tile (no split-K fixup) | repeatable (0 of 20), but slower than cuBLAS (backbone 134 ms) | no |
| Several prompts in one backbone pass | no gain: 8 pictures in 2.5 s against 2.6 s one by one (the backbone is compute bound) | no |
| CPU stages (input projection, sampling, final convolution) on 8 threads | same bits, about 25 ms less per picture | yes |
| Resident 16-bit copies of the quantized weights on the GPU (patch 0006) | about 15% faster, same bits, 8 GB more GPU memory | yes, in the fast files |
| The adapter added into those copies (patch 0008) | one product per layer matrix instead of three; other rounding, KL 0.361 against 0.362 | yes, in the fast files |
| Packed originals in mapped host memory, read once to make the copies (patch 0009) | about 1.5 GB less GPU memory, same bits as with them on the GPU | yes, in the fast files |
| Prompt and decision tokens in one backbone pass (patch 0010) | about 15 ms less per picture; logits within 0.030 of the two-pass reference, like two passes | yes, in the fast files |
| Fused attention in the decoder and the CLIP text tower; decoder on its own GPU stream | 84 ms per picture for separate prompts (11.9 per second), 13 per second in batches | yes, in the fast files |

Prior work that pointed the layer experiment: arXiv 2611.01909 (redundancy of Qwen3.5's DeltaNet layers, except the first)
and Gromov et al., arXiv 2403.17887 (The Unreasonable Ineffectiveness of the Deeper Layers).
