# Standard benchmarks

Run by `benchmarks/standard.py` on one RTX 4070. Higher is better except depth abs. and normals.

| | GenEval | HPSv2.1 | DPG-Bench | NYUv2 mIoU | depth abs. (m) | depth delta1 | normals mean (deg) | edges to image, HED F1 | depth to image, delta1 | colorize, Canny F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Jeveration, as published in its paper | 0.740 | 28.06 | 78.24 | 67.7 | 0.267 | 0.898 | 24.2 | 0.880 | 0.802 | 0.937 |
| Jeveration (original), this harness | 0.733 | 28.05 | 77.76 | 67.6 | 0.267 | 0.898 | 24.2 | 0.758 | 0.769 | 0.749 |
| Teveration 1 balanced, this harness | 0.715 | 27.91 | 77.71 | 66.8 | 0.278 | 0.888 | 25.0 | 0.746 | 0.764 | 0.745 |
| Teveration 1 high, this harness | 0.721 | 27.97 | 77.85 | 67.0 | 0.275 | 0.890 | 24.9 | 0.750 | 0.755 | 0.746 |
| Teveration 2, this harness | 0.722 | 27.80 | 77.48 | 67.0 | 0.273 | 0.892 | 24.5 | 0.758 | 0.760 | 0.746 |

The Teveration 1 rows are from its release. Per-request scores of every row: `original_*.json`, `balanced_*.json` and `high_*.json` (Teveration 1), `t2_*.json` (Teveration 2).

## Protocol

- Random state and sampling draw of every picture are made from the request's number and shared by all models.
- GenEval: detector is facebook/mask2former-swin-small-coco-instance run through transformers with mmdet's instance post-processing (the official script uses mmdet's own retraining of the same network); thresholds, counting, colour and position rules are the official ones.
- HPSv2.1: HPS_v2.1_compressed.pt on the four HPDv2 benchmark styles, 800 prompts each, one picture per prompt; mean of the four.
- DPG-Bench: official questions and scoring rule with the mPLUG VQA model, four pictures per prompt.
- NYUv2: the 654 test pictures at 288 x 384 with 13 classes (the multi-task version of the set); mIoU from the confusion matrix of the whole set, depth and normals over valid pixels.
- Image-to-image: 341 COCO val2017 photos with their first caption. The condition (HED edges, Depth Anything V2 depth, grey picture) is computed from the photo; the output's structure is compared with the photo's. The paper's own held-out set and its paired style targets are not published, so its style PSNR is not measured.

## Against the original, request by request

- Teveration 1 balanced: geneval: mean difference -0.0190 (standard error 0.0072, n 2212); hps: mean difference -0.1382 (standard error 0.0315, n 3200); dpg: mean difference -0.0463 (standard error 0.3052, n 1065)
- Teveration 2: geneval: mean difference -0.0127 (standard error 0.0071, n 2212); hps: mean difference -0.2545 (standard error 0.0318, n 3200); dpg: mean difference -0.2730 (standard error 0.3165, n 1065)

Teveration 2 against Teveration 1, request by request:

- against balanced: geneval: mean difference +0.0063 (standard error 0.0068); hps: -0.1162 (0.0324); dpg: -0.2267 (0.3087)
- against high: geneval: +0.0000 (0.0066); hps: -0.1725 (0.0317); dpg: -0.3708 (0.2830)

![geneval](standard_geneval.jpg)

![hps](standard_hps.jpg)

![dpg](standard_dpg.jpg)

![i2i](standard_i2i.jpg)

Rows from the top: original, Teveration 1 balanced, Teveration 1 high, Teveration 2 (image-to-image: the input first). Columns are requests spread evenly over each benchmark, not chosen.
