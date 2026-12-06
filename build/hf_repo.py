"""Assemble the Hugging Face repository of Teveration 2 from this repository and a folder of GGUF files.

    python build/hf_repo.py --gguf gguf --out hf_repo

The result loads with diffusers and transformers without installing anything from GitHub (trust_remote_code):
the engine binding is copied in as `teveration_engine.py` and inlined into `pipeline.py`.
"""
import argparse
import json
import os
import re
import shutil

import torch
from safetensors.torch import save_file

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    return open(os.path.join(REPO, *parts), encoding="utf-8").read()


def write(path, text):
    open(path, "w", encoding="utf-8", newline="\n").write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", default=None, help="folder with the one-file models")
    ap.add_argument("--link", action="store_true", help="hard-link the GGUF files instead of copying them")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    # the repository carries the one-file models only (build/gguf_single.py): from --single, or "gguf-single" next to --gguf
    single = a.single or os.path.join(os.path.dirname(os.path.abspath(a.gguf)), "gguf-single")
    names = ("Teveration-2-small.gguf", "Teveration-2.gguf", "Teveration-2-high.gguf")
    src = single if all(os.path.exists(os.path.join(single, n)) for n in names) else None
    for f in sorted(os.listdir(a.out)):
        if f.endswith(".gguf"):
            os.remove(os.path.join(a.out, f))
    for f in (names if src else sorted(f for f in os.listdir(a.gguf) if f.endswith(".gguf"))):
        (os.link if a.link else shutil.copyfile)(os.path.join(src or a.gguf, f), os.path.join(a.out, f))
    engine = read("teveration", "engine.py")
    write(os.path.join(a.out, "teveration_engine.py"), engine)
    # transformers: config + a one-tensor checkpoint + the model class
    write(os.path.join(a.out, "modeling_teveration.py"), read("teveration", "hf", "modeling_teveration.py"))
    json.dump({"model_type": "teveration", "architectures": ["TeverationModel"], "engine_device": "auto", "quality": "full", "vision": True,
               "image_size": 512, "num_codes": 128, "codebook_size": 8192,
               "auto_map": {"AutoConfig": "modeling_teveration.TeverationConfig", "AutoModel": "modeling_teveration.TeverationModel"}},
              open(os.path.join(a.out, "config.json"), "w"), indent=2)
    save_file({"anchor": torch.zeros(1)}, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    # diffusers: model_index + one self-contained pipeline file
    pipe = read("teveration", "hf", "pipeline_teveration.py")
    body = engine.split('"""', 2)[2]                                   # the binding without its module docstring
    pipe = re.sub(r"# <engine>.*?# </engine>\n", lambda _: "# ---- the engine binding (teveration/engine.py of the GitHub repository) ----\n" + body + "\n", pipe, flags=re.S)
    write(os.path.join(a.out, "pipeline.py"), pipe)
    json.dump({"_class_name": "TeverationPipeline", "_diffusers_version": "0.30.0"}, open(os.path.join(a.out, "model_index.json"), "w"), indent=2)
    for f in ("LICENSE", "LICENSE-WEIGHTS.md", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(os.path.join(REPO, f), os.path.join(a.out, f))
    if os.path.exists(os.path.join(REPO, "MODEL_CARD.md")):
        shutil.copyfile(os.path.join(REPO, "MODEL_CARD.md"), os.path.join(a.out, "README.md"))
    img = os.path.join(REPO, "benchmarks", "results")
    shutil.copyfile(os.path.join(img, "RESULTS.md"), os.path.join(a.out, "BENCHMARKS.md"))
    shutil.copyfile(os.path.join(img, "metrics.json"), os.path.join(a.out, "benchmark_metrics.json"))
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    for f in sorted(os.listdir(img)):
        if f.endswith(".jpg"):
            shutil.copyfile(os.path.join(img, f), os.path.join(a.out, "images", f))
    std = os.path.join(img, "standard")                              # benchmarks/standard.py results, when they exist
    if os.path.isdir(std):
        for f in sorted(os.listdir(std)):
            if f == "STANDARD.md":
                shutil.copyfile(os.path.join(std, f), os.path.join(a.out, "STANDARD_BENCHMARKS.md"))
            elif f == "standard_metrics.json":
                shutil.copyfile(os.path.join(std, f), os.path.join(a.out, f))
            elif f.endswith(".jpg"):
                shutil.copyfile(os.path.join(std, f), os.path.join(a.out, "images", f))
    print("\n".join(f"{os.path.getsize(os.path.join(a.out, f)) / 1e6:9.1f} MB  {f}" for f in sorted(os.listdir(a.out)) if os.path.isfile(os.path.join(a.out, f))))


if __name__ == "__main__":
    main()
