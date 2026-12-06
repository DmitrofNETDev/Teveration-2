"""Score Teveration builds against a reference build on the same prompts and seeds (text-to-image).

    python eval_tiny.py --spec variants.json --out DIR

variants.json: [{"name": ..., "backbone": path, "adapter": path, "image": path, "ref": true?}, ...]; the first with "ref"
is the reference. Writes DIR/<name>/*.png, DIR/metrics.json, DIR/grid_1.jpg, DIR/grid_2.jpg and prints a table.
Metrics: CLIP ViT-L/14-336 text score (cosine picture-prompt), similarity to the reference picture (cosine of picture
embeddings), seconds per picture, GPU memory after load, file size.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "D:/Dev/Teveration-1")
from teveration import engine as E  # noqa: E402

PROMPTS = [
    "a red apple on a wooden table", "a photo of a cat sitting on a windowsill", "two dogs playing in the snow",
    "a lighthouse on a cliff at sunset", "a bowl of ramen with chopsticks, top view",
    "a blue car parked next to a yellow fire hydrant", "an astronaut riding a horse on the moon",
    "a cozy living room with a fireplace and a green sofa", "a portrait of an old fisherman, dramatic lighting",
    "a watercolor painting of a mountain lake", "three oranges and a banana on a white plate",
    "a futuristic city skyline at night with neon lights", "a hot air balloon over a field of sunflowers",
    "a stack of books next to a cup of coffee", "a small wooden boat on a calm misty river",
    "a giraffe standing next to a zebra in the savanna"]
SEEDS = (0, 1)


def gpu_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])


def generate(v, out):
    os.makedirs(out, exist_ok=True)
    folder = os.path.join(out, "_model")
    os.makedirs(folder, exist_ok=True)
    for key, name in (("backbone", E.GGUF["backbone"]), ("image", E.GGUF["image"]), ("adapter", E.ADAPTERS["small"])):
        dst = os.path.join(folder, name)
        if os.path.exists(dst):
            os.remove(dst)
        os.link(v[key], dst)
    size = sum(os.path.getsize(v[k]) for k in ("backbone", "adapter", "image"))
    base = gpu_mb()
    t0 = time.time()
    m = E.Teveration(folder, device="cuda", vision=False, quality="small")
    load = time.time() - t0
    m.text_to_image(PROMPTS[0], seed=123)                                    # warm-up
    pics, t = {}, time.time()
    for i, p in enumerate(PROMPTS):
        for s in SEEDS:
            img = m.text_to_image(p, seed=s)[0]
            pics[(i, s)] = img
    per = (time.time() - t) / len(pics)
    mem = gpu_mb() - base
    m.close()
    del m
    from PIL import Image
    for (i, s), img in pics.items():
        Image.fromarray(img).save(os.path.join(out, f"{i:02d}_{s}.png"))
    for f in os.listdir(folder):
        os.remove(os.path.join(folder, f))
    os.rmdir(folder)
    return pics, {"size_gb": size / 1e9, "load_s": load, "s_per_pic": per, "gpu_mb": mem}


def clip_model():
    sys.path.insert(0, "D:/Dev/Teveration-1/third_party/Jeveration")
    import open_clip
    m = open_clip.create_model("ViT-L-14-336", force_quick_gelu=True, pretrained="D:/AI/jeveration/models/clip/open_clip_model.safetensors")
    tok = open_clip.get_tokenizer("ViT-L-14-336")
    return m.cuda().eval().half(), tok


@torch.no_grad()
def embed_pics(clip, pics):
    keys = sorted(pics)
    x = torch.from_numpy(np.stack([pics[k] for k in keys])).cuda().permute(0, 3, 1, 2).float() / 255
    x = torch.nn.functional.interpolate(x, size=336, mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda").view(1, 3, 1, 1)
    out = []
    for i in range(0, len(x), 8):
        out.append(clip.encode_image(((x[i:i + 8] - mean) / std).half()).float())
    e = torch.cat(out)
    return keys, e / e.norm(dim=-1, keepdim=True)


def grid(rows, names, idx, path, size=224):
    from PIL import Image, ImageDraw
    lab = 150
    g = Image.new("RGB", (lab + size * len(idx), size * len(rows) + 28), "white")
    d = ImageDraw.Draw(g)
    for c, i in enumerate(idx):
        d.text((lab + c * size + 4, 6), PROMPTS[i][:34], fill="black")
    for r, (pics, name) in enumerate(zip(rows, names)):
        y = 28 + r * size
        for k, line in enumerate(name.split("\n")):
            d.text((6, y + 8 + 14 * k), line, fill="black")
        for c, i in enumerate(idx):
            g.paste(Image.fromarray(pics[(i, 0)]).resize((size, size), Image.LANCZOS), (lab + c * size, y))
    g.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    os.makedirs(a.out, exist_ok=True)
    res, all_pics = {}, {}
    for v in spec:
        t = time.time()
        pics, sysm = generate(v, os.path.join(a.out, v["name"]))
        all_pics[v["name"]], res[v["name"]] = pics, sysm
        print(f"{v['name']}: {len(pics)} pictures, {sysm['size_gb']:.3f} GB, load {sysm['load_s']:.1f} s, "
              f"{sysm['s_per_pic']:.3f} s/picture, GPU {sysm['gpu_mb']:.0f} MB  ({time.time() - t:.0f}s)", flush=True)
    clip, tok = clip_model()
    with torch.no_grad():
        te = clip.encode_text(tok(PROMPTS).cuda()).float()
        te = te / te.norm(dim=-1, keepdim=True)
    ref = next(v["name"] for v in spec if v.get("ref"))
    emb = {n: embed_pics(clip, p) for n, p in all_pics.items()}
    rk, re_ = emb[ref]
    for n, (keys, e) in emb.items():
        ts = torch.stack([e[j] @ te[k[0]] for j, k in enumerate(keys)])
        sim = (e * re_).sum(-1)
        res[n].update(clip_text=ts.mean().item(), sim_mean=sim.mean().item(), sim_min=sim.min().item(),
                      sim_p10=sim.kthvalue(max(1, len(sim) // 10)).values.item())
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(f"\n{'build':34s} {'GB':>6s} {'CLIPtext':>8s} {'sim':>6s} {'p10':>6s} {'worst':>6s} {'s/pic':>6s} {'GPU MB':>7s}")
    for n, r in res.items():
        print(f"{n:34s} {r['size_gb']:6.3f} {r['clip_text']:8.4f} {r['sim_mean']:6.3f} {r['sim_p10']:6.3f} {r['sim_min']:6.3f} {r['s_per_pic']:6.3f} {r['gpu_mb']:7.0f}")
    names = [f"{v['name']}\n{res[v['name']]['size_gb']:.2f} GB\nsim {res[v['name']]['sim_mean']:.3f}" for v in spec]
    rows = [all_pics[v["name"]] for v in spec]
    grid(rows, names, list(range(0, 8)), os.path.join(a.out, "grid_1.jpg"))
    grid(rows, names, list(range(8, 16)), os.path.join(a.out, "grid_2.jpg"))
    print("saved", a.out)


if __name__ == "__main__":
    main()
