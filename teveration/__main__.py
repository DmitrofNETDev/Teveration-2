"""Command line of the Python package (the engine has its own, `teveration`, with the same tasks and a server).

    python -m teveration download [--variant full]        fetch the GGUF files and the engine for this machine
    python -m teveration info
    python -m teveration t2i "A lighthouse under a stormy sky." [more prompts] [--seed 0] [--out out]
    python -m teveration i2i colorize photo.jpg [--caption "..."] [--out out]      tasks: hed depth colorize anime ghibli watercolor
    python -m teveration dense room.png [--out out]                               segmentation, depth and surface normals
    python -m teveration serve [--port 8188]                                      OpenAI images API (runs the engine's server)
    python -m teveration webui [--port 7860]                                      a web page for every task; the model stays loaded

Common options: --model FILE (a Teveration-2*.gguf, or a folder with one), --device auto|cuda|vulkan|cpu, --variant full|t2i|fast|t2i-fast, --fast.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

from . import engine
from .engine import ADAPTERS, I2I_TASKS, Teveration

PALETTE = np.array([[230, 159, 0], [204, 121, 167], [240, 228, 186], [213, 94, 0], [166, 118, 82], [86, 180, 233], [0, 158, 115],
                    [240, 200, 60], [180, 70, 110], [120, 90, 200], [40, 40, 40], [200, 205, 215], [110, 200, 230]], dtype=np.float32)


def _save(images, out, stem):
    from PIL import Image
    os.makedirs(out, exist_ok=True)
    for i, im in enumerate(images):
        path = os.path.join(out, f"{stem}_{i:03d}.png")
        Image.fromarray(im).save(path)
        print(path)


def main():
    ap = argparse.ArgumentParser(prog="python -m teveration", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "vulkan", "cpu"))
    ap.add_argument("--variant", "--quality", dest="quality", default="full", choices=tuple(engine.SINGLE))
    ap.add_argument("--fast", action="store_true", help="16-bit weight copies on the GPU: faster, same pictures, more GPU memory")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    sub.add_parser("info")
    p = sub.add_parser("t2i")
    p.add_argument("prompt", nargs="+")
    p = sub.add_parser("i2i")
    p.add_argument("task", choices=I2I_TASKS)
    p.add_argument("source", nargs="+")
    p.add_argument("--caption", default="")
    p = sub.add_parser("dense")
    p.add_argument("image", nargs="+")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8188)
    p = sub.add_parser("webui")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    for name in ("t2i", "i2i", "dense"):
        sub.choices[name].add_argument("--seed", type=int, default=0)
        sub.choices[name].add_argument("--out", default="out")
    a = ap.parse_args()

    if a.cmd == "info":
        print(engine.info())
        return
    if a.cmd == "download":
        folder = engine.locate_model(a.model, True, a.quality)[0]
        lib = engine.find_library(a.device)
        print(f"model:  {folder}\nengine: {lib}")
        return
    if a.cmd == "serve":
        lib = engine.find_library(a.device)
        folder, quality = engine.locate_model(a.model, True, a.quality)
        if not engine.reads_single(lib):                 # an engine before 1.0.1 takes the four parts
            folder, quality = engine.resolve_model(folder, True, quality)
        exe = os.path.join(os.path.dirname(lib), "teveration.exe" if os.name == "nt" else "teveration")
        cmd = [exe, "serve", "--model", folder, "--variant", quality, "--host", a.host, "--port", str(a.port)] + (["--cpu"] if a.device == "cpu" else []) + (["--fast"] if a.fast else [])
        sys.exit(subprocess.call(cmd))
    if a.cmd == "webui":
        import time
        from . import webui
        webui.quiet((2,))                              # no engine messages; the only line printed is the page's address
        t0 = time.time()
        tev = Teveration(a.model, a.device, variant=a.quality, fast=a.fast or None)
        webui.serve(tev, a.host, a.port, time.time() - t0)
        return
    from PIL import Image
    tev = Teveration(a.model, a.device, vision=a.cmd != "t2i", variant=a.quality, fast=a.fast or None)
    if a.cmd == "t2i":
        _save(tev.text_to_image(a.prompt, seed=a.seed), a.out, "t2i")
    elif a.cmd == "i2i":
        for i, f in enumerate(a.source):
            _save(tev.image_to_image(Image.open(f), a.task, captions=a.caption, seed=a.seed + i), a.out, a.task + "_" + os.path.splitext(os.path.basename(f))[0])
    else:
        os.makedirs(a.out, exist_ok=True)
        for f in a.image:
            pic = np.asarray(Image.open(f).convert("RGB"))
            r = tev.dense_predict(pic)
            stem = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0])
            Image.fromarray((0.85 * PALETTE[r["seg"][0]] + 0.15 * pic).astype(np.uint8)).save(stem + "_seg.png")
            d = r["depth"][0]
            Image.fromarray((255 * (1 - (d - d.min()) / max(float(d.max() - d.min()), 1e-3))).astype(np.uint8)).save(stem + "_depth.png")
            Image.fromarray(((r["normal"][0] + 1) * 127.5).astype(np.uint8)).save(stem + "_normal.png")
            np.savez_compressed(stem + "_dense.npz", seg=r["seg"][0], depth=d, normal=r["normal"][0])
            print(stem + "_{seg,depth,normal}.png")


if __name__ == "__main__":
    main()
