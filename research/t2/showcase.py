"""showcase.py MODEL OUT.jpg : T2I, I2I and dense from one model file, one grid"""
import sys, numpy as np
sys.path.insert(0, "D:/Dev/Teveration-1")
from teveration import Teveration
from PIL import Image
A = "D:/Dev/Teveration-1/assets/inputs/"
tev = Teveration(model=sys.argv[1], device="auto", quality="balanced")
P = ["A red fox sitting in the snow.", "A bowl of ramen with a boiled egg.", "A lighthouse on a rocky coast at sunset.",
     "A yellow taxi on a rainy street at night.", "A watercolor painting of a cottage in a forest.", "A cat sleeping on a wooden chair."]
row1 = [np.asarray(x) for x in tev.text_to_image(P, seed=7)]
def src(n): return np.asarray(Image.open(A + n).convert("RGB").resize((512, 512)))
i2i = [("hed_puppy.png", "hed", "A puppy sitting on the grass."), ("depth_pancakes.png", "depth", "A stack of pancakes with berries."),
       ("gray_burger.jpg", "colorize", ""), ("photo_boathouse.jpg", "anime", "")]
row2 = []
for f, t, c in i2i:
    s = src(f); o = np.asarray(tev.image_to_image([s], t, captions=[c] if c else None, seed=1)[0])
    row2 += [s, o]
room = np.asarray(Image.open(A + "room_1.png").convert("RGB"))
d = tev.dense_predict(room)
tev.close()
def viz(x):
    x = np.asarray(x[0] if x.ndim == 4 or (x.ndim == 3 and x.shape[0] == 1) else x, dtype=np.float32)
    if x.ndim == 2:
        if x.dtype.kind in "iu" or np.allclose(x, x.round()):
            rng = np.random.default_rng(0); pal = rng.integers(40, 255, (256, 3)); return pal[x.astype(int) % 256].astype(np.uint8)
        x = (x - x.min()) / (np.ptp(x) + 1e-9); return (np.stack([x] * 3, -1) * 255).astype(np.uint8)
    return ((x * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
seg = d["seg"][0]; seg = viz(seg.astype(np.int64)) if seg.ndim == 2 else viz(seg)
dep = viz(np.asarray(d["depth"][0], dtype=np.float32)); nor = viz(np.asarray(d["normal"][0], dtype=np.float32))
row3 = [room, seg, dep, nor]
def tile(ims, h=256):
    out = [Image.fromarray(np.asarray(i, dtype=np.uint8)).resize((h * i.shape[1] // i.shape[0], h)) for i in ims]
    w = sum(o.width for o in out); g = Image.new("RGB", (w, h), "white"); x = 0
    for o in out: g.paste(o, (x, 0)); x += o.width
    return g
rows = [tile(row1), tile(row2), tile(row3)]
W = max(r.width for r in rows); G = Image.new("RGB", (W, sum(r.height for r in rows) + 16), "white"); y = 0
for r in rows: G.paste(r, (0, y)); y += r.height + 8
G.save(sys.argv[2], quality=88)
print("saved", sys.argv[2], G.size)
