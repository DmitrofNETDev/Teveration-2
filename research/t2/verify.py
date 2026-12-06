
import sys, os, time, json, ctypes, numpy as np
sys.path.insert(0, "D:/Dev/Teveration-1-t2")
from teveration import Teveration
from PIL import Image
model, out, label = sys.argv[1], sys.argv[2], sys.argv[3]
vision = "t2i" not in os.path.basename(model)
cud = ctypes.CDLL(os.path.join(os.environ["CUDA_PATH"], "bin", "cudart64_12.dll"))
def free_mb():
    f, t = ctypes.c_size_t(), ctypes.c_size_t(); cud.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)); return f.value / 2**20
cud.cudaFree(0); f0 = free_mb()
t = time.time(); tev = Teveration(model=model, device="auto", quality="balanced"); load = time.time() - t
P = ["A red fox sitting in the snow.", "A bowl of ramen on a wooden table, top view.", "An old lighthouse on a cliff at sunset.",
     "A watercolor painting of a city street in the rain.", "A cat wearing a tiny knight helmet.", "Two cups of coffee and a croissant."]
r = {"label": label, "load_s": round(load, 2), "vram_load_mb": round(f0 - free_mb())}
res = {}
imgs = [tev.text_to_image([p], seed=7 + i)[0] for i, p in enumerate(P)]   # first run fills the cache in fast mode
imgs = np.stack([tev.text_to_image([p], seed=7 + i)[0] for i, p in enumerate(P)])
res["t2i"] = imgs
ts = []
for _ in range(10):
    s = time.time(); tev.text_to_image([P[0]], seed=1); ts.append(time.time() - s)
r["t2i_s"] = round(float(np.median(ts)), 4); r["t2i_per_s"] = round(1 / r["t2i_s"], 2)
if vision:
    src = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/hed_puppy.png").convert("RGB").resize((512, 512)))
    room = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/room_1.png").convert("RGB"))
    tev.image_to_image([src], "hed", captions=["A puppy."], seed=1)
    res["i2i"] = tev.image_to_image([src], "hed", captions=["A puppy."], seed=1)[0]
    ts = []
    for _ in range(5):
        s = time.time(); tev.image_to_image([src], "hed", captions=["A puppy."], seed=1); ts.append(time.time() - s)
    r["i2i_s"] = round(float(np.median(ts)), 4)
    d = tev.dense_predict(room)
    ts, bad = [], 0
    for _ in range(10):
        s = time.time(); d2 = tev.dense_predict(room); ts.append(time.time() - s)
        bad += int(not (np.isfinite(d2["depth"]).all() and np.isfinite(d2["normal"]).all()))
    res["depth"], res["normal"], res["seg"] = d["depth"], d["normal"], d["seg"]
    r["dense_s"] = round(float(np.median(ts)), 4); r["dense_nan_runs"] = bad
r["vram_peak_mb"] = round(f0 - free_mb())
np.savez_compressed(out, **res)
print(json.dumps(r), flush=True)
