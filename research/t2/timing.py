
import sys, time, json, numpy as np
sys.path.insert(0, "D:/Dev/Teveration-1-t2")
from teveration import Teveration
from PIL import Image
m = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
tev = Teveration(model=m, device="auto", quality="balanced")
P = ["A red fox sitting in the snow."]
for _ in range(3): tev.text_to_image(P, seed=1)
r = {}
ts = []
for _ in range(5):
    t = time.time(); tev.text_to_image(P, seed=1); ts.append(time.time() - t)
r["t2i_full"] = round(float(np.median(ts)), 3)
# repeatability: logits of the same request
ref = None; diff = 0; nan = 0
for i in range(reps):
    out = tev.text_to_image(P, seed=1, return_logits=True, decode=False)
    lg = out[-1] if isinstance(out, tuple) else out
    lg = np.asarray(lg, dtype=np.float32)
    nan += int((~np.isfinite(lg)).sum() > 0)
    if ref is None: ref = lg
    elif not np.array_equal(lg, ref): diff += 1
r["repeat_runs"] = reps; r["repeat_differ"] = diff; r["repeat_nan"] = nan
# dense repeatability (vision + dense path)
try:
    room = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/room_1.png").convert("RGB"))
    dref = None; dd = 0; ts = []
    for i in range(6):
        t = time.time(); d = tev.dense_predict(room); ts.append(time.time() - t)
        cur = np.concatenate([d["depth"][0].ravel(), d["normal"][0].ravel()])
        if dref is None: dref = cur
        elif not np.array_equal(cur, dref): dd += 1
    r["dense"] = round(float(np.median(ts)), 3); r["dense_differ"] = dd
except Exception as e:
    r["dense"] = repr(e)[:100]
print(json.dumps(r), flush=True)
