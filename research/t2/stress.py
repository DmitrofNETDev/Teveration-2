
import os, sys, numpy as np, time
sys.path.insert(0, "D:/Dev/Teveration-1")
from teveration import Teveration
from PIL import Image
room = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/room_1.png").convert("RGB"), dtype=np.uint8)
N = int(sys.argv[1])
for pack in sys.argv[2:]:
    tev = Teveration(model=pack, device="auto", quality="balanced")
    ref, bad, t0 = None, [], time.time()
    for i in range(N):
        d = tev.dense_predict(room)
        nan = {k: int((~np.isfinite(d[k].astype(np.float32))).sum()) for k in ("depth", "normal")}
        cur = np.concatenate([d["seg"][0].ravel().astype(np.float32), d["depth"][0].ravel(), d["normal"][0].ravel()])
        if ref is None:
            ref = cur
        diff = float(np.nanmax(np.abs(cur - ref))) if np.isfinite(cur).any() else -1
        if any(nan.values()) or diff > 1e-3:
            bad.append((i, nan, round(diff, 4)))
    print(os.path.basename(pack), f"{N} runs, {len(bad)} differ/NaN: {bad[:6]}  ({time.time() - t0:.0f}s)", flush=True)
    tev.close()
