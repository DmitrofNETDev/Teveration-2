# Two packs must give bit-identical results on everything except prompts in the culled scripts.
import sys, numpy as np, json
sys.path.insert(0, "D:/Dev/Teveration-1"); sys.path.insert(0, "D:/AI/jeveration/work/t2")
from teveration import Teveration
from PIL import Image
exec(open("D:/AI/jeveration/work/t2/mling.py", encoding="utf-8").read().split("model = sys.argv[1]")[0])   # P
room = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/room_1.png").convert("RGB"), dtype=np.uint8)
src = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/room_1.png").convert("RGB").resize((512, 512)), dtype=np.uint8)
def run(pack):
    tev = Teveration(model=pack, device="auto", quality="balanced")
    out = {}
    for lang in P:
        out["t2i_" + lang] = np.asarray(tev.text_to_image(P[lang], seed=3))
    out["i2i"] = np.asarray(tev.image_to_image([src], "hed", captions=["A cozy living room with a sofa."], seed=1))
    d = tev.dense_predict(room)
    for k in ("seg", "depth", "normal"):
        out["dense_" + k] = np.asarray(d[k])
    tev.close()
    return out
a, b = run(sys.argv[1]), run(sys.argv[2])
res = {k: ("IDENTICAL" if np.array_equal(a[k], b[k]) else f"differs (max {np.abs(a[k].astype(np.float64) - b[k].astype(np.float64)).max():.3g})") for k in a}
print(json.dumps(res, indent=0))
