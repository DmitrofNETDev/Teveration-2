
import sys, time, json, numpy as np
sys.path.insert(0, "D:/Dev/Teveration-1-t2")
from teveration import Teveration
from PIL import Image
full, t2i = sys.argv[1], sys.argv[2]
P = ["A red fox sitting in the snow.", "A bowl of ramen on a wooden table, top view.", "An old lighthouse on a cliff at sunset.",
     "A watercolor painting of a city street in the rain.", "A cat wearing a tiny knight helmet.", "Two cups of coffee and a croissant."]
def run(path):
    tev = Teveration(model=path, device="auto", quality="balanced")
    imgs = [np.asarray(tev.text_to_image([p], seed=7 + i)[0]) for i, p in enumerate(P)]
    return tev, imgs
t_full, a = run(full); t_full.close()
t_t2i, b = run(t2i)
same = [bool(np.array_equal(x, y)) for x, y in zip(a, b)]
res = {"t2i_identical": same}
src = np.asarray(Image.open("D:/Dev/Teveration-1/assets/inputs/hed_puppy.png").convert("RGB").resize((512, 512)))
for name, f in [("i2i", lambda: t_t2i.image_to_image([src], "hed", captions=["A puppy."], seed=1)), ("dense", lambda: t_t2i.dense_predict(src))]:
    try:
        f(); res[name] = "RAN (unexpected)"
    except Exception as e:
        res[name] = repr(e)[:200]
# still usable after the errors?
res["after_errors_identical"] = bool(np.array_equal(np.asarray(t_t2i.text_to_image([P[0]], seed=7)[0]), a[0]))
print(json.dumps(res))
