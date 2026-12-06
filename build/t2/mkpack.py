"""python mkpack.py NAME --backbone F --image F --adapter F --mmproj F  -> work/t2/packs/NAME with the engine's part names (hard links)"""
import argparse, os
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--backbone", default="D:/AI/jeveration/work/gguf-v1/Teveration-1-backbone-PTQ1_0.gguf")
ap.add_argument("--image", default="D:/AI/jeveration/work/gguf-v1/Teveration-1-image-Q4_0.gguf")
ap.add_argument("--adapter", default="D:/AI/jeveration/work/gguf-v1/Teveration-1-adapter-Q6_mix.gguf")
ap.add_argument("--mmproj", default="D:/AI/jeveration/work/gguf-v1/Teveration-1-mmproj-Q8_0.gguf")
a = ap.parse_args()
d = "D:/AI/jeveration/work/t2/packs/" + a.name
os.makedirs(d, exist_ok=True)
names = {"backbone": "Teveration-1-backbone-PTQ1_0.gguf", "image": "Teveration-1-image-Q4_0.gguf", "adapter": "Teveration-1-adapter-Q6_mix.gguf", "mmproj": "Teveration-1-mmproj-Q8_0.gguf"}
tot = 0
for k, n in names.items():
    p = os.path.join(d, n)
    if os.path.exists(p):
        os.remove(p)
    os.link(getattr(a, k), p)
    tot += os.path.getsize(p)
    print(f"{k:9s} {os.path.getsize(p) / 1e9:.4f} GB  {getattr(a, k)}")
print(f"{d}  total {tot / 1e9:.4f} GB")
