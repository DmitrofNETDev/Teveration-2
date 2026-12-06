import os, sys, argparse
sys.path.insert(0, "D:/Dev/Teveration-1-t2/build"); sys.path.insert(0, "D:/Dev/Teveration-1-t2")
from teveration import engine as E
import gguf_single
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("out")
a = ap.parse_args()
size, nt, nkv = gguf_single.pack(a.pack, "balanced", a.out)
print(f"{a.out}: {size / 1e9:.3f} GB, {nt} tensors, {nkv} kv")
