
import sys, re, collections, os
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
f = sys.argv[1]
rd = gguf.GGUFReader(f)
tot_t = sum(int(t.n_bytes) for t in rd.tensors)
size = os.path.getsize(f)
print(f"file {size} B = {size/1e6:.2f} MB; tensor data {tot_t/1e6:.2f} MB; header+kv+align {(size-tot_t)/1e6:.3f} MB")
part = collections.defaultdict(int)
grp = collections.defaultdict(lambda: [0, 0, collections.Counter()])
for t in rd.tensors:
    n = t.name
    p = n.split(".")[0] if n.split(".")[0] in ("img", "adp", "mmp") else "bb"
    part[p] += int(t.n_bytes)
    nn = n if p == "bb" else n[4:]
    k = re.sub(r"\.\d+\.", ".N.", nn); k = ".".join(k.split(".")[:3]) if k.count(".") > 2 else k
    g = grp[(p, k)]; g[0] += int(t.n_bytes); g[1] += int(t.n_elements); g[2][t.tensor_type.name] += int(t.n_bytes)
names = {"bb": "backbone", "adp": "adapter", "img": "image", "mmp": "vision (mmproj)"}
for p, b in sorted(part.items(), key=lambda x: -x[1]): print(f"  {names[p]:16s} {b/1e6:8.2f} MB  {100*b/size:5.1f}%")
print("top groups:")
for (p, k), (b, n, ty) in sorted(grp.items(), key=lambda x: -x[1][0])[:24]:
    print(f"  {b/1e6:8.2f} MB {8*b/n:5.2f} bpw  {names[p][:8]:8s} {k:42s} {'+'.join(sorted(ty))}")
