"""python cull_vocab.py BACKBONE IMAGE OUT_BACKBONE OUT_IMAGE --drop hangul,arabic
Drops the normal tokens that contain a character of the named scripts (and the merges that make them), keeps every merge
parent of a kept token (so text without those scripts tokenizes exactly as before), renumbers the vocabulary, slices
token_embd's rows byte for byte, and remaps every token id the files hold (bos/eos/pad, the image file's prompt templates)."""
import sys, os, argparse, collections
import numpy as np
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
ap = argparse.ArgumentParser()
ap.add_argument("backbone"); ap.add_argument("image"); ap.add_argument("out_backbone"); ap.add_argument("out_image")
ap.add_argument("--drop", default="hangul,arabic")
a = ap.parse_args()
DROP = set(a.drop.split(","))
bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}
def script(ch):
    o = ord(ch)
    if 0xac00 <= o < 0xd7b0 or 0x1100 <= o < 0x1200 or 0x3130 <= o < 0x3190 or 0xa960 <= o < 0xa980 or 0xd7b0 <= o < 0xd800: return "hangul"
    if 0x600 <= o < 0x700 or 0x750 <= o < 0x780 or 0x8a0 <= o < 0x900 or 0xfb50 <= o < 0xfe00 or 0xfe70 <= o < 0xff00: return "arabic"
    if 0x900 <= o < 0xe00: return "indic"
    if 0xe00 <= o < 0xe80: return "thai"
    if 0x590 <= o < 0x600: return "hebrew"
    return "keep"
rd = gguf.GGUFReader(a.backbone)
F = rd.fields
toks = [bytes(F["tokenizer.ggml.tokens"].parts[i]).decode("utf-8") for i in F["tokenizer.ggml.tokens"].data]
types = [int(F["tokenizer.ggml.token_type"].parts[i][0]) for i in F["tokenizer.ggml.token_type"].data]
merges = [bytes(F["tokenizer.ggml.merges"].parts[i]).decode("utf-8") for i in F["tokenizer.ggml.merges"].data]
idx = {t: i for i, t in enumerate(toks)}
drop = set()
for i, (t, ty) in enumerate(zip(toks, types)):
    if ty != 1: continue
    try: s = bytes(dec[c] for c in t).decode("utf-8")
    except Exception: continue                       # partial UTF-8 / byte tokens stay
    if any(script(c) in DROP for c in s): drop.add(i)
parent = {}
for m in merges:
    x, y = m.split(" ")
    parent[x + y] = (x, y)
# keep every merge parent of a kept token
stack = [t for i, t in enumerate(toks) if i not in drop]
while stack:
    t = stack.pop()
    if t in parent:
        for p in parent[t]:
            j = idx.get(p)
            if j is not None and j in drop:
                drop.discard(j); stack.append(p)
keep = [i for i in range(len(toks)) if i not in drop]
new = {o: k for k, o in enumerate(keep)}
km = [m for m in merges if idx.get(m.replace(" ", "", 1)) is not None and idx[m.replace(" ", "", 1)] in new and all(idx.get(p) in new for p in m.split(" "))]
print(f"tokens {len(toks)} -> {len(keep)} (dropped {len(drop)}), merges {len(merges)} -> {len(km)}", flush=True)
def remap(v):
    assert v in new, v
    return new[v]
wr = gguf.GGUFWriter(a.out_backbone, arch=F["general.architecture"].contents())
for f in F.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]
    if f.name == "tokenizer.ggml.tokens": wr.add_array(f.name, [toks[i] for i in keep]); continue
    if f.name == "tokenizer.ggml.token_type": wr.add_array(f.name, [types[i] for i in keep]); continue
    if f.name == "tokenizer.ggml.merges": wr.add_array(f.name, km); continue
    val = f.contents()
    if f.name.endswith("token_id"): val = remap(int(val)); print(" ", f.name, f.contents(), "->", val)
    wr.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
data = {}
for t in rd.tensors:
    if t.name == "token_embd.weight":
        raw = np.asarray(t.data)
        assert raw.shape[0] == len(toks), raw.shape
        data[t.name] = np.ascontiguousarray(raw[keep])
    else:
        data[t.name] = t.data
for t in rd.tensors:
    wr.add_tensor_info(t.name, data[t.name].shape, data[t.name].dtype, data[t.name].nbytes, t.tensor_type)
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
for t in rd.tensors: wr.write_tensor_data(data[t.name])
wr.close()
print(a.out_backbone, f"{os.path.getsize(a.out_backbone) / 1e6:.2f} MB (was {os.path.getsize(a.backbone) / 1e6:.2f})", flush=True)
ri = gguf.GGUFReader(a.image)
wi = gguf.GGUFWriter(a.out_image, arch=ri.fields["general.architecture"].contents())
for f in ri.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]; val = f.contents()
    if f.name in ("teveration.t2i.head", "teveration.t2i.tail", "teveration.src.head", "teveration.src.mid", "teveration.src.tail"):
        val = [remap(int(v)) for v in val]; print(" ", f.name, f.contents(), "->", val)
    wi.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
for t in ri.tensors:
    wi.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
wi.write_header_to_file(); wi.write_kv_data_to_file(); wi.write_ti_data_to_file()
for t in ri.tensors: wi.write_tensor_data(t.data)
wi.close()
print(a.out_image, f"{os.path.getsize(a.out_image) / 1e6:.2f} MB (was {os.path.getsize(a.image) / 1e6:.2f})", flush=True)
