"""python emb_q1.py BACKBONE OUT [--type Q1_0] : token_embd re-quantized from Qwen's full-precision embedding in the same
Hadamard-rotated basis (the graph applies the inverse after get_rows whatever the table's type)."""
import sys, os, argparse
import numpy as np, torch
sys.path.insert(0, "D:/AI/jeveration/tools")
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
from gguf import quants
import t2_build as B
from bonsai_np import BonsaiPack
import t2lib as T
ap = argparse.ArgumentParser(); ap.add_argument("bb"); ap.add_argument("out"); ap.add_argument("--type", default="Q1_0")
a = ap.parse_args()
QT = gguf.GGMLQuantizationType
qt = getattr(QT, a.type)
pack = BonsaiPack(B.BONSAI)
signs = torch.from_numpy(np.asarray(pack.st["language_model.model.embed_tokens.signs"], dtype=np.float32))
E = B.QwenWeights()["model.language_model.embed_tokens.weight"]
rows = []
err = []
for s in range(0, E.shape[0], 16384):
    e = torch.from_numpy(np.ascontiguousarray(E[s:s + 16384])).float()
    r = T.rot_in(e, signs).numpy().astype(np.float32)
    q = quants.quantize(r, qt)
    back = quants.dequantize(q, qt).reshape(r.shape)
    err.append(float(((back - r) ** 2).sum() / (r ** 2).sum()))
    rows.append(q)
raw = np.concatenate(rows)
print("rel err^2 mean", np.mean(err), "rows", raw.shape)
rd = gguf.GGUFReader(a.bb)
wr = gguf.GGUFWriter(a.out, arch=rd.fields["general.architecture"].contents())
for f in rd.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]
    wr.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
data = {}
for t in rd.tensors:
    if t.name == "token_embd.weight":
        assert raw.shape[0] == int(t.shape[1]), (raw.shape, t.shape)
        data[t.name] = (raw, qt)
    else:
        data[t.name] = (t.data, t.tensor_type)
for t in rd.tensors:
    d, ty = data[t.name]
    wr.add_tensor_info(t.name, d.shape, d.dtype, d.nbytes, ty)
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
for t in rd.tensors:
    wr.write_tensor_data(data[t.name][0])
wr.close()
print(a.out, f"{os.path.getsize(a.out)/1e9:.4f} GB (was {os.path.getsize(a.bb)/1e9:.4f})")
