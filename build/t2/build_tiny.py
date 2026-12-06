"""Teveration tiny: requantize a Teveration GGUF part (image or mmproj) with error-minimising scales, no training.

    python build_tiny.py image  --src image-F32.gguf --ref image-Q4_0.gguf --out X.gguf --head TQ1_0 --decoder Q4_0 --clip Q2_0 --misc Q8_0 --ada F16
    python build_tiny.py mmproj --src mmproj-Q8_0.gguf --out X.gguf --vision Q4_0

The engine dequantizes the image part to float at load, so any ggml type with a CPU to_float works there.
Formats are standard ggml blocks; only the choice of scale differs from ggml's reference quantizer:
    Q4_0  32 values, (q - 8) d, q 0..15      scale searched over 27 candidates per block (least squared error)
    Q2_0  64 values, (q - 1) d, q 0..3       scale searched per block
    TQ1_0 256 values, {-1,0,1} d             threshold searched per block, d = least-squares scale
    Q8_0  ggml reference
Every packed tensor is decoded again with gguf-py and checked against what the search chose.
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf  # noqa: E402
from gguf import quants  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QT = gguf.GGMLQuantizationType
CHUNK = 1 << 22                                  # values per GPU chunk


def _chunks(r):
    step = max(1, CHUNK // r.shape[1])
    for i in range(0, r.shape[0], step):
        yield i, r[i:i + step].to(DEV)


def q4_0(w):
    r = w.reshape(-1, 32)
    out_q, out_d = torch.empty(r.shape, dtype=torch.uint8), torch.empty(r.shape[0], dtype=torch.float16)
    cands = torch.cat([torch.arange(-8.0, -5.39, 0.2), torch.arange(7.0, 5.39, -0.2)]).to(DEV)
    for i, x in _chunks(r):
        mx = x.gather(1, x.abs().argmax(1, keepdim=True))                  # signed extreme
        best_e, best_d = None, None
        for s in cands:
            d = (mx / s).half().float()
            inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
            q = (torch.round(x * inv) + 8).clamp(0, 15)
            e = ((q - 8) * d - x).pow(2).sum(1, keepdim=True)
            if best_e is None:
                best_e, best_d = e, d
            else:
                m = e < best_e
                best_e, best_d = torch.where(m, e, best_e), torch.where(m, d, best_d)
        inv = torch.where(best_d == 0, torch.zeros_like(best_d), 1 / best_d)
        q = (torch.round(x * inv) + 8).clamp(0, 15)
        out_q[i:i + len(x)] = q.to(torch.uint8).cpu()
        out_d[i:i + len(x)] = best_d.squeeze(1).half().cpu()
    qs = out_q[:, :16] | (out_q[:, 16:] << 4)
    raw = torch.cat([out_d.view(torch.uint8).reshape(-1, 2), qs], 1)
    rec = ((out_q.float() - 8) * out_d.float().unsqueeze(1))
    return raw.numpy(), rec


def q2_0(w):
    bs, ts = gguf.GGML_QUANT_SIZES[QT.Q2_0]
    assert ts == 2 + bs // 4, (bs, ts)
    r = w.reshape(-1, bs)
    out_q, out_d = torch.empty(r.shape, dtype=torch.uint8), torch.empty(r.shape[0], dtype=torch.float16)
    cands = torch.cat([torch.arange(2.2, 0.79, -0.1), torch.arange(-0.8, -1.81, -0.1)]).to(DEV)
    for i, x in _chunks(r):
        mx = x.gather(1, x.abs().argmax(1, keepdim=True))
        best_e, best_d = None, None
        for s in cands:
            d = (mx / s).half().float()
            inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
            q = (torch.round(x * inv) + 1).clamp(0, 3)
            e = ((q - 1) * d - x).pow(2).sum(1, keepdim=True)
            if best_e is None:
                best_e, best_d = e, d
            else:
                m = e < best_e
                best_e, best_d = torch.where(m, e, best_e), torch.where(m, d, best_d)
        inv = torch.where(best_d == 0, torch.zeros_like(best_d), 1 / best_d)
        q = (torch.round(x * inv) + 1).clamp(0, 3)
        out_q[i:i + len(x)] = q.to(torch.uint8).cpu()
        out_d[i:i + len(x)] = best_d.squeeze(1).half().cpu()
    q4 = out_q.reshape(-1, bs // 4, 4)
    qs = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    raw = torch.cat([out_d.view(torch.uint8).reshape(-1, 2), qs], 1)
    rec = (out_q.float() - 1) * out_d.float().unsqueeze(1)
    return raw.numpy(), rec


def tq1_0(w):
    r = w.reshape(-1, 256)
    rec = torch.empty(r.shape, dtype=torch.float32)
    cands = torch.arange(0.3, 1.31, 0.05).to(DEV)
    for i, x in _chunks(r):
        a = x.abs()
        m = a.mean(1, keepdim=True)
        best_e = best_v = None
        for c in cands:
            t = torch.sign(x) * (a > c * m)
            d = ((a * t.abs()).sum(1, keepdim=True) / t.abs().sum(1, keepdim=True).clamp_min(1)).half().float()
            v = t * d
            e = (v - x).pow(2).sum(1, keepdim=True)
            if best_e is None:
                best_e, best_v = e, v
            else:
                k = e < best_e
                best_e, best_v = torch.where(k, e, best_e), torch.where(k, v, best_v)
        rec[i:i + len(x)] = best_v.cpu()
    # every block is {-1, 0, 1} d with |d| its largest magnitude, so gguf-py's absmax packer stores it exactly
    raw = quants.quantize(rec.numpy(), QT.TQ1_0)
    return raw.reshape(r.shape[0], -1), rec


def q8_0(w):
    r = w.reshape(-1, 32)
    raw = quants.quantize(r.numpy(), QT.Q8_0)
    return raw, None


def q5_0(w):
    raw = quants.quantize(w.reshape(-1, 32).numpy(), QT.Q5_0)
    return raw, None


PACK = {"Q5_0": (q5_0, 32), "Q4_0": (q4_0, 32), "Q2_0": (q2_0, gguf.GGML_QUANT_SIZES[QT.Q2_0][0]), "TQ1_0": (tq1_0, 256), "Q8_0": (q8_0, 32)}


def quantize(w, qtype):
    """float32 torch tensor (any rank, last dim = row) -> (uint8 numpy shaped [..., bytes per row], relative error)"""
    fn, bs = PACK[qtype]
    if w.shape[-1] % bs:
        return None, None
    raw, rec = fn(w.float().contiguous())
    raw = np.ascontiguousarray(raw).reshape(*w.shape[:-1], -1)
    back = torch.from_numpy(quants.dequantize(raw, getattr(QT, qtype)).astype(np.float32)).reshape(w.shape)
    if rec is not None:
        bad = (back.reshape(-1) - rec.reshape(-1)).abs().max().item()
        assert bad < 1e-3 * (rec.abs().max().item() + 1e-12), f"{qtype}: packed tensor does not decode to the chosen values ({bad})"
    rel = ((back - w).pow(2).sum() / w.pow(2).sum().clamp_min(1e-20)).sqrt().item()
    return raw, rel


def copy_kv(reader, writer):
    for f in reader.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        vt = f.types[0]
        writer.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)


def as_float(t):
    a = np.asarray(t.data)
    if t.tensor_type in (QT.F32, QT.F16):
        return torch.from_numpy(a.astype(np.float32))
    return torch.from_numpy(quants.dequantize(a, t.tensor_type).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("image", "mmproj"))
    ap.add_argument("--src", required=True)
    ap.add_argument("--ref", help="image: the released Q4_0 file, it says which tensors are quantized")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", default="Q4_0")
    ap.add_argument("--decoder", default="Q8_0")
    ap.add_argument("--clip", default="Q4_0")
    ap.add_argument("--misc", default="Q8_0")
    ap.add_argument("--ada", default="F16")
    ap.add_argument("--vision", default="Q4_0")
    a = ap.parse_args()
    t0 = time.time()
    src = gguf.GGUFReader(a.src)
    arch = src.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(a.out, arch=arch)
    copy_kv(src, w)
    refty = {t.name: t.tensor_type.name for t in gguf.GGUFReader(a.ref).tensors} if a.ref else {}
    stats = {}
    for t in src.tensors:
        n = t.name
        want = None
        if a.what == "image":
            rt = refty.get(n, "F32")
            if rt == "Q4_0":
                want = a.head if n.startswith("head.") else a.clip
            elif rt == "Q8_0":
                want = a.decoder if n.startswith("decoder.") else a.misc
            elif rt == "F16":
                want = a.ada
        else:
            if t.tensor_type not in (QT.F32, QT.F16):
                want = a.vision
        x = as_float(t)
        grp = n.split(".")[0]
        if want in (None, "F32") or x.dim() < 2:
            if t.tensor_type == QT.F16 and want is None:
                w.add_tensor(n, np.asarray(t.data))
            else:
                w.add_tensor(n, x.numpy())
            ty = "F32" if (want in (None, "F32") and t.tensor_type != QT.F16) else t.tensor_type.name
        elif want == "F16":
            w.add_tensor(n, x.half().numpy())
            ty = "F16"
        else:
            raw, rel = quantize(x, want)
            if raw is None:                                   # row length does not fit the block: one step up
                fb = "Q8_0" if want != "Q8_0" else "F16"
                raw, rel = quantize(x, fb) if fb != "F16" else (None, None)
                if raw is None:
                    w.add_tensor(n, x.half().numpy())
                    ty = "F16"
                else:
                    w.add_tensor(n, raw, raw_dtype=getattr(QT, fb))
                    ty = fb
                print(f"  {n}: rows of {x.shape[-1]} do not fit {want}, stored as {ty}", flush=True)
            else:
                w.add_tensor(n, raw, raw_dtype=getattr(QT, want))
                ty = want
                s = stats.setdefault((grp, ty), [0, 0.0, 0])
                s[0] += x.numel()
                s[1] += rel * x.numel()
        s = stats.setdefault(("bytes", grp), [0, 0.0, 0])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    import os
    for (g, ty), (num, err, _) in sorted(stats.items()):
        if g != "bytes":
            print(f"  {g:10s} {ty:6s} {num / 1e6:8.1f}M values, relative error {err / num:.4f}")
    print(f"{a.out}  {os.path.getsize(a.out) / 1e9:.4f} GB  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
