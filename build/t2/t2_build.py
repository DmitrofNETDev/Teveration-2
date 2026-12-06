"""Teveration 2 backbone + adapter build.

    python t2_build.py cov                 input second moments of every adapted module (reference model, T2I + I2I + dense)
    python t2_build.py fit [--ranks ...]   own ternary base (GPTQ in PrismML's rotated basis) + GPTQ-quantized low-rank factors
    python t2_build.py eval [--ranks ...]  every feature in PyTorch vs the reference, also Teveration 1 balanced as built
    python t2_build.py export --rank R     GGUF: backbone (PTQ1_0) + adapter (Q4_0 factors)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "D:/AI/jeveration/tools")
import t2lib as T  # noqa: E402
from jevlab import BONSAI, CKPT, KINDS, PROMPTS, QWEN, ROOT, QwenWeights  # noqa: E402

W = ROOT + "/work/t2"
COV, FIT = W + "/cov", W + "/fit"
NK, NVK, HV = 16, 2, 128
FU = FA = "Q4_0"
R_BASE = 256

SUBJ = ["a red fox", "an old fisherman", "a steam locomotive", "a bowl of fruit", "a medieval castle", "a hummingbird", "a city street",
        "a mountain lake", "a ballerina", "a vintage motorcycle", "a field of lavender", "a robot gardener", "a sleeping cat",
        "a wooden sailboat", "a desert canyon", "a plate of sushi", "two dogs on a porch", "a glass of orange juice next to a croissant",
        "a yellow taxi in the rain", "an astronaut floating in space", "a bookshelf full of old books", "a snowy owl",
        "three red balloons in a blue sky", "a bicycle leaning on a brick wall"]
STYLE = ["a detailed photograph of {} in soft morning light", "an oil painting of {}, thick brush strokes", "a watercolor of {} with bleeding edges",
         "{} at night under neon lights, cinematic", "a minimalist flat illustration of {}", "{} in heavy snow, wide shot"]
CAL = [(st.format(su) + ".") for su in SUBJ for st in STYLE]
CAL = [p[0].upper() + p[1:] for p in CAL]                      # 144 prompts, disjoint from the evaluation prompts


def v_tiled(n, hd):
    return torch.arange(n).reshape(NK, NVK, hd).permute(1, 0, 2).reshape(n)


def taps(layer):
    if hasattr(layer, "linear_attn"):
        return {"attn_in": (layer.linear_attn.in_proj_qkv, ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
                "attn_out": (layer.linear_attn.out_proj, ["linear_attn.out_proj"]),
                "mlp_in": (layer.mlp.gate_proj, ["mlp.gate_proj", "mlp.up_proj"]),
                "mlp_down": (layer.mlp.down_proj, ["mlp.down_proj"])}
    return {"attn_in": (layer.self_attn.q_proj, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
            "attn_out": (layer.self_attn.o_proj, ["self_attn.o_proj"]),
            "mlp_in": (layer.mlp.gate_proj, ["mlp.gate_proj", "mlp.up_proj"]),
            "mlp_down": (layer.mlp.down_proj, ["mlp.down_proj"])}


LINEAR = [L for L in range(32) if (L + 1) % 4 != 0]               # Qwen3.5-4B: every 4th layer is full attention


def kinds_of(L):
    if L in LINEAR:
        return {"attn_in": ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"], "attn_out": ["linear_attn.out_proj"],
                "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "mlp_down": ["mlp.down_proj"]}
    return {"attn_in": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "attn_out": ["self_attn.o_proj"],
            "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "mlp_down": ["mlp.down_proj"]}


# ---- covariances -------------------------------------------------------------------------------------------------------------
def run_cov(a):
    from jevlab import JevLab
    from jevfull import FullEval
    os.makedirs(COV, exist_ok=True)
    lab = JevLab(visual=True)
    m = lab.model
    head = m.head
    head.to("cpu")

    class ZeroHead(torch.nn.Module):
        def forward(self, hq, state, c):
            return (torch.zeros(hq.shape[0], hq.shape[1], m.code_head.in_features, device=hq.device),
                    torch.zeros(hq.shape[0], hq.shape[1], m.code_wide.in_features, device=hq.device))
    m.head = ZeroHead()
    torch.cuda.empty_cache()
    ev = FullEval(lab)
    lm = m.lm
    t0 = time.time()
    for g0 in range(0, 32, a.per_pass):
        group = list(range(g0, min(32, g0 + a.per_pass)))
        if all(os.path.exists(f"{COV}/{L}_mlp_down.pt") for L in group):
            continue
        cov, hooks = {}, []
        for L in group:
            for name, (mod, _) in taps(lm.layers[L]).items():
                def pre(mm, args, key=(L, name)):
                    with torch.autocast("cuda", enabled=False):
                        x = args[0].detach().float().reshape(-1, args[0].shape[-1])
                        c = cov.get(key)
                        if c is None:
                            cov[key] = [x.T @ x, x.shape[0]]
                        else:
                            c[0] += x.T @ x
                            c[1] += x.shape[0]
                hooks.append(mod.register_forward_pre_hook(pre))
        with torch.no_grad():
            for i, p in enumerate(CAL):
                lab.logits([p], [7000 + i], batch=1)
            for i in range(len(ev.sources)):
                ev.i2i_logits(i)
            for im in ev.rooms:
                ev.dense(im)
        for h in hooks:
            h.remove()
        for (L, name), (c, n) in cov.items():
            torch.save({"C": c.cpu(), "n": n}, f"{COV}/{L}_{name}.pt")
        del cov
        torch.cuda.empty_cache()
        print(f"layers {group} done  ({time.time() - t0:.0f}s)", flush=True)


# ---- fitting -----------------------------------------------------------------------------------------------------------------
class Src:
    def __init__(self, dev):
        from bonsai_np import BonsaiPack
        self.dev = dev
        self.qw = QwenWeights()
        self.ck = torch.load(CKPT, map_location="cpu", mmap=True, weights_only=True)["ema"]
        self.pack = BonsaiPack(BONSAI)

    def target(self, L, kind):
        wq = torch.from_numpy(np.ascontiguousarray(self.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(self.dev, torch.float32)
        A = self.ck[f"lm.layers.{L}.{kind}.lora_A"].to(self.dev, torch.float32)
        B = self.ck[f"lm.layers.{L}.{kind}.lora_B"].to(self.dev, torch.float32)
        return wq + B @ A

    def signs(self, L, kind):
        return torch.from_numpy(np.ascontiguousarray(self.pack.st[f"language_model.model.layers.{L}.{kind}.signs"]).astype(np.float32)).to(self.dev)


def load_cov(L, tap, dev):
    d = torch.load(f"{COV}/{L}_{tap}.pt")
    C = d["C"].to(dev).float()
    return C / C.diagonal().mean()


def run_fit(a):
    os.makedirs(FIT, exist_ok=True)
    dev = torch.device("cuda")
    src = Src(dev)
    ranks = [int(x) for x in a.ranks.split(",")]
    t0, log = time.time(), []
    for L in range(32):
        for tap, kinds in kinds_of(L).items():
            C = None
            for kind in kinds:
                stem = f"{FIT}/{L}.{kind}"
                if all(os.path.exists(f"{stem}.r{r}.pt") for r in ranks) and os.path.exists(stem + ".base.pt"):
                    continue
                if C is None:
                    C = load_cov(L, tap, dev)
                    Csq = T.sqrtm_psd(C)
                t1 = time.time()
                Tw = src.target(L, kind)
                signs = src.signs(L, kind)
                Cr = T.rot_cov(C, signs)
                # A's columns in the engine's order (out_proj reads the value heads tiled): fit in that order
                perm = v_tiled(Tw.shape[1], HV).to(dev) if kind == "linear_attn.out_proj" else None
                Cp = C[perm][:, perm] if perm is not None else C
                Csqp = Csq[perm][:, perm] if perm is not None else Csq
                inv = torch.argsort(perm) if perm is not None else None

                def factors(R, r):
                    Rp = R[:, perm] if perm is not None else R
                    Uq, Aq, du, da = T.fit_factors(Rp, Cp, Csqp, r, FU, FA)
                    LR = Uq @ Aq
                    return Uq, Aq, du, da, (LR[:, inv] if inv is not None else LR)
                U = T.lowrank(Tw, Csq, R_BASE)
                LR = U @ (U.T @ Tw)
                Wt = T.unrot_in(T.ternary_gptq(T.rot_in(Tw - LR, signs), Cr), signs)
                Uq, Aq, du, da, LR = factors(Tw - Wt, R_BASE)
                Qr, S = T.ternary_gptq(T.rot_in(Tw - LR, signs), Cr, scales=True)
                Wt = T.unrot_in(Qr, signs)
                trits = torch.where(S[:, :, None] == 0, torch.zeros_like(Qr.view(Qr.shape[0], -1, 128)),
                                    (Qr.view(Qr.shape[0], -1, 128) / S[:, :, None].clamp_min(1e-30)).round()).view(Qr.shape).to(torch.int8)
                torch.save({"trits": trits.cpu(), "scales": S.half().cpu()}, stem + ".base.pt")
                row = {"L": L, "kind": kind, "base_only": T.rel_err(Tw - Wt, Tw, C)}
                for r in ranks:
                    Uq, Aq, du, da, LR = factors(Tw - Wt, r)
                    row[f"r{r}"] = T.rel_err(Tw - Wt - LR, Tw, C)
                    torch.save({"U": Uq.cpu(), "A": Aq.cpu(), "du": du.half().cpu(), "da": da.half().cpu(), "perm_cols": perm is not None},
                               f"{stem}.r{r}.pt")
                row["s"] = round(time.time() - t1, 1)
                log.append(row)
                print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), f"[{time.time() - t0:.0f}s]", flush=True)
                del Tw, Wt, Qr, Cr
                torch.cuda.empty_cache()
            if C is not None:
                del C, Csq
    json.dump(log, open(W + "/fit_log.json", "a"))


# ---- weights for PyTorch evaluation --------------------------------------------------------------------------------------------
def dense_weight(L, kind, r, signs, dev):
    stem = f"{FIT}/{L}.{kind}"
    b = torch.load(stem + ".base.pt")
    Qr = (b["trits"].to(dev).float().view(b["trits"].shape[0], -1, 128) * b["scales"].to(dev).float()[:, :, None]).view(b["trits"].shape)
    Wt = T.unrot_in(Qr, signs)
    if r:
        f = torch.load(f"{stem}.r{r}.pt")
        LR = f["U"].to(dev) @ f["A"].to(dev)
        if f["perm_cols"]:
            LR = LR[:, torch.argsort(v_tiled(LR.shape[1], HV).to(dev))]
        Wt = Wt + LR
    return Wt


def own_embedding(pack, dev):
    """Qwen's token embedding, ternary (RTN, least-squares scales) in the rotated basis -> (trits int8, scales fp16, dense bf16)"""
    qw = QwenWeights()
    E = qw["model.language_model.embed_tokens.weight"]
    signs = torch.from_numpy(np.asarray(pack.st["language_model.model.embed_tokens.signs"], dtype=np.float32)).to(dev)
    tr, sc, dense = [], [], []
    for a in range(0, E.shape[0], 16384):
        e = torch.from_numpy(np.ascontiguousarray(E[a:a + 16384])).to(dev, torch.float32)
        q = T.ternary_rtn(T.rot_in(e, signs))
        g = q.view(q.shape[0], -1, 128)
        s = g.abs().amax(-1)
        t = torch.where(s[:, :, None] == 0, torch.zeros_like(g), (g / s[:, :, None].clamp_min(1e-30)).round())
        tr.append(t.view(q.shape).to(torch.int8).cpu())
        sc.append(s.half().cpu())
        dense.append(T.unrot_in(q, signs).to(torch.bfloat16).cpu())
    return torch.cat(tr), torch.cat(sc), torch.cat(dense)


def run_eval(a):
    from jevlab import JevLab, compare
    from jevfull import FullEval, save_metrics
    from bonsai_np import BonsaiPack
    ranks = [int(x) for x in a.ranks.split(",")]
    lab = JevLab(visual=True)
    lab.model.head.to(torch.bfloat16)
    lab.pack = BonsaiPack(BONSAI)
    lab.H = torch.from_numpy(np.asarray(lab.pack.H, dtype=np.float32)).to(lab.dev)
    torch.cuda.empty_cache()
    ev = FullEval(lab)
    res, t00 = {}, time.time()
    res["reference"] = ev.collect()
    print(f"[{time.time() - t00:.0f}s] reference", flush=True)
    emb_q = lab.model.lm.embed_tokens.weight.detach().clone().cpu()
    _, _, emb_own = own_embedding(lab.pack, lab.dev)
    src_signs = {}

    def signs(L, kind):
        k = (L, kind)
        if k not in src_signs:
            src_signs[k] = torch.from_numpy(np.ascontiguousarray(lab.pack.st[f"language_model.model.layers.{L}.{kind}.signs"]).astype(np.float32)).to(lab.dev)
        return src_signs[k]

    def set_emb(which):
        e = lab.model.lm.embed_tokens.weight
        with torch.no_grad():
            if which == "own":
                e.copy_(emb_own.to(e.device))
            elif which == "bonsai":
                lab.set_base(verbose=False, base="bonsai", lora=False, embed=True, custom=lambda L, k, w: w, layers=[], kinds=[])
            else:
                e.copy_(emb_q.to(e.device))

    # Teveration 1 balanced as built: Bonsai base + closed-form rank 512, U Q4_0, A re-solved, Q8_0; Bonsai embedding
    def t1(L, kind, w):
        wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
        wb = lab.bonsai_dense(L, kind)
        D = lab.lora_delta(L, kind) + wq - wb
        U = torch.from_numpy(np.load(f"{ROOT}/work/warm_U/{L}.{kind}.npy")[:, :512].astype(np.float32)).to(lab.dev)
        Uq = T.q4_0_values(U)
        A = torch.linalg.solve(Uq.T.double() @ Uq.double(), Uq.T.double() @ D.double()).float()
        return wb + Uq @ T.q8_0_values(A)
    if not a.skip_t1:
        lab.set_base(verbose=False, base="bonsai", lora=False, embed=True, custom=t1)
        res["T1 balanced"] = ev.collect()
        print(f"[{time.time() - t00:.0f}s] T1 balanced", flush=True)
    for r in ranks:
        for emb in a.embs.split(","):
            lab.set_base(verbose=False, base="qwen", lora=False, custom=lambda L, k, w: dense_weight(L, k, r, signs(L, k), lab.dev))
            set_emb(emb)
            name = f"T2 r{r} emb-{emb}"
            res[name] = ev.collect()
            print(f"[{time.time() - t00:.0f}s] {name}", flush=True)
    for name, r in res.items():
        if name == "reference":
            continue
        kl, top1 = compare(res["reference"]["t2i_logits"], r["t2i_logits"])
        kli, top1i = compare(res["reference"]["i2i_logits"], r["i2i_logits"])
        print(f"  {name:24s} T2I code KL {kl.mean():.4f} (max {kl.max():.3f}) top1 {100 * top1.mean():.1f}% | I2I KL {kli.mean():.4f} (max {kli.max():.3f})", flush=True)
    ev.release_backbone()
    codec = ev.codec()
    for r in res.values():
        ev.render(codec, r)
    del codec
    torch.cuda.empty_cache()
    metrics = ev.score(res)
    os.makedirs(W + "/eval", exist_ok=True)
    save_metrics(metrics, W + "/eval/metrics.json")
    ev.grids(res, W + "/eval", "_t2")
    print("saved", W + "/eval", flush=True)


# ---- export ------------------------------------------------------------------------------------------------------------------
GK = {"mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down", "linear_attn.in_proj_qkv": "attn_qkv",
      "linear_attn.in_proj_z": "attn_gate", "linear_attn.out_proj": "ssm_out", "self_attn.q_proj": "attn_q",
      "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output"}
T1_BACKBONE = ROOT + "/work/gguf-v1/Teveration-1-backbone-PTQ1_0.gguf"


def gguf_mod():
    sys.path.insert(0, ROOT + "/src/llama.cpp-prism/gguf-py")
    import gguf
    return gguf


def rows_tiled(kind, n):
    """row order of the GGUF tensor (llama.cpp tiles the value heads) for a matrix with n rows"""
    if kind == "linear_attn.in_proj_qkv":
        qk = n - NK * NVK * HV
        return torch.cat([torch.arange(qk), qk + v_tiled(NK * NVK * HV, HV)])
    if kind == "linear_attn.in_proj_z":
        return v_tiled(n, HV)
    return None


def q4_0_bytes(q, d):
    """integer values q in [-8, 7] [rows, cols] and fp16 scales d [rows, cols/32] -> ggml Q4_0 bytes [rows, cols/32*18]"""
    rows, cols = q.shape
    u = (q.reshape(-1, 32).to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
    qs = u[:, :16] | (u[:, 16:] << 4)
    out = torch.cat([d.reshape(-1, 1).to(torch.float16).view(torch.uint8).reshape(-1, 2), qs], 1)
    return out.reshape(rows, -1).cpu().numpy()


def q4_0_ints(v, d):
    """recover the integers from the dequantized values and the block scales"""
    dd = d.float().reshape(v.shape[0], -1, 1)
    vv = v.float().reshape(v.shape[0], -1, 32)
    q = torch.where(dd == 0, torch.zeros_like(vv), vv / torch.where(dd == 0, torch.ones_like(dd), dd))
    qi = q.round()
    assert float((q - qi).abs().max()) < 1e-2, float((q - qi).abs().max())
    return qi.reshape(v.shape).to(torch.int16).clamp(-8, 7)


def rank_plan(spec):
    """'256' -> every module rank 256; 'auto0.03' -> per module the smallest fitted rank whose data-aware error is <= 0.03"""
    if spec.isdigit():
        return lambda L, kind: int(spec), True
    thr = float(spec[4:])
    rows = {}
    for line in open(W + "/fit.log", encoding="utf-8", errors="ignore"):
        line = line.strip().lstrip("\ufeff")
        if line.startswith("{"):
            d = json.loads(line.split("} [")[0] + "}")
            rows[(d["L"], d["kind"])] = d

    def pick(L, kind):
        d = rows[(L, kind)]
        for r in (128, 192, 256):
            if d[f"r{r}"] <= thr:
                return r
        return 256
    return pick, False


def run_export(a):
    import ptq1
    gguf = gguf_mod()
    r, emb = a.rank, a.emb
    plan, uniform = rank_plan(str(r))
    out = a.out or W + "/gguf"
    os.makedirs(out, exist_ok=True)
    path_b = f"{out}/Teveration-2-backbone-PTQ1_0-emb{emb}.gguf"
    if not os.path.exists(path_b):
        rd = gguf.GGUFReader(T1_BACKBONE)
        # ---- backbone
        wr = gguf.GGUFWriter(path_b, arch="qwen35")
        for f in rd.fields.values():
            if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
                continue
            vt = f.types[0]
            val = "Teveration-2 backbone" if f.name == "general.name" else f.contents()
            if f.name == "teveration.backbone.ternary":
                val = "own ternary of Qwen3.5-4B + Jeveration LoRA (GPTQ in PrismML's rotated basis, joint with the low-rank path)"
            wr.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
        inv = {v: k for k, v in GK.items()}
        data, nrep = {}, 0
        for t in rd.tensors:
            if t.tensor_type.name != "PTQ1_0":
                data[t.name] = t.data
                continue
            raw = np.asarray(t.data)
            parts = t.name.split(".")
            if parts[0] == "blk" and parts[2] in inv:
                L, kind = int(parts[1]), inv[parts[2]]
                if not os.path.exists(f"{FIT}/{L}.{kind}.base.pt"):
                    data[t.name] = t.data
                    continue
                b = torch.load(f"{FIT}/{L}.{kind}.base.pt")
                tr, sc = b["trits"], b["scales"]
                perm = rows_tiled(kind, tr.shape[0])
                if perm is not None:
                    tr, sc = tr[perm], sc[perm]
                new = ptq1.encode(tr.numpy().astype(np.int8), sc.numpy().astype(np.float16))
                assert new.shape == raw.reshape(new.shape).shape and new.nbytes == raw.nbytes, (t.name, new.shape, raw.shape)
                data[t.name] = new.reshape(raw.shape)
                nrep += 1
            elif t.name == "token_embd.weight" and emb == "own":
                from bonsai_np import BonsaiPack
                tr, sc, _ = own_embedding(BonsaiPack(BONSAI), torch.device("cuda"))
                new = ptq1.encode(tr.numpy().astype(np.int8), sc.numpy().astype(np.float16))
                assert new.nbytes == raw.nbytes, (new.shape, raw.shape)
                data[t.name] = new.reshape(raw.shape)
                nrep += 1
            else:
                data[t.name] = t.data
        print(f"  backbone: {nrep} ternary tensors replaced", flush=True)
        for t in rd.tensors:
            wr.add_tensor_info(t.name, t.data.shape, data[t.name].dtype, data[t.name].nbytes, t.tensor_type)
        wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
        for t in rd.tensors:
            wr.write_tensor_data(data[t.name])
        wr.close()
        print(f"{path_b}  {os.path.getsize(path_b) / 1e9:.3f} GB", flush=True)
    # ---- adapter
    path_a = f"{out}/Teveration-2-adapter-r{r}-Q4_0.gguf"
    wr = gguf.GGUFWriter(path_a, arch="qwen35")
    wr.add_string("general.type", "adapter")
    wr.add_string("general.name", "Teveration-2 adapter")
    wr.add_string("adapter.type", "lora")
    wr.add_float32("adapter.lora.alpha", float(r) if uniform else 0.0)          # 0: scale 1 for every tensor, whatever its rank
    wr.add_string("teveration.adapter.fit", f"rank {r}, GPTQ-quantized Q4_0 factors fitted jointly with the own ternary base")
    n = 0
    for L in range(32):
        for kinds in kinds_of(L).values():
            for kind in kinds:
                f = torch.load(f"{FIT}/{L}.{kind}.r{plan(L, kind)}.pt")
                U, A, du, da = f["U"].float(), f["A"].float(), f["du"], f["da"]
                qu, qa = q4_0_ints(U, du), q4_0_ints(A, da)
                perm = rows_tiled(kind, U.shape[0])
                if perm is not None:
                    qu, du = qu[perm], du[perm]
                name = f"blk.{L}.{GK[kind]}.weight"
                wr.add_tensor(name + ".lora_a", q4_0_bytes(qa, da), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
                wr.add_tensor(name + ".lora_b", q4_0_bytes(qu, du), raw_dtype=gguf.GGMLQuantizationType.Q4_0)
                n += 1
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file()
    wr.close()
    print(f"{path_a}  {os.path.getsize(path_a) / 1e9:.3f} GB  ({n} matrices)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("cov", "fit", "eval", "export"))
    ap.add_argument("--ranks", default="128,192,256")
    ap.add_argument("--rank", default="256")
    ap.add_argument("--per-pass", type=int, default=2)
    ap.add_argument("--embs", default="own,bonsai")
    ap.add_argument("--skip-t1", action="store_true")
    ap.add_argument("--emb", default="own")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"cov": run_cov, "fit": run_fit, "eval": run_eval, "export": run_export}[a.phase](a)


if __name__ == "__main__":
    main()

