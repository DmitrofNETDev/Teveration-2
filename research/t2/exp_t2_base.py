"""Teveration 2, go/no-go: residual error per module on 4 layers for
  bonsai + closed-form rank r            (Teveration 1's construction)
  own ternary of Qwen (RTN / GPTQ) jointly fitted with a rank-r path (alternating, LoftQ-style)
"""
import json, sys, time
import numpy as np
import torch
sys.path.insert(0, "D:/AI/jeveration/tools")
from jevlab import KINDS, ROOT, JevLab  # noqa
import t2lib as T

LAYERS = [2, 12, 23, 31]
SUBJ = ["a red fox", "an old fisherman", "a steam locomotive", "a bowl of fruit", "a medieval castle", "a hummingbird", "a city street",
        "a mountain lake", "a ballerina", "a vintage motorcycle", "a field of lavender", "a robot gardener", "a sleeping cat",
        "a wooden sailboat", "a desert canyon", "a plate of sushi"]
STYLE = ["a detailed photograph of {} in soft morning light", "an oil painting of {}, thick brush strokes", "a watercolor of {} with bleeding edges",
         "{} at night under neon lights, cinematic", "a minimalist flat illustration of {}", "{} in heavy snow, wide shot"]
CAL = [(st.format(su) + ".") for su in SUBJ for st in STYLE]
CAL = [p[0].upper() + p[1:] for p in CAL][:48]

lab = JevLab()
lab.model.head.to(torch.bfloat16)
torch.cuda.empty_cache()
from bonsai_np import BonsaiPack  # noqa
from jevlab import BONSAI  # noqa
lab.pack = BonsaiPack(BONSAI)
lab.H = torch.from_numpy(np.asarray(lab.pack.H, dtype=np.float32)).to(lab.dev)
lm = lab.model.lm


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


cov, hooks = {}, []
for L in LAYERS:
    for name, (mod, _) in taps(lm.layers[L]).items():
        def pre(m, args, key=(L, name)):
            with torch.autocast("cuda", enabled=False):
                x = args[0].detach().float().reshape(-1, args[0].shape[-1])
                cov[key] = cov.get(key, 0) + x.T @ x
        hooks.append(mod.register_forward_pre_hook(pre))
t0 = time.time()
for i, p in enumerate(CAL):
    lab.logits([p], [5000 + i], batch=1)
for h in hooks:
    h.remove()
print(f"covariances in {time.time() - t0:.0f}s", flush=True)
lab.model.to("cpu")
torch.cuda.empty_cache()
print(f"GPU after offload {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)

res = []
for L in LAYERS:
    for name, (_, kinds) in taps(lm.layers[L]).items():
        C = cov.pop((L, name)).float()
        C = C / C.diagonal().mean()
        Csq = T.sqrtm_psd(C)
        for kind in kinds:
            t1 = time.time()
            wq = torch.from_numpy(np.ascontiguousarray(lab.qw[f"model.language_model.layers.{L}.{kind}.weight"])).to(lab.dev, torch.float32)
            Tw = wq + lab.lora_delta(L, kind)
            wb = lab.bonsai_dense(L, kind)
            signs = torch.from_numpy(np.ascontiguousarray(lab.pack.st[f"language_model.model.layers.{L}.{kind}.signs"]).astype(np.float32)).to(lab.dev)
            row = {"L": L, "kind": kind}
            D = Tw - wb
            row["bonsai_r0"] = T.rel_err(D, Tw, C)
            for r in (256, 512):
                U = T.lowrank(D, Csq, r)
                row[f"bonsai_r{r}"] = T.rel_err(D - U @ (U.T @ D), Tw, C)
            Cr = T.rot_cov(C, signs)
            for r in (128, 256):
                for method in ("rtn", "gptq"):
                    U = T.lowrank(Tw, Csq, r)
                    LR = U @ (U.T @ Tw)
                    for it in range(2):
                        Rr = T.rot_in(Tw - LR, signs)
                        Qr = T.ternary_rtn(Rr) if method == "rtn" else T.ternary_gptq(Rr, Cr)
                        Wt = T.unrot_in(Qr, signs)
                        U = T.lowrank(Tw - Wt, Csq, r)
                        LR = U @ (U.T @ (Tw - Wt))
                    row[f"own_{method}_r{r}"] = T.rel_err(Tw - Wt - LR, Tw, C)
            # sanity: own GPTQ ternary of Qwen alone (no LoRA, no low-rank) vs bonsai, relative to Wq
            row["qwen_only_bonsai"] = T.rel_err(wq - wb, wq, C)
            row["qwen_only_rtn"] = T.rel_err(wq - T.unrot_in(T.ternary_rtn(T.rot_in(wq, signs)), signs), wq, C)
            row["s"] = round(time.time() - t1, 1)
            res.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            del wq, Tw, wb, D
        del C, Csq
        torch.cuda.empty_cache()
json.dump(res, open(ROOT + "/work/t2/exp_base.json", "w"), indent=1)
keys = [k for k in res[0] if k not in ("L", "kind", "s")]
print("\nmean over modules:")
for k in keys:
    print(f"  {k:22s} {np.mean([r[k] for r in res]):.4f}")



