"""Teveration 2, test 2: residual after QUANTIZED low-rank factors (what the files really hold), 4 layers.
Rows: T1 balanced / small as built (Bonsai base, rank 512, U Q4_0 RTN, A re-solved then Q8_0 / Q4_0);
own ternary base fitted jointly, factors by GPTQ (data-aware) in Q4_0 / Q2_0 at several ranks; bytes per config."""
import json, sys, time
import numpy as np
import torch
sys.path.insert(0, "D:/AI/jeveration/tools")
from jevlab import KINDS, ROOT, JevLab, BONSAI  # noqa
from bonsai_np import BonsaiPack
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
lab.pack = BonsaiPack(BONSAI)
lab.H = torch.from_numpy(np.asarray(lab.pack.H, dtype=np.float32)).to(lab.dev)
lm = lab.model.lm
exec(open("D:/AI/jeveration/tools/exp_t2_base.py").read().split("def taps")[1].split("cov, hooks")[0].join(["def taps", ""]) if False else "")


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
for i, p in enumerate(CAL):
    lab.logits([p], [5000 + i], batch=1)
for h in hooks:
    h.remove()
lab.model.to("cpu")
torch.cuda.empty_cache()

CONF = [("own", 256, "Q4_0", "Q4_0"), ("own", 384, "Q4_0", "Q4_0"), ("own", 256, "Q2_0", "Q4_0"), ("own", 384, "Q2_0", "Q2_0"),
        ("own", 512, "Q2_0", "Q2_0"), ("bonsai", 256, "Q4_0", "Q4_0"), ("bonsai", 512, "Q4_0", "Q4_0g")]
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
            del wq
            wb = lab.bonsai_dense(L, kind)
            signs = torch.from_numpy(np.ascontiguousarray(lab.pack.st[f"language_model.model.layers.{L}.{kind}.signs"]).astype(np.float32)).to(lab.dev)
            out_f, in_f = Tw.shape
            row = {"L": L, "kind": kind}
            # Teveration 1 as built: closed-form rank 512 on Bonsai, U Q4_0 (ggml reference), A re-solved, Q8_0 / Q4_0
            D = Tw - wb
            U = T.lowrank(D, Csq, 512)
            Uq = T.q4_0_values(U)
            A = torch.linalg.lstsq(Uq, D).solution
            row["T1_balanced"] = T.rel_err(D - Uq @ T.q8_0_values(A), Tw, C)
            row["T1_small"] = T.rel_err(D - Uq @ T.q4_0_values(A), Tw, C)
            row["T1_unrounded_r512"] = T.rel_err(D - U @ (U.T @ D), Tw, C)
            Cr = T.rot_cov(C, signs)
            for base, r, fu, fa in CONF:
                if base == "bonsai":
                    Wt = wb
                    if fa == "Q4_0g":
                        fa = "Q4_0"
                else:
                    U = T.lowrank(Tw, Csq, r)
                    LR = U @ (U.T @ Tw)
                    Wt = T.unrot_in(T.ternary_gptq(T.rot_in(Tw - LR, signs), Cr), signs)
                Uq, Aq = T.fit_factors(Tw - Wt, C, Csq, r, fu, fa)
                if base == "own":            # the base absorbs what the quantized factors miss, then the factors once more
                    Wt = T.unrot_in(T.ternary_gptq(T.rot_in(Tw - Uq @ Aq, signs), Cr), signs)
                    Uq, Aq = T.fit_factors(Tw - Wt, C, Csq, r, fu, fa)
                key = f"{base}_r{r}_{fu}_{fa}"
                row[key] = T.rel_err(Tw - Wt - Uq @ Aq, Tw, C)
                row["MB_" + key] = T.adapter_bytes(out_f, in_f, r, fu, fa) / 1e6
            row["MB_T1_balanced"] = T.adapter_bytes(out_f, in_f, 512, "Q4_0", "Q8_0") / 1e6
            row["MB_T1_small"] = T.adapter_bytes(out_f, in_f, 512, "Q4_0", "Q4_0") / 1e6
            row["s"] = round(time.time() - t1, 1)
            res.append(row)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if not k.startswith("MB_")}), flush=True)
            json.dump(res, open(ROOT + "/work/t2/exp_q.json", "w"), indent=1)
            del Tw, wb, D
            torch.cuda.empty_cache()
        del C, Csq
keys = [k for k in res[0] if k not in ("L", "kind", "s") and not k.startswith("MB_")]
print("\nmean over modules (relative error) / adapter MB summed over these modules:")
for k in keys:
    mb = sum(r.get("MB_" + k, 0) for r in res)
    print(f"  {k:28s} {np.mean([r[k] for r in res]):.5f}   {mb:7.1f} MB")
