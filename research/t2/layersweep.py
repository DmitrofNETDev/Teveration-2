"""Layer-drop sensitivity: for each layer L, drop it from backbone + adapter and measure code KL vs the original's
cached logits (bench_orig.pt): 32 T2I prompts and the 8 I2I sources, same states as bench_t2."""
import os, sys, json, time, subprocess, gc
import numpy as np, torch
REPO = "D:/Dev/Teveration-1"
sys.path[:0] = [REPO, REPO + "/research", REPO + "/benchmarks"]
SRC = "D:/AI/jeveration"; os.environ["TEVERATION_SOURCES"] = SRC
from evalkit import I2I, FullEval
from teveration import Teveration
c = torch.load(SRC + "/work/t2/bench_orig.pt", weights_only=False)
O = c["orig"]
class Dummy: dev = torch.device("cpu")
ev = FullEval(Dummy(), os.path.join(REPO, "assets", "inputs"), clip=SRC + "/models/clip", seeds=2)
prompts = [p for p, _ in ev.t2i]
def kl(ref, x):
    ref = torch.as_tensor(ref).double(); x = torch.as_tensor(x).double()
    lp, lq = torch.log_softmax(ref, -1), torch.log_softmax(x, -1)
    return float((lp.exp() * (lp - lq)).sum(-1).mean())
T2 = SRC + "/work/t2"
BB, AD = T2 + "/gguf/T2-backbone-own-q8s-cull.gguf", T2 + "/gguf/Teveration-2-adapter-r256-Q4_0.gguf"
IMG = T2 + "/packs/x-B-m5-cull/Teveration-1-image-Q4_0.gguf"; MM = T2 + "/packs/x-B-m5-cull/Teveration-1-mmproj-Q8_0.gguf"
PY = sys.executable
log = open(T2 + "/layersweep.jsonl", "a", encoding="utf-8")
def score(pack):
    tev = Teveration(model=pack, device="auto", quality="balanced")
    _, lg = tev.text_to_image(prompts, state=c["t2i_state"], k_masked=c["t2i_k"], return_logits=True, decode=False)
    t = kl(O["t2i_logits"], lg)
    il = []
    for i, (_, task, cap) in enumerate(I2I):
        _, l = tev.image_to_image(ev.sources[i][None], task, captions=[cap], state=c["i2i_state"][i:i+1], k_masked=c["i2i_k"][i:i+1], return_logits=True, decode=False)
        il.append(l[0])
    i = kl(O["i2i_logits"], np.stack(il))
    room = ev.rooms[0]; d = tev.dense_predict(room); R = O["dense"][0]
    seg = float((torch.from_numpy(d["seg"][0].astype(np.int64)) == R["seg"]).float().mean())
    tev.close(); del tev; gc.collect()
    return t, i, seg
layers = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [None] + list(range(32))
d = T2 + "/packs/drop"; os.makedirs(d, exist_ok=True)
for L in layers:
    t0 = time.time()
    for n in os.listdir(d): os.remove(os.path.join(d, n))
    if L is None:
        os.link(BB, d + "/Teveration-1-backbone-PTQ1_0.gguf"); os.link(AD, d + "/Teveration-1-adapter-Q6_mix.gguf")
    else:
        subprocess.run([PY, SRC + "/tools/drop_layers.py", BB, AD, d + "/Teveration-1-backbone-PTQ1_0.gguf", d + "/Teveration-1-adapter-Q6_mix.gguf", "--drop", str(L)], check=True, capture_output=True)
    os.link(IMG, d + "/Teveration-1-image-Q4_0.gguf"); os.link(MM, d + "/Teveration-1-mmproj-Q8_0.gguf")
    try:
        t, i, seg = score(d)
        rec = {"drop": L, "t2i_kl": round(t, 4), "i2i_kl": round(i, 4), "seg": round(seg, 4), "s": round(time.time() - t0, 1)}
    except Exception as e:
        rec = {"drop": L, "error": repr(e)[:300]}
    print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
