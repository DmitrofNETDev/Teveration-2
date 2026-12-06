"""Byte ledger: every tensor of a Teveration pack (bytes, type, bits per weight) + the share of rows really read for the
tables the engine reads by index, measured on real inputs (prompt corpora, the sampler's k_masked law, generated codes)."""
import sys, os, glob, json, math, collections
import numpy as np
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
sys.path.insert(0, "D:/AI/jeveration/tools")
from gguf import GGUFReader
pack = sys.argv[1]
B = "D:/AI/jeveration/bench"
# ---- prompt corpora (only to COUNT which rows are read)
P = []
for f in glob.glob(B + "/hps/HPDv2/benchmark/*.json"):
    P += [x for x in json.load(open(f, encoding="utf-8")) if isinstance(x, str)]
for f in glob.glob(B + "/ella_src/dpg_bench/prompts/*.txt"):
    P.append(open(f, encoding="utf-8").read().strip())
for f in glob.glob(B + "/geneval_src/**/evaluation_metadata.jsonl", recursive=True)[:1]:
    P += [json.loads(l)["prompt"] for l in open(f, encoding="utf-8")]
from qat_head import prompts as qp
P += qp(3000)
P = list(dict.fromkeys(P))
from tokenizers import Tokenizer
qt = Tokenizer.from_file("D:/AI/jeveration/models/Qwen3.5-4B/tokenizer.json")
ct = Tokenizer.from_file(B + "/clip_l14/tokenizer.json")
qids, cids = collections.Counter(), collections.Counter()
for p in P:
    qids.update(qt.encode("Generate an image: " + p, add_special_tokens=False).ids)
    cids.update(ct.encode(p).ids)
# k_masked ~ Binomial(128, 0.6): rows with probability > 1e-15 per draw
pk = [math.comb(128, k) * 0.6 ** k * 0.4 ** (128 - k) for k in range(129)]
krows = [k for k in range(129) if pk[k] > 1e-15]
codes_used = None
if os.path.exists("D:/AI/jeveration/work/t2/img/qat_codes.pt"):
    import torch
    codes_used = len(torch.unique(torch.load("D:/AI/jeveration/work/t2/img/qat_codes.pt")["codes"]))
usage = {"token_embd.weight": (len(qids), "Qwen tokens in %d prompts" % len(P)),
         "img.clip.token_embedding.weight": (len(cids), "CLIP tokens in the same prompts"),
         "img.head.ada": (len(krows), "k_masked rows with P>1e-15 (rows of 129, per block)"),
         "img.head.ada_f": (len(krows), "k_masked rows"), "img.gen.tc": (len(krows), "k_masked rows")}
if codes_used:
    usage["img.gen.codebook"] = (codes_used, "codes drawn in 3000 generations"); usage["img.gen.codebook_std"] = usage["img.gen.codebook"]
rows = []
r = GGUFReader(pack)
for t in r.tensors:
    n = t.name
    shape = [int(x) for x in t.shape]
    nel = int(np.prod(shape))
    rows.append((n, t.tensor_type.name, shape, int(t.n_bytes), 8 * int(t.n_bytes) / nel))
tot = sum(x[3] for x in rows)
print(f"file {os.path.getsize(pack)/1e6:.2f} MB, tensors {tot/1e6:.2f} MB, metadata+pad {(os.path.getsize(pack)-tot)/1e6:.2f} MB, {len(rows)} tensors, {len(P)} prompts")
grp = collections.defaultdict(lambda: [0, 0, collections.Counter()])
def gkey(n):
    p = n.split(".")
    if p[0] == "blk": return "bb." + ".".join(p[2:-1])
    if p[0] in ("img", "adp", "mmp"):
        q = [x for x in p[1:] if not x.isdigit()]
        return p[0] + "." + ".".join(q[:2])
    return "bb." + p[0]
for n, ty, sh, b, bpw in rows:
    g = grp[gkey(n)]; g[0] += b; g[1] += int(np.prod(sh)); g[2][ty] += b
print(f"{'group':42s} {'MB':>8s} {'%':>5s} {'bpw':>5s}  types")
for k, (b, nel, tys) in sorted(grp.items(), key=lambda x: -x[1][0]):
    if b < 2e5: continue
    print(f"{k:42s} {b/1e6:8.2f} {100*b/tot:5.1f} {8*b/nel:5.2f}  {dict((a, round(c/1e6,2)) for a, c in tys.items())}")
print("\nrow usage of index-read tables (measured):")
for n, ty, sh, b, bpw in rows:
    if n in usage:
        used, why = usage[n]
        nrows = sh[-1] if n != "img.head.ada" else 129
        frac = used / nrows
        print(f"  {n:34s} {b/1e6:7.2f} MB  rows used {used}/{nrows} = {100*frac:.1f}%  -> unread {b*(1-frac)/1e6:.2f} MB  ({why})")
json.dump({"rows": rows, "usage": {k: v[0] for k, v in usage.items()}}, open(pack + ".ledger.json", "w"))
