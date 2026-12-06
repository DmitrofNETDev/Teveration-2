"""Benchmark candidate Teveration builds (engine) against the original, same protocol as benchmarks/run.py (32 T2I, 8 I2I,
4 rooms), with the original's outputs cached once.

    python bench_t2.py --variants "T1 balanced=D:/AI/jeveration/work/gguf-v1:balanced,T2 x=D:/.../pack_x:balanced" --out DIR
A variant's model is a folder with the four parts (Teveration-1-* names) or a one-file model.
"""
import argparse, gc, json, os, sys, time
import numpy as np
import torch

REPO = "D:/Dev/Teveration-1"
sys.path.insert(0, REPO)
sys.path.insert(0, REPO + "/research")
sys.path.insert(0, REPO + "/benchmarks")
SRC = "D:/AI/jeveration"
CACHE = SRC + "/work/t2/bench_orig.pt"
ORIG = "Jeveration (original)"


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--dec", action="store_true")
    a = ap.parse_args()
    os.environ["TEVERATION_SOURCES"] = SRC
    os.makedirs(a.out, exist_ok=True)
    from evalkit import I2I, FullEval, draw, save_metrics
    from teveration import Teveration
    from jeveration.pipeline import i2i_texts
    m = SRC + "/models/"

    class Dummy:
        dev = torch.device("cuda")
    res = {}
    if os.path.exists(CACHE):
        c = torch.load(CACHE, weights_only=False)
        ev = FullEval(Dummy(), os.path.join(REPO, "assets", "inputs"), clip=m + "clip", seeds=a.seeds)
        res[ORIG], t2i_state, t2i_k, i2i_state, i2i_k = c["orig"], c["t2i_state"], c["t2i_k"], c["i2i_state"], c["i2i_k"]
    else:
        from jevlab import JevLab
        from jeveration.random_state import sample_random_state
        lab = JevLab(visual=True)
        lab.model.head.to(torch.bfloat16)
        ev = FullEval(lab, os.path.join(REPO, "assets", "inputs"), clip=m + "clip", seeds=a.seeds)
        res[ORIG] = ev.collect()

        def states(seeds):
            st, ks = [], []
            for s in seeds:
                g = torch.Generator(device=lab.dev).manual_seed(int(s))
                x, t = sample_random_state(lab.model.mask_emb, lab.model.codebook_std, 1, g)
                st.append(x[0].float().cpu().numpy())
                ks.append(int(round(float(t) * 128)))
            return np.stack(st), np.array(ks)
        t2i_state, t2i_k = states([s for _, s in ev.t2i])
        i2i_state, i2i_k = states([200 + i for i in range(len(I2I))])
        del lab.model, lab
        ev.lab = None
        free()
        from jeveration.tokenizer import ImageCodec
        codec = ImageCodec(m + "tatitok", m + "clip").to("cuda")
        codec.load_decoder(m + "official/source_decoder512.pt")
        codec.load_source_decoder(m + "official/source_decoder512.pt")
        ev.render(codec, res[ORIG])
        del codec
        free()
        torch.save({"orig": res[ORIG], "t2i_state": t2i_state, "t2i_k": t2i_k, "i2i_state": i2i_state, "i2i_k": i2i_k}, CACHE)
    print("original ready", flush=True)
    prompts = [p for p, _ in ev.t2i]
    dec_texts = [i2i_texts(task, cap, 0)[1] for _, task, cap in I2I]
    times = {}
    for spec in a.variants.split(","):
        name, rest = spec.split("=", 1)
        model, quality = rest.rsplit(":", 1)
        t0 = time.time()
        tev = Teveration(model=model, device="auto", quality=quality)
        r = {}
        t1 = time.time()
        _, lg = tev.text_to_image(prompts, state=t2i_state, k_masked=t2i_k, return_logits=True, decode=False)
        r["t2i_logits"] = torch.from_numpy(lg)
        r["t2i_codes"] = torch.stack([draw(l, s) for l, (_, s) in zip(r["t2i_logits"], ev.t2i)])
        r["t2i_img"] = tev.decode(r["t2i_codes"].numpy(), prompts)
        t2 = time.time()
        il, ic, ii = [], [], []
        for i, (_, task, cap) in enumerate(I2I):
            _, lg = tev.image_to_image(ev.sources[i][None], task, captions=[cap], state=i2i_state[i:i + 1], k_masked=i2i_k[i:i + 1], return_logits=True, decode=False)
            l = torch.from_numpy(lg[0])
            c = draw(l, 500 + i)
            il.append(l); ic.append(c)
            ii.append(tev.decode(c[None].numpy(), [dec_texts[i]], sources=ev.sources[i][None], task=task, captions=[cap])[0])
        r["i2i_logits"], r["i2i_codes"], r["i2i_img"] = torch.stack(il), torch.stack(ic), np.stack(ii)
        nf = [int((~torch.isfinite(x)).sum()) for x in il] + [int((~torch.isfinite(r["t2i_logits"])).sum())]
        if any(nf):
            print(f"  NONFINITE logits in {name}: i2i {nf[:-1]} t2i {nf[-1]}", flush=True)
        r["dense"] = []
        for room in ev.rooms:
            d = tev.dense_predict(room)
            r["dense"].append({"seg": torch.from_numpy(d["seg"][0].astype(np.int64)), "depth": torch.from_numpy(d["depth"][0]), "normal": torch.from_numpy(d["normal"][0])})
        times[name] = {"load_s": round(t1 - t0, 1), "t2i_s_per_pic": round((t2 - t1) / len(prompts), 3)}
        res[name] = r
        if a.dec:                                  # the original's codes through this build's decoders: decoder + CLIP text alone
            O = res[ORIG]
            res[name + " | decoder only"] = {"t2i_codes": O["t2i_codes"], "i2i_codes": O["i2i_codes"],
                                             "t2i_img": tev.decode(O["t2i_codes"].numpy(), prompts),
                                             "i2i_img": np.stack([tev.decode(O["i2i_codes"][i:i + 1].numpy(), [dec_texts[i]], sources=ev.sources[i][None], task=I2I[i][1], captions=[I2I[i][2]])[0]
                                                                  for i in range(len(I2I))])}
        tev.close()
        del tev
        free()
        print(f"{name}: done {times[name]}", flush=True)
    ev.dev = torch.device("cuda")
    metrics = ev.score(res)
    save_metrics({"quality": metrics, "times": times}, os.path.join(a.out, "metrics.json"))
    ev.grids({k: res[k] for k in list(res)[:5]}, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
