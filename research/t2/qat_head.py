"""Image head at 2 bits (ggml Q2_0) by quantization-aware distillation from the full-precision head.

    python qat_head.py data  [--n 3000]     head inputs (hq, state, c) for template prompts + image-to-image prefixes -> shards
    python qat_head.py train [--steps 2000] student = Q2_0 fake-quant blocks (STE, learned block scales), teacher = FP head;
                                            loss = KL of the code distributions (codebook branch + wide branch, both frozen)
    python qat_head.py eval                 code KL vs the FP head on the 16 evaluation prompts' head inputs: FP, T1 (RTN Q4_0),
                                            GPTQ Q4_0, GPTQ Q2_0, QAT Q2_0
Output: work/t2/img/qat/head.blocks.N.<lin>.weight.pt with {"Q2_0": {"q", "d"}} like img_gptq's files.
"""
import argparse, glob, json, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "D:/AI/jeveration/tools")
sys.path.insert(0, "D:/AI/jeveration/src/Jeveration")
import t2lib as T  # noqa: E402

ROOT = "D:/AI/jeveration"
W = ROOT + "/work/t2/img"
D = W + "/qat_data"
OUT = W + "/qat"
LINS = ("qkv", "proj", "mlp.0", "mlp.2")

SUBJ = ["a red fox", "an old fisherman", "a steam locomotive", "a bowl of fruit", "a medieval castle", "a hummingbird", "a city street",
        "a mountain lake", "a ballerina", "a vintage motorcycle", "a field of lavender", "a robot", "a sleeping cat", "a wooden sailboat",
        "a desert canyon", "a plate of sushi", "two dogs", "a glass of orange juice", "a yellow taxi", "an astronaut", "a bookshelf",
        "a snowy owl", "three balloons", "a bicycle", "a lighthouse", "a cup of coffee", "a giraffe", "a pair of sneakers", "a waterfall",
        "a teddy bear", "a grand piano", "a small cottage", "a green parrot", "a laptop on a desk", "a bowl of ramen", "a horse",
        "an elephant", "a pizza", "a red umbrella", "a chess board", "a fire truck", "a sunflower", "a koi pond", "a skyscraper",
        "a wizard", "a samurai", "a little girl with a kite", "an old man reading", "a jellyfish", "a dragon", "a castle in the clouds",
        "a vase of roses", "a toy train", "a camping tent", "a frog on a leaf", "a lion", "a penguin", "a sports car", "a hot air balloon",
        "a stack of books", "a guitar", "a bridge over a river", "a market stall", "a windmill", "a sailboat at sunset", "a cactus",
        "a plate of pancakes", "a polar bear", "a butterfly", "a tiger", "a train station", "a kitchen", "a living room", "a forest path",
        "a beach with palm trees", "a snowman", "a raccoon", "a bowl of soup", "a slice of cake", "a cyclist", "a dog wearing sunglasses"]
ADJ = ["", "a blue ", "a tiny ", "a giant ", "an old ", "a shiny ", "a glowing ", "a broken ", "a colorful ", "a golden "]
STYLE = ["a photo of {}", "a detailed photograph of {} in soft morning light", "an oil painting of {}", "a watercolor of {}",
         "{} at night under neon lights, cinematic", "a minimalist flat illustration of {}", "{} in heavy snow, wide shot",
         "a pencil sketch of {}", "{}, studio lighting, close-up", "an anime drawing of {}", "a 3d render of {}", "{} on a rainy day",
         "a vintage postcard of {}", "{} seen from above", "a children's book illustration of {}", "{} in a misty forest",
         "a macro photo of {}", "{} next to a window", "a pixel art image of {}", "{} at golden hour, 35mm film"]


def prompts(n, seed=0):
    rng = random.Random(seed)
    out = set()
    while len(out) < n:
        s = rng.choice(SUBJ)
        if rng.random() < 0.3:
            s2 = rng.choice(SUBJ)
            s = f"{s} and {s2}"
        p = rng.choice(STYLE).format(s) + "."
        out.add(p[0].upper() + p[1:])
    return sorted(out)


def run_data(a):
    from jevlab import JevLab
    os.makedirs(D, exist_ok=True)
    lab = JevLab(visual=True)
    m = lab.model
    buf, shard = [], [0]

    def grab(mod, args):
        hq, state, c = args
        buf.append((hq.detach().half().cpu(), state.detach().half().cpu(), c.detach().float().cpu()))

    def flush():
        if buf:
            torch.save([torch.cat([b[i] for b in buf]) for i in range(3)], f"{D}/shard{shard[0]:03d}.pt")
            shard[0] += 1
            buf.clear()
    h = m.head.register_forward_pre_hook(grab)
    ps = prompts(a.n)
    t0 = time.time()
    from jevfull import draw
    codes = []
    with torch.no_grad():
        for i in range(0, min(len(ps), a.t2i_limit), 8):
            if os.path.exists(f"{D}/shard{i // 128:03d}.pt") and i // 128 < a.t2i_limit // 128:
                shard[0] = i // 128 + 1                  # a finished shard of an earlier run: same prompts, same seeds
                continue
            sd = [90000 + i + k for k in range(8)][:len(ps[i:i + 8])]
            lg = lab.logits(ps[i:i + 8], sd, batch=8)
            codes += [draw(l, s_).cpu() for l, s_ in zip(lg, sd)]
            if len(buf) >= 16:
                flush()
        flush()
        if codes:
            torch.save({"codes": torch.stack(codes), "prompts": ps}, W + "/qat_codes_part.pt")
        print(f"[{time.time() - t0:.0f}s] {len(ps)} text-to-image prompts", flush=True)
        # image-to-image prefixes on pictures rendered from the calibration prompts (no evaluation inputs)
        from jeveration.pipeline import i2i_texts
        from jeveration.prompts import build_prefix, vision_tokens
        from jeveration.random_state import sample_random_state
        from jeveration.images import to_gray
        from img_gptq import sobel, fake_depth
        from t2_build import CAL
        imgs = np.load(W + "/cal_images.npy")
        tasks = ["hed", "depth", "colorize", "anime", "ghibli", "watercolor"]
        for i in range(len(imgs)):
            for j, task in enumerate(tasks[(i % 6):(i % 6) + 2]):
                u8 = imgs[i]
                srcimg = sobel(u8) if task == "hed" else fake_depth(u8) if task == "depth" else to_gray(u8) if task == "colorize" else u8
                instr, _ = i2i_texts(task, CAL[i] if task in ("hed", "depth") else "", 0)
                src = torch.from_numpy(np.ascontiguousarray(srcimg))[None].to(lab.dev)
                vis, grid = vision_tokens(m.visual, src)
                prefix = build_prefix(m.lm, lab.sptok, vis, grid, [lab.sptok.encode(instr)])
                g = torch.Generator(device=lab.dev).manual_seed(77000 + 2 * i + j)
                state, t = sample_random_state(m.mask_emb, m.codebook_std, 1, g)
                m.code_logits(None, None, state, t, prefix)
            if len(buf) >= 128:
                flush()
        flush()
        print(f"[{time.time() - t0:.0f}s] + image-to-image prefixes", flush=True)
        # the evaluation prompts' head inputs, for the eval phase only (never trained on)
        from jevlab import PROMPTS
        buf.clear()
        lab.logits(list(PROMPTS[:16]), list(range(16)), batch=4)
        torch.save([torch.cat([b[i] for b in buf]) for i in range(3)], f"{W}/qat_eval_inputs.pt")
        buf.clear()
    h.remove()
    # the frozen pieces the student needs: head (FP), code_head, code_wide
    torch.save({k: v.detach().cpu() for k, v in m.head.state_dict().items()}, W + "/head_fp.pt")
    torch.save({"code_head": {k: v.detach().cpu() for k, v in m.code_head.state_dict().items()},
                "code_wide": {k: v.detach().cpu() for k, v in m.code_wide.state_dict().items()}}, W + "/code_branches.pt")
    print(f"[{time.time() - t0:.0f}s] done", flush=True)


# ---- model pieces ---------------------------------------------------------------------------------------------------------
def build(dev):
    from jeveration.heads import ImageHead
    ck = torch.load(ROOT + "/models/official/jeveration.pt", map_location="cpu", mmap=True, weights_only=True)["ema"]
    in_dim = ck["head.inp.weight"].shape[1]
    head = ImageHead(in_dim)
    head.load_state_dict({k[5:]: v for k, v in ck.items() if k.startswith("head.")})
    ch = torch.nn.Linear(ck["code_head.weight"].shape[1], ck["code_head.weight"].shape[0])
    ch.load_state_dict({"weight": ck["code_head.weight"], "bias": ck["code_head.bias"]})
    cw = torch.nn.Linear(ck["code_wide.weight"].shape[1], ck["code_wide.weight"].shape[0])
    cw.load_state_dict({"weight": ck["code_wide.weight"], "bias": ck["code_wide.bias"]})
    return head.to(dev).float(), ch.to(dev).float().requires_grad_(False), cw.to(dev).float().requires_grad_(False)


def logits(head, ch, cw, hq, state, c):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        proj, u = head(hq.float(), state.float(), c.float())
        return ch(proj.float()) + cw(u.float())


class FQ(torch.nn.Module):
    """fake-quantized Linear: ggml block format with learned block scales, straight-through rounding"""

    def __init__(self, lin, fmt, d0):
        super().__init__()
        self.g, self.lo, self.hi = T.QFMT[fmt]
        self.weight = torch.nn.Parameter(lin.weight.detach().clone())
        self.bias = lin.bias
        self.logd = torch.nn.Parameter(d0.abs().clamp_min(1e-8).log().clone())
        self.sgn = torch.sign(d0).clone()
        self.sgn[self.sgn == 0] = 1

    def qweight(self):
        d = (self.logd.exp() * self.sgn)[:, :, None]
        w = self.weight.view(self.weight.shape[0], -1, self.g)
        x = w / d
        q = (x.round() - x).detach() + x
        q = q.clamp(self.lo, self.hi)
        return (q * d).view_as(self.weight)

    def forward(self, x):
        return F.linear(x, self.qweight().to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))

    def export(self):
        with torch.no_grad():
            d = (self.logd.exp() * self.sgn).half().float()
            w = self.weight.view(self.weight.shape[0], -1, self.g)
            q = (w / d[:, :, None]).round().clamp(self.lo, self.hi)
            return {"q": q.view_as(self.weight).to(torch.int8).cpu(), "d": d.half().cpu()}


def get_sub(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p) if not p.isdigit() else mod[int(p)]
    return mod


def set_sub(mod, path, new):
    *pre, last = path.split(".")
    parent = get_sub(mod, ".".join(pre)) if pre else mod
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def quantize_head(head, fmt0, source, fmt_qkv=""):
    """source: 'rtn' (ggml reference-like, T1) | 'gptq' (img_gptq files) -> fake-quant modules (frozen values)"""
    for b in range(len(head.blocks)):
        for ln in LINS:
            fmt = fmt_qkv if (ln == "qkv" and fmt_qkv) else fmt0
            path = f"blocks.{b}.{ln}"
            lin = get_sub(head, path)
            if source == "gptq":
                r = torch.load(f"{W}/q/head.{path}.weight.pt")[fmt]
                g = T.QFMT[fmt][0]
                wq = (r["q"].float().view(r["q"].shape[0], -1, g) * r["d"].float()[:, :, None]).view(r["q"].shape)
            elif source == "qat":
                r = torch.load(f"{OUT}/head.{path}.weight.pt")[fmt]
                g = T.QFMT[fmt][0]
                wq = (r["q"].float().view(r["q"].shape[0], -1, g) * r["d"].float()[:, :, None]).view(r["q"].shape)
            else:
                wq, _ = T.block_rtn(lin.weight.detach().float(), fmt)
            with torch.no_grad():
                lin.weight.copy_(wq.to(lin.weight.device))
    return head


def shards():
    return sorted(glob.glob(D + "/shard*.pt"))


def run_train(a):
    dev = torch.device("cuda")
    teacher, ch, cw = build(dev)
    teacher.requires_grad_(False).eval()
    student, _, _ = build(dev)
    for b in range(len(student.blocks)):
        for ln in LINS:
            fmt = a.fmt_qkv if (ln == "qkv" and a.fmt_qkv) else a.fmt
            path = f"blocks.{b}.{ln}"
            r = torch.load(f"{W}/q/head.{path}.weight.pt")[fmt]
            lin = get_sub(student, path)
            g = T.QFMT[fmt][0]
            with torch.no_grad():                     # start from the GPTQ solution (its values lie on the grid)
                lin.weight.copy_((r["q"].float().view(r["q"].shape[0], -1, g) * r["d"].float()[:, :, None]).view(r["q"].shape).to(dev))
            set_sub(student, path, FQ(lin, fmt, r["d"].float().to(dev)))
    student.train()
    data = [torch.load(f) for f in shards()]
    hq = torch.cat([d[0] for d in data]); st = torch.cat([d[1] for d in data]); cc = torch.cat([d[2] for d in data])
    n = hq.shape[0]
    print(f"{n} samples", flush=True)
    wparams = [p for nm, p in student.named_parameters() if not nm.endswith("logd")]
    dparams = [p for nm, p in student.named_parameters() if nm.endswith("logd")]
    opt = torch.optim.AdamW([{"params": wparams, "lr": a.lr}, {"params": dparams, "lr": a.lr * 10}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / a.steps))
    g = torch.Generator().manual_seed(0)
    t0 = time.time()
    ema = None
    for step in range(a.steps):
        idx = torch.randint(0, n, (a.batch,), generator=g)
        x, s_, c_ = hq[idx].to(dev), st[idx].to(dev), cc[idx].to(dev)
        with torch.no_grad():
            tl = logits(teacher, ch, cw, x, s_, c_).float()
        sl = logits(student, ch, cw, x, s_, c_).float()
        loss = F.kl_div(F.log_softmax(sl, -1), F.log_softmax(tl, -1), log_target=True, reduction="none").sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wparams, 1.0)
        opt.step()
        sched.step()
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 50 == 0 or step == a.steps - 1:
            print(f"step {step} KL {ema:.4f}  [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(OUT, exist_ok=True)
    for b in range(len(student.blocks)):
        for ln in LINS:
            fmt = a.fmt_qkv if (ln == "qkv" and a.fmt_qkv) else a.fmt
            path = f"blocks.{b}.{ln}"
            torch.save({fmt: get_sub(student, path).export()}, f"{OUT}/head.{path}.weight.pt")
    print("saved", OUT, flush=True)


@torch.no_grad()
def run_eval(a):
    dev = torch.device("cuda")
    x, s_, c_ = [t.to(dev) for t in torch.load(f"{W}/qat_eval_inputs.pt")]
    fp, ch, cw = build(dev)
    ref = logits(fp, ch, cw, x, s_, c_).float()
    rows = {}
    for name, fmt, src, fq in [("T1 head (RTN Q4_0)", "Q4_0", "rtn", ""), ("GPTQ Q4_0", "Q4_0", "gptq", ""), ("GPTQ Q2_0", "Q2_0", "gptq", ""),
                               ("GPTQ Q2 + qkv Q4", "Q2_0", "gptq", "Q4_0"), (f"QAT {a.fmt} + qkv {a.fmt_qkv or a.fmt}", a.fmt, "qat", a.fmt_qkv)]:
        if src == "qat" and not os.path.exists(f"{OUT}/head.blocks.0.qkv.weight.pt"):
            continue
        h, _, _ = build(dev)
        quantize_head(h, fmt, src, fq)
        l = logits(h, ch, cw, x, s_, c_).float()
        kl = F.kl_div(F.log_softmax(l, -1), F.log_softmax(ref, -1), log_target=True, reduction="none").sum(-1)
        top1 = (l.argmax(-1) == ref.argmax(-1)).float().mean()
        rows[name] = {"kl": float(kl.mean()), "kl_max": float(kl.max()), "top1": float(top1)}
        print(f"{name:20s} KL {kl.mean():.4f} (max {kl.max():.3f}) top1 {100 * top1:.1f}%", flush=True)
        del h
    json.dump(rows, open(W + "/qat_eval.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("data", "train", "eval"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--t2i-limit", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--fmt", default="Q2_0")
    ap.add_argument("--fmt-qkv", default="Q4_0")
    a = ap.parse_args()
    {"data": run_data, "train": run_train, "eval": run_eval}[a.phase](a)


if __name__ == "__main__":
    main()
