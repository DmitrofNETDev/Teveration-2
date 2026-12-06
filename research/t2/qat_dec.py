"""Image decoder (TA-TiTok source decoder) by quantization-aware distillation from the full-precision decoder.

    python qat_dec.py check                  which decoder tensors are quantized in the GGUF, and their GPTQ files
    python qat_dec.py train --fmt Q4_0 --steps 1500 [--data cal|qat]
                                             student = fake-quant decoder (STE, learned block scales), init from GPTQ (RTN for
                                             attn.out_proj); text guidance from the GPTQ CLIP text tower (what the GGUF ships),
                                             teacher = FP decoder + FP CLIP; loss = MSE of the decoded pictures. Mix of
                                             text-to-image decodes and source-conditioned (image-to-image) decodes.
    python qat_dec.py eval --fmt Q4_0        PSNR to the FP decoder on held-out codes: RTN, GPTQ, QAT
Output: work/t2/img/qat_dec_<fmt>/<gguf name>.pt with {fmt: {"q", "d"}} (img_gptq's layout).
"""
import argparse, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

sys.path.insert(0, "D:/AI/jeveration/tools")
sys.path.insert(0, "D:/AI/jeveration/src/Jeveration")
import t2lib as T  # noqa: E402

ROOT = "D:/AI/jeveration"
W = ROOT + "/work/t2/img"
Q = W + "/q"
TASKS = ["hed", "depth", "colorize", "anime", "ghibli", "watercolor"]


class FakeQ(torch.nn.Module):
    def __init__(self, w, fmt, d0):
        super().__init__()
        self.fmt = fmt
        self.g, self.lo, self.hi = T.QFMT[fmt]
        self.shape = w.shape
        self.logd = torch.nn.Parameter(d0.abs().clamp_min(1e-8).log().clone())
        sgn = torch.sign(d0).clone(); sgn[sgn == 0] = 1
        self.register_buffer("sgn", sgn)

    def forward(self, w):
        d = (self.logd.exp() * self.sgn)[:, :, None]
        x = w.reshape(w.shape[0], -1, self.g) / d
        q = ((x.round() - x).detach() + x).clamp(self.lo, self.hi)
        return (q * d).reshape(self.shape)

    def export(self, w):
        with torch.no_grad():
            d = (self.logd.exp() * self.sgn).half().float()
            q = (w.reshape(w.shape[0], -1, self.g) / d[:, :, None]).round().clamp(self.lo, self.hi)
            return {"q": q.reshape(w.shape[0], -1).to(torch.int8).cpu(), "d": d.half().cpu()}


def deq(r, fmt):
    g = T.QFMT[fmt][0]
    return (r["q"].float().view(r["q"].shape[0], -1, g) * r["d"].float()[:, :, None]).view(r["q"].shape[0], -1)


def codec_fp(dev):
    from jeveration.tokenizer import ImageCodec
    c = ImageCodec(ROOT + "/models/tatitok", ROOT + "/models/clip").to(dev)
    c.load_source_decoder(ROOT + "/models/official/source_decoder512.pt")
    return c


def targets(dec):
    """(module, attr, gguf name) for every decoder weight the GGUF quantizes"""
    out = []
    for name, mod in dec.named_modules():
        for attr in ("weight", "in_proj_weight"):
            p = getattr(mod, attr, None) if attr in mod._parameters else None
            if p is None or p.dim() < 2:
                continue
            gname = f"decoder.{name}.{attr}"
            if os.path.exists(f"{Q}/{gname}.pt") or gname.endswith("attn.out_proj.weight"):
                out.append((mod, attr, gname))
    return out


def quantize_clip(codec, fmt="Q4_0"):
    n = 0
    for name, mod in codec.clip.transformer.named_modules():
        for attr in ("weight", "in_proj_weight"):
            if attr not in mod._parameters or mod._parameters[attr] is None or mod._parameters[attr].dim() < 2:
                continue
            f = f"{Q}/clip.transformer.{name}.{attr}.pt"
            if os.path.exists(f):
                with torch.no_grad():
                    p = mod._parameters[attr]
                    p.copy_(deq(torch.load(f)[fmt], fmt).view_as(p).to(p))
                n += 1
    return n


FMT_RE, FMT_OTHER = "", "Q4_0"


def make_student(dev, fmt0, init="gptq"):
    import re
    c = codec_fp(dev)
    nclip = quantize_clip(c)
    dec = c.source_decoder.float()
    fqs = []
    for mod, attr, gname in targets(dec):
        fmt = fmt0 if not FMT_RE or re.search(FMT_RE, gname) else FMT_OTHER
        w = getattr(mod, attr).detach().float()
        f = f"{Q}/{gname}.pt"
        if init == "gptq" and os.path.exists(f) and fmt in torch.load(f):
            r = torch.load(f)[fmt]
            wq, d = deq(r, fmt).view_as(w), r["d"].float()
        else:
            wq, d = T.block_rtn(w.reshape(w.shape[0], -1), fmt)
            wq = wq.view_as(w)
        with torch.no_grad():
            getattr(mod, attr).copy_(wq.to(dev))
        fq = FakeQ(w, fmt, d.to(dev)).to(dev)
        P.register_parametrization(mod, attr, fq, unsafe=True)
        fqs.append((mod, attr, gname, fq))
    return c, dec, fqs, nclip


def data(kind):
    if kind == "qat" and os.path.exists(W + "/qat_codes.pt"):
        d = torch.load(W + "/qat_codes.pt")
        return d["codes"], list(d["prompts"])
    from t2_build import CAL
    return torch.load(W + "/cal_codes.pt"), list(CAL)


def sobel(u8):
    from img_gptq import sobel as s
    return s(u8)


def fake_depth(u8):
    from img_gptq import fake_depth as f
    return f(u8)


def batch_inputs(codec_t, codes, texts, rng, dev, p_i2i):
    """-> z, tg_fp, (texts) and optional (cond, task) for a source-conditioned decode; cond built from the teacher's own picture"""
    from jeveration import config
    from jeveration.images import to_uint8, to_gray
    from jeveration.pipeline import i2i_texts
    z = codec_t.codebook[codes.to(dev)].float().permute(0, 2, 1).unsqueeze(2)
    if rng.random() >= p_i2i:
        return z, texts, None, None
    with torch.no_grad():
        pics = to_uint8(run_dec(codec_t, codec_t.source_decoder, z, texts, None, None))
    conds, tids, tx = [], [], []
    for i in range(len(texts)):
        task = rng.choice(TASKS)
        u8 = pics[i]
        src = sobel(u8) if task == "hed" else fake_depth(u8) if task == "depth" else to_gray(u8) if task == "colorize" else u8
        conds.append(torch.from_numpy(np.ascontiguousarray(src)).permute(2, 0, 1).float().div(255))
        tids.append(config.DECODER_TASK_ID[task])
        tx.append(i2i_texts(task, texts[i] if task in ("hed", "depth") else "", 0)[1])
    return z, tx, torch.stack(conds).to(dev), torch.tensor(tids, dtype=torch.long, device=dev)


def run_dec(codec, dec, z, texts, cond, task):
    from jeveration.tokenizer import TATiTokDecoder
    with torch.no_grad():
        tg = codec.text_guidance(texts).float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if cond is None:
            return TATiTokDecoder.forward(dec, z, tg).float()
        return dec(z, tg, cond, task).float()


def run_check(a):
    dev = torch.device("cuda")
    c = codec_fp(dev)
    t = targets(c.source_decoder)
    have = sum(os.path.exists(f"{Q}/{g}.pt") for _, _, g in t)
    print(len(t), "quantized decoder tensors,", have, "with GPTQ files; params",
          sum(getattr(m, a_).numel() for m, a_, _ in t) / 1e6, "M")
    for m, a_, g in t[:5] + t[-3:]:
        print(" ", g, tuple(getattr(m, a_).shape))


def run_train(a):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    teacher = codec_fp(dev)
    teacher.source_decoder.float()
    codec_s, dec, fqs, nclip = make_student(dev, a.fmt, a.init)
    print(f"student: {len(fqs)} fake-quant tensors ({a.fmt}), CLIP text tower GPTQ Q4_0 ({nclip} tensors)", flush=True)
    codes, texts = data(a.data)
    n = len(codes) - a.hold
    print(f"{n} training codes ({a.data}), {a.hold} held out", flush=True)
    dec.train()
    for p in dec.parameters():
        p.requires_grad_(False)
    wps, dps = [], []
    for mod, attr, gname, fq in fqs:
        orig = mod.parametrizations[attr].original
        orig.requires_grad_(True); wps.append(orig)
        fq.logd.requires_grad_(True); dps.append(fq.logd)
    opt = torch.optim.AdamW([{"params": wps, "lr": a.lr}, {"params": dps, "lr": a.lr * 10}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(0.05, 1 - s / a.steps))
    rng = random.Random(0)
    t0, ema = time.time(), None
    for step in range(a.steps):
        idx = [rng.randrange(n) for _ in range(a.batch)]
        z, tx, cond, task = batch_inputs(teacher, codes[idx], [texts[i] for i in idx], rng, dev, a.p_i2i)
        with torch.no_grad():
            tgt = run_dec(teacher, teacher.source_decoder, z, tx, cond, task)
        out = run_dec(codec_s, dec, z, tx, cond, task)
        loss = F.mse_loss(out, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wps, 1.0)
        opt.step(); sched.step()
        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
        if step % 25 == 0 or step == a.steps - 1:
            # decoder output in [-1, 1]-ish? report PSNR assuming the [0, 1] range of to_uint8
            print(f"step {step} mse {ema:.6f} psnr~{10 * np.log10(1 / max(ema, 1e-12)):.2f}  [{time.time() - t0:.0f}s]", flush=True)
    out_dir = f"{W}/qat_dec_{a.tag or a.fmt}"
    os.makedirs(out_dir, exist_ok=True)
    for mod, attr, gname, fq in fqs:
        w = mod.parametrizations[attr].original.detach().float()
        torch.save({fq.fmt: fq.export(w)}, f"{out_dir}/{gname}.pt")
    print("saved", out_dir, flush=True)


@torch.no_grad()
def run_eval(a):
    from jeveration.images import to_uint8
    from jevfull import psnr
    dev = torch.device("cuda")
    teacher = codec_fp(dev)
    codes, texts = data(a.data)
    hold = list(range(len(codes) - a.hold, len(codes)))
    ref = []
    for i in range(hold[0], len(codes), 4):
        z = teacher.codebook[codes[i:i + 4].to(dev)].float().permute(0, 2, 1).unsqueeze(2)
        ref.append(to_uint8(run_dec(teacher, teacher.source_decoder, z, texts[i:i + 4], None, None)))
    ref = np.concatenate(ref)
    del teacher
    torch.cuda.empty_cache()
    for name, init, qat in [("RTN", "rtn", False), ("GPTQ", "gptq", False), ("QAT", "gptq", True)]:
        c, dec, fqs, _ = make_student(dev, a.fmt, init)
        if qat:
            out_dir = f"{W}/qat_dec_{a.tag or a.fmt}"
            if not os.path.exists(out_dir):
                continue
            for mod, attr, gname, fq in fqs:
                r = torch.load(f"{out_dir}/{gname}.pt")[fq.fmt]
                orig = mod.parametrizations[attr].original
                orig.copy_(deq(r, fq.fmt).view_as(orig).to(orig))
                fq.logd.copy_(r["d"].float().abs().clamp_min(1e-8).log().to(dev))
        dec.eval()
        from jeveration.tokenizer import TATiTokDecoder
        imgs = []
        for i in range(hold[0], len(codes), 4):
            z = c.codebook[codes[i:i + 4].to(dev)].float().permute(0, 2, 1).unsqueeze(2)
            imgs.append(to_uint8(run_dec(c, dec, z, texts[i:i + 4], None, None)))
        p = psnr(np.concatenate(imgs), ref)
        print(f"{a.fmt} {name}: PSNR to FP decoder {p.mean():.2f} dB (worst {p.min():.2f})", flush=True)
        del c, dec, fqs
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "train", "eval"])
    ap.add_argument("--fmt", default="Q4_0")
    ap.add_argument("--fmt-re", default="", help="only decoder tensors matching this regex take --fmt; the rest --fmt-other")
    ap.add_argument("--fmt-other", default="Q4_0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default="gptq")
    ap.add_argument("--data", default="qat")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--hold", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--p-i2i", type=float, default=0.3)
    a = ap.parse_args()
    global FMT_RE, FMT_OTHER
    FMT_RE, FMT_OTHER = a.fmt_re, a.fmt_other
    {"check": run_check, "train": run_train, "eval": run_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
