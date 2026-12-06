"""Image part + vision tower: data-aware (GPTQ) quantization.

    python img_gptq.py cov      input second moments of every linear in the image head, the decoders, the vision tower
                                (calibration: the 144 CAL prompts of t2_build and pictures rendered from them; no evaluation data)
    python img_gptq.py quant    GPTQ per tensor for each format in --fmts, plus the RTN baselines; data-aware errors
    python img_gptq.py write --head Q2_0 --decoder Q4_0 --vision Q4_0 --tag X     image GGUF + mmproj GGUF
"""
import argparse, re, json, os, re, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "D:/AI/jeveration/tools")
sys.path.insert(0, "D:/AI/jeveration/src/Jeveration")
import t2lib as T  # noqa: E402

ROOT = "D:/AI/jeveration"
W = ROOT + "/work/t2/img"
COV = W + "/cov"
Q = W + "/q"
T1_IMG = ROOT + "/work/gguf-v1/Teveration-1-image-Q4_0.gguf"
F32_IMG = ROOT + "/work/gguf/Teveration-1-image-F32.gguf"
T1_MMPROJ = ROOT + "/work/gguf-v1/Teveration-1-mmproj-Q8_0.gguf"
T.QFMT.setdefault("Q5_0", (32, -16, 15))


def lin_modules(root):
    for n, mod in root.named_modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight.shape[1] % 32 == 0 and mod.weight.numel() >= 400_000:
            yield n, mod
        elif isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (1, 1) and mod.weight.shape[1] % 32 == 0 and mod.weight.numel() >= 400_000:
            yield n, mod


class Cov:
    def __init__(self):
        self.c, self.hooks = {}, []

    def attach(self, prefix, root, mha_only=False):
        mods = [(n + ".in_proj", m) for n, m in root.named_modules() if isinstance(m, torch.nn.MultiheadAttention)]
        if not mha_only:
            mods += list(lin_modules(root))
        for n, mod in mods:
            conv = isinstance(mod, torch.nn.Conv2d)
            mha = isinstance(mod, torch.nn.MultiheadAttention)
            width = mod.in_proj_weight.shape[1] if mha else mod.weight.shape[1]

            def pre(mm, args, key=prefix + n, conv=conv, width=width):
                x = args[0].detach()
                with torch.autocast("cuda", enabled=False):
                    x = (x.permute(0, 2, 3, 1) if conv else x).float().reshape(-1, width)
                    c = self.c.get(key)
                    if c is None:
                        self.c[key] = [x.T @ x, x.shape[0]]
                    else:
                        c[0] += x.T @ x
                        c[1] += x.shape[0]
            self.hooks.append(mod.register_forward_pre_hook(pre))

    def dump(self, fp):
        for h in self.hooks:
            h.remove()
        self.hooks = []
        for k, (c, n) in self.c.items():
            torch.save({"C": c.cpu(), "n": n, "fp": fp.get(k)}, f"{COV}/{k}.pt")
        self.c = {}
        torch.cuda.empty_cache()


def fingerprints(prefix, root):
    out = {prefix + n: [list(m.weight.shape), float(m.weight.detach().float().reshape(-1)[:4096].double().sum())] for n, m in lin_modules(root)}
    for n, m in root.named_modules():
        if isinstance(m, torch.nn.MultiheadAttention):
            out[prefix + n + ".in_proj"] = [list(m.in_proj_weight.shape), float(m.in_proj_weight.detach().float().reshape(-1)[:4096].double().sum())]
    return out


def sobel(u8):
    g = torch.from_numpy(u8).float().mean(-1)[None, None]
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)[None, None]
    e = (F.conv2d(g, kx, padding=1) ** 2 + F.conv2d(g, kx.transpose(-1, -2), padding=1) ** 2).sqrt()[0, 0]
    e = (e / e.amax().clamp_min(1) * 255 * 1.5).clamp(0, 255).byte().numpy()
    return np.repeat(e[..., None], 3, -1)


def fake_depth(u8):
    g = torch.from_numpy(u8).float().mean(-1)[None, None]
    g = F.avg_pool2d(g, 31, 1, 15)
    g = (g - g.min()) / (g.max() - g.min() + 1e-6) * 255
    return np.repeat(g[0, 0].byte().numpy()[..., None], 3, -1)


def run_cov(a):
    from t2_build import CAL
    from jevlab import JevLab
    from jevfull import FullEval, draw
    from jeveration.images import to_uint8, to_gray
    from jeveration.pipeline import i2i_texts
    from jeveration.prompts import vision_tokens
    from jeveration.dense import resize_for_vision
    os.makedirs(COV, exist_ok=True)
    t0 = time.time()
    lab = JevLab(visual=True)
    m = lab.model
    ev = FullEval(lab)
    cv = Cov()
    saved = []

    def grab(mod, args, kwargs):
        saved.append(([x.detach().cpu() if torch.is_tensor(x) else x for x in args],
                      {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in kwargs.items()}))
    h = m.head.register_forward_pre_hook(grab, with_kwargs=True)
    for name in ("code_wide",):
        mod = getattr(m, name)

        def pre(mm, args, key="gen." + name):
            with torch.autocast("cuda", enabled=False):
                x = args[0].detach().float().reshape(-1, mm.weight.shape[1])
                c = cv.c.get(key)
                if c is None:
                    cv.c[key] = [x.T @ x, x.shape[0]]
                else:
                    c[0] += x.T @ x
                    c[1] += x.shape[0]
        cv.hooks.append(mod.register_forward_pre_hook(pre))
    lg = lab.logits(CAL, [7000 + i for i in range(len(CAL))], batch=4)
    codes = torch.stack([draw(l, 7000 + i) for i, l in enumerate(lg)])
    h.remove()
    cv.dump({"gen.code_wide": [list(m.code_wide.weight.shape), 0.0]})
    torch.save(codes, W + "/cal_codes.pt")
    print(f"[{time.time() - t0:.0f}s] generator pass, {len(saved)} head calls", flush=True)
    del m.lm
    torch.cuda.empty_cache()
    # ---- image head replay
    cv.attach("head.", m.head)
    fp = fingerprints("head.", m.head)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for args, kw in saved:
            m.head(*[x.to(lab.dev) if torch.is_tensor(x) else x for x in args], **{k: (v.to(lab.dev) if torch.is_tensor(v) else v) for k, v in kw.items()})
    cv.dump(fp)
    del saved
    print(f"[{time.time() - t0:.0f}s] head", flush=True)
    # ---- decoders
    codec = ev.codec()
    cv.attach("dec.", codec.decoder)
    cv.attach("src.", codec.source_decoder)
    imgs = []
    with torch.no_grad():
        for s in range(0, len(CAL), 4):
            imgs.append(to_uint8(codec.decode(codes[s:s + 4].to(lab.dev), CAL[s:s + 4])))
        imgs = np.concatenate(imgs)
        tasks = ["hed", "depth", "colorize", "anime", "ghibli", "watercolor"]
        for i in range(48):
            task = tasks[i % 6]
            u8 = imgs[i]
            srcimg = sobel(u8) if task == "hed" else fake_depth(u8) if task == "depth" else to_gray(u8) if task == "colorize" else u8
            cond = torch.from_numpy(np.ascontiguousarray(srcimg))[None].permute(0, 3, 1, 2).float().div(255).to(lab.dev)
            tid = torch.tensor([ev.config.DECODER_TASK_ID[task]], dtype=torch.long, device=lab.dev)
            codec.decode(codes[i:i + 1].to(lab.dev), [i2i_texts(task, CAL[i], 0)[1]], cond, tid)
    fp = {**fingerprints("dec.", codec.decoder), **fingerprints("src.", codec.source_decoder)}
    cv.dump(fp)
    np.save(W + "/cal_images.npy", imgs)
    del codec
    torch.cuda.empty_cache()
    print(f"[{time.time() - t0:.0f}s] decoders", flush=True)
    # ---- vision tower
    cv.attach("vis.", m.visual)
    with torch.no_grad():
        for i, u8 in enumerate(imgs):
            for v in ([u8] + ([to_gray(u8), sobel(u8), fake_depth(u8)] if i < 24 else [])):
                vision_tokens(m.visual, torch.from_numpy(np.ascontiguousarray(v))[None].to(lab.dev))
            if i < 24:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = resize_for_vision(torch.from_numpy(u8)[None].to(lab.dev))
                    vision_tokens(m.visual, x)
    cv.dump(fingerprints("vis.", m.visual))
    print(f"[{time.time() - t0:.0f}s] vision; done", flush=True)


def run_cov2(a):
    from t2_build import CAL
    from jeveration import config
    from jeveration.images import to_uint8, to_gray
    from jeveration.pipeline import i2i_texts
    from jeveration.tokenizer import ImageCodec
    dev = torch.device("cuda")
    codes = torch.load(W + "/cal_codes.pt")
    imgs = np.load(W + "/cal_images.npy")
    codec = ImageCodec(ROOT + "/models/tatitok", ROOT + "/models/clip").to(dev)
    codec.load_decoder(ROOT + "/models/official/source_decoder512.pt")
    codec.load_source_decoder(ROOT + "/models/official/source_decoder512.pt")
    cv = Cov()
    cv.attach("dec.", codec.decoder, mha_only=True)
    cv.attach("src.", codec.source_decoder, mha_only=True)
    cv.attach("clip.", codec.clip.transformer)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(CAL), 4):
            codec.decode(codes[s:s + 4].to(dev), CAL[s:s + 4])
        tasks = ["hed", "depth", "colorize", "anime", "ghibli", "watercolor"]
        for i in range(48):
            task = tasks[i % 6]
            u8 = imgs[i]
            srcimg = sobel(u8) if task == "hed" else fake_depth(u8) if task == "depth" else to_gray(u8) if task == "colorize" else u8
            cond = torch.from_numpy(np.ascontiguousarray(srcimg))[None].permute(0, 3, 1, 2).float().div(255).to(dev)
            tid = torch.tensor([config.DECODER_TASK_ID[task]], dtype=torch.long, device=dev)
            codec.decode(codes[i:i + 1].to(dev), [i2i_texts(task, CAL[i], 0)[1]], cond, tid)
    fp = {**fingerprints("dec.", codec.decoder), **fingerprints("src.", codec.source_decoder), **fingerprints("clip.", codec.clip.transformer)}
    cv.dump(fp)
    print(f"[{time.time() - t0:.0f}s] decoder attention + CLIP text: done", flush=True)


_F32 = {}


def f32_tensor(name):
    if not _F32:
        sys.path.insert(0, ROOT + "/src/llama.cpp-prism/gguf-py")
        import gguf
        r = gguf.GGUFReader(F32_IMG)
        _F32.update({t.name: t for t in r.tensors})
    t = _F32[name]
    return torch.from_numpy(np.asarray(t.data, dtype=np.float32).copy()).reshape(int(t.shape[1]), int(t.shape[0])) if len(t.shape) == 2 else None



# ---- sources of the full-precision weights ----------------------------------------------------------------------------------
def sources():
    from safetensors import safe_open
    ck = torch.load(ROOT + "/models/official/jeveration.pt", map_location="cpu", mmap=True, weights_only=True)["ema"]
    sd = torch.load(ROOT + "/models/official/source_decoder512.pt", map_location="cpu", mmap=True, weights_only=True)
    sd = sd.get("ema_plain", sd)
    return ck, sd


def weight_for(key, ck, sd, qwv):
    """cov key -> (gguf/image name or vision module name, fp32 weight [out, in])"""
    grp, n = key.split(".", 1)
    if grp == "head":
        return "head." + n + ".weight", ck["head." + n + ".weight"].float()
    if grp == "gen":
        return n + ".weight", ck[n + ".weight"].float()
    if grp in ("dec", "src"):
        return None, None                     # resolved by value below
    if grp == "vis":
        return n, qwv(n)


def run_quant(a):
    import glob
    from jevlab import QwenWeights
    os.makedirs(Q, exist_ok=True)
    dev = torch.device(a.device)
    torch.set_num_threads(int(os.environ.get("TQ_THREADS", "6")))
    ck, sd = sources()
    qw = QwenWeights()

    def qwv(n):
        for k in (f"model.visual.{n}.weight", f"visual.{n}.weight"):
            try:
                return torch.from_numpy(np.ascontiguousarray(qw[k])).float()
            except Exception:  # noqa: BLE001
                pass
        raise KeyError(n)
    # decoder: map module keys to the checkpoint keys by value
    sd2 = {k: v for k, v in sd.items() if v.dim() >= 2 and v.numel() >= 400_000}
    fps = {}
    for k, v in sd2.items():
        w = v.float().reshape(v.shape[0], -1)
        fps.setdefault(tuple(w.shape), []).append((k, float(w.reshape(-1)[:4096].double().sum())))
    groups = {}
    for f in sorted(glob.glob(COV + "/*.pt")):
        key = os.path.basename(f)[:-3]
        d = torch.load(f, mmap=True)
        grp = key.split(".")[0]
        if grp in ("dec", "src"):
            shp, s = d["fp"]
            cands = fps.get((shp[0], int(np.prod(shp[1:]))), [])
            best = min(cands, key=lambda c: abs(c[1] - s)) if cands else None
            assert best and abs(best[1] - s) < 1e-3 * (abs(s) + 1), (key, shp, s, cands[:3])
            name, src_key = "decoder." + best[0], ("dec", best[0])
        else:
            name, src_key = None, ("key", key)
            if grp == "head":
                name = "head." + key.split(".", 1)[1] + ".weight"
            elif grp == "gen":
                name = key.split(".", 1)[1] + ".weight"
            elif grp == "clip":
                rest = key.split(".", 1)[1]
                name = "clip.transformer." + (rest[:-len(".in_proj")] + ".in_proj_weight" if rest.endswith(".in_proj") else rest + ".weight")
                src_key = ("f32", name)
            else:
                name = key.split(".", 1)[1]
        groups.setdefault(name, {"files": [], "src": src_key})["files"].append(f)
        del d

    def load_group(name, g):
        kind, k = g["src"]
        if kind == "dec":
            w = sd[k].float().reshape(sd[k].shape[0], -1)
        elif kind == "f32":
            w = f32_tensor(k)
        else:
            w = weight_for(k, ck, sd, qwv)[1]
        C, n = 0, 0
        for f in g["files"]:
            d = torch.load(f)
            C = C + d["C"].double().to(dev)
            n += d["n"]
            del d
        return w, C, n
    fmts = a.fmts.split(",")
    log = []
    t0 = time.time()
    for name, g in groups.items():
        if a.only and not name.startswith(tuple(a.only.split(","))):
            continue
        out = f"{Q}/{name}.pt"
        if os.path.exists(out) and not a.force:
            continue
        w, C, nn_ = load_group(name, g)
        Wt = w.to(dev)
        C = (C / nn_).float()
        C = C / C.diagonal().mean()
        row, res = {"name": name, "shape": list(Wt.shape)}, {}
        for fmt in ["Q8_0", "Q4_0"]:
            Wq, _ = T.block_rtn(Wt, fmt)
            row["rtn_" + fmt] = T.rel_err(Wt - Wq, Wt, C)
        for fmt in fmts:
            Wq, d = T.block_gptq(Wt, C, fmt)
            row["gptq_" + fmt] = T.rel_err(Wt - Wq, Wt, C)
            gs = T.QFMT[fmt][0]
            qi = (Wq.view(Wq.shape[0], -1, gs) / torch.where(d == 0, torch.ones_like(d), d)[:, :, None]).round()
            res[fmt] = {"q": qi.view(Wq.shape).to(torch.int8).cpu(), "d": d.half().cpu()}
        torch.save(res, out)
        log.append(row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), f"[{time.time() - t0:.0f}s]", flush=True)
        del Wt, C
        torch.cuda.empty_cache()
    json.dump(log, open(W + "/quant_log.json", "a"))


# ---- packing ----------------------------------------------------------------------------------------------------------------
def pack(q, d, fmt):
    """integers q [rows, cols] and fp16 block scales d [rows, cols / block] -> ggml bytes [rows, ...]"""
    rows = q.shape[0]
    q = q.to(torch.int16)
    dd = d.reshape(-1, 1).to(torch.float16).view(torch.uint8).reshape(-1, 2)
    if fmt == "Q4_0":
        u = (q.reshape(-1, 32) + 8).clamp(0, 15).to(torch.uint8)
        body = torch.cat([dd, u[:, :16] | (u[:, 16:] << 4)], 1)
    elif fmt == "Q5_0":
        u = (q.reshape(-1, 32) + 16).clamp(0, 31).to(torch.int32)
        lo = (u & 15).to(torch.uint8)
        hb = (u >> 4) & 1
        qh = (hb << torch.arange(32, dtype=torch.int32)).sum(1).to(torch.int64)
        qhb = torch.stack([(qh >> (8 * i)) & 255 for i in range(4)], 1).to(torch.uint8)
        body = torch.cat([dd, qhb, lo[:, :16] | (lo[:, 16:] << 4)], 1)
    elif fmt == "Q8_0":
        body = torch.cat([dd, q.reshape(-1, 32).clamp(-127, 127).to(torch.int8).view(torch.uint8)], 1)
    elif fmt == "Q2_0":
        u = (q.reshape(-1, 64) + 1).clamp(0, 3).to(torch.uint8).reshape(-1, 16, 4)
        body = torch.cat([dd, u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)], 1)
    else:
        raise ValueError(fmt)
    return body.reshape(rows, -1).numpy()


def packed(q, d, fmt, gguf, quants):
    raw = pack(q, d, fmt)
    back = quants.dequantize(raw, getattr(gguf.GGMLQuantizationType, fmt)).reshape(q.shape)
    want = (q.float().view(q.shape[0], -1, T.QFMT[fmt][0]) * d.float()[:, :, None]).view(q.shape).numpy()
    assert np.abs(back - want).max() <= 1e-6 * (np.abs(want).max() + 1e-12), (fmt, float(np.abs(back - want).max()))
    return raw


def run_write(a):
    sys.path.insert(0, ROOT + "/src/llama.cpp-prism/gguf-py")
    import gguf
    from gguf import quants
    from build_tiny import copy_kv, as_float, quantize
    QT = gguf.GGMLQuantizationType
    out = a.out or W + "/gguf"
    os.makedirs(out, exist_ok=True)
    want = {"head": a.head, "decoder": a.decoder, "code_wide": a.misc, "clip": a.clip}
    # ---- image part
    if a.part in ("image", "both"):
        write_image(a, gguf, quants, QT, copy_kv, as_float, quantize, want, out)
    if a.part in ("mmproj", "both") and a.vision != "keep":
        write_mmproj(a, gguf, quants, QT, copy_kv, as_float, out)


def write_image(a, gguf, quants, QT, copy_kv, as_float, quantize, want, out):
    src, ref = gguf.GGUFReader(F32_IMG), {t.name: t.tensor_type.name for t in gguf.GGUFReader(T1_IMG).tensors}
    path = f"{out}/image-{a.tag}.gguf"
    w = gguf.GGUFWriter(path, arch=src.fields["general.architecture"].contents())
    copy_kv(src, w)
    nb = {}
    for t in src.tensors:
        n, grp = t.name, t.name.split(".")[0]
        fmt = want.get(grp)
        qf = f"{Q}/{n}.pt"
        if grp == "head" and not (n.startswith("head.blocks.") or (a.head_inp and n == "head.inp.weight")):
            fmt = None
        elif grp == "head" and n == "head.inp.weight":
            fmt = a.head_inp
        if grp == "head" and fmt and a.head_qkv and ".qkv." in n:
            fmt = a.head_qkv
        if grp == "clip" and fmt and a.clip_q2 and re.search(a.clip_q2, n):
            fmt = "Q2_0"
        if grp == "decoder" and fmt and a.dec_q2 and re.search(a.dec_q2, n) and not n.endswith("attn.out_proj.weight"):
            fmt = "Q2_0"
        for od in (a.qdirs.split(",") if a.qdirs else []):     # e.g. quantization-aware results, searched before the GPTQ files
            if fmt and os.path.exists(f"{od}/{n}.pt") and fmt in torch.load(f"{od}/{n}.pt"):
                qf = f"{od}/{n}.pt"
                break
        if fmt and fmt != "keep" and os.path.exists(qf):
            r = torch.load(qf)[fmt]
            x = as_float(t)
            raw = packed(r["q"], r["d"], fmt, gguf, quants)
            w.add_tensor(n, raw.reshape(*x.shape[:-1], -1), raw_dtype=getattr(QT, fmt))
            ty = fmt
        elif fmt and fmt != "keep" and grp == "decoder" and n.endswith("attn.out_proj.weight"):
            x = as_float(t)                       # no input statistics (MultiheadAttention calls the weight directly): RTN
            Wq, d = T.block_rtn(x.float(), fmt)
            g_ = T.QFMT[fmt][0]
            qi = (Wq.view(Wq.shape[0], -1, g_) / torch.where(d == 0, torch.ones_like(d), d)[:, :, None]).round().view(Wq.shape).to(torch.int8)
            w.add_tensor(n, packed(qi, d.half(), fmt, gguf, quants), raw_dtype=getattr(QT, fmt))
            ty = fmt + "rtn"
        else:
            rt = ref.get(n, "F32")
            x = as_float(t)
            if rt in ("Q4_0", "Q8_0") and x.dim() >= 2:
                if grp == "clip" and a.clip != "keep":
                    rt = a.clip
                if a.dense and n.startswith(("dense_q_vis.", "dense_heads.")):
                    rt = a.dense
                raw, _ = quantize(x, rt)
                w.add_tensor(n, raw, raw_dtype=getattr(QT, rt))
                ty = rt
            elif rt == "F16" and a.ada != "F16":
                raw, _ = quantize(x, a.ada)
                w.add_tensor(n, raw, raw_dtype=getattr(QT, a.ada))
                ty = a.ada
            elif rt == "F16":
                w.add_tensor(n, x.half().numpy())
                ty = "F16"
            else:
                # F16 only where the engine reads the tensor on the host or as a product's weight: the CUDA add kernel
                # wants both operands in F32 (head.pos and the decoder's positional embeddings are added on the GPU)
                f16 = a.small_f16 and x.numel() >= 4096 and x.dim() >= 2 and (a.pos_f16 or n not in (
                    "head.pos", "decoder.latent_token_positional_embedding", "decoder.text_guidance_positional_embedding"))
                f16 = f16 or (a.tiny_f16 and x.dim() == 1)      # engine widens 1-D F16 to F32 on load (image_net.cpp)
                w.add_tensor(n, (x.half() if f16 else x).numpy())
                ty = "F16" if f16 else "F32"
        nb[(grp, ty)] = nb.get((grp, ty), 0) + 1
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(path, f"{os.path.getsize(path) / 1e9:.4f} GB", {f"{k[0]}:{k[1]}": v for k, v in sorted(nb.items())}, flush=True)


def write_mmproj(a, gguf, quants, QT, copy_kv, as_float, out):
    from jevlab import QwenWeights
    src = gguf.GGUFReader(T1_MMPROJ)
    vq = {}
    import glob
    for f in glob.glob(Q + "/blocks.*.pt") + glob.glob(Q + "/merger*.pt") + glob.glob(Q + "/*.pt"):
        b = os.path.basename(f)[:-3]
        if b.startswith(("head.", "decoder.", "code_wide", "code_head", "clip.")):
            continue
        vq[b] = f
    qw = QwenWeights()
    fpv = {}
    for b in vq:
        for k in (f"model.visual.{b}.weight", f"visual.{b}.weight"):
            try:
                v = np.asarray(qw[k], dtype=np.float32)
                fpv[b] = v
                break
            except Exception:  # noqa: BLE001
                pass
    path = f"{out}/mmproj-{a.tag}.gguf"
    w = gguf.GGUFWriter(path, arch=src.fields["general.architecture"].contents())
    copy_kv(src, w)
    used, nrep = set(), 0
    for t in src.tensors:
        x = as_float(t)
        hit = None
        if t.tensor_type == QT.Q8_0 and x.dim() == 2:
            xs = x.numpy()
            best = None
            for b, v in fpv.items():
                if b in used or v.shape != xs.shape:
                    continue
                e = float(np.abs(v - xs).max() / (np.abs(v).max() + 1e-12))
                if best is None or e < best[0]:
                    best = (e, b)
            if best and best[0] < 0.02:
                hit = best[1]
        if hit and a.vision_keep and re.search(a.vision_keep, hit):
            used.add(hit)
            hit = None                            # stays as in Teveration 1 (Q8_0)
        if hit:
            used.add(hit)
            if a.vision_rtn:
                Wq, d = T.block_rtn(torch.from_numpy(fpv[hit]).float(), a.vision)
                g_ = T.QFMT[a.vision][0]
                r = {"q": (Wq.view(Wq.shape[0], -1, g_) / torch.where(d == 0, torch.ones_like(d), d)[:, :, None]).round().view(Wq.shape).to(torch.int8), "d": d.half()}
            else:
                vf = "Q2_0" if a.vision_q2 and re.search(a.vision_q2, hit) else a.vision
                r = torch.load(vq[hit])[vf]
            vf = vf if not a.vision_rtn else a.vision
            w.add_tensor(t.name, packed(r["q"], r["d"], vf, gguf, quants), raw_dtype=getattr(QT, vf))
            nrep += 1
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type) if t.tensor_type not in (QT.F32, QT.F16) else w.add_tensor(t.name, np.asarray(t.data))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(path, f"{os.path.getsize(path) / 1e9:.4f} GB", f"{nrep} vision tensors replaced of {len(fpv)} quantized", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("cov", "cov2", "quant", "write"))
    ap.add_argument("--fmts", default="Q2_0,Q4_0,Q5_0")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default="")
    ap.add_argument("--head", default="Q4_0")
    ap.add_argument("--decoder", default="Q4_0")
    ap.add_argument("--vision", default="Q4_0")
    ap.add_argument("--misc", default="keep")
    ap.add_argument("--clip", default="keep")
    ap.add_argument("--small-f16", action="store_true")
    ap.add_argument("--head-qkv", default="")
    ap.add_argument("--head-inp", default="")
    ap.add_argument("--qdirs", default="")
    ap.add_argument("--ada", default="F16")
    ap.add_argument("--pos-f16", action="store_true", help="position tables in F16 too (engine casts them, patch 0005 + image_net f32())")
    ap.add_argument("--tiny-f16", action="store_true", help="1-D tensors (norms, biases) in F16, widened on load")
    ap.add_argument("--vision-q2", default="", help="regex on the vision tensor key (e.g. blocks.N.mlp.linear_fc1): GPTQ Q2_0")
    ap.add_argument("--clip-q2", default="", help="regex: CLIP text tower tensors stored as GPTQ Q2_0")
    ap.add_argument("--dec-q2", default="", help="regex: decoder tensors stored as GPTQ Q2_0 (out_proj, RTN-only, never)")
    ap.add_argument("--dense", default="", help="format for dense_q_vis / dense_heads (Q8_0 in T1)")
    ap.add_argument("--vision-rtn", action="store_true")
    ap.add_argument("--vision-keep", default="")
    ap.add_argument("--part", default="both", choices=("image", "mmproj", "both"))
    ap.add_argument("--tag", default="x")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"cov": run_cov, "cov2": run_cov2, "quant": run_quant, "write": run_write}[a.phase](a)


if __name__ == "__main__":
    main()
