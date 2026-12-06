"""The benchmarks of the Jeveration paper, run on Teveration 1 and on the original Jeveration with one harness.

    python benchmarks/standard.py all --who balanced --data D:/AI/jeveration/bench
    python benchmarks/standard.py all --who original --data D:/AI/jeveration/bench --sources D:/AI/jeveration
    python benchmarks/standard.py report --data D:/AI/jeveration/bench

Text-to-image (paper, table 1)
    geneval   553 prompts x 4 pictures, object detector + CLIP colour check       (Ghosh et al. 2023)
    hps       HPSv2.1 on the 3,200 HPDv2 benchmark prompts                         (Wu et al. 2023)
    dpg       DPG-Bench, 1,064 prompts as 2 x 2 grids, mPLUG question answering    (Hu et al. 2024)
Dense prediction (table 3)
    nyu       the 654 NYUv2 test pictures against ground truth: 13-class mIoU, depth error and delta1, normal angle
Image-to-image (table 2)
    i2i       structure fidelity on photos: HED edge F1, depth delta1, Canny F1 for colorization

--who is small | balanced | high (the GGUF files in the engine) or original (PyTorch, from the source files).
Every model answers a request with the SAME random state and the same sampling draw per code position (made here from
the request's number), so two models differ only where their code distributions differ.

What differs from the papers' own protocols is listed in PROTOCOL below and written into the report. In short: the
GenEval detector is the Mask2Former Swin-S COCO checkpoint of its authors (through transformers) instead of the mmdet
retraining of the same network, and the image-to-image set is 341 COCO val2017 photos, because the paper's held-out set
and its paired style targets are not published. The original is measured with the same harness, so the comparison
between the two models is like for like; its published numbers are printed next to it as a check of the harness.

Data (--data): geneval_src (github.com/djghosh13/geneval), ella_src (github.com/TencentQQGYLab/ELLA, dpg_bench),
hps/HPS_v2.1_compressed.pt + hps/HPDv2/benchmark, m2f, clip_l14, mplug, nyuv2 (tanganke/nyuv2, val split), coco.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "research"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MASK_PROB, STATE_NOISE, N_CODES = 0.6, 0.1, 128          # jeveration/config.py
SUITE_BASE = {"geneval": 1_000_000, "hps": 2_000_000, "dpg": 3_000_000, "i2i": 4_000_000}
PAPER = {"geneval": 0.74, "hps": 28.06, "dpg": 78.24, "miou": 67.7, "depth_abs": 0.267, "delta1": 0.898, "normal_mean": 24.2,
         "i2i_hed": 0.880, "i2i_depth": 0.802, "i2i_colorize": 0.937}
NAMES = {"original": "Jeveration (original)", "small": "Teveration 1 small", "balanced": "Teveration 1 balanced", "high": "Teveration 1 high"}
PROTOCOL = [
    "Random state and sampling draw of every picture are made from the request's number and shared by all models.",
    "GenEval: detector is facebook/mask2former-swin-small-coco-instance run through transformers with mmdet's instance "
    "post-processing (the official script uses mmdet's own retraining of the same network); thresholds, counting, colour and "
    "position rules are the official ones.",
    "HPSv2.1: HPS_v2.1_compressed.pt on the four HPDv2 benchmark styles, 800 prompts each, one picture per prompt; mean of the four.",
    "DPG-Bench: official questions and scoring rule with the mPLUG VQA model, four pictures per prompt.",
    "NYUv2: the 654 test pictures at 288 x 384 with 13 classes (the multi-task version of the set); mIoU from the confusion "
    "matrix of the whole set, depth and normals over valid pixels.",
    "Image-to-image: 341 COCO val2017 photos with their first caption. The condition (HED edges, Depth Anything V2 depth, grey "
    "picture) is computed from the photo; the output's structure is compared with the photo's. The paper's own held-out set and "
    "its paired style targets are not published, so its style PSNR is not measured.",
]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---- requests ------------------------------------------------------------------------------------------------------------------
def requests(suite, data, limit=0):
    """-> list of (name, prompt, number); the number seeds the request's random state and draw"""
    out = []
    if suite == "geneval":
        meta = [json.loads(l) for l in open(os.path.join(data, "geneval_src", "prompts", "evaluation_metadata.jsonl"), encoding="utf-8")]
        out = [(f"{i:05d}_{k}", m["prompt"], i * 4 + k) for i, m in enumerate(meta) for k in range(4)]
    elif suite == "hps":
        n = 0
        for style in ("anime", "concept-art", "paintings", "photo"):
            for i, p in enumerate(json.load(open(os.path.join(data, "hps", "HPDv2", "benchmark", style + ".json"), encoding="utf-8"))):
                out.append((f"{style}_{i:04d}", p, n))
                n += 1
    elif suite == "dpg":
        files = sorted(glob.glob(os.path.join(data, "ella_src", "dpg_bench", "prompts", "*.txt")))
        for i, f in enumerate(files):
            text = open(f, encoding="utf-8").read().strip()
            out += [(f"{os.path.basename(f)[:-4]}__{k}", text, i * 4 + k) for k in range(4)]
    if limit:
        step = max(1, len(out) // limit)
        out = out[::step][:limit] if suite != "dpg" and suite != "geneval" else out[:limit - limit % 4 or 4]
    return [(n, p, SUITE_BASE[suite] + s) for n, p, s in out]


class Randoms:
    """the random state [128, 64], its number of masked positions and the sampling draw [128] of request `number`"""

    def __init__(self, image_gguf):
        # read with the package's own GGUF parser: gguf-py from pip does not know every tensor type of the files
        import struct
        from teveration.engine import gguf_header
        h = gguf_header(image_gguf)
        t = {}
        for name, raw, off in h["tensors"]:
            key = name.split(".", 1)[1] if name.startswith("img.") else name
            if key not in ("gen.mask_emb", "gen.codebook_std"):
                continue
            nd = struct.unpack_from("<I", raw, 0)[0]
            dims = struct.unpack_from(f"<{nd}Q", raw, 4)
            typ = struct.unpack_from("<I", raw, 4 + 8 * nd)[0]
            dt = {0: np.float32, 1: np.float16}[typ]
            t[key] = np.fromfile(image_gguf, dt, int(np.prod(dims)), offset=h["data"] + off).astype(np.float32)
        self.mask = t["gen.mask_emb"].reshape(-1)
        self.cb = t["gen.codebook_std"].reshape(-1, self.mask.shape[0])
        assert self.cb.shape == (8192, 64), self.cb.shape

    def __call__(self, number):
        g = np.random.default_rng(int(number))
        masked = g.random(N_CODES) < MASK_PROB
        codes = g.integers(0, self.cb.shape[0], N_CODES)
        state = np.where(masked[:, None], self.mask[None], self.cb[codes])
        state = math.sqrt(1 - STATE_NOISE ** 2) * state + STATE_NOISE * g.standard_normal(state.shape)
        return state.astype(np.float32), int(masked.sum()), g.random(N_CODES).astype(np.float32)


def image_gguf(a):
    from teveration.engine import GGUF, find_model
    return os.path.join(find_model(a.model, vision=False, quality="balanced"), GGUF["image"])


def save_png(arr, path):
    Image.fromarray(arr).save(path + ".tmp.png", compress_level=1)
    os.replace(path + ".tmp.png", path)


def draw_codes(logits, u):
    """logits [B, 128, K] torch, u [B, 128] -> codes [B, 128]: the first code whose cumulative probability reaches u"""
    import torch
    p = torch.softmax(logits.double(), -1).cumsum(-1)
    return (p < torch.as_tensor(u, dtype=torch.float64, device=p.device)[..., None]).sum(-1).clamp_max(logits.shape[-1] - 1)


# ---- the two models ----------------------------------------------------------------------------------------------------------
class Engine:
    def __init__(self, a, vision=False):
        from teveration import Teveration
        self.tev = Teveration(model=a.model, device=a.device, quality=a.who, vision=vision)

    def t2i(self, todo, rnd, write):
        for name, prompt, number in todo:
            st, k, u = rnd(number)
            write(name, self.tev.text_to_image([prompt], state=st[None], k_masked=np.array([k]), u=u[None])[0])

    def i2i(self, src, task, caption, st, k, u):
        return self.tev.image_to_image(src[None], task, captions=[caption], state=st[None], k_masked=np.array([k]), u=u[None])[0]

    def dense(self, image):
        d = self.tev.dense_predict(image[None])
        return d["seg"][0], d["depth"][0], d["normal"][0]

    def close(self):
        self.tev.close()


class Original:
    """the source model in PyTorch (research/jevlab.py). The generator and the decoders do not fit a 12 GB card together:
    codes first, pictures after the generator is freed."""

    def __init__(self, a, vision=False):
        import torch
        os.environ["TEVERATION_SOURCES"] = a.sources
        from jevlab import JevLab
        self.torch, self.a = torch, a
        self.lab = JevLab(visual=vision)
        self.lab.model.head.to(torch.bfloat16)
        self.dev = self.lab.dev

    def codes(self, prompts, rs, batch=4):
        torch, lab, out = self.torch, self.lab, []
        for b in range(0, len(prompts), batch):
            ids, mask = lab.ptok(prompts[b:b + batch])
            r = rs[b:b + batch]
            state = torch.from_numpy(np.stack([x[0] for x in r])).to(self.dev)
            t = torch.tensor([x[1] / N_CODES for x in r], dtype=torch.float32, device=self.dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                proj, u = lab.model.decide(ids.to(self.dev), mask.to(self.dev), state, t)
                lg = lab.model.code_head(proj.float()) + lab.model.code_wide(u.float())
            out.append(draw_codes(lg.float(), np.stack([x[2] for x in r])).cpu())
        return torch.cat(out)

    def free(self):
        import gc
        del self.lab.model
        self.lab = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def codec(self):
        from jeveration.tokenizer import ImageCodec
        m = self.a.sources + "/models/"
        c = ImageCodec(m + "tatitok", m + "clip").to("cuda")
        c.load_decoder(m + "official/source_decoder512.pt")
        c.load_source_decoder(m + "official/source_decoder512.pt")
        return c

    def t2i(self, todo, rnd, write, cache):
        torch = self.torch
        codes = np.load(cache) if os.path.exists(cache) else None
        if codes is None or len(codes) != len(todo):
            parts, t0 = [], time.time()
            for b in range(0, len(todo), 64):
                chunk = todo[b:b + 64]
                parts.append(self.codes([p for _, p, _ in chunk], [rnd(s) for _, _, s in chunk]))
                if b % 640 == 0:
                    log(f"  original codes {b + len(chunk)} of {len(todo)}, {(time.time() - t0) / (b + len(chunk)):.2f} s each")
            codes = torch.cat(parts).numpy().astype(np.int16)
            np.save(cache, codes)
        self.free()
        from jeveration.images import to_uint8
        codec = self.codec()
        with torch.no_grad():
            for b in range(0, len(todo), 4):
                im = to_uint8(codec.decode(torch.from_numpy(codes[b:b + 4].astype(np.int64)).to("cuda"), [p for _, p, _ in todo[b:b + 4]]))
                for (name, _, _), x in zip(todo[b:b + 4], im):
                    write(name, np.asarray(x))

    def i2i_codes(self, src, task, caption, st, k, u):
        torch, lab = self.torch, self.lab
        from jeveration.pipeline import i2i_texts
        from jeveration.prompts import build_prefix, vision_tokens
        instr, _ = i2i_texts(task, caption, 0)
        with torch.no_grad():
            vis, grid = vision_tokens(lab.model.visual, torch.from_numpy(src)[None].to(self.dev))
            prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(instr)])
            state = torch.from_numpy(st)[None].to(self.dev)
            t = torch.tensor([k / N_CODES], dtype=torch.float32, device=self.dev)
            lg = lab.model.code_logits(None, None, state, t, prefix)
        return draw_codes(lg.float(), u[None])[0].cpu().numpy()

    def i2i_render(self, codec, codes, src, task, caption):
        torch = self.torch
        from jeveration import config
        from jeveration.images import to_uint8
        from jeveration.pipeline import i2i_texts
        cond = torch.from_numpy(src)[None].permute(0, 3, 1, 2).float().div(255).to("cuda")
        tid = torch.tensor([config.DECODER_TASK_ID[task]], dtype=torch.long, device="cuda")
        with torch.no_grad():
            return np.asarray(to_uint8(codec.decode(torch.from_numpy(codes.astype(np.int64))[None].to("cuda"), [i2i_texts(task, caption, 0)[1]], cond, tid))[0])

    def dense(self, image):
        torch, lab = self.torch, self.lab
        import torch.nn.functional as F
        from jeveration import config
        from jeveration.dense import resize_for_vision, to_predictions
        from jeveration.prompts import build_prefix, vision_tokens
        im = torch.from_numpy(image)[None].to(self.dev)
        size, tasks = tuple(im.shape[1:3]), config.DENSE_TASKS
        x = resize_for_vision(im).repeat(len(tasks), 1, 1, 1)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vis, grid = vision_tokens(lab.model.visual, x)
            prefix = build_prefix(lab.model.lm, lab.sptok, vis, grid, [lab.sptok.encode(config.DENSE_INSTRUCTIONS[t], cut=False) for t in tasks])
            hq = lab.model.dense_states(prefix, vis, grid, len(lab.sptok.head_ids))
            raw = {t: F.interpolate(lab.model.dense_readout(t, hq[j:j + 1]).float(), size=size, mode="bilinear", align_corners=False) for j, t in enumerate(tasks)}
        o = {t: to_predictions(t, v)[0].cpu().numpy() for t, v in raw.items()}
        return o["seg"].astype(np.uint8), o["depth"].astype(np.float32), o["normal"].astype(np.float32)

    def close(self):
        if self.lab is not None:
            self.free()


def model(a, vision=False):
    return Original(a, vision) if a.who == "original" else Engine(a, vision)


def folder(a, suite):
    d = os.path.join(a.out, a.who, suite)
    os.makedirs(d, exist_ok=True)
    return d


def save_scores(a, suite, scores):
    scores = dict(scores, who=a.who, time=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(scores, open(os.path.join(a.out, a.who, suite + ".json"), "w"), indent=1)
    log("SCORE", a.who, suite, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in scores.items() if not isinstance(v, (dict, list))}))


def have(a, suite):
    return os.path.exists(os.path.join(a.out, a.who, suite + ".json")) and not a.limit and not a.redo


# ---- text-to-image: pictures ---------------------------------------------------------------------------------------------------
def gen(a, suites):
    jobs = []
    for s in suites:
        d = folder(a, s)
        todo = [r for r in requests(s, a.data, a.limit) if not os.path.exists(os.path.join(d, r[0] + ".png"))]
        if todo:
            jobs.append((s, d, todo))
    if not jobs:
        return
    rnd = Randoms(image_gguf(a))
    m = model(a)
    for s, d, todo in jobs:
        t0 = time.time()
        log(f"{a.who} {s}: {len(todo)} pictures")
        done = [0]

        def write(name, arr, d=d, done=done, t0=t0):
            save_png(arr, os.path.join(d, name + ".png"))
            done[0] += 1
            if done[0] % 500 == 0:
                log(f"  {done[0]} pictures, {(time.time() - t0) / done[0]:.2f} s each")
        if a.who == "original":
            cache = os.path.join(a.out, a.who, s + "_codes.npy")
            if os.path.exists(cache) and len(todo) != len(requests(s, a.data, a.limit)):
                os.remove(cache)                                  # a partial rerun: the cached codes belong to another list
            m.t2i(todo, rnd, write, cache)
            m = model(a) if s != jobs[-1][0] else None
        else:
            m.t2i(todo, rnd, write)
        log(f"{a.who} {s}: done in {time.time() - t0:.0f} s")
    if m is not None:
        m.close()


# ---- GenEval -------------------------------------------------------------------------------------------------------------------
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]


class Detector:
    """Mask2Former Swin-S, COCO instances, with mmdet's post-processing: the 100 best (query, class) pairs, each a mask, a box
    around it, and score = class probability x mean mask probability inside the mask"""

    def __init__(self, path):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch = torch
        self.proc = AutoImageProcessor.from_pretrained(path)
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(path).cuda().eval()
        self.labels = [self.net.config.id2label[i] for i in range(len(self.net.config.id2label))]

    def __call__(self, image):
        torch = self.torch
        import torch.nn.functional as F
        w, h = image.size
        x = self.proc(images=image, return_tensors="pt")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = self.net(pixel_values=x["pixel_values"].cuda())
        cls, masks = o.class_queries_logits[0].float(), o.masks_queries_logits[0].float()
        n_cls = cls.shape[-1] - 1
        scores, idx = cls.softmax(-1)[:, :n_cls].flatten().topk(100, sorted=False)
        labels, q = idx % n_cls, idx // n_cls
        m = F.interpolate(masks[q][None], size=x["pixel_values"].shape[-2:], mode="bilinear", align_corners=False)
        m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)[0]
        binary = m > 0
        ms = (m.sigmoid() * binary).flatten(1).sum(1) / (binary.flatten(1).sum(1) + 1e-6)
        det = (scores * ms).cpu().numpy()
        binary, labels = binary.cpu().numpy(), labels.cpu().numpy()
        out = {}
        for i in range(len(det)):
            ys, xs = np.where(binary[i])
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, det[i]], np.float32) if len(xs) else np.array([0, 0, 0, 0, det[i]], np.float32)
            out.setdefault(int(labels[i]), []).append((box, binary[i]))
        return out


class ColorJudge:
    """CLIP ViT-L/14 zero-shot colour of an object cut out by its mask on a grey background (the official check)"""

    def __init__(self, path):
        import open_clip
        import torch
        self.torch = torch
        self.net, _, self.tf = open_clip.create_model_and_transforms("ViT-L-14", pretrained=os.path.join(path, "open_clip_model.safetensors"), force_quick_gelu=True)
        self.net = self.net.cuda().eval()
        self.tok = open_clip.get_tokenizer("ViT-L-14")
        self.clf = {}

    def classifier(self, classname):
        torch = self.torch
        if classname not in self.clf:
            rows = []
            with torch.no_grad():
                for c in COLORS:
                    texts = [f"a photo of a {c} {classname}", f"a photo of a {c}-colored {classname}", f"a photo of a {c} object"]
                    e = torch.nn.functional.normalize(self.net.encode_text(self.tok(texts).cuda()), dim=-1).mean(0)
                    rows.append(e / e.norm())
            self.clf[classname] = torch.stack(rows, 1)
        return self.clf[classname]

    def __call__(self, image, objects, classname):
        torch = self.torch
        blank = Image.new("RGB", image.size, color="#999")
        crops = []
        for box, mask in objects:
            im = Image.composite(image, blank, Image.fromarray(mask))
            crops.append(self.tf(im.crop(tuple(float(v) for v in box[:4]))))
        with torch.no_grad():
            f = torch.nn.functional.normalize(self.net.encode_image(torch.stack(crops).cuda()), dim=-1)
            pred = (100.0 * f @ self.classifier(classname)).argmax(1)
        return [COLORS[int(i)] for i in pred]


def geneval_position(obj_a, obj_b, threshold=0.1):
    boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
    center_a, center_b = boxes.mean(axis=-2)
    dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
    offset = center_a - center_b
    revised = np.maximum(np.abs(offset) - threshold * (dim_a + dim_b), 0) * np.sign(offset)
    if np.all(np.abs(revised) < 1e-3):
        return set()
    dx, dy = revised / np.linalg.norm(offset)
    rel = set()
    if dx < -0.5:
        rel.add("left of")
    if dx > 0.5:
        rel.add("right of")
    if dy < -0.5:
        rel.add("above")
    if dy > 0.5:
        rel.add("below")
    return rel


def geneval_judge(image, objects, meta, colour):
    """the official rule (evaluation/evaluate_images.py, evaluate)"""
    correct, groups = True, []
    for req in meta.get("include", []):
        name, matched = req["class"], True
        found = objects.get(name, [])[:req["count"]]
        if len(found) < req["count"]:
            correct = matched = False
        else:
            if "color" in req:
                if colour(image, found, name).count(req["color"]) < req["count"]:
                    correct = matched = False
            if "position" in req and matched:
                expected, target = req["position"]
                if groups[target] is None:
                    correct = matched = False
                else:
                    for obj in found:
                        for tobj in groups[target]:
                            if expected not in geneval_position(obj, tobj):
                                correct = matched = False
                                break
                        if not matched:
                            break
        groups.append(found if matched else None)
    for req in meta.get("exclude", []):
        if len(objects.get(req["class"], [])) >= req["count"]:
            correct = False
    return correct


def score_geneval(a):
    d = folder(a, "geneval")
    src = os.path.join(a.data, "geneval_src")
    meta = [json.loads(l) for l in open(os.path.join(src, "prompts", "evaluation_metadata.jsonl"), encoding="utf-8")]
    names = [l.strip() for l in open(os.path.join(src, "evaluation", "object_names.txt"), encoding="utf-8")]
    det, colour = Detector(os.path.join(a.data, "m2f")), ColorJudge(os.path.join(a.data, "clip_l14"))
    assert len(det.labels) == len(names) == 80, (len(det.labels), len(names))
    rows = []
    for name, _, _ in requests("geneval", a.data, a.limit):
        m = meta[int(name[:5])]
        image = Image.open(os.path.join(d, name + ".png")).convert("RGB")
        raw = det(image)
        thr = 0.9 if m["tag"] == "counting" else 0.3
        objects = {}
        for ci, cname in enumerate(names):
            got = sorted([o for o in raw.get(ci, []) if o[0][4] > thr], key=lambda o: -o[0][4])[:16]
            if got:
                objects[cname] = got
        rows.append((m["tag"], int(name[:5]), geneval_judge(image, objects, m, colour)))
    tags = {}
    for tag, _, ok in rows:
        tags.setdefault(tag, []).append(ok)
    per = {t: float(np.mean(v)) for t, v in tags.items()}
    save_scores(a, "geneval", {"geneval": float(np.mean(list(per.values()))), "pictures": len(rows), "correct_pictures": float(np.mean([r[2] for r in rows])),
                               "tasks": per, "per_picture": [[r[1], int(r[2])] for r in rows]})


# ---- HPSv2.1 -------------------------------------------------------------------------------------------------------------------
def score_hps(a):
    import open_clip
    import torch
    d = folder(a, "hps")
    net, _, tf = open_clip.create_model_and_transforms("ViT-H-14", pretrained=None, precision="fp32")
    ck = torch.load(os.path.join(a.data, "hps", "HPS_v2.1_compressed.pt"), map_location="cpu", weights_only=True)
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net = net.cuda().eval()
    tok = open_clip.get_tokenizer("ViT-H-14")
    reqs = requests("hps", a.data, a.limit)
    scores = {}
    with torch.no_grad(), torch.autocast("cuda"):
        for b in range(0, len(reqs), 32):
            chunk = reqs[b:b + 32]
            im = torch.stack([tf(Image.open(os.path.join(d, n + ".png")).convert("RGB")) for n, _, _ in chunk]).cuda()
            fi = torch.nn.functional.normalize(net.encode_image(im).float(), dim=-1)
            ft = torch.nn.functional.normalize(net.encode_text(tok([p for _, p, _ in chunk]).cuda()).float(), dim=-1)
            for (n, _, _), s in zip(chunk, (fi * ft).sum(-1).tolist()):
                scores.setdefault(n.rsplit("_", 1)[0], []).append(100.0 * s)
    per = {k: float(np.mean(v)) for k, v in scores.items()}
    save_scores(a, "hps", {"hps": float(np.mean(list(per.values()))), "pictures": len(reqs), "styles": per,
                           "per_picture": [round(x, 3) for v in scores.values() for x in v]})


# ---- DPG-Bench -----------------------------------------------------------------------------------------------------------------
def dpg_questions(csv):
    """item -> (question id -> text, question id -> parents, question id -> tuple); as prepare_dpg_data of the official script,
    which also skips the first row of the table"""
    import pandas as pd
    q = {}
    for i, line in pd.read_csv(csv).iterrows():
        if i == 0:
            continue
        e = q.setdefault(line.item_id, ({}, {}, {}))
        qid = int(line.proposition_id)
        e[0][qid] = line.question_natural_language
        e[1][qid] = [int(x.strip()) for x in str(line.dependency).split(",")]
        e[2][qid] = line.tuple
    return q


def score_dpg(a):
    tf4 = os.path.join(a.data, "tf4")
    if os.path.isdir(tf4) and not os.environ.get("TEVERATION_DPG_CHILD"):
        # modelscope's mPLUG code needs transformers 4: <data>/tf4 holds one (pip install --target, with tokenizers and
        # huggingface_hub to match), used by a process of its own for this step only
        import subprocess
        env = dict(os.environ, TEVERATION_DPG_CHILD="1", PYTHONPATH=tf4 + os.pathsep + os.environ.get("PYTHONPATH", ""))
        cmd = [sys.executable, os.path.abspath(__file__), "dpg", "--who", a.who, "--data", a.data, "--out", a.out] + (["--limit", str(a.limit)] if a.limit else [])
        if subprocess.run(cmd, env=env).returncode != 0:
            raise RuntimeError("the DPG-Bench step failed in its own process")
        return
    from mplug_vqa import MPlugVQA
    d = folder(a, "dpg")
    questions = dpg_questions(os.path.join(a.data, "ella_src", "dpg_bench", "dpg_bench.csv"))
    vqa = MPlugVQA(os.path.join(a.data, "mplug"))
    reqs = requests("dpg", a.data, a.limit)
    items = sorted({n.rsplit("__", 1)[0] for n, _, _ in reqs})
    scores, cats, t0 = [], {}, time.time()
    for j, item in enumerate(items):
        qt, qd, qtu = questions[item]
        ids = list(qt)
        per_picture = []
        for k in range(4):
            image = Image.open(os.path.join(d, f"{item}__{k}.png")).convert("RGB")
            ans = vqa(image, [qt[i] for i in ids])
            s = {i: float(x == "yes") for i, x in zip(ids, ans)}
            raw = dict(s)
            for i in ids:                                         # a question whose parent was answered "no" scores 0
                if any(p != 0 and s.get(p, 1.0) == 0 for p in qd[i]):
                    s[i] = 0.0
            per_picture.append(sum(s.values()) / len(s))
            for i in ids:
                cats.setdefault(qtu[i].split("(")[0].strip(), []).append(raw[i])
        scores.append(float(np.mean(per_picture)))
        if j % 100 == 0:
            log(f"  dpg {j} of {len(items)}, {(time.time() - t0) / (j + 1):.1f} s per prompt, running score {100 * np.mean(scores):.2f}")
    l1 = {}
    for c, v in cats.items():
        l1.setdefault(c.split("-")[0].strip(), []).extend(v)
    save_scores(a, "dpg", {"dpg": 100 * float(np.mean(scores)), "prompts": len(items), "categories": {c: 100 * float(np.mean(v)) for c, v in l1.items()},
                           "per_prompt": [round(x, 4) for x in scores]})


# ---- NYUv2 ---------------------------------------------------------------------------------------------------------------------
def nyu_val(data):
    """the 654 test pictures -> image uint8 [n, 288, 384, 3], seg int8 [n, H, W] (-1: unlabelled), depth [n, H, W] meters
    (0: no reading), normal [n, H, W, 3]"""
    cache = os.path.join(data, "nyuv2", "val_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["image"], z["seg"], z["depth"], z["normal"]
    import pyarrow.parquet as pq
    cols = {"image": [], "segmentation": [], "depth": [], "normal": []}
    for f in sorted(glob.glob(os.path.join(data, "nyuv2", "data", "val-*.parquet"))):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8, columns=list(cols)):
            for c in cols:
                col = batch.column(c)
                flat = col
                while hasattr(flat, "values"):
                    flat = flat.values
                cols[c].append(flat.to_numpy(zero_copy_only=False).reshape(len(col), -1))
    im = np.concatenate(cols["image"]).reshape(-1, 3, 288, 384)
    hi = float(im.max())
    image = (im.transpose(0, 2, 3, 1) * (255.0 if hi <= 1.5 else 1.0)).round().clip(0, 255).astype(np.uint8)
    seg = np.concatenate(cols["segmentation"]).reshape(-1, 288, 384).astype(np.int8)
    depth = np.concatenate(cols["depth"]).reshape(-1, 288, 384).astype(np.float32)
    normal = np.concatenate(cols["normal"]).reshape(-1, 3, 288, 384).transpose(0, 2, 3, 1).astype(np.float32)
    np.savez(cache, image=image, seg=seg, depth=depth, normal=normal)
    return image, seg, depth, normal


def nyu(a):
    image, seg, depth, normal = nyu_val(a.data)
    n = a.limit or len(image)
    pred_file = os.path.join(a.out, a.who, "nyu_pred.npz")
    if os.path.exists(pred_file) and not a.limit and not a.redo:
        z = np.load(pred_file)
        ps, pd_, pn = z["seg"], z["depth"].astype(np.float32), z["normal"].astype(np.float32)
    else:
        m = model(a, vision=True)
        ps, pd_, pn, t0 = [], [], [], time.time()
        for i in range(n):
            s, d, nm = m.dense(image[i])
            ps.append(s.astype(np.uint8))
            pd_.append(d.astype(np.float32))
            pn.append(nm.astype(np.float32))
            if i % 100 == 99:
                log(f"  nyu {i + 1} of {n}, {(time.time() - t0) / (i + 1):.2f} s each")
        m.close()
        ps, pd_, pn = np.stack(ps), np.stack(pd_), np.stack(pn)
        if not a.limit:
            np.savez_compressed(pred_file, seg=ps, depth=pd_.astype(np.float16), normal=pn.astype(np.float16))
    seg, depth, normal = seg[:n], depth[:n], normal[:n]
    k = 13
    ok = (seg >= 0) & (seg < k)
    conf = np.bincount(seg[ok].astype(np.int64) * k + np.minimum(ps[ok], k - 1), minlength=k * k).reshape(k, k).astype(np.float64)
    iou = np.diag(conf) / np.maximum(conf.sum(0) + conf.sum(1) - np.diag(conf), 1)
    dv = depth > 0
    gt, pr = depth[dv].astype(np.float64), np.maximum(pd_[dv].astype(np.float64), 1e-6)
    ratio = np.maximum(gt / pr, pr / gt)
    nv = np.abs(normal).sum(-1) > 0
    g = normal[nv].astype(np.float64)
    g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
    p = pn[nv].astype(np.float64)
    p /= np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip((g * p).sum(-1), -1, 1)))
    save_scores(a, "nyu", {"miou": 100 * float(iou.mean()), "pixel_acc": 100 * float(np.diag(conf).sum() / conf.sum()), "depth_abs": float(np.abs(gt - pr).mean()),
                           "depth_rel": float((np.abs(gt - pr) / gt).mean()), "delta1": float((ratio < 1.25).mean()), "normal_mean": float(ang.mean()),
                           "normal_median": float(np.median(ang)), "normal_within_11": float((ang < 11.25).mean()),
                           "normal_within_22": float((ang < 22.5).mean()), "normal_within_30": float((ang < 30).mean()),
                           "pictures": int(n), "iou": [round(100 * float(x), 2) for x in iou]})


# ---- image-to-image: structure fidelity ----------------------------------------------------------------------------------------
I2I_SET = ("hed", "depth", "colorize")


def edge_f1(pred, ref):
    """two boolean edge maps -> F1 with a one-pixel tolerance"""
    import cv2
    ker = np.ones((3, 3), np.uint8)
    pd_, rd = cv2.dilate(pred.astype(np.uint8), ker) > 0, cv2.dilate(ref.astype(np.uint8), ker) > 0
    prec = (pred & rd).sum() / max(pred.sum(), 1)
    rec = (ref & pd_).sum() / max(ref.sum(), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-9))


class Annotators:
    """the structure maps of jeveration/annotators.py (ControlNet's HED, Depth Anything V2 Small) with the networks kept loaded;
    local copies under <sources>/models are used when present"""

    def __init__(self, sources):
        import torch
        from jeveration import annotators
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        hed = os.path.join(sources, "models", "annotators", "ControlNetHED.pth")
        if not os.path.exists(hed):
            from huggingface_hub import hf_hub_download
            hed = hf_hub_download("lllyasviel/Annotators", "ControlNetHED.pth")
        self.hed_net = annotators._ControlNetHED()
        self.hed_net.load_state_dict(torch.load(hed, map_location="cpu", weights_only=True), strict=True)
        self.hed_net = self.hed_net.cuda().eval()
        dep = os.path.join(sources, "models", "depth-anything-v2-small")
        dep = dep if os.path.exists(dep) else "depth-anything/Depth-Anything-V2-Small-hf"
        self.proc, self.dep_net = AutoImageProcessor.from_pretrained(dep), AutoModelForDepthEstimation.from_pretrained(dep).cuda().eval()

    def to(self, device):
        self.hed_net.to(device)
        self.dep_net.to(device)
        self.torch.cuda.empty_cache()

    def hed(self, img):
        """uint8 [H, W, 3] -> soft edges float [H, W] in 0..1"""
        torch, F = self.torch, self.torch.nn.functional
        with torch.no_grad():
            ps = self.hed_net(torch.from_numpy(np.ascontiguousarray(img).astype(np.float32)).permute(2, 0, 1)[None].cuda())
            m = torch.stack([F.interpolate(p, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0] for p in ps]).mean(0)
            return torch.sigmoid(m).cpu().numpy()

    def depth(self, img):
        """uint8 [H, W, 3] -> relative inverse depth float [H, W] in 0..1, 1 = near"""
        torch, F = self.torch, self.torch.nn.functional
        with torch.no_grad():
            o = self.dep_net(**{k: v.cuda() for k, v in self.proc(images=Image.fromarray(img), return_tensors="pt").items()}).predicted_depth
            d = F.interpolate(o[None], size=img.shape[:2], mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
        return (d - d.min()) / max(float(d.max() - d.min()), 1e-6)

    def map(self, img, task):
        x = self.hed(img) if task == "hed" else self.depth(img)
        return np.repeat((x * 255).round().astype(np.uint8)[..., None], 3, axis=2)


def i2i(a):
    import cv2
    import torch
    os.environ.setdefault("TEVERATION_SOURCES", a.sources)
    sys.path.insert(0, os.path.join(a.sources, "src", "Jeveration"))
    from jeveration.images import load_square, to_gray
    ann = Annotators(a.sources)
    meta = json.load(open(os.path.join(a.data, "coco", "meta.json")))[:a.limit or 341]
    d = folder(a, "i2i")
    cond_dir = os.path.join(a.out, "i2i_inputs")
    os.makedirs(cond_dir, exist_ok=True)
    photos = [load_square(os.path.join(a.data, "coco", "images", m["file"]), 512) for m in meta]

    def cond(i, task):                                           # the task's input, made once and shared by all models
        f = os.path.join(cond_dir, f"{i:04d}_{task}.png")
        if not os.path.exists(f):
            x = to_gray(photos[i]) if task == "colorize" else ann.map(np.asarray(photos[i], np.uint8), task)
            save_png(np.asarray(x, np.uint8), f)
        return np.asarray(Image.open(f).convert("RGB"), np.uint8)
    conds = {(i, t): cond(i, t) for i in range(len(meta)) for t in I2I_SET}
    torch.cuda.empty_cache()
    todo = [(i, t) for i in range(len(meta)) for t in I2I_SET if not os.path.exists(os.path.join(d, f"{i:04d}_{t}.png"))]
    if todo:
        ann.to("cpu")                                            # the original needs the whole card
        rnd = Randoms(image_gguf(a))
        m = model(a, vision=True)
        log(f"{a.who} i2i: {len(todo)} pictures")
        codes = {}
        for i, t in todo:
            st, k, u = rnd(SUITE_BASE["i2i"] + i * 8 + I2I_SET.index(t))
            cap = meta[i]["caption"] if t != "colorize" else ""
            if a.who == "original":
                codes[(i, t)] = m.i2i_codes(conds[(i, t)], t, cap, st, k, u)
            else:
                save_png(m.i2i(conds[(i, t)], t, cap, st, k, u), os.path.join(d, f"{i:04d}_{t}.png"))
        if a.who == "original":
            m.free()
            codec = m.codec()
            for i, t in todo:
                save_png(m.i2i_render(codec, codes[(i, t)], conds[(i, t)], t, meta[i]["caption"] if t != "colorize" else ""), os.path.join(d, f"{i:04d}_{t}.png"))
            del codec
        else:
            m.close()
        torch.cuda.empty_cache()
        ann.to("cuda")
    # score: the structure of each output against the structure of the photo it was derived from
    res = {t: [] for t in I2I_SET}
    for i in range(len(meta)):
        for t in I2I_SET:
            out = np.asarray(Image.open(os.path.join(d, f"{i:04d}_{t}.png")).convert("RGB"), np.uint8)
            photo = np.asarray(photos[i], np.uint8)
            if t == "hed":
                res[t].append(edge_f1(ann.hed(out) > 0.5, ann.hed(photo) > 0.5))
            elif t == "depth":
                e = ann.depth(out).astype(np.float64).ravel() + 0.05
                r = ann.depth(photo).astype(np.float64).ravel() + 0.05
                A = np.stack([e, np.ones_like(e)], 1)             # scale and shift alignment of the output's map to the photo's
                s, b = np.linalg.lstsq(A, r, rcond=None)[0]
                al = np.maximum(s * e + b, 1e-3)
                res[t].append(float((np.maximum(al / r, r / al) < 1.25).mean()))
            else:
                g1 = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
                g0 = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
                res[t].append(edge_f1(cv2.Canny(g1, 100, 200) > 0, cv2.Canny(g0, 100, 200) > 0))
    save_scores(a, "i2i", {"i2i_" + t: float(np.mean(v)) for t, v in res.items()} | {"pictures": len(meta), "per_picture": {t: [round(x, 4) for x in v] for t, v in res.items()}})


# ---- report --------------------------------------------------------------------------------------------------------------------
def report(a):
    rows = {}
    for who in ("original", "small", "balanced", "high"):
        r = {}
        for s in ("geneval", "hps", "dpg", "nyu", "i2i"):
            f = os.path.join(a.out, who, s + ".json")
            if os.path.exists(f):
                r.update({k: v for k, v in json.load(open(f)).items() if isinstance(v, (int, float))} | {"_" + s: json.load(open(f))})
        if r:
            rows[who] = r
    cols = [("geneval", "GenEval", "{:.3f}"), ("hps", "HPSv2.1", "{:.2f}"), ("dpg", "DPG-Bench", "{:.2f}"), ("miou", "NYUv2 mIoU", "{:.1f}"),
            ("depth_abs", "depth abs. (m)", "{:.3f}"), ("delta1", "depth delta1", "{:.3f}"), ("normal_mean", "normals mean (deg)", "{:.1f}"),
            ("i2i_hed", "edges to image, HED F1", "{:.3f}"), ("i2i_depth", "depth to image, delta1", "{:.3f}"), ("i2i_colorize", "colorize, Canny F1", "{:.3f}")]
    out = ["# Standard benchmarks", "", "Run by `benchmarks/standard.py` on one RTX 4070. Higher is better except depth abs. and normals.", "",
           "| | " + " | ".join(c[1] for c in cols) + " |", "|---|" + "---|" * len(cols),
           "| Jeveration, as published in its paper | " + " | ".join(c[2].format(PAPER[c[0]]) if c[0] in PAPER else "" for c in cols) + " |"]
    for who, r in rows.items():
        out.append(f"| {NAMES[who]}, this harness | " + " | ".join(c[2].format(r[c[0]]) if c[0] in r else "not run" for c in cols) + " |")
    out += ["", "## Protocol", ""] + ["- " + p for p in PROTOCOL]
    # paired differences against the original, where both were run
    if "original" in rows:
        out += ["", "## Against the original, request by request", ""]
        for who, r in rows.items():
            if who == "original":
                continue
            bits = []
            for s, key in (("geneval", "per_picture"), ("hps", "per_picture"), ("dpg", "per_prompt")):
                x, y = r.get("_" + s, {}).get(key), rows["original"].get("_" + s, {}).get(key)
                if x and y and len(x) == len(y):
                    xa = np.array([v[1] if isinstance(v, list) else v for v in x], np.float64)
                    ya = np.array([v[1] if isinstance(v, list) else v for v in y], np.float64)
                    dlt = xa - ya
                    scale = 100 if s == "dpg" else 1
                    bits.append(f"{s}: mean difference {scale * dlt.mean():+.4f} (standard error {scale * dlt.std(ddof=1) / math.sqrt(len(dlt)):.4f}, n {len(dlt)})")
            if bits:
                out.append(f"- {NAMES[who]}: " + "; ".join(bits))
    text = "\n".join(out) + "\n"
    open(os.path.join(a.out, "STANDARD.md"), "w", encoding="utf-8").write(text)
    json.dump({w: {k: v for k, v in r.items() if not k.startswith("_")} for w, r in rows.items()} | {"paper": PAPER, "protocol": PROTOCOL},
              open(os.path.join(a.out, "standard_metrics.json"), "w"), indent=1)
    print(text)


def sheets(a, per_sheet=10, size=256):
    """comparison sheets: one column per request, one row per model; the requests are spread evenly over each suite, not chosen"""
    whos = [w for w in ("original", "small", "balanced", "high") if os.path.isdir(os.path.join(a.out, w))]
    picks = {s: [r[0] for r in requests(s, a.data)] for s in ("geneval", "hps", "dpg")}
    picks = {s: v[::max(1, len(v) // per_sheet)][:per_sheet] for s, v in picks.items()}
    meta = json.load(open(os.path.join(a.data, "coco", "meta.json")))
    picks["i2i"] = [f"{i:04d}_{t}" for i in range(0, 341, 341 // 3 + 1) for t in I2I_SET] + ["0001_hed"]
    for s, names in picks.items():
        rows = whos if s != "i2i" else ["i2i_inputs"] + whos
        rows = [w for w in rows if all(os.path.exists(os.path.join(a.out, w, s if w != "i2i_inputs" else "", n + ".png")) for n in names)]
        if not rows:
            continue
        sheet = Image.new("RGB", (size * len(names), size * len(rows)), "white")
        for y, w in enumerate(rows):
            for x, n in enumerate(names):
                im = Image.open(os.path.join(a.out, w, s if w != "i2i_inputs" else "", n + ".png")).convert("RGB").resize((size, size), Image.LANCZOS)
                sheet.paste(im, (x * size, y * size))
        sheet.save(os.path.join(a.out, f"standard_{s}.jpg"), quality=90)
        log(f"sheet {s}: rows {rows}, columns {names}")
    del meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "gen", "geneval", "hps", "dpg", "nyu", "i2i", "report", "sheets"])
    ap.add_argument("--who", default="balanced", choices=list(NAMES))
    ap.add_argument("--data", default=os.environ.get("TEVERATION_BENCH", "bench"))
    ap.add_argument("--out", default=None, help="default: <data>/out")
    ap.add_argument("--sources", default=os.environ.get("TEVERATION_SOURCES", "sources"), help="the original's files (research/jevlab.py)")
    ap.add_argument("--model", default=None, help="folder with the GGUF files (default: download)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--suites", default="geneval,hps,dpg")
    ap.add_argument("--limit", type=int, default=0, help="a smoke test on the first N requests")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    a.out = a.out or os.path.join(a.data, "out" if not a.limit else "out_smoke")
    os.makedirs(os.path.join(a.out, a.who), exist_ok=True)
    if a.cmd == "report":
        return report(a)
    if a.cmd == "sheets":
        return sheets(a)
    suites = a.suites.split(",")
    steps = {"geneval": score_geneval, "hps": score_hps, "dpg": score_dpg, "nyu": nyu, "i2i": i2i}
    if a.cmd == "gen":
        return gen(a, suites)
    if a.cmd != "all":
        return steps[a.cmd](a)
    # everything, most important first; a step that fails does not stop the rest
    plan = [("gen", lambda: gen(a, [s for s in suites if not have(a, s)]))] + [(s, lambda s=s: steps[s](a)) for s in suites + ["nyu", "i2i"] if not have(a, s)]
    for name, f in plan:
        try:
            t0 = time.time()
            f()
            log(f"step {name} of {a.who}: {time.time() - t0:.0f} s")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            log(f"step {name} of {a.who} FAILED: {type(e).__name__}: {e}")
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    report(a)


if __name__ == "__main__":
    main()
