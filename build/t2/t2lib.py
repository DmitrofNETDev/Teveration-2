"""t2lib: joint ternary + low-rank fitting of Qwen3.5-4B + Jeveration's LoRA (Teveration 2).

Target per module:  T = Wq + B A  (what Jeveration computes).  Model:  T' = Wt + U A'  with Wt ternary in PrismML's rotated
basis (PTQ1_0: groups of 128 along the rotated input, one fp16 scale each) and a rank-r low-rank path.
Error measure: data-aware, || (T - T') C^(1/2) ||_F / || T C^(1/2) ||_F with C = E[x x^T] of the module's real inputs.
"""
import math

import torch

_H = {}


def hadamard(n=512, dev="cuda"):
    if (n, str(dev)) not in _H:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _H[(n, str(dev))] = (h / math.sqrt(n)).to(dev)
    return _H[(n, str(dev))]


def rot_in(W, signs):
    """weight in the original basis -> weight in the rotated input basis (Wr = W S H, so W x = Wr (H S x))"""
    H = hadamard(512, W.device)
    out, n = W.shape
    return ((W * signs).view(out, n // 512, 512) @ H).view(out, n)


def unrot_in(Wr, signs):
    H = hadamard(512, Wr.device)
    out, n = Wr.shape
    return ((Wr.view(out, n // 512, 512) @ H).view(out, n)) * signs


def rot_cov(C, signs):
    """C of x -> C of H S x"""
    n = C.shape[0]
    H = hadamard(512, C.device)
    M = C * signs[:, None] * signs[None, :]
    M = (M.view(n // 512, 512, n) .transpose(1, 2) @ H).transpose(1, 2).reshape(n, n)     # H on rows (block diag)
    M = (M.view(n, n // 512, 512) @ H).reshape(n, n)                                       # H on columns
    return M



_HCACHE = {}


def _hinv(Hs, damp):
    """upper Cholesky factor of the damped inverse Hessian (fp64 work, cached per input matrix and damping)"""
    key = (Hs.data_ptr(), tuple(Hs.shape), float(Hs.diagonal().double().sum()), float(damp))
    if key in _HCACHE:
        return _HCACHE[key]
    n = Hs.shape[0]
    H = Hs.clone().double()
    dead = H.diagonal() == 0
    H[dead, dead] = 1
    eye = torch.eye(n, device=H.device, dtype=torch.float64)
    d = damp
    while True:
        try:
            L = torch.linalg.cholesky(H + d * H.diagonal().mean() * eye)
            Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).float()
            break
        except Exception:  # noqa: BLE001
            d *= 3
    if len(_HCACHE) > 6:
        _HCACHE.clear()
    _HCACHE[key] = (Hinv, dead)
    return Hinv, dead


def top_svd(M, r):
    """top-r left singular vectors and values of M through the eigenvectors of the smaller Gram matrix"""
    out, n = M.shape
    if n <= out:
        lam, V = torch.linalg.eigh((M.T @ M).double())
        V = V[:, -r:].flip(1).float()
        S = lam[-r:].flip(0).clamp_min(0).sqrt().float()
        U = (M @ V) / S.clamp_min(1e-20)
    else:
        lam, U = torch.linalg.eigh((M @ M.T).double())
        U = U[:, -r:].flip(1).float()
        S = lam[-r:].flip(0).clamp_min(0).sqrt().float()
    return U, S


def sqrtm_psd(C):
    try:                                          # float32 on the GPU: fp64 eigh of a 9216 x 9216 matrix costs ~30 s on a 4070
        lam, V = torch.linalg.eigh(C.float())
        if not torch.isfinite(lam).all():
            raise RuntimeError("eigh")
    except Exception:  # noqa: BLE001
        lam, V = torch.linalg.eigh(C.double())
    return ((V * lam.clamp_min(0).sqrt()) @ V.T).float()


def rel_err(E, T, C):
    return math.sqrt(max(0.0, float(torch.einsum("ij,jk,ik->", E, C, E))) / float(torch.einsum("ij,jk,ik->", T, C, T)))


def lowrank(R, Csq, r):
    """best rank-r U U^T R for inputs with covariance C (Csq = C^(1/2)); returns U [out, r]"""
    if r <= 0:
        return None
    U, _ = top_svd(R @ Csq, r)
    return U.contiguous()


def ternary_rtn(W, group=128):
    """{-1,0,1} * s per group of `group` along the input, threshold and least-squares scale searched per group"""
    out, n = W.shape
    g = W.view(out, n // group, group)
    a = g.abs()
    m = a.mean(-1, keepdim=True).clamp_min(1e-12)
    best_e = best_q = None
    for c in torch.arange(0.3, 1.21, 0.05, device=W.device):
        t = torch.sign(g) * (a > c * m)
        s = (a * t.abs()).sum(-1, keepdim=True) / t.abs().sum(-1, keepdim=True).clamp_min(1)
        q = t * s.half().float()
        e = (q - g).pow(2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_q = e, q
        else:
            k = e < best_e
            best_e, best_q = torch.where(k, e, best_e), torch.where(k, q, best_q)
    return best_q.view(out, n)


def _group_scale(Wg):
    """per row of Wg [out, g]: the scale s minimising || w - s clip(round(w / s), -1, 1) ||"""
    m = Wg.abs().mean(-1, keepdim=True).clamp_min(1e-12)
    best_e = best_s = None
    for a in torch.arange(0.6, 2.41, 0.1, device=Wg.device):
        s = (a * m).half().float()
        q = (Wg / s).round().clamp(-1, 1) * s
        e = (q - Wg).pow(2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_s = e, s
        else:
            k = e < best_e
            best_e, best_s = torch.where(k, e, best_e), torch.where(k, s, best_s)
    return best_s


def ternary_gptq(W, C, group=128, damp=0.01, scales=False):
    """GPTQ with ternary groups (scale chosen when the group is reached, from the error-updated weights); W, C in the same
    (rotated) basis; returns the quantized W (and the per-group scales [out, n/group] with scales=True)"""
    W = W.clone().float()
    out, n = W.shape
    Hinv, dead = _hinv(C, damp)
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    S_all = torch.zeros(out, n // group, device=W.device)
    for i1 in range(0, n, group):
        i2 = i1 + group
        W1 = W[:, i1:i2].clone()
        Hi = Hinv[i1:i2, i1:i2]
        s = _group_scale(W1)
        S_all[:, i1 // group] = s[:, 0]
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        for i in range(group):
            w = W1[:, i]
            q = (w / s[:, 0]).round().clamp(-1, 1) * s[:, 0]
            Q1[:, i] = q
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return (Q, S_all) if scales else Q


def q4_0_values(w):
    r = w.float().reshape(-1, 32)
    d = r.gather(1, r.abs().argmax(1, keepdim=True)) / -8.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = (r * inv + 8.5).to(torch.int8).clamp(0, 15).float()
    return ((q - 8.0) * d.to(torch.float16).float()).reshape(w.shape)


def q8_0_values(w):
    r = w.float().reshape(-1, 32)
    d = r.abs().amax(1, keepdim=True) / 127.0
    inv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    return (torch.round(r * inv).clamp(-127, 127) * d.to(torch.float16).float()).reshape(w.shape)


# ---- block quantizers for the low-rank factors (ggml Q4_0 / Q2_0 / Q8_0 value sets) -----------------------------------------------
QFMT = {"Q4_0": (32, -8, 7), "Q2_0": (64, -1, 2), "Q8_0": (32, -127, 127)}


def _cands(lo, hi, dev):
    # d = signed extreme / c : the extreme lands on level -c (lo side) or +c (hi side) after rounding
    neg = torch.linspace(float(-lo), max(1.0, float(-lo) * 0.55), 16, device=dev)
    pos = torch.linspace(float(hi), max(1.0, float(hi) * 0.55), 12, device=dev)
    return [(-c).item() for c in neg] + [c.item() for c in pos]


def block_scale(Wg, lo, hi):
    """per row of Wg [out, g]: the fp16 scale d minimising || w - d clamp(round(w / d), lo, hi) ||"""
    mx = Wg.gather(1, Wg.abs().argmax(1, keepdim=True))
    best_e = best_d = None
    for c in _cands(lo, hi, Wg.device):
        d = (mx / c).half().float()
        inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
        q = (Wg * inv).round().clamp(lo, hi) * d
        e = (q - Wg).pow(2).sum(-1, keepdim=True)
        if best_e is None:
            best_e, best_d = e, d
        else:
            k = e < best_e
            best_e, best_d = torch.where(k, e, best_e), torch.where(k, d, best_d)
    return best_d


def block_rtn(W, fmt):
    g, lo, hi = QFMT[fmt]
    out, n = W.shape
    Wg = W.reshape(-1, g)
    d = block_scale(Wg, lo, hi)
    inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
    return ((Wg * inv).round().clamp(lo, hi) * d).view(out, n), d.view(out, n // g)


def block_gptq(W, Hs, fmt, damp=0.01):
    """GPTQ for a ggml block format along the input axis of W [out, n], with the input second moment Hs [n, n]"""
    g, lo, hi = QFMT[fmt]
    W = W.clone().float()
    out, n = W.shape
    Hinv, dead = _hinv(Hs, damp)
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    Dsc = torch.zeros(out, n // g, device=W.device)
    B = 128 if n % 128 == 0 else g
    for i1 in range(0, n, B):
        i2 = i1 + B
        W1 = W[:, i1:i2].clone()
        Hi = Hinv[i1:i2, i1:i2]
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        d = None
        for i in range(B):
            if i % g == 0:
                d = block_scale(W1[:, i:i + g], lo, hi)[:, 0]
                inv = torch.where(d == 0, torch.zeros_like(d), 1 / d)
                Dsc[:, (i1 + i) // g] = d
            w = W1[:, i]
            q = (w * inv).round().clamp(lo, hi) * d
            Q1[:, i] = q
            e = (w - q) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q, Dsc


def fit_factors(R, C, Csq, r, fmt_u, fmt_a, rounds=2, method="gptq"):
    """rank-r U A ~ R for inputs with second moment C, both factors quantized; returns (Uq, Aq)"""
    Ur, S = top_svd(R @ Csq, r)
    sc = S.sqrt() / (S.sqrt().mean() + 1e-20)
    U = Ur * sc                                                   # balanced magnitudes
    A = torch.linalg.lstsq(U, R).solution
    qfun = (lambda W, Hs, f: block_gptq(W, Hs, f)) if method == "gptq" else (lambda W, Hs, f: block_rtn(W, f))
    for k in range(rounds):
        Hu = A @ C @ A.T                                          # second moment of the latent A x
        Uq, du = qfun(U, Hu, fmt_u)
        A = torch.linalg.lstsq(Uq, R).solution                    # data-aware LS for A is the plain LS (C cancels)
        Aq, da = qfun(A, C, fmt_a)
        if k + 1 < rounds:                                        # U again for the quantized A
            G = Aq @ C @ Aq.T
            U = torch.linalg.solve(G + 1e-6 * G.diagonal().mean() * torch.eye(r, device=G.device), (R @ C @ Aq.T).T).T
    return Uq, Aq, du, da


def adapter_bytes(out_f, in_f, r, fmt_u, fmt_a):
    bpw = {"Q4_0": 4.5, "Q2_0": 2.25, "Q8_0": 8.5, "F16": 16}
    return (out_f * r * bpw[fmt_u] + r * in_f * bpw[fmt_a]) / 8

