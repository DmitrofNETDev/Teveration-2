"""PTQ1_0 (PrismML ternary, 128 per block, fp16 scale) encode / decode in numpy, bit-compatible with ggml-quants.c."""
import numpy as np

BLOCK, BYTES = 128, 28


def decode(raw, n_per_row):
    """uint8 [rows, n/128*28] -> (trits int8 [rows, n], scales float32 [rows, n/128])"""
    rows = raw.shape[0]
    b = raw.reshape(-1, BYTES)
    qs, qh, d = b[:, :24], b[:, 24:26], b[:, 26:28].copy().view(np.float16).astype(np.float32)[:, 0]
    out = np.empty((b.shape[0], BLOCK), np.int8)
    p3 = np.array([1, 3, 9, 27, 81], np.uint16)

    def unpack(q, n):                    # q uint8 [nb, c] -> trits [nb, n, c] for n trits each
        v = (q[:, None, :].astype(np.uint16) * p3[:n, None]) & 0xFF
        return (((v * 3) >> 8).astype(np.int16) - 1).astype(np.int8)
    out[:, 0:80] = unpack(qs[:, 0:16], 5).reshape(-1, 80)
    out[:, 80:120] = unpack(qs[:, 16:24], 5).reshape(-1, 40)
    out[:, 120:128] = unpack(qh, 4).reshape(-1, 8)
    return out.reshape(rows, n_per_row), d.reshape(rows, -1)


def encode(trits, scales):
    """trits int8 [rows, n] in {-1,0,1}, scales [rows, n/128] -> uint8 [rows, n/128*28]"""
    rows, n = trits.shape
    t = (trits.reshape(-1, BLOCK).astype(np.uint16) + 1)
    nb = t.shape[0]
    out = np.zeros((nb, BYTES), np.uint8)

    def pack(v, n):                      # v [nb, n, c] -> bytes [nb, c]
        q = np.zeros((nb, v.shape[2]), np.uint16)
        for i in range(n):
            q = q * 3 + v[:, i, :]
        if n == 4:
            q = q * 3
        return ((q * 256 + 242) // 243).astype(np.uint8)
    out[:, 0:16] = pack(t[:, 0:80].reshape(nb, 5, 16), 5)
    out[:, 16:24] = pack(t[:, 80:120].reshape(nb, 5, 8), 5)
    out[:, 24:26] = pack(t[:, 120:128].reshape(nb, 4, 2), 4)
    out[:, 26:28] = np.asarray(scales, np.float32).reshape(-1).astype(np.float16).view(np.uint8).reshape(-1, 2)
    return out.reshape(rows, -1)
