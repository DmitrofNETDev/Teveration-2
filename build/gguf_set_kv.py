"""python build/gguf_set_kv.py IN OUT KEY=VALUE ...   copy a GGUF file with metadata entries set (bool true/false, int, or text).

The tensor data is copied unchanged; the data offsets in the header are relative to the data section, so they stay valid.
Used for the fast files: Teveration-2-fast.gguf = Teveration-2.gguf + teveration.fast = true.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teveration.engine import _copy, _gguf_str, _gguf_write_head, gguf_header  # noqa: E402


def raw_value(v):
    if v in ("true", "false"):
        return (7).to_bytes(4, "little") + (b"\x01" if v == "true" else b"\x00")
    try:
        return (5).to_bytes(4, "little") + int(v).to_bytes(4, "little", signed=True)
    except ValueError:
        return (8).to_bytes(4, "little") + _gguf_str(v)


def main():
    src, dst, sets = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
    h = gguf_header(src)
    kv = [(k, r) for k, r in h["kv"] if k not in sets] + [(k, raw_value(v)) for k, v in sets.items()]
    tmp = dst + ".part"
    with open(src, "rb") as s, open(tmp, "wb") as f:
        _gguf_write_head(f, h["version"], kv, h["tensors"], h["align"])
        _copy(s, f, h["data"], h["size"] - h["data"])
    os.replace(tmp, dst)
    print(f"{dst}: {os.path.getsize(dst)} bytes, {len(kv)} metadata entries")


if __name__ == "__main__":
    main()
