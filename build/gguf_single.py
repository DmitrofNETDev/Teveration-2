"""Pack the four GGUF parts of Teveration 1 into one file per quality: Teveration-1-small / -balanced / -high.gguf.

    python build/gguf_single.py --gguf gguf --out single [--quality balanced] [--check]

The file is one GGUF. The backbone's metadata and tensors keep their names; the image model, the adapter and the vision
tower follow under a prefix (metadata "part.<part>.", tensors "img." / "adp." / "mmp."). "single.<part>.offset" and ".size"
say where each part's tensor data is. --check unpacks every file again and compares the parts with the originals byte by byte.
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from teveration import engine as E  # noqa: E402

PARTS = ("backbone", "image", "adapter", "mmproj")


def u32(v):
    return (4).to_bytes(4, "little") + v.to_bytes(4, "little")


def u64(v):
    return (10).to_bytes(4, "little") + v.to_bytes(8, "little")


def text(s):
    return (8).to_bytes(4, "little") + E._gguf_str(s)


def pack(folder, quality, out):
    names = dict(E.GGUF, adapter=E.ADAPTERS[quality])
    # the vision tower is optional: without it the file is a text-to-image-only model
    parts = [p for p in PARTS if p != "mmproj" or os.path.exists(os.path.join(folder, names[p]))]
    heads = {p: E.gguf_header(os.path.join(folder, names[p])) for p in parts}
    align, version = heads["backbone"]["align"], heads["backbone"]["version"]
    kv, tensors, offset, plan = [], [], 0, []
    for p in parts:
        h = heads[p]
        assert h["align"] == align and h["version"] == version, f"{p}: alignment or GGUF version differs from the backbone"
        size = h["size"] - h["data"]
        plan.append((p, offset, size))
        offset += -(-size // align) * align
    others = tuple(v for v in E.PART_PREFIX.values() if v)
    for k, raw in heads["backbone"]["kv"]:
        assert not k.startswith(("part.", "single.")), k
        kv.append((k, raw))
    kv += [("single.version", u32(1)), ("single.quality", text(quality))]
    for p, off, size in plan:
        kv += [(f"single.{p}.offset", u64(off)), (f"single.{p}.size", u64(size)), (f"single.{p}.file", text(names[p]))]
    for p, off, _ in plan:
        pre = E.PART_PREFIX[p]
        if p != "backbone":
            kv += [(f"part.{p}.{k}", raw) for k, raw in heads[p]["kv"]]
        for n, raw, o in heads[p]["tensors"]:
            assert p != "backbone" or not n.startswith(others), n
            assert len((pre + n).encode()) < 64, f"tensor name too long: {pre + n}"
            tensors.append((pre + n, raw, o + off))
    assert len({t[0] for t in tensors}) == len(tensors)
    tmp = out + ".part"
    with open(tmp, "wb") as f:
        E._gguf_write_head(f, version, kv, tensors, align)
        base = f.tell()
        for p, off, size in plan:
            f.write(b"\0" * (base + off - f.tell()))
            with open(os.path.join(folder, names[p]), "rb") as src:
                E._copy(src, f, heads[p]["data"], size)
    os.replace(tmp, out)
    return os.path.getsize(out), len(tensors), len(kv)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quality", nargs="*", default=list(E.SINGLE))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for q in a.quality:
        out = os.path.join(a.out, E.SINGLE[q])
        size, nt, nkv = pack(a.gguf, q, out)
        print(f"{E.SINGLE[q]}: {size / 1e9:.2f} GB, {nt} tensors, {nkv} metadata entries", flush=True)
        if a.check:
            os.environ["TEVERATION_HOME"] = os.path.join(a.out, "_check")
            folder, quality = E.unpack_single(out)
            assert quality == q
            for p in PARTS:
                name = E.GGUF.get(p) or E.ADAPTERS[q]
                same = sha(os.path.join(folder, name)) == sha(os.path.join(a.gguf, name))
                print(f"  {p}: {'identical to the original' if same else 'DIFFERENT'}", flush=True)
                assert same, p
            print(f"  sha256 {sha(out)}", flush=True)


if __name__ == "__main__":
    main()
