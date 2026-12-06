"""python drop_layers.py BACKBONE ADAPTER OUT_BB OUT_AD --drop 5,9
Removes whole blocks from the backbone and its LoRA adapter, renumbers the rest, and writes block_count plus the
per-layer recurrent flags (qwen35.attention.recurrent_layers) so the kept layers keep their own attention kind."""
import sys, os, re, argparse
import numpy as np
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
ap = argparse.ArgumentParser()
ap.add_argument("bb"); ap.add_argument("ad"); ap.add_argument("out_bb"); ap.add_argument("out_ad")
ap.add_argument("--drop", required=True)
a = ap.parse_args()
DROP = sorted(int(x) for x in a.drop.split(",") if x != "")
def rewrite(src, dst, is_bb):
    rd = gguf.GGUFReader(src)
    arch = rd.fields["general.architecture"].contents()
    nl = int(rd.fields[f"{arch}.block_count"].contents()) if f"{arch}.block_count" in rd.fields else 32
    keep = [i for i in range(32) if i not in DROP]
    remap = {o: n for n, o in enumerate(keep)}
    wr = gguf.GGUFWriter(dst, arch=arch)
    for f in rd.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
        if f.name == f"{arch}.block_count":
            wr.add_uint32(f.name, len(keep)); continue
        if f.name == f"{arch}.attention.recurrent_layers": continue
        vt = f.types[0]
        v = f.contents()
        if vt == gguf.GGUFValueType.ARRAY and f.types[-1] == gguf.GGUFValueType.STRING and any(re.match(r"blk\.\d+\.", x) for x in v):
            nv = []                                # per-tensor name lists (prism.hadamard.weight_names): drop + renumber
            for x in v:
                m = re.match(r"blk\.(\d+)\.(.*)", x)
                if not m: nv.append(x)
                elif int(m.group(1)) not in DROP: nv.append(f"blk.{remap[int(m.group(1))]}.{m.group(2)}")
            v = nv
        wr.add_key_value(f.name, v, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
    if is_bb:
        flags = [((i + 1) % 4 != 0) for i in keep]
        wr.add_array(f"{arch}.attention.recurrent_layers", flags)
    out = []
    for t in rd.tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", t.name)
        if m:
            o = int(m.group(1))
            if o in DROP: continue
            name = f"blk.{remap[o]}.{m.group(2)}"
        else:
            name = t.name
        out.append((name, t))
    for name, t in out:
        wr.add_tensor_info(name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
    for name, t in out:
        wr.write_tensor_data(t.data)
    wr.close()
    print(dst, f"{os.path.getsize(dst)/1e9:.4f} GB (was {os.path.getsize(src)/1e9:.4f})")
rewrite(a.bb, a.out_bb, True)
rewrite(a.ad, a.out_ad, False)
