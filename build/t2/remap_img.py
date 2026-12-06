"""python remap_img.py ORIG_BACKBONE CULLED_BACKBONE IMAGE_IN IMAGE_OUT : rewrite an image file's prompt-template token ids
(teveration.t2i.* / teveration.src.*) from the original vocabulary to the culled one, by token string."""
import sys, os
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
def toks(p):
    F = gguf.GGUFReader(p).fields
    return [bytes(F["tokenizer.ggml.tokens"].parts[i]).decode("utf-8") for i in F["tokenizer.ggml.tokens"].data]
a, b = toks(sys.argv[1]), toks(sys.argv[2])
nb = {t: i for i, t in enumerate(b)}
ri = gguf.GGUFReader(sys.argv[3])
wi = gguf.GGUFWriter(sys.argv[4], arch=ri.fields["general.architecture"].contents())
for f in ri.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]; val = f.contents()
    if f.name in ("teveration.t2i.head", "teveration.t2i.tail", "teveration.src.head", "teveration.src.mid", "teveration.src.tail"):
        val = [nb[a[int(v)]] for v in val]; print(" ", f.name, f.contents()[:4], "->", val[:4])
    wi.add_key_value(f.name, val, vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
for t in ri.tensors:
    wi.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
wi.write_header_to_file(); wi.write_kv_data_to_file(); wi.write_ti_data_to_file()
for t in ri.tensors: wi.write_tensor_data(t.data)
wi.close()
print(sys.argv[4], os.path.getsize(sys.argv[4]), "bytes (was", os.path.getsize(sys.argv[3]), ")")
