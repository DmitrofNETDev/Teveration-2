"""python gguf_strip.py IN OUT REGEX : copy a GGUF without the tensors whose names match REGEX (metadata unchanged)"""
import sys, os, re
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
src, dst, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
rd = gguf.GGUFReader(src)
wr = gguf.GGUFWriter(dst, arch=rd.fields["general.architecture"].contents())
for f in rd.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."): continue
    vt = f.types[0]
    wr.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
keep = [t for t in rd.tensors if not rx.search(t.name)]
gone = [t for t in rd.tensors if rx.search(t.name)]
for t in keep: wr.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
for t in keep: wr.write_tensor_data(t.data)
wr.close()
print(dst, os.path.getsize(dst), "bytes; removed", len(gone), "tensors,", sum(int(t.n_bytes) for t in gone), "bytes")
