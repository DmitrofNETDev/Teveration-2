"""python gguf_f16.py IN OUT REGEX : the F32 tensors whose name matches REGEX stored as F16, everything else as is"""
import sys, os, re
import numpy as np
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
src, dst, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
rd = gguf.GGUFReader(src)
wr = gguf.GGUFWriter(dst, arch=rd.fields["general.architecture"].contents())
for f in rd.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    wr.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
data, types, n = {}, {}, []
for t in rd.tensors:
    if t.tensor_type.name == "F32" and rx.search(t.name):
        data[t.name], types[t.name] = np.asarray(t.data, dtype=np.float32).astype(np.float16), gguf.GGMLQuantizationType.F16
        n.append(t.name)
    else:
        data[t.name], types[t.name] = t.data, t.tensor_type
for t in rd.tensors:
    wr.add_tensor_info(t.name, data[t.name].shape, data[t.name].dtype, data[t.name].nbytes, types[t.name])
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
for t in rd.tensors:
    wr.write_tensor_data(data[t.name])
wr.close()
print(dst, f"{os.path.getsize(dst) / 1e9:.4f} GB ({os.path.getsize(src) / 1e9:.4f})", n)
