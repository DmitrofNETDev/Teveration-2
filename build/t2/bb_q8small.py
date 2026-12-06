"""python bb_q8small.py IN OUT : the backbone with its F32 ssm_alpha / ssm_beta matrices (plain products) stored as Q8_0"""
import sys, os
import numpy as np
sys.path.insert(0, "D:/AI/jeveration/src/llama.cpp-prism/gguf-py")
import gguf
from gguf import quants
src, dst = sys.argv[1], sys.argv[2]
rd = gguf.GGUFReader(src)
wr = gguf.GGUFWriter(dst, arch=rd.fields["general.architecture"].contents())
for f in rd.fields.values():
    if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
        continue
    vt = f.types[0]
    wr.add_key_value(f.name, f.contents(), vt, sub_type=f.types[-1] if vt == gguf.GGUFValueType.ARRAY else None)
data, types, n = {}, {}, 0
for t in rd.tensors:
    if t.tensor_type.name == "F32" and (t.name.endswith("ssm_alpha.weight") or t.name.endswith("ssm_beta.weight")):
        x = np.asarray(t.data, dtype=np.float32).reshape(int(t.shape[1]), int(t.shape[0]))
        data[t.name] = quants.quantize(x, gguf.GGMLQuantizationType.Q8_0)
        types[t.name] = gguf.GGMLQuantizationType.Q8_0
        n += 1
    else:
        data[t.name], types[t.name] = t.data, t.tensor_type
for t in rd.tensors:
    wr.add_tensor_info(t.name, data[t.name].shape, data[t.name].dtype, data[t.name].nbytes, types[t.name])
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_ti_data_to_file()
for t in rd.tensors:
    wr.write_tensor_data(data[t.name])
wr.close()
print(dst, f"{os.path.getsize(dst) / 1e9:.4f} GB ({os.path.getsize(src) / 1e9:.4f}), {n} tensors to Q8_0")
