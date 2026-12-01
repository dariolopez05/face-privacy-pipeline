"""
Comprime los pesos de un modelo ONNX a int8 por canal sin cambiar el cálculo:
cada peso grande se guarda como int8 + escala por canal y se reconstruye en float32
con un nodo DequantizeLinear. El modelo pesa ~4 veces menos y la inferencia sigue
siendo float32 (compatible con onnxruntime-web/WASM y más precisa que la
cuantización dinámica).

  python web/tools/compress_weights.py web/models/age_classifier.onnx web/models/age_classifier.int8.onnx
"""
import sys

import numpy as np
import onnx
from onnx import numpy_helper, helper

MIN_SIZE = 1024


def channel_axis(node, input_idx, w):
    if node.op_type == 'Conv' and input_idx == 1:
        return 0                     # [out, in, kh, kw]
    if node.op_type in ('MatMul',) and input_idx == 1 and w.ndim == 2:
        return 1                     # [in, out]
    if node.op_type == 'Gemm' and input_idx == 1 and w.ndim == 2:
        trans_b = next((a.i for a in node.attribute if a.name == 'transB'), 0)
        return 0 if trans_b else 1
    return None


def main(src, dst):
    model = onnx.load(src)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    users = {}
    for node in g.node:
        for idx, name in enumerate(node.input):
            users.setdefault(name, []).append((node, idx))

    new_inits, new_nodes, replaced = [], [], 0
    for name, init in list(inits.items()):
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.size < MIN_SIZE or name not in users:
            continue
        axes = {channel_axis(n, i, w) for n, i in users[name]}
        axis = axes.pop() if len(axes) == 1 else None
        if axis is None:
            continue
        red = tuple(d for d in range(w.ndim) if d != axis)
        scale = np.abs(w).max(axis=red) / 127.0
        scale[scale == 0] = 1e-12
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)

        qn, sn, zn = f'{name}_q', f'{name}_scale', f'{name}_zp'
        new_inits += [numpy_helper.from_array(q, qn),
                      numpy_helper.from_array(scale.astype(np.float32), sn),
                      numpy_helper.from_array(np.zeros_like(scale, dtype=np.int8), zn)]
        new_nodes.append(helper.make_node('DequantizeLinear', [qn, sn, zn], [name],
                                          name=f'{name}_dequant', axis=axis))
        g.initializer.remove(init)
        replaced += 1

    g.initializer.extend(new_inits)
    for n in reversed(new_nodes):
        g.node.insert(0, n)
    if all(o.domain not in ('', 'ai.onnx') or o.version >= 13 for o in model.opset_import):
        pass
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f'{replaced} pesos comprimidos → {dst}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
