#!/usr/bin/env python3
"""Fold only constant ONNX dequantization; retain activation quantization and state I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper


def fold(source, target, emulate_quantization=False):
    model = onnx.load(source)
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'Constant':
            tensors = [a.t for a in node.attribute if a.name == 'value']
            if tensors:
                values[node.output[0]] = numpy_helper.to_array(tensors[0])
    kept, folded = [], 0
    for node in model.graph.node:
        if node.op_type != 'DequantizeLinear' or not all(name in values for name in node.input if name):
            kept.append(node)
            continue
        x, scale = [values[name] for name in node.input[:2]]
        zero = values[node.input[2]] if len(node.input) > 2 and node.input[2] else np.array(0, dtype=x.dtype)
        if x.dtype == np.int32 and np.any(zero != 0):
            raise ValueError('Nonzero int32 zero point needs separately validated rounding semantics')
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if set(attrs) - {'axis'} or scale.dtype != np.float32:
            raise ValueError('Only validated FP32 scalar/per-axis dequantization is supported')
        shape = [1] * x.ndim
        if scale.size > 1:
            shape[int(attrs.get('axis', 1)) % x.ndim] = scale.size
            scale = scale.reshape(shape)
            if zero.size > 1:
                zero = zero.reshape(shape)
        output = ((x.astype(np.int64) - zero.astype(np.int64)).astype(np.float32) * scale).astype(np.float32)
        model.graph.initializer.append(numpy_helper.from_array(output, node.output[0]))
        values[node.output[0]] = output
        folded += 1
    del model.graph.node[:]
    model.graph.node.extend(kept)
    if emulate_quantization:
        # TensorRT GPU does not support asymmetric Q/DQ zero points. Preserve
        # the original round/clip/scale rules as FP32 arithmetic, rather than
        # silently changing calibration to symmetric quantization.
        rewritten, quant_outputs = [], set()
        def constant(name, value):
            model.graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name))
            return name
        for index, node in enumerate(model.graph.node):
            if node.op_type not in ('QuantizeLinear', 'DequantizeLinear'):
                rewritten.append(node)
                continue
            scale = values[node.input[1]]
            zero = values[node.input[2]] if len(node.input) > 2 else np.array(0, dtype=np.int8)
            if scale.size != 1 or zero.size != 1:
                raise ValueError('Dynamic per-axis Q/DQ emulation is not implemented')
            prefix = f'__dereverb_qdq_{index}_'
            sp = constant(prefix + 'scale', scale)
            zp = constant(prefix + 'zero', zero)
            def op(kind, inputs, output):
                rewritten.append(onnx.helper.make_node(kind, inputs, [output], name=prefix + kind))
            if node.op_type == 'QuantizeLinear':
                info = np.iinfo(zero.dtype)
                op('Div', [node.input[0], sp], prefix + 'scaled')
                op('Round', [prefix + 'scaled'], prefix + 'rounded')
                op('Add', [prefix + 'rounded', zp], prefix + 'shifted')
                op('Clip', [prefix + 'shifted', constant(prefix + 'min', info.min), constant(prefix + 'max', info.max)], node.output[0])
                quant_outputs.add(node.output[0])
            else:
                op('Sub', [node.input[0], zp], prefix + 'unshifted')
                op('Mul', [prefix + 'unshifted', sp], node.output[0])
        del model.graph.node[:]
        model.graph.node.extend(rewritten)
        for value in model.graph.value_info:
            if value.name in quant_outputs:
                value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    # Remove only data that became unreachable from the original graph outputs.
    needed = {o.name for o in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(name in needed for name in node.output):
            live.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(live))
    tensors = [t for t in model.graph.initializer if t.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    onnx.helper.set_model_props(model, {**{p.key: p.value for p in model.metadata_props},
                                     'dereverb_source_sha256': source_sha})
    onnx.checker.check_model(model)
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, target)
    return {'source_sha256': source_sha, 'file': target.name,
            'sha256': hashlib.sha256(target.read_bytes()).hexdigest(), 'folded_nodes': folded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--output-dir', type=Path, default=root / 'Models/gpu')
    args = parser.parse_args()
    manifest = {'format_version': 2, 'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for name in ('a', 'b'):
        source = root / f'Models/model_{name}_{"fast" if name == "a" else "quality"}.onnx'
        manifest[f'{name}_cuda'] = fold(source, args.output_dir / f'model_{name}_gpu.onnx')
        manifest[f'{name}_tensorrt'] = fold(source, args.output_dir / f'model_{name}_trt.onnx', emulate_quantization=True)
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
