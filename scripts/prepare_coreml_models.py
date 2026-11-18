#!/usr/bin/env python3
"""Prepare equivalent selected-model graphs for contiguous CoreML execution."""
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
from prepare_gpu_models import fold


def adapt(model):
    """Adapt rank-3 PReLU and scalar Gather while retaining ONNX semantics."""
    inferred = onnx.shape_inference.infer_shapes(model)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output]}
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.name == 'value':
                    values[node.output[0]] = numpy_helper.to_array(attr.t)
    kept, prelus, gathers = [], 0, 0

    def constant(name, value):
        model.graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.int64), name))
        return name

    for index, node in enumerate(model.graph.node):
        prefix = f'__dereverb_coreml_{index}_'
        if node.op_type == 'PRelu':
            shape, slope = shapes.get(node.input[0]), values.get(node.input[1])
            if (not shape or len(shape) != 3 or slope is None or slope.ndim != 2
                    or slope.shape[1] != 1 or shape[1] not in (0, slope.shape[0])):
                raise ValueError('Only validated [N,C,T] PReLU with constant [C,1] slopes is supported')
            # CoreML PReLU treats the third-last dimension as channels and
            # requires [C,1,1] slopes. A trailing singleton preserves all values.
            model.graph.initializer.append(numpy_helper.from_array(slope.reshape(-1, 1, 1), prefix + 'slope'))
            axes = constant(prefix + 'axis', [3])
            kept.extend([
                helper.make_node('Unsqueeze', [node.input[0], axes], [prefix + 'input']),
                helper.make_node('PRelu', [prefix + 'input', prefix + 'slope'], [prefix + 'output']),
                helper.make_node('Squeeze', [prefix + 'output', axes], list(node.output))])
            prelus += 1
        elif node.op_type == 'Gather' and node.input[1] in values and values[node.input[1]].ndim == 0:
            shape = shapes.get(node.input[0])
            axis = int(next((helper.get_attribute_value(a) for a in node.attribute if a.name == 'axis'), 0))
            if not shape:
                raise ValueError('Scalar Gather rewrite requires a known input rank')
            axis %= len(shape)
            position = int(values[node.input[1]])
            if position < 0:
                if shape[axis] <= 0:
                    raise ValueError('Negative scalar Gather requires a known dimension')
                position += shape[axis]
            if position < 0 or (shape[axis] > 0 and position >= shape[axis]):
                raise ValueError('Scalar Gather index is out of range')
            axes = constant(prefix + 'axis', [axis])
            kept.extend([
                helper.make_node('Slice', [node.input[0], constant(prefix + 'start', [position]),
                    constant(prefix + 'end', [position + 1]), axes, constant(prefix + 'step', [1])], [prefix + 'slice']),
                helper.make_node('Squeeze', [prefix + 'slice', axes], list(node.output))])
            gathers += 1
        else:
            kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    needed = {name for n in model.graph.node for name in n.input}
    live = [t for t in model.graph.initializer if t.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(live)
    onnx.checker.check_model(model)
    return {'adapted_prelus': prelus, 'adapted_scalar_gathers': gathers}


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / 'Models/gpu'
    generator = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    shared = hashlib.sha256((Path(__file__).parent / 'prepare_gpu_models.py').read_bytes()).hexdigest()
    manifest = {'format_version': 1, 'generator_sha256': generator, 'shared_generator_sha256': shared}
    for name in ('a', 'b'):
        source = root / f'Models/model_{name}_{"fast" if name == "a" else "quality"}.onnx'
        target = output / f'model_{name}_coreml.onnx'
        details = fold(source, target, emulate_quantization=True)
        model = onnx.load(target)
        details.update(adapt(model))
        # ORT's fallback I/O-name cache key aliases A and B. Bind the key to
        # original model bytes and both transformations instead.
        key = hashlib.sha256((details['source_sha256'] + generator + shared).encode()).hexdigest()
        helper.set_model_props(model, {**{p.key: p.value for p in model.metadata_props}, 'COREML_CACHE_KEY': key})
        onnx.save(model, target)
        details['sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
        manifest[name] = details
    (output / 'coreml-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
