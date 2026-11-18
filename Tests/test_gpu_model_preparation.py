"""Check derived graph rounding/clipping against the original ORT CPU graph.
Run with a development Python containing numpy, onnx and onnxruntime.
"""
import importlib.util
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

spec = importlib.util.spec_from_file_location(
    'prepare_gpu_models', Path(__file__).resolve().parents[1] / 'scripts/prepare_gpu_models.py')
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_coreml_models import adapt


class PreparationTests(unittest.TestCase):
    def compare(self, nodes, initializers, samples, emulate):
        graph = helper.make_graph(nodes, 'quantization-edge-cases',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, list(samples.shape))],
            [helper.make_tensor_value_info('out', TensorProto.FLOAT, list(samples.shape))],
            initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
        model.ir_version = 9
        with tempfile.TemporaryDirectory() as directory:
            source, target = (Path(directory) / name for name in ('source.onnx', 'derived.onnx'))
            onnx.save(model, source)
            prepare.fold(source, target, emulate_quantization=emulate)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            expected = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider']).run(None, {'x': samples})[0]
            actual = ort.InferenceSession(str(target), options, providers=['CPUExecutionProvider']).run(None, {'x': samples})[0]
            np.testing.assert_array_equal(actual, expected)

    def test_activation_rounding_and_clipping(self):
        for dtype, zeros in ((np.int8, (-128, -17, 0, 17, 127)), (np.uint8, (0, 17, 127, 255))):
            for zero in zeros:
                for scale in (0.125, 0.0314):
                    with self.subTest(dtype=dtype, zero=zero, scale=scale):
                        # Every tie, its two adjacent floats, and out-of-range values.
                        ties = np.arange(-512.5, 512.5, dtype=np.float32) * np.float32(scale)
                        samples = np.concatenate((np.nextafter(ties, -np.inf), ties, np.nextafter(ties, np.inf)))
                        self.compare([
                            helper.make_node('QuantizeLinear', ['x', 'scale', 'zero'], ['q']),
                            helper.make_node('DequantizeLinear', ['q', 'scale', 'zero'], ['out'])],
                            [numpy_helper.from_array(np.array(scale, np.float32), 'scale'),
                             numpy_helper.from_array(np.array(zero, dtype), 'zero')], samples, True)

    def test_constant_per_axis_dequantization(self):
        weights = np.arange(-128, 128, dtype=np.int8).reshape(2, 128)
        self.compare([
            helper.make_node('DequantizeLinear', ['weights', 'scale', 'zero'], ['float_weights'], axis=0),
            helper.make_node('Add', ['x', 'float_weights'], ['out'])],
            [numpy_helper.from_array(weights, 'weights'),
             numpy_helper.from_array(np.array([.0314, .125], np.float32), 'scale'),
             numpy_helper.from_array(np.array([-17, 19], np.int8), 'zero')],
            np.zeros(weights.shape, np.float32), False)


class CoreMlPreparationTests(unittest.TestCase):
    def compare(self, nodes, initializers, samples, output_shape):
        graph = helper.make_graph(nodes, 'coreml-layout-cases',
            [helper.make_tensor_value_info('x', TensorProto.FLOAT, list(samples.shape))],
            [helper.make_tensor_value_info('out', TensorProto.FLOAT, output_shape)], initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)])
        model.ir_version = 9
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        expected = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider']).run(None, {'x': samples})[0]
        adapt(model)
        actual = ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider']).run(None, {'x': samples})[0]
        np.testing.assert_array_equal(actual, expected)

    def test_prelu_channel_layout(self):
        samples = np.linspace(-4, 4, 24, dtype=np.float32).reshape(2, 3, 4)
        self.compare([helper.make_node('PRelu', ['x', 'slopes'], ['out'])],
            [numpy_helper.from_array(np.array([[-.2], [0], [.35]], np.float32), 'slopes')],
            samples, list(samples.shape))

    def test_scalar_gather_axes_and_negative_indices(self):
        samples = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        for axis in (0, 1, 2, -1):
            for index in (0, -1):
                shape = list(samples.shape)
                del shape[axis]
                with self.subTest(axis=axis, index=index):
                    self.compare([helper.make_node('Gather', ['x', 'index'], ['out'], axis=axis)],
                        [numpy_helper.from_array(np.array(index, np.int64), 'index')], samples, shape)


if __name__ == '__main__':
    unittest.main()
