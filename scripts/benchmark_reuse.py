#!/usr/bin/env python3
"""CPU feasibility measurements, not a plugin integration or quality benchmark.

Uses pinned author code/weights under Dependencies/reuse-benchmark. Mamba's
author Python implementation is unchanged; only its CUDA selective scan is
replaced with reuse_scan_cpu.cpp. Validate that replacement before timing.
DPDFNet uses the production ONNX backend. Timings across these backends are
deployment feasibility results, not architecture speed limits.
"""
import argparse
import ast
import ctypes
import importlib.util
import importlib.metadata
import json
import platform
import statistics
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Dependencies/reuse-benchmark'
SCAN_THREADS = 1
SCAN_SECONDS = 0.
lib = ctypes.CDLL(str(DATA / 'reuse_scan_cpu.dylib'))
lib.reuse_scan.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5
lib.reuse_scan.restype = None


def cpu_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None,
             delta_softplus=False, return_last_state=False):
    global SCAN_SECONDS
    assert not return_last_state and u.device.type == 'cpu'
    assert u.dtype == torch.float32 and B.ndim == C.ndim == 3
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None]
    if delta_softplus:
        delta = F.softplus(delta)
    tensors = [u.contiguous(), delta.contiguous(), A.contiguous(),
               B.transpose(1, 2).contiguous(), C.transpose(1, 2).contiguous()]
    y = torch.empty_like(tensors[0])
    batch, channels, length = u.shape
    begin = time.perf_counter()
    lib.reuse_scan(*[v.data_ptr() for v in tensors], y.data_ptr(),
                   batch, channels, length, A.shape[1], SCAN_THREADS)
    SCAN_SECONDS += time.perf_counter() - begin
    if D is not None:
        y = y + u * D[None, :, None]
    return y * F.silu(z) if z is not None else y


def install_cpu_mamba():
    interface = types.ModuleType('mamba_ssm.ops.selective_scan_interface')
    interface.selective_scan_fn = cpu_scan
    interface.mamba_inner_fn = None
    sys.modules[interface.__name__] = interface
    package = types.ModuleType('mamba_ssm')
    package.__path__ = []
    sys.modules['mamba_ssm'] = package
    spec = importlib.util.spec_from_file_location('cpu_mamba_author', DATA / 'mamba_simple.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    package.Mamba = module.Mamba
    return module


def validate_scan(mamba):
    tree = ast.parse((DATA / 'selective_scan_interface.py').read_text())
    fn = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'selective_scan_ref')
    scope = {'torch': torch, 'F': F, 'repeat': repeat, 'rearrange': rearrange}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), '<author selective_scan_ref>', 'exec'), scope)
    reference = scope['selective_scan_ref']
    u, delta, z = [torch.randn(2, 256, 19) for _ in range(3)]
    a = -torch.rand(256, 16) * 16
    b, c = [torch.randn(2, 16, 19) for _ in range(2)]
    d, bias = [torch.randn(256) for _ in range(2)]
    expected = reference(u, delta, a, b, c, d, z, bias, True)
    actual = cpu_scan(u, delta, a, b, c, d, z, bias, True)
    scan_error = float((actual - expected).abs().max())
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    model = mamba.Mamba(64, d_state=16, d_conv=4, expand=4).eval()
    x = torch.randn(3, 17, 64)
    actual = model(x)
    mamba.selective_scan_fn = reference
    expected = model(x)
    mamba.selective_scan_fn = cpu_scan
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
    return {'scan_max_abs_error': scan_error,
            'mamba_max_abs_error': float((actual - expected).abs().max())}


def load_model(name):
    folder = DATA / name
    for key in list(sys.modules):
        if key == 'models' or key.startswith('models.'):
            del sys.modules[key]
    sys.path.insert(0, str(folder))
    realtime = name == 'Real-time_RE-USE'
    filename = ('streaming_generator_SEMamba_time_d1_random_layer_ahead_sep_conv'
                if realtime else 'generator_SEMamba_time_d4')
    module = __import__('models.' + filename, fromlist=['SEMamba'])
    cfg = json.loads((folder / 'config.json').read_text())
    cfg = cfg.get('cfg', cfg)
    cls = module.SEMamba_decoder_list if realtime else module.SEMamba
    model = cls(cfg)
    model.load_state_dict(load_file(str(folder / 'model.safetensors')), strict=True)
    model.eval()
    sys.path.pop(0)
    return model, cfg


def load_streaming(model):
    # Extract only the author's streaming classes; avoid CLI/HF/CUDA side effects.
    source = (DATA / 'Real-time_RE-USE/online_inference.py').read_text()
    tree = ast.parse(source)
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) or
             isinstance(n, ast.FunctionDef) and n.name == 'get_causal_padding_2d']
    scope = {'torch': torch, 'nn': torch.nn, 'F': F}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<author streaming classes>', 'exec'), scope)
    return scope['StreamingSEMamba'](model).eval()


def measure(call, repeats, seconds, label):
    global SCAN_SECONDS
    call()  # Warmup, excluded from all measurements.
    walls, cpus, scans = [], [], []
    for _ in range(repeats):
        SCAN_SECONDS = 0.
        cpu_begin, begin = time.process_time(), time.perf_counter()
        result = call()
        walls.append(time.perf_counter() - begin)
        cpus.append(time.process_time() - cpu_begin)
        scans.append(SCAN_SECONDS)
        outputs = (result,) if isinstance(result, torch.Tensor) else result
        if outputs is not None:
            assert all(bool(torch.isfinite(v).all()) for v in outputs)
    row = {'label': label, 'audio_seconds': seconds, 'wall_seconds': walls,
           'cpu_seconds': cpus, 'median_wall_rtf': statistics.median(walls) / seconds,
           'median_cpu_seconds_per_audio_second': statistics.median(cpus) / seconds,
           'median_scan_wall_seconds': statistics.median(scans)}
    print(json.dumps(row), flush=True)
    return row


def dpdf(variant, threads, repeats, seconds):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / f'Models/dpdfnet{variant}_48khz_hr.onnx'),
                                options, providers=['CPUExecutionProvider'])
    meta = sess.get_modelmeta().custom_metadata_map
    state = np.zeros(int(meta['state_size']), np.float32)
    erb = np.fromstring(meta['erb_norm_init'], sep=',', dtype=np.float32)
    spec = np.fromstring(meta['spec_norm_init'], sep=',', dtype=np.float32)
    state[:len(erb)], state[len(erb):len(erb)+len(spec)] = erb, spec
    spectra = np.random.default_rng(42).standard_normal((max(100, round(seconds*100)), 1, 1, 481, 2)).astype(np.float32)
    initial = state.copy()
    def call():
        nonlocal state
        state = initial.copy()
        for spectrum in spectra:
            out, state = sess.run(None, {'spec': spectrum, 'state_in': state})
        assert np.isfinite(out).all() and np.isfinite(state).all()
    return measure(call, repeats, len(spectra)/100, f'DPDFNet-{variant}-ORT-t{threads}')


def main():
    global SCAN_THREADS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', default=['dpdf', 'NVIDIA-NemotronLabs-RE-USE',
                   'NVIDIA-NemotronLabs-RE-USE-laughter', 'Real-time_RE-USE'])
    p.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    p.add_argument('--seconds', type=float, nargs='+', default=[0.5])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--stream-frames', type=int, default=25)
    p.add_argument('--exits', type=int, nargs='+', default=[3, 8, 12])
    p.add_argument('--output', type=Path, default=DATA / 'benchmark.json')
    args = p.parse_args()
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    mamba = install_cpu_mamba()
    report = {'platform': platform.platform(), 'torch': torch.__version__,
              'sample_rate': 48000, 'dtype': 'float32', 'channels': 1,
              'note': 'Network-only. DPDF: production ORT; RE-USE: author PyTorch + validated C++ CPU scan. No GPU.',
              'validation': {}, 'results': [], 'operation_counts': []}
    report['runtime_versions'] = {name: importlib.metadata.version(name)
                                  for name in ['torch', 'onnxruntime', 'numpy', 'einops', 'safetensors']}
    report['source_manifest'] = json.loads((DATA / 'source-manifest.json').read_text())
    report['model_revisions'] = {name: json.loads((DATA / name / 'metadata.json').read_text())['sha']
                                 for name in args.models if name != 'dpdf'}
    with torch.inference_mode():
        report['validation'].update(validate_scan(mamba))
        for name in args.models:
            if name != 'dpdf':
                model, cfg = load_model(name)
                realtime = name == 'Real-time_RE-USE'
                if realtime:
                    stream = load_streaming(model)
            for threads in args.threads:
                SCAN_THREADS = threads
                torch.set_num_threads(threads)
                if name == 'dpdf':
                    for variant in [2, 8]:
                        report['results'].append(dpdf(variant, threads, args.repeats, 5.))
                        args.output.write_text(json.dumps(report, indent=2)+'\n')
                    continue
                for seconds in args.seconds:
                    # SFI STFT: 40 ms window, 20 ms RT hop / 5 ms noncausal hop.
                    hop = 960 if realtime else 240
                    frames = round(seconds * 48000 / hop) + 1
                    mag = torch.rand(1, 961, frames)
                    pha = torch.randn_like(mag)
                    for exit_layer in args.exits if realtime else [30]:
                        call = (lambda: model(mag, pha, exit_layer, 0)) if realtime else (lambda: model(mag, pha))
                        row = measure(call, args.repeats, seconds,
                                      f'{name}-offline-exit{exit_layer}-t{threads}-{seconds}s')
                        report['results'].append(row)
                        if threads == args.threads[0]:
                            from torch.utils.flop_counter import FlopCounterMode
                            with FlopCounterMode(display=False) as counter:
                                call()
                            report['operation_counts'].append({'model': name, 'exit': exit_layer,
                                'seconds': seconds, 'dense_conv_matmul_gmac_per_audio_second':
                                counter.get_total_flops() / (2e9 * seconds),
                                'note': 'Counts dispatched conv/matmul FLOPs/2; C++ selective scan and other elementwise work excluded.'})
                        args.output.write_text(json.dumps(report, indent=2)+'\n')
                if realtime:
                    frames = args.stream_frames
                    mag = torch.rand(1, 961, frames)
                    pha = torch.randn_like(mag)
                    for exit_layer in args.exits:
                        def call_stream():
                            stream.reset(481)
                            outputs = [stream(mag[:,:,t:t+1], pha[:,:,t:t+1], exit_layer, 0)
                                       for t in range(frames)]
                            return tuple(torch.stack([x[i] for x in outputs], dim=-1) for i in [0,1])
                        offline = model(mag, pha, exit_layer, 0)
                        online = call_stream()
                        complex_off = torch.polar(F.relu(offline[0]).expm1(), offline[1])
                        complex_on = torch.polar(F.relu(online[0]).expm1(), online[1])
                        error = float((complex_off - complex_on).abs().max())
                        torch.testing.assert_close(complex_on, complex_off, atol=5e-4, rtol=5e-4)
                        report['validation'][f'stream_exit{exit_layer}_t{threads}_max_complex_error'] = error
                        row = measure(call_stream, args.repeats, frames * .02,
                                      f'{name}-stream-exit{exit_layer}-t{threads}')
                        row['mean_wall_ms_per_20ms_hop'] = row['median_wall_rtf'] * 20
                        report['results'].append(row)
                        args.output.write_text(json.dumps(report, indent=2)+'\n')
        args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
