#!/usr/bin/env python3
"""Network-only CPU probes of unchanged released weights, not quality tests.

Expected evaluation downloads are documented in model-evaluation.md. VR source
is the author's nets_new.py/layers_new.py. Only its crop_center helper is loaded
in isolation to avoid importing unrelated audio frontend dependencies.
"""
import ast
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import types

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]


def timed(call):
    call()
    walls, cpus = [], []
    for _ in range(3):
        cpu, wall = time.process_time(), time.perf_counter()
        result = call()
        walls.append(time.perf_counter() - wall)
        cpus.append(time.process_time() - cpu)
        if isinstance(result, torch.Tensor):
            assert torch.isfinite(result).all()
        else:
            assert all(np.isfinite(x).all() for x in result)
    return {'wall_seconds': walls, 'cpu_seconds': cpus}


def main():
    torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    ort.disable_telemetry_events()
    vr_root = ROOT / 'Dependencies/vr-dereverb-evaluation'
    expected = 'fff726b0adf09f2eadc2151645557db81e1a01fe15d91f9bbbfa9b50a007f1fd'
    with (vr_root / 'model.pth').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == expected
    source = ROOT / 'Dependencies/alternative-research/uvr-spec_utils.py'
    tree = ast.parse(source.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'crop_center')
    scope = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), scope)
    package = types.ModuleType('lib_v5')
    package.spec_utils = types.SimpleNamespace(crop_center=scope['crop_center'])
    sys.modules['lib_v5'] = package
    sys.path.insert(0, str(vr_root))
    from vr.nets_new import CascadedNet
    model = CascadedNet(1792, nout=32, nout_lstm=128).eval()
    model.load_state_dict(torch.load(vr_root / 'model.pth', map_location='cpu', weights_only=True), strict=True)
    rows = []
    with torch.inference_mode():
        for threads in [1, 4]:
            torch.set_num_threads(threads)
            for frames in [160, 512]:
                x = torch.rand(1, 2, 897, frames)
                row = timed(lambda: model.predict_mask(x))
                # 64 frames at each edge are discarded by the unmodified model.
                seconds = (frames - 128) * 576 / 44100
                row.update(threads=threads, input_frames=frames, useful_seconds=seconds,
                           wall_rtf_per_kept_output=statistics.median(row['wall_seconds'])/seconds,
                           cpu_seconds_per_kept_audio_second=statistics.median(row['cpu_seconds'])/seconds)
                rows.append(row)
                print(json.dumps({'model': 'UVR De-Reverb', **row}), flush=True)
    (vr_root / 'benchmark.json').write_text(json.dumps({
        'parameters': sum(p.numel() for p in model.parameters()), 'weight_sha256': expected,
        'note': 'Author PyTorch, float32 CPU, unchanged weights. Multiband spectral frontend excluded. Cost normalized by kept output.',
        'rows': rows}, indent=2) + '\n')

    ns_root = ROOT / 'Dependencies/nsnet2-evaluation'
    rows = []
    for threads in [1, 4]:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(ns_root / 'nsnet2-20ms-48k-baseline.onnx'),
                                       options, providers=['CPUExecutionProvider'])
        for frames in [47, 469]:
            features = np.random.default_rng(42).uniform(-8, 0, (1, frames, 513)).astype(np.float32)
            row = timed(lambda: session.run(None, {session.get_inputs()[0].name: features}))
            seconds = frames * 512 / 48000  # Actual hop in the released 48 kHz frontend.
            row.update(threads=threads, frames=frames, represented_seconds=seconds,
                       median_wall_rtf=statistics.median(row['wall_seconds'])/seconds,
                       median_cpu_s_per_audio_second=statistics.median(row['cpu_seconds'])/seconds)
            rows.append(row)
            print(json.dumps({'model': 'NSNet2 48k', **row}), flush=True)
        del session
    (ns_root / 'benchmark.json').write_text(json.dumps({
        'note': 'Archived Microsoft ONNX, unchanged. Whole-sequence calls reset internal recurrent state. Network only; dry-target capability unconfirmed.',
        'rows': rows}, indent=2) + '\n')


if __name__ == '__main__':
    main()
