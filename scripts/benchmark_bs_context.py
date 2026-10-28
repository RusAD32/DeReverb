#!/usr/bin/env python3
"""CPU-only rolling-window context benchmark for the 1.13M BS pilot.

Untrained weights: this measures computation, not dereverberation quality.
"""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import torch
import benchmark_tiny_roformer as sizing

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, q):
    return float(np.percentile(values, q))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--past', type=float, nargs='+', default=[.3, .6, 1.2, 2., 3., 4.])
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--output-ms', type=float, default=250.)
    parser.add_argument('--lookahead-ms', type=float, default=125.)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--calls-per-round', type=int, default=20)
    parser.add_argument('--report', type=Path, default=ROOT/'validation/bs-context-sizing-2026-10-28.json')
    args = parser.parse_args()
    assert min(args.past) >= 0 and min(args.threads) >= 1
    assert args.output_ms > 0 and args.lookahead_ms > 22 and args.rounds > 0 and args.calls_per_round > 0
    sr = 48000
    step = round(sr*args.output_ms/1000)
    future = round(sr*args.lookahead_ms/1000)
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(42)
    mods = sizing.load_sources()
    cfg = next(c for c in sizing.configs() if c['label'] == 'BS-64-compact-nonlinear-mask')
    model = sizing.make_model(mods, cfg).eval()
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == 1129958
    call_count = args.rounds*args.calls_per_round
    maximum = round(max(args.past)*sr)+step+future+(call_count-1)*step
    source = torch.randn(1, maximum)*.05
    cpu_name = platform.processor()
    if platform.system() == 'Darwin':
        try:
            cpu_name = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            cpu_name = platform.processor()+' (CPU brand query unavailable)'
    report = {
        'note': 'Untrained 1.13M BS architecture, mono48k FP32 CPU PyTorch; full noncausal forward recomputed for each useful output block. Cropping/copy included, context assembly allocations, seam blending and DAW scheduling excluded. Thread count is not core affinity. No quality or actual VST latency claim.',
        'source_revision': sizing.REV, 'source_sha256': sizing.EXPECTED,
        'platform': platform.platform(), 'cpu': cpu_name,
        'versions': {n: importlib.metadata.version(n) for n in ['torch','einops','rotary-embedding-torch','beartype','librosa']},
        'config': cfg, 'parameters': parameters, 'fp32_weight_bytes': parameters*4,
        'sample_rate': sr, 'output_samples': step, 'lookahead_samples': future,
        'output_seconds': step/sr, 'lookahead_seconds': future/sr,
        'nominal_buffering_seconds': (step+future)/sr,
        'rounds': args.rounds, 'calls_per_round': args.calls_per_round,
        'rows': []}
    rows = {}
    for threads in args.threads:
        for past in args.past:
            past_samples = round(past*sr)
            rows[(threads,past)] = {'threads': threads, 'past_seconds': past_samples/sr,
                'input_seconds': (past_samples+step+future)/sr,
                'stft_frames': (past_samples+step+future)//512+1,
                'wall_seconds': [], 'cpu_seconds': []}
    with torch.inference_mode():
        for past in args.past:
            count = round(past*sr)+step+future
            counts = sizing.operation_count(model, source[:,:count], mods['attend'].Attend)
            for threads in args.threads: rows[(threads,past)]['macs_per_forward'] = counts
        for threads in args.threads:
            torch.set_num_threads(threads)
            # Rotate context order to reduce correlation with warmup/temperature.
            for round_index in range(args.rounds):
                order = args.past[round_index % len(args.past):]+args.past[:round_index % len(args.past)]
                for past in order:
                    row = rows[(threads,past)]
                    past_samples = round(past*sr)
                    count = past_samples+step+future
                    # Warm RoPE/kernel caches for this shape outside measurement.
                    model(source[:,:count]); model(source[:,:count])
                    for i in range(args.calls_per_round):
                        offset = (round_index*args.calls_per_round+i)*step
                        wave = source[:, offset:offset+count]
                        c,t = time.process_time(), time.perf_counter()
                        y = model(wave)
                        chunk = y[..., past_samples:past_samples+step].clone()
                        wall,cpu = time.perf_counter()-t, time.process_time()-c
                        assert chunk.shape[-1] == step and torch.isfinite(chunk).all()
                        row['wall_seconds'].append(wall); row['cpu_seconds'].append(cpu)
                    print('round', round_index+1, 'threads',threads,'past',past,
                          'median_ms',round(statistics.median(row['wall_seconds'])*1000,2),flush=True)
    for threads in args.threads:
        for past in args.past:
            row = rows[(threads,past)]
            wall,cpu = row['wall_seconds'], row['cpu_seconds']
            period = step/sr
            row.update(calls=len(wall),median_call_wall_ms=statistics.median(wall)*1000,
                p95_call_wall_ms=percentile(wall,95)*1000,p99_call_wall_ms=percentile(wall,99)*1000,
                max_call_wall_ms=max(wall)*1000,median_cpu_seconds_per_output_second=statistics.median(cpu)/period,
                mean_cpu_seconds_per_output_second=sum(cpu)/(len(cpu)*period),
                median_wall_seconds_per_output_second=statistics.median(wall)/period,
                forwards_exceeding_output_period=sum(t > period for t in wall),
                observed_p99_buffering_plus_compute_ms=(period+future/sr)*1000+percentile(wall,99)*1000)
            report['rows'].append(row)
    report['limitations'] = ['Random weights: no trained quality or context benefit established.',
        '60 calls per default row; observed p99/max is not a reliable worst-case realtime guarantee.',
        'Chunk assembly, overlap seam treatment and host overhead need additional budget.',
        'Longer past retains the same 375ms nominal buffering under this framing, but requires more execution time.',
        'OS may migrate threads; Intel 13700KF/Linux and simultaneous plugin instances are not measured here.',
        'No causal state caching, quantization, torch.compile, ONNX or native DSP optimization.']
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print('PASS', args.report)
    for r in report['rows']:
        print(r['threads'],r['past_seconds'],round(r['median_call_wall_ms'],2),round(r['p99_call_wall_ms'],2),round(r['median_cpu_seconds_per_output_second'],4))


if __name__ == '__main__': main()
