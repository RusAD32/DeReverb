#!/usr/bin/env python3
"""Compare processing wall time and total CPU, including concurrent instances.

Uses offline processes as a host-independent approximation of independent
anticipative FX jobs. Startup is included in batch wall time but excluded from
each renderer's processing measurements. It is not a DAW scheduling benchmark.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--render', type=Path, default=ROOT / 'build/macos-release-arm64/DeReverbRender')
    p.add_argument('--model', type=int, choices=[2, 8, 112, 64], default=2)
    p.add_argument('--threads', type=int, choices=[1, 2, 4], nargs='+', default=[1, 2, 4])
    p.add_argument('--instances', type=int, nargs='+', default=[1])
    p.add_argument('--output', type=Path, default=ROOT / 'validation-output/thread-benchmark')
    args = p.parse_args()
    if any(n < 1 or n > 16 for n in args.instances):
        p.error('instances must be 1..16')
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    reference = None
    for count in args.instances:
        for threads in args.threads:
            def run(index):
                output = args.output / f'model{args.model}-instances{count}-threads{threads}-{index}.wav'
                result = subprocess.run([str(args.render), str(args.input.resolve()), str(output),
                                         '257', '0', '1', str(args.model), '1', '0', '0', str(threads)],
                                        check=True, capture_output=True, text=True)
                return json.loads(result.stdout), sf.read(output, dtype='float32', always_2d=True)[0]
            begin = time.perf_counter()
            with ThreadPoolExecutor(max_workers=count) as pool:
                runs = list(pool.map(run, range(count)))
            batch_wall = time.perf_counter() - begin
            if reference is None:
                reference = runs[0][1]
            error = max(float(np.max(np.abs(audio - reference))) for _, audio in runs)
            assert error < 5e-5, f'Thread count changed output: {error}'
            record = {'model': args.model, 'threads': threads, 'instances': count,
                      'batch_wall_s_including_startup': batch_wall,
                      'processing_wall_s_per_instance': [m['seconds'] for m, _ in runs],
                      'total_processing_cpu_s': sum(m['process_cpu_seconds'] for m, _ in runs),
                      'max_hop_ms': max(m['max_hop_ms'] for m, _ in runs),
                      'peak_output_error': error}
            records.append(record)
            print(json.dumps(record), flush=True)
    (args.output / 'report.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
