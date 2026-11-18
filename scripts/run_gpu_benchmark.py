#!/usr/bin/env python3
"""Run isolated Linux CPU/CUDA comparisons and retain JSONL results and GPU telemetry."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    parser.add_argument('--cuda-library-root', type=Path)
    parser.add_argument('--seconds', type=float, default=6)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--micro-repeats', type=int, default=3)
    args = parser.parse_args()
    env = os.environ.copy()
    if args.cuda_library_root:
        libraries = sorted(str(p) for p in args.cuda_library_root.glob('*/lib'))
        env['LD_LIBRARY_PATH'] = ':'.join(libraries + ([env['LD_LIBRARY_PATH']] if env.get('LD_LIBRARY_PATH') else []))
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    monitor_file = prefix.with_suffix('.gpu.csv').open('w')
    monitor = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm,clocks.mem',
                                '--format=csv,noheader,nounits', '-l', '1'], stdout=monitor_file, stderr=subprocess.DEVNULL)
    metadata = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'gpu': subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
                'cpu': subprocess.check_output(['lscpu'], text=True)}
    prefix.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    jobs = []
    for repeat in range(args.micro_repeats):
        for model in ('A', 'B'):
            devices = ['openvino', 'ort', 'cuda']
            devices = devices[repeat % 3:] + devices[:repeat % 3]
            for device in devices:
                jobs.append(['micro', model, device, str(repeat)])
    for repeat in range(args.repeats):
        for model in (('A', 'B') if repeat % 2 == 0 else ('B', 'A')):
            workloads = [(1, 0), (5, 0), (8, 0), (8, 1)]
            if repeat % 2:
                workloads.reverse()
            for instances, stereo in workloads:
                for device in (('openvino', 'cuda') if repeat % 2 == 0 else ('cuda', 'openvino')):
                    jobs.append(['paced', model, device, str(instances), str(stereo), str(repeat), str(args.seconds)])
    try:
        # Capture a short baseline before this process submits GPU work.
        time.sleep(4)
        with prefix.with_suffix('.jsonl').open('w') as results, prefix.with_suffix('.log').open('w') as log:
            for index, job in enumerate(jobs):
                started = datetime.datetime.now(datetime.timezone.utc).isoformat()
                command = [str(args.binary.resolve())] + job
                completed = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
                log.write(started + ' ' + ' '.join(job) + '\n' + completed.stderr)
                log.flush()
                if completed.returncode:
                    raise RuntimeError(f'Benchmark failed ({completed.returncode}): {job}; see {prefix.with_suffix(".log")}')
                rows = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith('{')]
                if len(rows) != 1:
                    raise RuntimeError(f'Expected one result for {job}')
                row = rows[0]
                row['started_utc'] = started
                results.write(json.dumps(row) + '\n')
                results.flush()
                print(f'{index+1}/{len(jobs)} {json.dumps(row)}', flush=True)
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()
    print('Saved benchmark results:', prefix.with_suffix('.jsonl'), flush=True)


if __name__ == '__main__':
    main()
