#!/usr/bin/env python3
"""Check that reported tail includes model/filter output after input silence."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--render', type=Path, default=ROOT / 'build/macos-release-arm64/DeReverbRender')
    args = p.parse_args()
    folder = ROOT / 'validation-output/tail'
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    for rate in [44100, 48000, 96000]:
        last_input = rate + 13  # exercise a non-hop-aligned end
        t = np.arange(last_input) / rate
        voice = 0.1 * np.sin(2 * np.pi * 130 * t) + 0.03 * np.sin(2 * np.pi * 260 * t)
        voice += np.random.default_rng(1).normal(0, 0.01, last_input)
        audio = np.zeros((3 * rate, 2), np.float32)
        audio[:last_input, 0] = audio[:last_input, 1] = voice
        input_path = folder / f'input-{rate}.wav'
        sf.write(input_path, audio, rate, subtype='FLOAT')
        for model in [2, 8]:
            output_path = folder / f'output-{rate}-{model}.wav'
            run = subprocess.run([str(args.render), str(input_path), str(output_path), '257', '0', '1', str(model)],
                                 capture_output=True, text=True, check=True)
            metadata = json.loads(run.stdout)
            result = sf.read(output_path, dtype='float32', always_2d=True)[0]
            nonzero = np.flatnonzero(np.any(result != 0, axis=1))
            measured = int(nonzero[-1]) - (last_input - 1) + metadata['latency_samples'] if len(nonzero) else 0
            assert measured <= metadata['tail_samples'], (model, rate, measured, metadata)
            assert metadata['tail_samples'] < rate, 'Unexpectedly long host tail'
            record = {'model': model, 'rate': rate, 'reported_tail_samples': metadata['tail_samples'],
                      'measured_tail_samples_24bit': measured, 'latency_samples': metadata['latency_samples']}
            records.append(record)
            print(json.dumps(record), flush=True)
    (folder / 'report.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
