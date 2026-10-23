#!/usr/bin/env python3
"""Verify dual-mono skipping and forks against two fully independent networks."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--render', type=Path, default=ROOT / 'build/macos-release-arm64/DeReverbRender')
    args = parser.parse_args()
    folder = ROOT / 'validation-output/dual-mono'
    folder.mkdir(parents=True, exist_ok=True)
    base, rate = sf.read(ROOT / 'validation-output/model2/fixture.wav', dtype='float32', always_2d=True)
    assert rate == 48000
    records = []
    for model in [2, 8]:
        for rate in [48000, 44100]:
            source = base if rate == 48000 else resample_poly(base, 147, 160, axis=0).astype(np.float32)
            for case in ['identical', 'split-rejoin', 'different']:
                audio = source.copy()
                if case != 'different':
                    audio[:, 1] = audio[:, 0]
                if case == 'split-rejoin':
                    # Fork in a partial host/model hop, then rejoin. Rejoining
                    # inputs must retain independent, different recurrent states.
                    start = 2 * rate + 13
                    audio[start:3 * rate, 1] = source[start:3 * rate, 1]
                input_path = folder / f'{model}-{rate}-{case}.wav'
                sf.write(input_path, audio, rate, subtype='FLOAT')
                runs, outputs = [], []
                for independent in [True, False]:
                    output_path = input_path.with_stem(input_path.stem + f'-independent{int(independent)}')
                    run = subprocess.run([str(args.render), str(input_path), str(output_path), '257', '0', '1', str(model), '1', '0', str(int(independent))], capture_output=True, text=True, check=True)
                    runs.append(json.loads(run.stdout))
                    outputs.append(sf.read(output_path, dtype='float32', always_2d=True)[0])
                error = float(np.max(np.abs(outputs[0] - outputs[1])))
                assert np.array_equal(outputs[0], outputs[1]), (model, rate, case, error)
                record = {'model': model, 'rate': rate, 'case': case, 'peak_error': error,
                          'independent_s': runs[0]['seconds'], 'optimized_s': runs[1]['seconds'],
                          'speedup': runs[0]['seconds'] / runs[1]['seconds']}
                records.append(record)
                print(json.dumps(record), flush=True)
    (folder / 'report.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
