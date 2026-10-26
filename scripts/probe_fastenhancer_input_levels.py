#!/usr/bin/env python3
"""Measure level sensitivity on the user's post-chain bypass; no quality score."""
import json
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT/'validation-output/public-comparison-2026-10-26/user'
    renderer = ROOT/'build/macos-release-arm64/DeReverbRender'
    x, sr = sf.read(folder/'snippet_no_dereberb.flac')
    rows = []
    for step in [3000, 36000]:
        for gain in [.03, .1, .3, 1., 3.]:
            source = folder/f'level-input-{gain}.wav'
            output = folder/f'level-output-{step}-{gain}.wav'
            sf.write(source, x*gain, sr, subtype='FLOAT')
            result = subprocess.run([str(renderer), str(source), str(output), '257', '0', '1', str(step),
                                     '1', '0', '0', '1'], capture_output=True, text=True, check=True)
            stats = json.loads(result.stdout)
            assert stats['missed_hops'] == stats['dropped_hops'] == 0
            y, out_sr = sf.read(output)
            y /= gain
            assert out_sr == sr and y.shape == x.shape
            row = {'step': step, 'input_gain_db': float(20*np.log10(gain)), 'gain_undone_after_inference': True, 'intervals': {}}
            for a, b in [(0.36, .40), (5.72, 5.76), (5.76, 5.80), (3.6, 3.7)]:
                sl = slice(round(a*sr), round(b*sr))
                row['intervals'][f'{a:.2f}-{b:.2f}'] = float(10*np.log10(max(np.sum(y[sl]**2), 1e-20)/max(np.sum(x[sl]**2), 1e-20)))
            rows.append(row)
            print(row, flush=True)
    report = {'note': 'Same post-chain bypass at five input gains, gain undone after inference. Does not recreate the unknown pre-slot signal or DAW pre-roll; no clean reference.', 'rows': rows}
    (folder/'level-probe.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
