#!/usr/bin/env python3
"""Compare the full processor with continuous inference on exact plugin input."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, default=Path.home()/'Downloads/snippet_clean.flac')
    p.add_argument('--build', type=Path, default=ROOT/'build/macos-release-arm64')
    p.add_argument('--output', type=Path, default=ROOT/'validation-output/exact-input-2026-10-26')
    p.add_argument('--report', type=Path, default=ROOT/'validation/exact-input-silence-fix-2026-10-26.json')
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    x, sr = sf.read(args.input)
    assert x.ndim == 1 and sr == 48000
    if args.input.resolve() != (args.output/args.input.name).resolve():
        shutil.copyfile(args.input, args.output/args.input.name)
    report = {'note': 'Exact user plugin-input recording, not an anechoic target. Processor/direct inference compared before downstream EQ/compression/de-essing.',
              'input': {'file': args.input.name, 'sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(), 'samples': len(x), 'sample_rate': sr},
              'models': json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text()),
              'baseline': [], 'fixed': []}

    def levels(y):
        result = {}
        for a, b in [(0.36, .4), (5.72, 5.76), (5.76, 5.8), (3.6, 3.7)]:
            sl = slice(round(a*sr), round(b*sr))
            result[f'{a:.2f}-{b:.2f}'] = float(10*np.log10(max(np.sum(y[sl]**2), 1e-20)/max(np.sum(x[sl]**2), 1e-20)))
        return result

    for name in ['Small-best', 'Medium-best']:
        before = args.output/(name+'-processor.wav')
        control = args.output/(name+'-processor-floor.wav')
        if before.exists():
            y, _ = sf.read(before)
            row = {'model': name, 'captured_before_fix': True, 'levels_db': levels(y), 'sha256': hashlib.sha256(before.read_bytes()).hexdigest()}
            if control.exists():
                y, _ = sf.read(control); row['zero_floor_control_levels_db'] = levels(y)
            report['baseline'].append(row)

    variants = [('Small-best', 3000), ('Small-latest', 7750), ('Medium-best', 36000), ('Medium-latest', 46750)]
    for selection, (name, step) in enumerate(variants):
        for block in [257, 4097]:
            direct = args.output/f'{name}-continuous-{block}.wav'
            run = subprocess.run([str(args.build/'DeReverbRender'), str(args.input), str(direct), str(block), '0', '1', str(step),
                                  '1', '0', '0', '1'], capture_output=True, text=True, check=True)
            direct_stats = json.loads(run.stdout)
            d, _ = sf.read(direct)
            fixed = args.output/f'{name}-fixed-{block}.wav'
            run = subprocess.run([str(args.build/'DeReverbProcessorTests'), '--render-input', str(args.input), str(fixed),
                                  str(selection), str(block), '0', '0'], capture_output=True, text=True, check=True)
            y, _ = sf.read(fixed)
            stats = json.loads(run.stdout)
            error = float(np.max(np.abs(y-d)))
            assert y.shape == d.shape == x.shape and error < 2e-6
            assert 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
            assert stats['latency_samples'] == direct_stats['latency_samples']
            report['fixed'].append({'model': name, 'step': step, 'block': block, 'realtime': False,
                'peak_error_vs_continuous': error, 'levels_db': levels(y), 'processor': stats})
            print(name, block, error, flush=True)
        if selection in [0, 2]:
            path = args.output/f'{name}-fixed-paced.wav'
            run = subprocess.run([str(args.build/'DeReverbProcessorTests'), '--render-input', str(args.input), str(path),
                                  str(selection), '257', '1', '0'], capture_output=True, text=True, check=True)
            y, _ = sf.read(path); d, _ = sf.read(args.output/f'{name}-continuous-257.wav')
            stats = json.loads(run.stdout); error = float(np.max(np.abs(y-d)))
            assert error < 2e-6 and 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
            report['fixed'].append({'model': name, 'step': step, 'block': 257, 'realtime': True,
                'peak_error_vs_continuous': error, 'levels_db': levels(y), 'processor': stats})
    for filename in ['freeze-probe.json', 'silent-state-probe.json']:
        if (args.output/filename).exists(): report[filename] = json.loads((args.output/filename).read_text())
    # Insert a common-hop-aligned silent gap inside the user's existing gap.
    # The full clip preserves context around the annotated aspiration.
    extended = args.output/'tail-freeze/user-extended-input.wav'
    if extended.exists():
        ex, rate = sf.read(extended); assert rate == sr
        shift = (len(ex)-len(x))/sr
        report['extended_silent_gap_checks'] = []
        for selection, (name, step) in enumerate(variants):
            for silence in [0, 1, 2]:
                dest = args.output/f'extended-{step}-silence{silence}.wav'
                run = subprocess.run([str(args.build/'DeReverbProcessorTests'), '--render-input', str(extended), str(dest),
                                      str(selection), '257', '0', '0', str(silence)], capture_output=True, text=True, check=True)
                stats = json.loads(run.stdout)
                assert 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
                y, _ = sf.read(dest)
                sl = slice(round((5.76+shift)*sr), round((5.80+shift)*sr))
                gain = float(10*np.log10(max(np.sum(y[sl]**2), 1e-20)/np.sum(ex[sl]**2)))
                report['extended_silent_gap_checks'].append({'model': name, 'step': step, 'silence_mode': silence,
                    'added_silence_seconds': shift, 'aspiration_40ms_gain_db': gain, 'processor': stats})
    warmed_report = args.output/'warmed-state-exact-input-silence-fix-2026-10-26.json'
    if warmed_report.exists():
        report['rejected_neutral_state_experiment'] = json.loads(warmed_report.read_text()).get('extended_silent_gap_checks', [])
    report['conclusion'] = ('Reset-and-suspend caused the observed processor/direct discrepancy. '
        'FastEnhancer now keeps the analysis/resampler timeline running; the default holds existing neural memory '
        'after two seconds of exactly zero analysis frames. Continuous and one-second options are available. '
        'No model weights changed. Original short-gap input matches continuous; extended gaps validate aspiration separately.')
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS', args.report)


if __name__ == '__main__':
    main()
