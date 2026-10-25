#!/usr/bin/env python3
"""Check native FastEnhancer against retained benchmark WAVs and host contracts."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--renderer', type=Path, default=ROOT/'build/macos-release-arm64/DeReverbRender')
    p.add_argument('--fixtures', type=Path, default=ROOT/'validation-output/fastenhancer-full-2026-10-25')
    p.add_argument('--output', type=Path, default=ROOT/'validation-output/fastenhancer-plugin-0.8')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'note': 'Native CPU FP32 M3 Pro. Python/ONNX benchmark-reference parity, PDC-trimmed WAVs; 24-bit renderer output. No subjective quality claim.',
              'manifest': json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text()),
              'reference_cases': [], 'host_cases': []}

    def render(source, tag, step, block=257, realtime=0, independent=0):
        output = args.output/(tag+'.wav')
        run = subprocess.run([str(args.renderer), str(source), str(output), str(block),
                              str(realtime), '1', str(step), '1', '0', str(independent)],
                             capture_output=True, text=True, check=True)
        stats = json.loads(run.stdout)
        assert stats['missed_hops'] == stats['dropped_hops'] == 0
        y, sr = sf.read(output)
        assert np.isfinite(y).all()
        return y, sr, stats

    for folder in sorted((args.fixtures/'core').iterdir()):
        if not folder.is_dir():
            continue
        for step, label in [(103000, 'New-best'), (128000, 'New-latest')]:
            y, sr, stats = render(folder/'input.wav', folder.name+'-'+str(step), step)
            reference, ref_sr = sf.read(folder/(label+'.wav'))
            assert sr == ref_sr == 48000 and y.shape == reference.shape
            error = y-reference
            peak = float(np.max(np.abs(error)))
            rms = float(np.sqrt(np.mean(error**2)))
            snr = float(10*np.log10(np.sum(reference**2)/max(np.sum(error**2), 1e-30)))
            # KissFFT and torch FFT differ in FP32 rounding; compressed complex
            # masks amplify some near-zero-bin perturbations. Check both peak
            # and signal-relative error rather than exact float equality.
            assert peak < 5e-5 and snr > 80, (folder.name, step, peak, snr)
            report['reference_cases'].append({'case': folder.name, 'step': step, 'peak_error': peak,
                                              'rms_error': rms, 'agreement_snr_db': snr, 'native': stats})
            print('reference', folder.name, step, peak, flush=True)
    base = args.fixtures/'core/p002_emo_adoration_sentences-room/input.wav'
    x, _ = sf.read(base)
    for rate in [44100, 48000, 96000]:
        source = args.output/f'host-{rate}.wav'
        data = resample_poly(x, rate//100, 480)
        # Equal channels first, then diverging: exercise actual state forking.
        stereo = np.column_stack([data, data])
        start = rate//3
        stereo[start:, 1] += 0.007*np.sin(np.arange(len(data)-start)*0.037)
        sf.write(source, stereo, rate, subtype='FLOAT')
        for step in [103000, 128000]:
            a, _, stats = render(source, f'host-{rate}-{step}-small', step)
            b, _, _ = render(source, f'host-{rate}-{step}-large', step, block=4097)
            c, _, _ = render(source, f'host-{rate}-{step}-independent', step, independent=1)
            block_error = float(np.max(np.abs(a-b)))
            fork_error = float(np.max(np.abs(a-c)))
            assert block_error < 1e-7 and fork_error < 1e-7
            report['host_cases'].append({'rate': rate, 'step': step, 'block_partition_peak_error': block_error,
                                         'dual_mono_fork_peak_error': fork_error, 'native': stats})
    for step in [103000, 128000]:
        y, _, stats = render(base, f'paced-{step}', step, realtime=1)
        offline, _, _ = render(base, f'offline-{step}', step)
        error = float(np.max(np.abs(y-offline)))
        assert error < 1e-7
        report['host_cases'].append({'step': step, 'paced_realtime_peak_error': error, 'native': stats})
    destination = ROOT/'validation/fastenhancer-0.8-macos-arm64.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS:', destination)


if __name__ == '__main__':
    main()
