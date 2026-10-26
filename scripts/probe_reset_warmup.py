#!/usr/bin/env python3
"""Compare one zero GRU step and one zero audio hop at startup; no weight changes."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import benchmark_fastenhancer_checkpoints as bench
from compare_fastenhancer_audio import metrics
from score_fastenhancer_refinement import measures

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); ort.disable_telemetry_events()
    out = ROOT/'validation-output/reset-warmup-2026-10-26'; out.mkdir(exist_ok=True)
    ext = ROOT/'validation-output/fastenhancer-refinement-2026-10-24/extended'
    cases = []
    for folder in ['p012_rainbow_05_whisper-dry', 'p016_rainbow_03_regular-dry',
                   'p014_rainbow_04_loud-dry_loud', 'p020_freeform_speech_01-early',
                   'p014_rainbow_04_loud-short_room', 'p017_rainbow_08_fast-long_room']:
        x, sr = sf.read(ext/folder/'input.wav', dtype='float32')
        target, _ = sf.read(ext/folder/'reference.wav', dtype='float32')
        cases.append((folder, x, target, None))
    user, sr = sf.read(Path.home()/'Downloads/snippet_clean.flac', dtype='float32')
    cases += [('user-full', user, None, [(0.36, .40), (5.72, 5.80), (5.76, 5.80)]),
              ('user-aspiration-at-start', user[round(5.3*sr):round(6.3*sr)], None, [(.42, .50), (.46, .50)])]
    report = {'note': 'Reference inference startup experiment. Cache-one-step primes only recurrent state; prepend-one-hop also primes STFT history with silence. Cropping removes the extra hop. Not deployed automatically.', 'rows': []}
    for m in json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())['models']:
        session = ort.InferenceSession(str(ROOT/'Models'/m['file']), bench.options(1), providers=['CPUExecutionProvider'])
        hop = m['native_hop']; names = [i.name for i in session.get_inputs()]
        initial = [np.zeros(i.shape, dtype='f') for i in session.get_inputs()[1:]]
        primed = session.run(None, dict(zip(names, [np.zeros((1, 513, 1, 2), dtype='f')]+initial)))[1:]
        frontend = SimpleNamespace(stft=SimpleNamespace(window=torch.hann_window(1024), n_fft=1024, hop_size=hop))
        for case, x, target, intervals in cases:
            for strategy in ['current', 'cache-one-step', 'prepend-one-hop']:
                source = np.r_[np.zeros(hop, dtype='f'), x] if strategy == 'prepend-one-hop' else x
                state = primed if strategy == 'cache-one-step' else initial
                y = bench.waveform(session, frontend, source, state)
                if strategy == 'prepend-one-hop': y = y[hop:]
                assert len(y) == len(x) and np.isfinite(y).all()
                row = {'step': m['step'], 'case': case, 'strategy': strategy, 'clean_reference': target is not None}
                if target is not None: row.update(metrics(y, target)); row.update(measures(y, target, sr))
                if intervals:
                    row['levels_db'] = {}
                    for a, b in intervals:
                        sl = slice(round(a*sr), round(b*sr))
                        row['levels_db'][f'{a:.2f}-{b:.2f}'] = float(10*np.log10(max(np.sum(y[sl].astype('d')**2), 1e-20)/np.sum(x[sl].astype('d')**2)))
                report['rows'].append(row)
                sf.write(out/f'{m["step"]}-{case}-{strategy}.wav', y, sr, subtype='FLOAT')
            print(m['step'], case, flush=True)
    report['summary'] = {}
    for strategy in ['current', 'cache-one-step', 'prepend-one-hop']:
        rows = [r for r in report['rows'] if r['strategy'] == strategy and r['clean_reference']]
        report['summary'][strategy] = {'mean_stoi': float(np.mean([r['stoi'] for r in rows])), 'mean_si_sdr_db': float(np.mean([r['si_sdr_db'] for r in rows]))}
    report['deployment_decision'] = 'Keep existing reset initialization. One-frame priming modestly improves Small aspiration in an isolated crop, but worsens Medium Best 40ms aspiration from -0.17 dB to -1.14 dB (GRU-only) or -1.52 dB (prepend audio hop). Aggregate intelligibility changes are small and SI-SDR slightly worsens. Full user clip is essentially unchanged.'
    destination = ROOT/'validation/reset-warmup-2026-10-26.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS', destination, report['summary'])


if __name__ == '__main__': main()
