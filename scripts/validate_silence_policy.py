#!/usr/bin/env python3
"""Validate native pause timing, state-preserving reference and CPU saving."""
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess

import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort
import benchmark_fastenhancer_checkpoints as bench
from compare_fastenhancer_audio import metrics
from score_fastenhancer_refinement import measures

ROOT = Path(__file__).resolve().parents[1]


class ReferencePause:
    def __init__(self, session, tail_frames):
        self.s, self.limit = session, tail_frames
        self.silent = 0
        self.paused = False

    def run(self, _, inputs):
        self.silent = self.silent+1 if np.all(inputs['spec_in'] == 0) else 0
        if self.silent > self.limit:
            self.paused = True
            return [np.zeros_like(inputs['spec_in'])]+[inputs[f'cache_in_{i}'] for i in range(len(inputs)-1)]
        self.paused = False
        return self.s.run(None, inputs)


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); ort.disable_telemetry_events()
    out = ROOT/'validation-output/exact-input-2026-10-26/native-policy'
    out.mkdir(exist_ok=True)
    executable = ROOT/'build/macos-release-arm64/DeReverbProcessorTests'
    prefix, sr = sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav', dtype='float32')
    target, _ = sf.read(ROOT/'validation-output/fastenhancer-refinement-2026-10-24/extended/p012_rainbow_05_whisper-dry/reference.wav', dtype='float32')
    zero_file = out/'zeros-30s.wav'; sf.write(zero_file, np.zeros(30*sr, dtype='f'), sr, subtype='FLOAT')
    report = {'note': 'M3 Pro, mono 48k. Native gap consistency uses common-hop-rounded silence. Quality compares dry whisper with its clean target. CPU excludes preparation/output encoding.',
              'gap_checks': [], 'cpu': [], 'paced': []}

    def render(source, dest, selection, silence, realtime=0):
        run = subprocess.run([str(executable), '--render-input', str(source), str(dest), str(selection),
                              '257', str(realtime), '0', str(silence)], capture_output=True, text=True, check=True)
        stats = json.loads(run.stdout)
        assert 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
        y, rate = sf.read(dest); assert rate == sr and np.isfinite(y).all()
        return y, stats

    models = json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())['models']
    for selection, m in enumerate(models):
        session = ort.InferenceSession(str(ROOT/'Models'/m['file']), bench.options(1), providers=['CPUExecutionProvider'])
        hop = m['native_hop']; names = [i.name for i in session.get_inputs()]
        initial = [np.zeros(i.shape, dtype='f') for i in session.get_inputs()[1:]]
        frontend = SimpleNamespace(stft=SimpleNamespace(window=torch.hann_window(1024), n_fft=1024, hop_size=hop))
        for silence in [1, 2]:
            previous = None
            for gap in [5, 10, 30, 60]:
                gap_samples = round(gap*sr/2560)*2560
                start = len(prefix)+gap_samples
                x = np.r_[prefix, np.zeros(gap_samples, dtype='f'), target]
                source = out/f'gap-{gap}.wav'; sf.write(source, x, sr, subtype='FLOAT')
                dest = out/f'{m["step"]}-tail{silence}-gap{gap}.wav'
                y, stats = render(source, dest, selection, silence)
                resumed = y[start:]
                delta = 0.0 if previous is None else float(np.max(np.abs(resumed-previous)))
                assert delta < 2e-6
                previous = resumed.copy()
                row = {'step': m['step'], 'tail_seconds': silence, 'gap_seconds_requested': gap,
                       'gap_seconds_actual': gap_samples/sr, 'peak_change_vs_5s': delta,
                       'quality': {**metrics(resumed, target), **measures(resumed, target, sr)}, 'processor': stats}
                if gap == 5:
                    wrapper = ReferencePause(session, int(np.ceil(silence*sr/hop)))
                    reference = bench.waveform(wrapper, frontend, x, initial)
                    error = y-reference
                    snr = float(10*np.log10(np.sum(reference.astype('d')**2)/max(np.sum(error.astype('d')**2), 1e-30)))
                    row.update(python_peak_error=float(np.max(np.abs(error))), python_agreement_snr_db=snr)
                    assert row['python_peak_error'] < 2e-4 and snr > 75
                report['gap_checks'].append(row)
                print('gap', m['step'], silence, gap, delta, flush=True)
                (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
        for silence in [0, 1, 2]:
            runs = []
            for repeat in range(2):
                y, stats = render(zero_file, out/'cpu-output.wav', selection, silence)
                assert np.max(np.abs(y)) == 0
                runs.append(stats['process_cpu_seconds'])
            report['cpu'].append({'step': m['step'], 'silence_mode': silence, 'audio_seconds': 30,
                                  'process_cpu_seconds': runs, 'mean_cpu_seconds': float(np.mean(runs))})
            print('cpu', m['step'], silence, runs, flush=True)
        (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    # Paced checks for both best checkpoints: measure real worker behaviour.
    short = out/'zeros-10s.wav'; sf.write(short, np.zeros(10*sr, dtype='f'), sr, subtype='FLOAT')
    for selection in [0, 2]:
        for silence in [0, 2]:
            _, stats = render(short, out/'paced-output.wav', selection, silence, 1)
            report['paced'].append({'step': models[selection]['step'], 'silence_mode': silence, 'audio_seconds': 10, 'processor': stats})
            print('paced', models[selection]['step'], silence, stats['process_cpu_seconds'], flush=True)
    destination = ROOT/'validation/silence-policy-0.8.1-macos-arm64.json'
    destination.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS', destination)


if __name__ == '__main__':
    main()
