#!/usr/bin/env python3
"""Quality and gap-consistency probes; continuous inference is not ground truth."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn.functional as F

import benchmark_fastenhancer_checkpoints as bench
from compare_fastenhancer_audio import metrics
from score_fastenhancer_refinement import measures

ROOT = Path(__file__).resolve().parents[1]


def spectra(x, hop, window):
    w = F.pad(torch.from_numpy(x)[None], (0, (-len(x)) % hop+hop))
    return torch.view_as_real(torch.stft(w, 1024, hop_length=hop, window=window, return_complex=True)).numpy()


def snapshot(session, names, spec, states):
    return session.run(None, dict(zip(names, [spec]+states)))[1:]


class Resume:
    def __init__(self, session, frozen):
        self.session, self.frozen = session, frozen

    def run(self, _, inputs):
        if self.frozen and np.all(inputs['spec_in'] == 0):
            return [np.zeros_like(inputs['spec_in'])]+[inputs[f'cache_in_{i}'].copy() for i in range(len(inputs)-1)]
        self.frozen = False
        return self.session.run(None, inputs)


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); ort.disable_telemetry_events()
    out = ROOT/'validation-output/exact-input-2026-10-26/strategy-quality'
    out.mkdir(exist_ok=True)
    ext = ROOT/'validation-output/fastenhancer-refinement-2026-10-24/extended'
    case_specs = [('whisper-dry', 'p012_rainbow_05_whisper-dry'),
                  ('regular-dry', 'p016_rainbow_03_regular-dry'),
                  ('loud-dry', 'p014_rainbow_04_loud-dry_loud'),
                  ('early-freeform', 'p020_freeform_speech_01-early'),
                  ('short-room', 'p014_rainbow_04_loud-short_room'),
                  ('long-room', 'p017_rainbow_08_fast-long_room')]
    cases = []
    for name, folder in case_specs:
        x, sr = sf.read(ext/folder/'input.wav', dtype='float32')
        target, _ = sf.read(ext/folder/'reference.wav', dtype='float32')
        cases.append((name, x, target))
    user, sr = sf.read(out.parent/'snippet_clean.flac', dtype='float32')
    cases.append(('user-aspiration', user[round(5.3*sr):round(6.3*sr)].copy(), None))
    prefix, _ = sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav', dtype='float32')
    report = {'note': 'Prefix followed by silence and a new target clip. Known clean references score quality, not similarity to continuous inference. Gap measured between nonzero spectral frames; rounded to model hops with a fixed second-clip analysis grid.',
              'gaps_seconds': [5, 10, 30, 60], 'rows': [], 'state_diagnostics': []}
    for m in json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())['models']:
        hop = m['native_hop']; window = torch.hann_window(1024)
        session = ort.InferenceSession(str(ROOT/'Models'/m['file']), bench.options(1), providers=['CPUExecutionProvider'])
        names = [i.name for i in session.get_inputs()]
        initial = [np.zeros(i.shape, dtype='f') for i in session.get_inputs()[1:]]
        zero = np.zeros((1, 513, 1, 2), dtype='f')
        prefix_spec = spectra(prefix, hop, window)
        last = np.flatnonzero(np.any(prefix_spec != 0, axis=(0, 1, 3)))[-1]
        states = [a.copy() for a in initial]
        for i in range(int(last)+1):
            states = snapshot(session, names, prefix_spec[:, :, i:i+1].copy(), states)
        case_data = []
        record_frames = {round(sr/hop), round(2*sr/hop)}
        for name, x, target in cases:
            padded = np.r_[np.zeros(4*hop, dtype='f'), x]
            spec = spectra(padded, hop, window)
            leading = int(np.flatnonzero(np.any(spec != 0, axis=(0, 1, 3)))[0])
            needed = {gap: max(0, round(gap*sr/hop)-leading) for gap in [5, 10, 30, 60]}
            record_frames.update(needed.values())
            case_data.append((name, x, target, padded, needed))
        recorded = {0: [a.copy() for a in states]}
        for i in range(1, max(record_frames)+1):
            states = snapshot(session, names, zero, states)
            if i in record_frames: recorded[i] = [a.copy() for a in states]
        neutral_frames = {round(.2*sr/hop): 'neutral-200ms', round(sr/hop): 'neutral-1s'}
        neutral = {}; states = [a.copy() for a in initial]
        for i in range(1, max(neutral_frames)+1):
            states = snapshot(session, names, zero, states)
            if i in neutral_frames: neutral[neutral_frames[i]] = [a.copy() for a in states]
        fixed = {'hold-1s': recorded[round(sr/hop)], 'hold-2s': recorded[round(2*sr/hop)], **neutral}
        frontend = SimpleNamespace(stft=SimpleNamespace(n_fft=1024, hop_size=hop, window=window))
        for name, x, target, padded, needed in case_data:
            strategies = [(f'continuous-{gap}s', recorded[n], False, gap) for gap, n in needed.items()]
            strategies += [(tag, state, True, None) for tag, state in fixed.items()]
            for tag, state, frozen, gap in strategies:
                y = bench.waveform(Resume(session, frozen), frontend, padded, state)[4*hop:]
                assert y.shape == x.shape and np.isfinite(y).all()
                row = {'step': m['step'], 'case': name, 'strategy': tag, 'gap_seconds': gap,
                       'clean_reference': target is not None, 'output_sha256': hashlib.sha256(y.tobytes()).hexdigest()}
                if target is not None:
                    row.update(metrics(y, target)); row.update(measures(y, target, sr))
                    frame = 1920; n = len(target)//frame
                    tr = np.mean(target[:n*frame].astype('d').reshape(n, frame)**2, axis=1)
                    yr = np.mean(y[:n*frame].astype('d').reshape(n, frame)**2, axis=1)
                    active = tr > max(tr.max()*1e-6, 1e-14)
                    db = 10*np.log10(np.maximum(yr[active], 1e-20)/tr[active])
                    row.update(worst_active_40ms_gain_db=float(db.min()), active_frames_attenuated_over_6db=int(np.sum(db < -6)), active_frames=int(active.sum()))
                else:
                    sl = slice(round(.42*sr), round(.50*sr))
                    row['aspiration_gain_db'] = float(10*np.log10(max(np.sum(y[sl].astype('d')**2), 1e-20)/np.sum(x[sl].astype('d')**2)))
                if gap in [None, 5]: sf.write(out/f'{m["step"]}-{name}-{tag}.wav', y, sr, subtype='FLOAT')
                report['rows'].append(row)
                (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
            print('quality', m['step'], name, flush=True)
    report['summary'] = {}
    for strategy in sorted({r['strategy'] for r in report['rows']}):
        rows = [r for r in report['rows'] if r['strategy'] == strategy and r['clean_reference']]
        report['summary'][strategy] = {'paired_cases': len(rows),
            'mean_stoi': float(np.mean([r['stoi'] for r in rows])),
            'mean_si_sdr_db': float(np.mean([r['si_sdr_db'] for r in rows])),
            'frames_attenuated_over_6db': sum(r['active_frames_attenuated_over_6db'] for r in rows)}
    report['selected_policy'] = {'mode': 'Pause after 2 s', 'resume_state': 'Existing GRU state held after two seconds of zero analysis frames; no reset or neutral-state replacement', 'weights_changed': False, 'continuous_available': True, 'reason': 'Preserves the annotated aspiration in the full-context extended user clip. Neutral warm-state replacement improved average synthetic metrics but worsened Medium aspiration, so it is not deployed. Hold is not uniformly better than continuous: intelligibility is comparable but mean SI-SDR and attenuation-frame counts can worsen.'}
    report['limitations'] = ['Small diagnostic set; broader acted-vocalization listening validation remains necessary.', 'Same training-overlap caveat as the earlier public-model comparison.', 'Host-level automatic bypass that stops callbacks is outside the validated internal pause path.']
    for destination in [out/'results.json', ROOT/'validation/silence-strategy-quality-2026-10-26.json']:
        destination.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS', out/'results.json')


if __name__ == '__main__':
    main()
