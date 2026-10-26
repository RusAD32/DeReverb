#!/usr/bin/env python3
"""Compare one/two-second zero tails before freezing recurrent state."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import benchmark_fastenhancer_checkpoints as bench

ROOT = Path(__file__).resolve().parents[1]


class TailFreeze:
    def __init__(self, session, frames):
        self.session, self.frames = session, frames
        self.zeros = self.skips = self.calls = 0

    def run(self, _, inputs):
        self.zeros = self.zeros+1 if np.all(inputs['spec_in'] == 0) else 0
        if self.frames is not None and self.zeros > self.frames:
            self.skips += 1
            return [np.zeros_like(inputs['spec_in'])]+[inputs[f'cache_in_{i}'].copy() for i in range(len(inputs)-1)]
        self.calls += 1
        return self.session.run(None, inputs)


def main():
    torch.set_num_threads(1); torch.set_num_interop_threads(1); ort.disable_telemetry_events()
    out = ROOT/'validation-output/exact-input-2026-10-26/tail-freeze'
    out.mkdir(exist_ok=True)
    raw, sr = sf.read(out.parent/'snippet_clean.flac', dtype='float32')
    # Common multiple of Small/Medium hops keeps the post-gap analysis grid.
    insertion = 94*2560
    z = np.r_[False, raw == 0, False]
    runs = np.flatnonzero(z[1:] != z[:-1]).reshape(-1, 2)
    a, b = max(((a, b) for a, b in runs if a > sr and b < len(raw)-sr), key=lambda v: v[1]-v[0])
    mid = (int(a)+int(b))//2
    extended = np.r_[raw[:mid], np.zeros(insertion, dtype='f'), raw[mid:]]
    src = ROOT/'validation-output/fastenhancer-refinement-2026-10-24/extended'
    dry, _ = sf.read(src/'p012_rainbow_05_whisper-dry/input.wav', dtype='float32')
    room, _ = sf.read(src/'p017_rainbow_08_fast-long_room/input.wav', dtype='float32')
    prefix, _ = sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav', dtype='float32')
    gap = np.zeros(5*sr, dtype='f')
    cases = [('user-extended', extended, int(b)+insertion),
             ('room-to-whisper', np.r_[prefix, gap, dry], len(prefix)+len(gap)),
             ('whisper-to-room', np.r_[dry, gap, room], len(dry)+len(gap))]
    rows = []
    models = json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())['models']
    for m in models:
        hop = m['native_hop']
        session = ort.InferenceSession(str(ROOT/'Models'/m['file']), bench.options(1), providers=['CPUExecutionProvider'])
        states = [np.zeros(i.shape, dtype='f') for i in session.get_inputs()[1:]]
        frontend = SimpleNamespace(stft=SimpleNamespace(window=torch.hann_window(1024), n_fft=1024, hop_size=hop))
        for name, x, onset in cases:
            sf.write(out/(name+'-input.wav'), x, sr, subtype='FLOAT')
            reference = None
            for seconds in [None, 1, 2]:
                wrapper = TailFreeze(session, None if seconds is None else int(np.ceil(seconds*sr/hop)))
                y = bench.waveform(wrapper, frontend, x, states)
                sf.write(out/f'{m["step"]}-{name}-{seconds}.wav', y, sr, subtype='FLOAT')
                if seconds is None: reference = y.copy()
                n = 1920; stop = min(len(y), onset+sr); active = reference[onset:stop]
                count = len(active)//n
                rr = np.mean(active[:count*n].astype('d').reshape(count, n)**2, axis=1)
                yy = np.mean(y[onset:onset+count*n].astype('d').reshape(count, n)**2, axis=1)
                valid = rr > max(rr.max()*1e-4, 1e-12)
                delta = 10*np.log10(np.maximum(yy[valid], 1e-20)/rr[valid])
                row = {'step': m['step'], 'case': name, 'tail_seconds': seconds, 'skipped': wrapper.skips,
                       'inferences': wrapper.calls, 'peak_difference': float(np.max(np.abs(y-reference))),
                       'next_second_worst_40ms_change_db': float(delta.min()),
                       'next_second_max_40ms_change_db': float(delta.max())}
                rows.append(row); print(row, flush=True)
                (out/'results.json').write_text(json.dumps({'note': 'Temporal approximation versus continuous inference. Synthetic long gaps; no hidden delay/gain matching.', 'rows': rows}, indent=2)+'\n')


if __name__ == '__main__':
    main()
