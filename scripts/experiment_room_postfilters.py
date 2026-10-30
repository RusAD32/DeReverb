#!/usr/bin/env python3
"""CPU-only, frozen-model postfilter experiment. Does not train or change a VST.

Native DeReverbRender supplies the baseline. Research postfilters operate on a
second, shared STFT of its latency-compensated output; these are hypotheses, not
an implementation of Acon or an exact reproduction of a published algorithm.
Validation selects parameters; test results never participate in selection.
"""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from numba import njit
from scipy import signal
import soundfile as sf

SR, FFT, HOP = 48000, 1024, 512
WINDOW = signal.windows.hann(FFT, sym=False).astype(np.float32)
GROUPS = ('close-v4', 'lowmid-v5', 'measured', 'edinburgh', 'dry-vctk',
          'dry-hifi', 'dry-jvnv', 'dry-jnv', 'wet-jvnv-v4',
          'wet-jvnv-v5', 'wet-jnv-v4', 'wet-jnv-v5')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def group(row):
    branch, corpus = row['sampling_branch'], row['corpus']
    if branch.startswith('dry_'):
        return 'dry-' + corpus
    if branch == 'expressive_room':
        return 'wet-' + corpus + ('-v5' if row['room_bank'] == 'lowmid-v5' else '-v4')
    if branch == 'simulated':
        return 'lowmid-v5' if row['room_bank'] == 'lowmid-v5' else 'close-v4'
    return branch


def choose(rows, split, count):
    result = []
    for name in GROUPS:
        buckets = defaultdict(list)
        for r in rows:
            if r['split'] == split and group(r) == name:
                buckets[r['speaker_id']].append(r)
        # Round robin speakers; hash ordering avoids manifest-order bias.
        for bucket in buckets.values():
            bucket.sort(key=lambda r: hashlib.sha256((r['clean_path'] + r['room_id']).encode()).hexdigest())
        candidates = []
        while any(buckets.values()) and len(candidates) < count:
            for speaker in sorted(buckets):
                if buckets[speaker] and len(candidates) < count:
                    candidates.append(buckets[speaker].pop(0))
        for r in candidates:
            result.append(dict(r, experiment_group=name))
    return result


def prepare(row, seconds):
    clean, sr = sf.read(row['clean_path'], dtype='float32')
    assert sr == SR and clean.ndim == 1 and np.isfinite(clean).all()
    clean *= row.get('target_polarity', 1)
    size = min(len(clean), int(seconds*SR))
    # Preserve annotated nonverbal events in the crop when available.
    intervals = row.get('nv_intervals_seconds', [])
    center = .5*sum(intervals[0]) if intervals else .5*min(seconds, len(clean)/SR)
    start = max(0, min(len(clean)-size, int((center-seconds/2)*SR)))
    prefix, suffix = SR//4, 3*SR//4
    if row.get('rir_path'):
        h, rate = sf.read(row['rir_path'], dtype='float32')
        assert rate == SR
        direct = int(row['direct_index'])
        h = h/h[direct]
        # Real preceding context, rather than convolving an isolated middle crop.
        end = start+size
        left = max(0, start-len(h))
        source = clean[left:end].copy()
        # If capped mid-utterance, end smoothly before making a synthetic tail.
        if end < len(clean):
            fade = min(1200, size)
            source[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        conv = signal.fftconvolve(source, h)
        offset = start-left+direct
        wet = conv[offset:offset+size+suffix]
        wet = np.pad(wet, (0, max(0, size+suffix-len(wet))))
        target = np.pad(source[start-left:], (0, suffix))
    elif row.get('identity'):
        target = clean[start:start+size]
        if start+size < len(clean):
            target = target.copy()
            fade = min(1200, size)
            target[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        target = np.pad(target, (0, suffix))
        wet = target.copy()
    else:
        lag = row.get('alignment_samples', 0)
        wet, rate = sf.read(row['input_path'], start=start+lag, frames=size+suffix, dtype='float32')
        assert rate == SR
        target = clean[start:start+size+suffix]
        n = max(len(wet), len(target))
        wet, target = np.pad(wet, (0, n-len(wet))), np.pad(target, (0, n-len(target)))
    gain = float(min(1., .9/max(np.max(np.abs(wet)), np.max(np.abs(target)), 1e-8)))
    wet = np.pad(wet*gain, (prefix, 0)).astype(np.float32)
    target = np.pad(target*gain, (prefix, 0)).astype(np.float32)
    metadata = dict(crop_start=start, crop_samples=size, prefix_samples=prefix,
                    suffix_samples=suffix, shared_gain=gain,
                    synthetic_end_fade_samples=1200 if row.get('rir_path') and start+size < len(clean) else 0)
    nv = np.zeros(len(wet), bool)
    for a, b in intervals:
        lo = max(prefix, prefix+int(a*SR)-start)
        hi = min(prefix+size, prefix+int(b*SR)-start)
        if hi > lo:
            nv[lo:hi] = True
    if row['corpus'] == 'jnv':
        nv[prefix:prefix+size] = True
    return wet, target, nv, metadata


def stft(x):
    return signal.stft(x, SR, window=WINDOW, nperseg=FFT, noverlap=FFT-HOP,
                       boundary='zeros', padded=True)[2].T.copy()


def istft(z, n):
    return signal.istft(z.T, SR, window=WINDOW, nperseg=FFT,
                        noverlap=FFT-HOP, boundary=True)[1][:n].astype(np.float32)


@njit(cache=True)
def temporal(x, y, hold_ms, onset_ratio, max_cut_db):
    """Hold predicted removal unless a spectral energy rise releases it.

    Apply only EXTRA attenuation to the original complex prediction. This
    preserves its phase and amplification; it is not input-phase masking.
    """
    out = y.copy()
    old = np.zeros(y.shape[1], np.float32)
    old_power = np.zeros(y.shape[1], np.float32)
    alpha = math.exp(-HOP/(SR*hold_ms*.001))
    floor = 10**(-max_cut_db/20)
    for t in range(len(y)):
        peak = 1e-18
        for k in range(y.shape[1]):
            peak = max(peak, abs(x[t, k])**2)
        for k in range(y.shape[1]):
            px = abs(x[t, k])**2
            current = max(0., min(1., 1-abs(y[t, k])/max(abs(x[t, k]), 1e-12)))
            history = alpha*old[k]
            if px > onset_ratio*max(old_power[k], peak*1e-5):
                history = 0.
            shaped = max(current, history)
            extra = max(floor, min(1., (1-shaped)/max(1-current, 1e-5)))
            out[t, k] *= extra
            old[k], old_power[k] = shaped, px
    return out


@njit(cache=True)
def residual(y, decay_ms, strength, max_cut_db, lowmid_multiplier):
    """Band-dependent decaying power estimate and bounded Wiener-like gain.

    One-hop prediction from past model output; no future frames or reference.
    Strength is a residual-reverb hypothesis, not an estimated physical DRR.
    """
    out = y.copy()
    memory = np.zeros(y.shape[1], np.float32)
    floor2 = 10**(-max_cut_db/10)
    coefficients = np.zeros(y.shape[1], np.float32)
    for k in range(y.shape[1]):
        frequency = k*SR/FFT
        weight = math.exp(-.5*(math.log(max(frequency, 1.)/300)/.45)**2)
        rt60 = decay_ms*.001*(1+(lowmid_multiplier-1)*weight)
        # Power falls by 60 dB over RT60.
        coefficients[k] = math.exp(-math.log(1e6)*HOP/(SR*rt60))
    for t in range(len(y)):
        for k in range(y.shape[1]):
            a = coefficients[k]
            p = abs(y[t, k])**2
            g = math.sqrt(max(floor2, 1-strength*memory[k]/max(p, 1e-18)))
            out[t, k] *= g
            memory[k] = a*memory[k] + (1-a)*p
    return out


def processed(case, method, params):
    if method == 'baseline':
        return case['baseline']
    if method == 'resynthesis':
        z = case['Y']
    elif method == 'magnitude-control':
        z = case['X']*np.minimum(1., np.abs(case['Y'])/np.maximum(np.abs(case['X']), 1e-12))
    elif method == 'temporal':
        z = temporal(case['X'], case['Y'], **params)
    else:
        z = residual(case['Y'], **params)
    return istft(z, len(case['target']))


def db_ratio(a, b):
    return float(10*np.log10(max(float(a), 1e-20)/max(float(b), 1e-20)))


def mask_power(x, mask):
    return float(np.mean(x[mask]**2)) if mask.any() else 0.


def features(case):
    t = case['target'].astype(np.float64)
    n = len(t)//960*960
    frames = (t[:n].reshape(-1, 960)**2).mean(1)
    active = frames > max(frames.max()*1e-4, 1e-12)
    quiet = frames < max(frames.max()*1e-6, 1e-14)
    # These are reference-level masks, not phonetic or aspiration annotations.
    case['active'] = np.pad(np.repeat(active, 960), (0, len(t)-n))
    case['quiet'] = np.pad(np.repeat(quiet, 960), (0, len(t)-n))
    case['T'] = np.fft.rfft(t)
    f = np.fft.rfftfreq(len(t), 1/SR)
    case['band'] = (f >= 200) & (f <= 400)
    case['target_power'] = max(float(np.mean(t*t)), 1e-15)
    # Fixed low-mid filter for within-speech error (same phase for both).
    case['sos'] = signal.butter(3, [200, 400], 'bandpass', fs=SR, output='sos')
    case['band_target'] = signal.sosfilt(case['sos'], t)


def metrics(case, output):
    y, t = output.astype(np.float64), case['target'].astype(np.float64)
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite postfilter result')
    e, p = y-t, case['target_power']
    band_y = signal.sosfilt(case['sos'], y)
    band_e = band_y-case['band_target']
    band_ref = mask_power(case['band_target'], case['active'])
    gain = float(np.dot(y, t)/max(np.dot(t, t), 1e-20))
    projected = gain*t
    result = dict(error_db=db_ratio(np.mean(e*e), p),
                  speech_error_db=db_ratio(mask_power(e, case['active']), mask_power(t, case['active'])),
                  lowmid_speech_error_db=db_ratio(mask_power(band_e, case['active']), band_ref),
                  si_sdr_db=db_ratio(np.mean(projected**2), np.mean((y-projected)**2)),
                  projection_gain_db=float(20*np.log10(max(abs(gain), 1e-15))),
                  tail_db=db_ratio(mask_power(y, case['quiet']), p),
                  nv_error_db=db_ratio(mask_power(e, case['nv']), mask_power(t, case['nv'])) if case['nv'].any() else None,
                  nv_gain_db=float(20*np.log10(max(abs(np.dot(y[case['nv']], t[case['nv']])/max(np.dot(t[case['nv']], t[case['nv']]), 1e-20)), 1e-15))) if case['nv'].any() else None)
    return result


def summarize(cases, values):
    groups = {}
    for name in sorted({c['group'] for c in cases} | {'all'}):
        ix = [i for i, c in enumerate(cases) if name == 'all' or c['group'] == name]
        groups[name] = {'examples': len(ix)}
        for key in values[0]:
            numbers = [values[i][key] for i in ix if values[i][key] is not None]
            groups[name][key] = float(np.mean(numbers)) if numbers else None
    return groups


def assess(cases, values, base):
    """Exploratory guardrails, declared before search; not perceptual claims."""
    deltas = [{k: (v[k]-b[k] if v[k] is not None and b[k] is not None else None)
               for k in v} for v, b in zip(values, base)]
    groups = summarize(cases, deltas)
    wet = [i for i, c in enumerate(cases) if not c['dry']]
    # Equal group weight prevents large speech groups drowning out vocalizations.
    wet_groups = [v for k, v in groups.items() if k != 'all' and not k.startswith('dry-')]
    score = float(np.mean([.65*g['lowmid_speech_error_db']+.35*g['speech_error_db'] for g in wet_groups]))
    failures = []
    for name, g in groups.items():
        if name.startswith('dry-'):
            if g['error_db'] > .25:
                failures.append(name+': error +>0.25 dB')
            if abs(g['projection_gain_db']) > .15:
                failures.append(name+': gain shift >0.15 dB')
        elif name != 'all' and g['speech_error_db'] > .25:
            failures.append(name+': speech error +>0.25 dB')
        if name != 'all' and g['nv_error_db'] is not None and g['nv_error_db'] > .3:
            failures.append(name+': annotated NV error +>0.30 dB')
        if name != 'all' and g['nv_gain_db'] is not None and abs(g['nv_gain_db']) > .2:
            failures.append(name+': annotated NV gain shift >0.20 dB')
    if max(deltas[i]['speech_error_db'] for i in wet) > 1.:
        failures.append('individual wet speech error +>1 dB')
    return dict(score=score, eligible=not failures, failures=failures, group_deltas=groups)


def candidates(method):
    if method == 'temporal':
        return [dict(zip(('hold_ms', 'onset_ratio', 'max_cut_db'), v))
                for v in itertools.product((15., 35., 70., 140.), (1.5, 3., 6.), (1., 3., 6.))]
    return [dict(zip(('decay_ms', 'strength', 'max_cut_db', 'lowmid_multiplier'), v))
            for v in itertools.product((80., 180., 400.), (.02, .06, .15, .35), (1., 3.), (1., 2.))]


def report(out, summary):
    lines = ['# Frozen-model room postfilter experiment', '',
             'CPU inference and parameter search only. The VST and all model weights are unchanged.', '',
             'These are causal research approximations, not Acon reproductions. A second 1024-point STFT processes the native renderer output. No extra lookahead is used by the gain rules; a streaming wrapper would still need STFT buffering.', '',
             f"Tuning: {summary['counts']['valid']} validation examples. Evaluation: {summary['counts']['test']} test examples. Parameters were locked before test evaluation.", '',
             'The model has previously used validation for checkpoint selection. This experiment reuses corpus-held-out splits, rather than claiming a newly collected independent test corpus.', '',
             'Negative error deltas mean improvement. Tail reduction is reported separately and does not contribute to the selection objective.', '',
             '| Method | Validation wet score Δ dB | Pass tuning guards | Test wet score Δ dB | Pass test guards |',
             '|---|---:|---|---:|---|']
    for name, item in summary['methods'].items():
        a, b = item['valid'], item['test']
        lines.append(f"| {name} | {a['score']:+.4f} | {a['eligible']} | {b['score']:+.4f} | {b['eligible']} |")
    for name, item in summary['methods'].items():
        lines += ['', '## '+name, '', 'Parameters: `'+json.dumps(item['params'])+'`', '',
                  'Test guard failures: '+('; '.join(item['test']['failures']) or 'none'), '',
                  '| Test group | N | Speech error Δ dB | 200–400 Hz speech error Δ dB | Tail level Δ dB | NV error Δ dB |',
                  '|---|---:|---:|---:|---:|---:|']
        for g, v in item['test']['group_deltas'].items():
            nv = '—' if v['nv_error_db'] is None else f"{v['nv_error_db']:+.3f}"
            lines.append(f"| {g} | {v['examples']} | {v['speech_error_db']:+.3f} | {v['lowmid_speech_error_db']:+.3f} | {v['tail_db']:+.3f} | {nv} |")
    lines += ['', '## Interpretation limits', '',
              '- Voice activity uses reference-level 20 ms frames; it is not phoneme segmentation.',
              '- JVNV annotated nonverbal intervals and JNV full-event crops are protection probes, not exhaustive aspiration labels.',
              '- Existing dry recordings are identity controls, not certified anechoic recordings.',
              '- Low-mid error measures closeness to the clean reference; it does not isolate a physically separate early-reflection component.',
              '- No candidate is called an improvement merely for reducing tail energy. Passing exploratory guards is not a substitute for listening.',
              '- Absolute test metrics, per-example results, search histories, hashes, corpus metadata and matched audio accompany this report.', '']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=root/'FastEnhancerTraining/data/permissive/lowmid-v5/refinement-v5.jsonl')
    p.add_argument('--renderer', type=Path, default=root/'DeReverb/build/linux-release-x64/DeReverbRender')
    p.add_argument('--out', type=Path, default=root/'DeReverb/validation-output/room-postfilter-20261028')
    p.add_argument('--tune-per-group', type=int, default=6)
    p.add_argument('--test-per-group', type=int, default=8)
    p.add_argument('--seconds', type=float, default=4.)
    args = p.parse_args()
    if min(args.tune_per_group, args.test_per_group) < 1 or args.seconds <= 0:
        p.error('counts and duration must be positive')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out/'audio').mkdir(exist_ok=True)
    (out/'cache').mkdir(exist_ok=True)
    started = time.monotonic()
    # Inspect training metadata for split leakage, but never load training audio.
    rows, train_speakers, train_paths, train_rooms = [], set(), set(), set()
    for line in args.manifest.open():
        row = json.loads(line)
        if row['split'] == 'train':
            train_speakers.add(row['speaker_id'])
            train_paths.add(row['clean_path'])
            if row.get('physical_room_id'):
                train_rooms.add(row['physical_room_id'])
        else:
            rows.append(row)
    selected = choose(rows, 'valid', args.tune_per_group)+choose(rows, 'test', args.test_per_group)
    for row in selected:
        assert row['speaker_id'] not in train_speakers, 'speaker leaks from training'
        assert row['clean_path'] not in train_paths, 'source leaks from training'
        assert not row.get('physical_room_id') or row['physical_room_id'] not in train_rooms, 'physical room leaks from training'
    for key in ('speaker_id', 'clean_path', 'physical_room_id'):
        a = {r[key] for r in selected if r['split'] == 'valid' and r.get(key)}
        b = {r[key] for r in selected if r['split'] == 'test' and r.get(key)}
        assert not a & b, key+' leaks between tuning and test'
    contract = dict(model_step=13000, model_sha256=digest(root/'DeReverb/Models/fastenhancer_best_13000.onnx'),
                    renderer_sha256=digest(args.renderer), manifest_sha256=digest(args.manifest),
                    script_sha256=digest(__file__), sample_rate=SR, fft=FFT, hop=HOP,
                    seconds=args.seconds, tune_per_group=args.tune_per_group, test_per_group=args.test_per_group,
                    selection_objective='equal-wet-group mean of 0.65 lowmid speech error delta + 0.35 broadband speech error delta',
                    guards=dict(dry_group_error_delta_db=.25, dry_group_gain_delta_db=.15,
                                wet_group_speech_error_delta_db=.25, individual_wet_speech_error_delta_db=1.,
                                annotated_nv_group_error_delta_db=.3, annotated_nv_group_gain_delta_db=.2),
                    methods={m:candidates(m) for m in ('temporal', 'residual')})
    old = json.loads((out/'contract.json').read_text()) if (out/'contract.json').exists() else None
    if old and old != contract:
        raise RuntimeError('Experiment contract changed; choose a fresh --out directory')
    save(out/'contract.json', contract)
    cases, meta = [], []
    # Sanity check shared analysis/synthesis and attenuation rules before inference.
    rng = np.random.default_rng(123)
    probe = rng.normal(0, .1, SR).astype(np.float32)
    z = stft(probe)
    reconstruction_error = float(np.max(np.abs(istft(z, len(probe))-probe)))
    assert reconstruction_error < 2e-6
    assert np.array_equal(temporal(z, z, 35., 3., 3.), z)
    for fn, kwargs in ((temporal, dict(hold_ms=70., onset_ratio=3., max_cut_db=3.)),
                       (residual, dict(decay_ms=180., strength=.15, max_cut_db=3., lowmid_multiplier=2.))):
        y = z*.6
        args1 = (z, y) if fn is temporal else (y,)
        out1 = fn(*args1, **kwargs)
        changed = y.copy()
        changed[40:] *= .1
        args2 = (z, changed) if fn is temporal else (changed,)
        out2 = fn(*args2, **kwargs)
        assert np.array_equal(out1[:40], out2[:40]), 'gain rule uses future frames'
        ratio = np.abs(out1)/np.maximum(np.abs(y), 1e-12)
        assert ratio.max() <= 1.00001 and ratio.min() >= 10**(-3/20)-1e-5, 'unbounded gain'
    for i, row in enumerate(selected):
        ident = f"{row['split']}-{row['experiment_group']}-{i:03d}"
        wet, target, nv, crop = prepare(row, args.seconds)
        cache = out/'cache'/f'{ident}.npz'
        if cache.exists():
            baseline = np.load(cache)['baseline']
        else:
            source, dest = out/'audio'/f'{ident}-input.wav', out/'audio'/f'{ident}-baseline.wav'
            sf.write(source, wet, SR, subtype='FLOAT')
            result = subprocess.run([str(args.renderer.resolve()), str(source), str(dest), '257', '0', '1', '13000', '1', '0', '0', '1'],
                                    text=True, capture_output=True, check=True)
            stats = json.loads(result.stdout.strip().splitlines()[-1])
            assert stats['missed_hops'] == stats['dropped_hops'] == 0
            baseline, rate = sf.read(dest, dtype='float32')
            assert rate == SR and len(baseline) == len(target)
            np.savez_compressed(cache, baseline=baseline)
            save(out/'cache'/f'{ident}-render.json', stats)
        sf.write(out/'audio'/f'{ident}-target.wav', target, SR, subtype='FLOAT')
        case = dict(id=ident, split=row['split'], group=row['experiment_group'],
                    dry=bool(row.get('identity')), wet=wet, target=target,
                    baseline=baseline, X=stft(wet), Y=stft(baseline), nv=nv)
        features(case)
        cases.append(case)
        meta.append(dict(id=ident, source=row, crop=crop, annotated_nv_samples=int(nv.sum())))
        print(json.dumps(dict(event='baseline', done=i+1, total=len(selected), case=ident)), flush=True)
    save(out/'cases.json', meta)
    valid = [c for c in cases if c['split'] == 'valid']
    test = [c for c in cases if c['split'] == 'test']
    base_valid = [metrics(c, c['baseline']) for c in valid]
    base_test = [metrics(c, c['baseline']) for c in test]
    save(out/'baseline.json', dict(valid=summarize(valid, base_valid), test=summarize(test, base_test),
                                   reconstruction_max_error=reconstruction_error))
    selected_params = {}
    for method in ('temporal', 'residual'):
        trials = []
        history = out/f'{method}-search.jsonl'
        with history.open('w') as stream:
            for i, params in enumerate(candidates(method)):
                values = [metrics(c, processed(c, method, params)) for c in valid]
                assessment = assess(valid, values, base_valid)
                record = dict(trial=i, params=params, **assessment)
                stream.write(json.dumps(record, allow_nan=False)+'\n')
                stream.flush()
                trials.append(record)
                if i % 6 == 0:
                    print(json.dumps(dict(event='tuning', method=method, trial=i+1, total=len(candidates(method)),
                                          score=assessment['score'], eligible=assessment['eligible'])), flush=True)
        eligible = [t for t in trials if t['eligible']]
        best = min(eligible or trials, key=lambda t:t['score'])
        selected_params[method] = dict(params=best['params'], eligible_candidates=len(eligible),
                                       total_candidates=len(trials), selected_with_guards=bool(eligible), valid=best)
        save(out/'selected-validation-only.json', selected_params)
    # Test evaluation begins only after both methods have locked parameters.
    result = dict(counts=dict(valid=len(valid), test=len(test)), methods={},
                  baseline=dict(valid=summarize(valid, base_valid), test=summarize(test, base_test)))
    for method in ('resynthesis', 'magnitude-control', 'temporal', 'residual'):
        params = selected_params.get(method, {}).get('params', {})
        a = [metrics(c, processed(c, method, params)) for c in valid]
        b = [metrics(c, processed(c, method, params)) for c in test]
        result['methods'][method] = dict(params=params, valid=assess(valid, a, base_valid),
                                         test=assess(test, b, base_test), absolute_test=summarize(test, b),
                                         tuning=selected_params.get(method))
        save(out/f'{method}-examples.json', [dict(id=c['id'], metrics=v, baseline=base)
                                              for c,v,base in zip(test,b,base_test)])
        for c in test:
            sf.write(out/'audio'/f"{c['id']}-{method}.wav", processed(c, method, params), SR, subtype='FLOAT')
        print(json.dumps(dict(event='test', method=method, **{k:result['methods'][method]['test'][k] for k in ('score','eligible','failures')})), flush=True)
    result['seconds'] = time.monotonic()-started
    save(out/'summary.json', result)
    report(out, result)
    print(json.dumps(dict(event='complete', seconds=result['seconds'], report=str(out/'README.md'))), flush=True)


if __name__ == '__main__':
    main()
