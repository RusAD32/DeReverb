#!/usr/bin/env python3
"""Frozen-model, CPU-only search for a selective residual-reverb postfilter.

Uses existing native renders; never trains a model or modifies a VST. Room
confidence is a heuristic derived from input/model disagreement, not a room
classifier. Falling-band slopes estimate decay only approximately. No clean
reference, annotation or RIR information enters the filter at inference.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from numba import njit
import soundfile as sf

import experiment_room_postfilters as core

SR, HOP, FFT = core.SR, core.HOP, core.FFT
EDGES = np.array([0, 120, 200, 320, 500, 800, 1600, 3200, 6400, 12000, 24001])
FREQUENCIES = np.arange(FFT//2+1)*SR/FFT
BAND = np.clip(np.searchsorted(EDGES, FREQUENCIES, side='right')-1, 0, len(EDGES)-2)
FOCUS = np.exp(-.5*(np.log(np.maximum(FREQUENCIES, 1)/300)/.65)**2).astype(np.float32)


@njit(cache=True)
def estimates(x, y, band):
    """Prepare causal evidence and power memories, independent of search knobs.

    Decay fitting uses THREE or more consecutive declining smoothed error-power
    observations. Rates outside RT60 80 ms--1.2 s are excluded; estimates update
    slowly. This is not guaranteed to distinguish a room decay from speech.
    """
    frames, bins = x.shape
    nb = 10
    evidence = np.zeros((frames, nb), np.float32)
    decays = np.zeros((frames, nb), np.float32)
    adaptive_memory = np.zeros((frames, bins), np.float32)
    fixed_memory = np.zeros((frames, bins), np.float32)
    input_ema, error_ema = np.zeros(nb), np.zeros(nb)
    smooth_error, old_error = np.zeros(nb), np.zeros(nb)
    decline, log_sum = np.zeros(nb, np.int64), np.zeros(nb)
    rt = np.full(nb, .4)
    memory_a, memory_f = np.zeros(bins), np.zeros(bins)
    # Evidence smoothing reduces instantaneous phase/bin fluctuations.
    beta = math.exp(-HOP/(SR*.12))
    for t in range(frames):
        px, pe = np.zeros(nb), np.zeros(nb)
        for k in range(bins):
            b = band[k]
            px[b] += abs(x[t, k])**2
            pe[b] += abs(x[t, k]-y[t, k])**2
        coeff = np.zeros(nb)
        for b in range(nb):
            input_ema[b] = beta*input_ema[b]+(1-beta)*px[b]
            error_ema[b] = beta*error_ema[b]+(1-beta)*pe[b]
            evidence[t, b] = min(1., error_ema[b]/max(input_ema[b], 1e-16))
            smooth_error[b] = .65*smooth_error[b]+.35*pe[b]
            if smooth_error[b] > 1e-14 and old_error[b] > smooth_error[b]:
                rate = math.log(old_error[b]/smooth_error[b])
                min_rate = math.log(1e6)*HOP/(SR*1.2)
                max_rate = math.log(1e6)*HOP/(SR*.08)
                if min_rate <= rate <= max_rate:
                    decline[b] += 1
                    log_sum[b] += rate
                    if decline[b] >= 3:
                        observed = math.log(1e6)*HOP/(SR*(log_sum[b]/decline[b]))
                        rt[b] = .95*rt[b]+.05*observed
                else:
                    decline[b], log_sum[b] = 0, 0.
            else:
                decline[b], log_sum[b] = 0, 0.
            old_error[b] = smooth_error[b]
            decays[t, b] = rt[b]
            coeff[b] = math.exp(-math.log(1e6)*HOP/(SR*rt[b]))
        for k in range(bins):
            # Store the prediction BEFORE ingesting the current frame.
            adaptive_memory[t, k], fixed_memory[t, k] = memory_a[k], memory_f[k]
            p = abs(y[t, k])**2
            a = coeff[band[k]]
            frequency = k*SR/FFT
            lowmid = math.exp(-.5*(math.log(max(frequency, 1.)/300)/.45)**2)
            f = math.exp(-math.log(1e6)*HOP/(SR*(.4*(1+lowmid))))
            memory_a[k] = a*memory_a[k]+(1-a)*p
            memory_f[k] = f*memory_f[k]+(1-f)*p
    return evidence, decays, adaptive_memory, fixed_memory


@njit(cache=True)
def selective(y, predicted_power, evidence, band, focus_shape,
              strength, focus, threshold, max_cut_db):
    """Confidence-gated, frequency-weighted, bounded extra attenuation."""
    out = y.copy()
    floor2 = 10**(-max_cut_db/10)
    gains = np.ones(y.shape[1], np.float32)
    for t in range(len(y)):
        for k in range(y.shape[1]):
            # No extra attenuation below threshold; full confidence at 5x.
            c = max(0., min(1., (evidence[t, band[k]]-threshold)/(4*threshold)))
            c = c*c*(3-2*c)
            weight = 1-focus+focus*focus_shape[k]
            p = abs(y[t, k])**2
            gains[k] = math.sqrt(max(floor2, 1-strength*weight*c*predicted_power[t,k]/max(p,1e-18)))
        # Smooth ONLY the gain across bins. Convex averaging preserves bounds.
        for k in range(y.shape[1]):
            left, right = max(0,k-1), min(y.shape[1]-1,k+1)
            out[t,k] *= .25*gains[left]+.5*gains[k]+.25*gains[right]
    return out


def candidates():
    keys = ('adaptive_decay', 'strength', 'focus', 'threshold', 'max_cut_db')
    return [dict(zip(keys, values)) for values in itertools.product(
        (False, True), (.01, .03, .08, .20), (0., .7, .95), (.001, .005, .02), (1.5, 3., 6.))]


def filter_spectrum(case, params):
    kw = {k:v for k,v in params.items() if k != 'adaptive_decay'}
    memory = case['adaptive_memory'] if params['adaptive_decay'] else case['fixed_memory']
    return selective(case['Y'], memory, case['evidence'], BAND, FOCUS, **kw)


def apply(case, params):
    return core.istft(filter_spectrum(case, params), len(case['target']))


def make_report(out, summary, selection):
    lines = ['# Selective residual filtering: frozen-model experiment', '',
             'Model: Small Best step 13,000. CPU numerical tuning only; neural weights and the VST remain unchanged.', '',
             'The previous postfilter is the reference residual comparison. New candidates add frequency weighting, a confidence gate based on input/model disagreement, and optional bandwise decay estimation. The confidence gate is a heuristic, not a trained or verified room classifier.', '',
             f"Search: {summary['trials']} configurations on {summary['counts']['valid']} validation examples. Locked selections evaluated on {summary['counts']['test']} test examples. The test clips are reused exploratory material, not a fresh blind holdout.", '',
             'Wet score is the equal-group mean of 65% within-speech 200–400 Hz error change and 35% within-speech broadband error change. Lower is better. Quiet-region tail level is reported separately, never used to select settings.', '',
             '| Suffix | Wet score Δ dB | Mean dry error Δ dB | Mean dry SI-SDR Δ dB | Mean wet tail Δ dB | Test preservation guards |',
             '|---|---:|---:|---:|---:|---|']
    for name,r in summary['methods'].items():
        g = r['assessment']['group_deltas']
        dry = [v for k,v in g.items() if k.startswith('dry-')]
        wet = [v for k,v in g.items() if k != 'all' and not k.startswith('dry-')]
        lines.append(f"| {name} | {r['assessment']['score']:+.4f} | {np.mean([v['error_db'] for v in dry]):+.3f} | {np.mean([v['si_sdr_db'] for v in dry]):+.3f} | {np.mean([v['tail_db'] for v in wet]):+.3f} | {r['assessment']['eligible']} |")
    lines += ['', '## Selection', '',
              '`selective-fixed` and `selective-adaptive` are the best validation candidates passing the predeclared preservation guards in their respective families, if any pass. `selective-wet` minimizes validation wet error across both families WITHOUT the preservation constraint; it is provided to expose the tradeoff, not to label it safe.', '']
    for name,r in selection.items():
        lines += [f"- **{name}:** `{json.dumps(r['params'])}`; {r['eligible_candidates']}/{r['total_candidates']} validation candidates passed preservation guards. Selected with guards: {r['selected_with_guards']}."]
    for name,r in summary['methods'].items():
        lines += ['', '## '+name, '', 'Test guard failures: '+('; '.join(r['assessment']['failures']) or 'none'), '',
                  '| Group | N | Speech error Δ dB | 200–400 Hz speech error Δ dB | SI-SDR Δ dB | Quiet tail Δ dB | NV error Δ dB |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for group,g in r['assessment']['group_deltas'].items():
            nv = '—' if g['nv_error_db'] is None else f"{g['nv_error_db']:+.3f}"
            lines.append(f"| {group} | {g['examples']} | {g['speech_error_db']:+.3f} | {g['lowmid_speech_error_db']:+.3f} | {g['si_sdr_db']:+.3f} | {g['tail_db']:+.3f} | {nv} |")
    lines += ['', '## What the filters know', '',
              '- Input and model-output spectra only. Clean targets and annotations enter scoring, never filtering.',
              '- Ten broad bands provide smoothed input/model disagreement energy ratios. Confidence rises smoothly between the selected threshold and five times that threshold.',
              '- Frequency focus weights suppression around 300 Hz; focus zero is flat, focus 0.95 leaves 5% of peak strength far from that band.',
              '- Adaptive decay follows accepted falling-energy slopes of the input/model difference over at least three frames. Estimates start at 400 ms and are bounded to 80 ms–1.2 s. Speech changes can also cause these slopes, so these are approximate decay estimates, not measured room RT60.',
              '- The fixed-decay ablation retains the earlier 400 ms profile, longer around 300 Hz, while using the same new confidence and frequency weighting.',
              '- Gain is bounded, smoothed over three frequency bins, and applied to the original model output without changing its complex phase.', '',
              '## Limits and artifacts', '',
              'The same 4-second crops, common gains, prefix/tail handling and native renders as the first experiment are reused. Existing dry recordings are identity controls, not certified anechoic recordings. Available nonverbal annotations do not label all aspirations. The metrics do not isolate a physically separate early-reflection signal. Listening remains necessary.', '',
              'Files: `summary.json`, `examples.json`, `selection-validation-only.json`, `search.jsonl`, `contract.json`, `decay-diagnostics.json`, `LISTENING.md`, and `audio/`. Original inputs, targets, baselines and the previous residual outputs accompany the new selected outputs.', '',
              'No individual output loudness normalization is applied. Negative error deltas mean closer to the reference, not a reduction in output volume.', '']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=root/'DeReverb/validation-output/room-postfilter-20261028')
    p.add_argument('--out', type=Path, default=root/'DeReverb/validation-output/room-selective-residual-20261027')
    args = p.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    if out == source:
        p.error('Use a new output directory')
    old_contract = json.loads((source/'contract.json').read_text())
    assert core.digest(core.__file__) == old_contract['script_sha256']
    assert core.digest(root/'DeReverb/Models/fastenhancer_best_13000.onnx') == old_contract['model_sha256']
    metadata = json.loads((source/'cases.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out/'audio').mkdir(exist_ok=True)
    contract = dict(script_sha256=core.digest(__file__), helper_sha256=core.digest(core.__file__),
                    original_contract_sha256=core.digest(source/'contract.json'),
                    cases_sha256=core.digest(source/'cases.json'), model_sha256=old_contract['model_sha256'],
                    grid=candidates(), inference_inputs=['wet spectrum','model spectrum'],
                    band_edges_hz=EDGES.tolist(), evidence_smoothing_ms=120,
                    decay_init_ms=400, decay_bounds_ms=[80,1200], decay_min_declining_frames=3,
                    selection='best validation wet score within preservation guards, separately by decay family; plus unconstrained wet optimum',
                    guards=old_contract['guards'], neural_training=False, baseline_inference_cached=True)
    if (out/'contract.json').exists():
        assert json.loads((out/'contract.json').read_text()) == contract, 'Use a fresh output directory'
    core.save(out/'contract.json', contract)
    shutil.copyfile(__file__, out/'experiment-script.py')
    shutil.copyfile(core.__file__, out/'postfilter-implementation.py')
    started = time.monotonic()
    # Check bounded gains, identity preservation, and causal estimation/filtering.
    rng = np.random.default_rng(2710)
    z = (rng.normal(size=(32,513))+1j*rng.normal(size=(32,513))).astype(np.complex64)
    e,d,a,f = estimates(z,z,BAND)
    assert np.array_equal(e,np.zeros_like(e))
    assert np.array_equal(selective(z,a,e,BAND,FOCUS,.2,.7,.001,6.),z)
    y = z*.7
    e,d,a,f = estimates(z,y,BAND)
    altered = y.copy(); altered[16:] *= .1
    e2,d2,a2,f2 = estimates(z,altered,BAND)
    for left,right in ((e,e2),(d,d2),(a,a2),(f,f2)):
        assert np.array_equal(left[:16],right[:16]), 'estimator uses future frames'
    filtered = selective(y,a,e,BAND,FOCUS,.2,.7,.001,6.)
    filtered2 = selective(altered,a2,e2,BAND,FOCUS,.2,.7,.001,6.)
    assert np.array_equal(filtered[:16],filtered2[:16]), 'filter uses future frames'
    ratio = np.abs(filtered)/np.maximum(np.abs(y),1e-15)
    assert ratio.min() >= 10**(-6/20)-1e-5 and ratio.max() <= 1.00001
    cases, diagnostics = [], []
    for row in metadata:
        ident = row['id']
        wet,target,nv,crop = core.prepare(row['source'],old_contract['seconds'])
        original,rate = sf.read(source/'audio'/f'{ident}-input.wav',dtype='float32')
        assert rate == SR and np.array_equal(wet,original)
        with np.load(source/'cache'/f'{ident}.npz') as cache:
            baseline = cache['baseline']
        case = dict(id=ident,split=row['source']['split'],group=row['source']['experiment_group'],
                    dry=bool(row['source'].get('identity')),target=target,baseline=baseline,wet=wet,nv=nv,
                    X=core.stft(wet),Y=core.stft(baseline))
        core.features(case)
        evidence,decays,adaptive,fixed = estimates(case['X'],case['Y'],BAND)
        case.update(evidence=evidence,adaptive_memory=adaptive,fixed_memory=fixed)
        diagnostics.append(dict(id=ident,group=case['group'],split=case['split'],
                                evidence_median_by_band=np.median(evidence,axis=0).tolist(),
                                decay_final_ms_by_band=(decays[-1]*1000).tolist(),
                                decay_p10_ms_by_band=(np.percentile(decays,10,axis=0)*1000).tolist(),
                                decay_p90_ms_by_band=(np.percentile(decays,90,axis=0)*1000).tolist()))
        cases.append(case)
    core.save(out/'decay-diagnostics.json',dict(edges_hz=EDGES.tolist(),cases=diagnostics))
    valid = [c for c in cases if c['split']=='valid']
    test = [c for c in cases if c['split']=='test']
    base_valid = [core.metrics(c,c['baseline']) for c in valid]
    base_test = [core.metrics(c,c['baseline']) for c in test]
    print(json.dumps(dict(event='prepared',valid=len(valid),test=len(test),trials=len(candidates()))),flush=True)
    trials = []
    with (out/'search.jsonl').open('w') as stream:
        for i,params in enumerate(candidates()):
            values = [core.metrics(c,apply(c,params)) for c in valid]
            assessment = core.assess(valid,values,base_valid)
            record = dict(trial=i,params=params,**assessment)
            trials.append(record)
            stream.write(json.dumps(record,allow_nan=False)+'\n'); stream.flush()
            if i%12 == 0:
                print(json.dumps(dict(event='search',trial=i+1,total=len(candidates()),
                                      wet_score=assessment['score'],eligible=assessment['eligible'])),flush=True)
    selections = {}
    for name,adaptive in (('selective-fixed',False),('selective-adaptive',True),('selective-wet',None)):
        subset = trials if adaptive is None else [r for r in trials if r['params']['adaptive_decay']==adaptive]
        eligible = [r for r in subset if r['eligible']]
        use_guards = adaptive is not None and bool(eligible)
        best = min(eligible if use_guards else subset,key=lambda r:r['score'])
        selections[name] = dict(params=best['params'],valid=best,eligible_candidates=len(eligible),
                                 total_candidates=len(subset),selected_with_guards=use_guards)
    # Freeze all selections before evaluating any new test result.
    core.save(out/'selection-validation-only.json',selections)
    summary = dict(counts=dict(valid=len(valid),test=len(test)),trials=len(trials),methods={},
                   baseline=core.summarize(test,base_test))
    legacy_params = json.loads((source/'selected-validation-only.json').read_text())['residual']['params']
    outputs_by_method = {}
    for name in ('residual','selective-fixed','selective-adaptive','selective-wet'):
        outputs = [core.processed(c,'residual',legacy_params) if name=='residual' else apply(c,selections[name]['params']) for c in test]
        values = [core.metrics(c,y) for c,y in zip(test,outputs)]
        summary['methods'][name] = dict(params=legacy_params if name=='residual' else selections[name]['params'],
                                        assessment=core.assess(test,values,base_test),absolute=core.summarize(test,values))
        outputs_by_method[name] = values
        for c,y in zip(test,outputs):
            assert np.isfinite(y).all()
            sf.write(out/'audio'/f"{c['id']}-{name}.wav",y,SR,subtype='FLOAT')
        print(json.dumps(dict(event='test',method=name,wet_score=summary['methods'][name]['assessment']['score'],
                              eligible=summary['methods'][name]['assessment']['eligible'])),flush=True)
    old_summary = json.loads((source/'summary.json').read_text())
    assert abs(summary['methods']['residual']['assessment']['score']-old_summary['methods']['residual']['test']['score'])<1e-7
    for c in test:
        for suffix in ('input','target','baseline'):
            shutil.copyfile(source/'audio'/f"{c['id']}-{suffix}.wav",out/'audio'/f"{c['id']}-{suffix}.wav")
    summary['seconds']=time.monotonic()-started
    core.save(out/'summary.json',summary)
    core.save(out/'examples.json',[dict(id=c['id'],group=c['group'],baseline=b,
                                         variants={name:rows[i] for name,rows in outputs_by_method.items()})
                                   for i,(c,b) in enumerate(zip(test,base_test))])
    make_report(out,summary,selections)
    listening = ['# Matched listening examples','','`baseline` is the native model output; `residual` is the previous filter. `selective-fixed` and `selective-adaptive` use the new confidence/frequency selection. `selective-wet` ignores preservation guards during validation selection, and may damage dry speech. All settings were locked before scoring these test examples.','']
    for title,ident in [('Short room','test-close-v4-060'),('Low-mid room','test-lowmid-v5-068'),('Dry speech','test-dry-vctk-092'),('Dry expressive voice','test-dry-jvnv-108')]:
        listening += ['## '+title,'']
        for suffix in ('target','input','baseline','residual','selective-fixed','selective-adaptive','selective-wet'):
            assert (out/'audio'/f'{ident}-{suffix}.wav').exists()
            listening.append(f'- [{suffix}](audio/{ident}-{suffix}.wav)')
        listening.append('')
    (out/'LISTENING.md').write_text('\n'.join(listening))
    print(json.dumps(dict(event='complete',seconds=summary['seconds'],report=str(out/'README.md'))),flush=True)


if __name__=='__main__':
    main()
