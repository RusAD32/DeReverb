#!/usr/bin/env python3
"""Compare frozen selective-adaptive residual and D12-W2 postfilter orders."""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import experiment_room_postfilters as core
import experiment_selective_residual as residual
import experiment_harmonic_placement as harmonic
import experiment_harmonic_gain as gain_test
import wpe_streaming as framing


ROOT = Path(__file__).resolve().parents[2]
V = ROOT / 'DeReverb/validation-output'
SOURCE = V / 'room-postfilter-20261028'
RESIDUAL = V / 'room-selective-residual-20261027'
HARMONIC = V / 'harmonic-inference-placement-20261027'
OUT = V / 'residual-harmonic-order-20261027'
METHODS = ('residual', 'd12-w2', 'residual-then-d12-w2', 'd12-w2-then-residual')


def apply_residual(wet, current, params):
    x, y = core.stft(wet), core.stft(current)
    evidence, decay, adaptive, fixed = residual.estimates(x, y, residual.BAND)
    state = dict(Y=y, evidence=evidence, adaptive_memory=adaptive, fixed_memory=fixed)
    return core.istft(residual.filter_spectrum(state, params), len(current))


def main():
    old = json.loads((SOURCE / 'contract.json').read_text())
    rc = json.loads((RESIDUAL / 'contract.json').read_text())
    hc = json.loads((HARMONIC / 'contract.json').read_text())
    assert core.digest(core.__file__) == old['script_sha256']
    assert core.digest(residual.__file__) == rc['script_sha256']
    assert core.digest(harmonic.__file__) == hc['sources'][Path(harmonic.__file__).name]
    assert core.digest(ROOT / 'DeReverb/Models/fastenhancer_best_13000.onnx') == old['model_sha256']
    rp = json.loads((RESIDUAL / 'selection-validation-only.json').read_text())['selective-adaptive']['params']
    hp, base = hc['detector'], hc['detector_base']
    rows = [r for r in json.loads((SOURCE / 'cases.json').read_text()) if r['source']['split'] == 'test']
    OUT.mkdir(exist_ok=True)
    audio = OUT / 'audio'
    audio.mkdir(exist_ok=True)
    hashes = {}
    for path in (Path(__file__), Path(core.__file__), Path(residual.__file__), Path(harmonic.__file__),
                 Path(gain_test.__file__), Path(harmonic.temporal.__file__), Path(harmonic.harmonic.__file__),
                 Path(harmonic.temporal.original.__file__), Path(framing.__file__)):
        hashes[path.name] = core.digest(path)
        shutil.copyfile(path, OUT / path.name)
    contract = dict(sources=hashes, model_sha256=old['model_sha256'], residual=rp,
                    harmonic=dict(depth_db=12, radius_bins=2, detector=hp, base=base),
                    cases=len(rows), model_inference='Cached native Small step-13000, one pass per path',
                    residual_reference='Original wet input versus current signal entering residual stage; evidence and decay re-estimated after D12-W2 in reverse order',
                    harmonic_reference='Independent detector on current signal entering harmonic stage',
                    retuning=False, neural_training=False, reused_benchmark=True,
                    timing='Known stage delays compensated for scoring; no waveform-dependent alignment')
    if (OUT / 'contract.json').exists():
        assert json.loads((OUT / 'contract.json').read_text()) == contract, 'Use a new output folder'
    core.save(OUT / 'contract.json', contract)
    cases, baselines = [], []
    values = {name: [] for name in METHODS}
    controls, probes = {}, {}
    labels = {'test-close-v4-063': {'100Hz': (2.49, 2.58, 80, 125)},
              'test-close-v4-067': {'750Hz-return': (1.315, 1.38, 700, 800), '1000Hz': (1.27, 1.38, 900, 1020)}}
    start = time.monotonic()
    for index, row in enumerate(rows):
        ident = row['id']
        wet, target, nv, crop = core.prepare(row['source'], old['seconds'])
        original, rate = sf.read(SOURCE / 'audio' / f'{ident}-input.wav', dtype='float32')
        assert rate == 48000 and np.array_equal(wet, original)
        baseline, rate = sf.read(SOURCE / 'audio' / f'{ident}-baseline.wav', dtype='float32')
        assert rate == 48000 and len(baseline) == len(target)
        case = dict(id=ident, group=row['source']['experiment_group'], dry=bool(row['source'].get('identity')),
                    wet=wet, target=target, baseline=baseline, nv=nv)
        core.features(case)
        cases.append(case)
        baselines.append(core.metrics(case, baseline))
        r = apply_residual(wet, baseline, rp)
        h = harmonic.apply_filter(baseline, base, hp)
        expected_r, rate = sf.read(RESIDUAL / 'audio' / f'{ident}-selective-adaptive.wav', dtype='float32')
        expected_h, rate = sf.read(HARMONIC / 'audio' / f'{ident}-post.wav', dtype='float32')
        re = float(np.max(abs(r-expected_r)))
        he = float(np.max(abs(h-expected_h)))
        assert re < 2e-7 and he < 2e-7
        controls[ident] = dict(residual_max_error=re, harmonic_max_error=he)
        outputs = {'residual': r, 'd12-w2': h,
                   'residual-then-d12-w2': harmonic.apply_filter(r, base, hp),
                   'd12-w2-then-residual': apply_residual(wet, h, rp)}
        for name, output in outputs.items():
            assert np.isfinite(output).all() and len(output) == len(target)
            values[name].append(core.metrics(case, output))
            sf.write(audio / f'{ident}-{name}.wav', output, 48000, subtype='FLOAT')
        for suffix in ('input', 'target', 'baseline'):
            shutil.copyfile(SOURCE / 'audio' / f'{ident}-{suffix}.wav', audio / f'{ident}-{suffix}.wav')
        if ident in labels:
            z, t = framing.analyse(baseline, 3072), framing.analyse(target, 3072)
            probes[ident] = {name: {region: gain_test.probe(z, t, framing.analyse(output, 3072), *bounds)
                                   for region, bounds in labels[ident].items()} for name, output in outputs.items()}
        print(json.dumps(dict(event='comparison', done=index+1, total=len(rows), id=ident,
                              seconds=round(time.monotonic()-start, 1))), flush=True)
    summary = dict(examples=len(cases), seconds=time.monotonic()-start, methods={},
                   baseline=core.summarize(cases, baselines), controls=controls, development_probes=probes)
    for name in METHODS:
        assessment = core.assess(cases, values[name], baselines)
        versus_r = core.assess(cases, values[name], values['residual'])
        summary['methods'][name] = dict(assessment=assessment, versus_residual=versus_r,
                absolute=core.summarize(cases, values[name]),
                wet_deltas=harmonic.averages(assessment['group_deltas'], False),
                dry_deltas=harmonic.averages(assessment['group_deltas'], True))
    # Aggregate regressions must also reproduce the previous score calculations.
    previous = json.loads((HARMONIC / 'summary.json').read_text())['methods']['post']['assessment']['score']
    assert abs(summary['methods']['d12-w2']['assessment']['score']-previous) < 1e-9
    previous = json.loads((RESIDUAL / 'summary.json').read_text())['methods']['selective-adaptive']['assessment']['score']
    assert abs(summary['methods']['residual']['assessment']['score']-previous) < 1e-9
    core.save(OUT / 'summary.json', summary)
    core.save(OUT / 'examples.json', [dict(id=c['id'], group=c['group'], baseline=b,
                  variants={n: values[n][i] for n in METHODS}) for i, (c, b) in enumerate(zip(cases, baselines))])
    lines = ['# Selective-adaptive residual and D12-W2: post-inference order', '',
             'R = the previously preferred selective-adaptive residual filter (adaptive decay, strength 0.2, flat frequency focus, confidence threshold 0.02, maximum cut 6 dB). H = the frozen D12-W2 harmonic filter. Every path follows the same native Small step-13000 inference. No model training or VST changes.', '',
             'Same 96 reused benchmark clips: 64 wet, 32 dry. All settings are fixed; no search or automatic winner selection. Clean targets only enter metrics, never filtering.', '',
             '## Scores versus inference alone', '',
             'Negative error changes mean closer to the paired clean target; positive SI-SDR changes mean improvement. Group means give each corpus/room group equal weight. Tail reduction is separate from speech error.', '',
             '| Post-inference path | Wet speech error Δ | Wet SI-SDR Δ | Wet tail level Δ | Dry waveform error Δ | Preservation guards |',
             '|---|---:|---:|---:|---:|---|']
    for name, item in summary['methods'].items():
        w, d = item['wet_deltas'], item['dry_deltas']
        lines.append(f"| {name} | {w['speech_error_db']:+.4f} dB | {w['si_sdr_db']:+.4f} dB | {w['tail_db']:+.4f} dB | {d['error_db']:+.4f} dB | {item['assessment']['eligible']} |")
    lines += ['', '## Changes relative to residual alone', '',
              '| Path | Wet speech error Δ | Dry waveform error Δ |', '|---|---:|---:|']
    for name in METHODS[2:]:
        g = summary['methods'][name]['versus_residual']['group_deltas']
        w, d = harmonic.averages(g, False), harmonic.averages(g, True)
        lines.append(f"| {name} | {w['speech_error_db']:+.4f} dB | {d['error_db']:+.4f} dB |")
    lines += ['', '## Selected ringing regions', '',
              'Energy changes and reference-error changes are measured after waveform synthesis and reanalysis, relative to inference alone.', '',
              '| Clip / region | Path | Energy Δ | Reference error Δ |', '|---|---|---:|---:|']
    for ident, methods in probes.items():
        for name, regions in methods.items():
            for region, p in regions.items():
                e = gain_test.db_ratio(p['output_error_energy'], p['baseline_error_energy'])
                lines.append(f"| {ident} / {region} | {name} | {p['output_energy_delta_db']:+.2f} dB | {e:+.2f} dB |")
    lines += ['', '## Listening comparisons', '', 'No independent loudness normalization. Each link is a final output after inference; input and clean target are also provided.', '']
    for ident in ('test-close-v4-063', 'test-close-v4-067', 'test-dry-vctk-094', 'test-wet-jvnv-v4-130'):
        lines += [f'### {ident}', '', f'[Input](audio/{ident}-input.wav) · [Target](audio/{ident}-target.wav) · [Inference alone](audio/{ident}-baseline.wav)', '']
        for name in METHODS:
            lines.append(f'- [{name}](audio/{ident}-{name}.wav)')
        lines.append('')
    lines += ['## Implementation and limits', '',
              'Each second filter receives the actual waveform produced by the first; spectra are recomputed. H after R reruns harmonic detection on R output. R after H recomputes decay and confidence from original wet input versus H output. Consequently, its disagreement evidence includes H attenuation as well as neural removal; these are the literal cascades, not frozen-mask swaps.', '',
              'Both single-filter outputs must reproduce their previous renders within 2e-7 peak sample error for every clip, and their aggregate legacy scores must agree within 1e-9. All processing reuses the frozen inference output and needs only one model pass in a live chain.', '',
              'These are finite-context causal gain rules with fixed STFT buffering, not whole-clip fitted filters. The residual wrapper retains the original 1024-point STFT convention; H retains the trailing 3072-point wrapper. This replay compensates fixed framing delays for scoring. Full VST cascade latency and CPU cost still require implementation measurements.', '',
              'The legacy 65% low-mid / 35% broadband score and full per-group checks are retained in summary.json. Broadband scores are emphasized here because the target anomalies span beyond 200–400 Hz. Reused clips and sparse nonverbal annotations do not establish general perceptual safety.', '']
    for name, item in summary['methods'].items():
        lines += [f'### Preservation checks: {name}', '', '; '.join(item['assessment']['failures']) or 'No failures.', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(event='complete', report=str(OUT / 'README.md'), seconds=summary['seconds'])), flush=True)


if __name__ == '__main__':
    main()
