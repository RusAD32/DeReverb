#!/usr/bin/env python3
"""Factorial gain-depth/bandwidth audition; detector and neural weights frozen."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

import harmonic_temporal as temporal
import wpe_streaming as framing


ROOT = Path(__file__).resolve().parents[2]
V = ROOT / 'DeReverb/validation-output'
PRIOR = V / 'harmonic-temporal-refinement-20261027'
SOURCE = V / 'harmonic-detector-refinement-20261027'
INITIAL = V / 'harmonic-decay-20261027'
OUT = V / 'harmonic-gain-ablation-20261027'
VARIANTS = [dict(name=f'd{depth:g}-w{radius}', depth_db=depth, radius_bins=radius)
            for depth in (1.5, 6., 12.) for radius in (0, 1, 2)]


def load(path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def gain(score, depth_db, radius_bins):
    # All strengths preserve the original confidence-to-gain curve shape.
    # Widen in frequency ONLY, with tapered shoulders and no temporal dilation.
    cut = depth_db * np.minimum(1., np.maximum(score - 3., 0.) / 6.)
    expanded = cut.copy()
    for offset in range(1, radius_bins + 1):
        shoulder = 1. - offset / (radius_bins + 1.)
        expanded[:, offset:] = np.maximum(expanded[:, offset:], cut[:, :-offset] * shoulder)
        expanded[:, :-offset] = np.maximum(expanded[:, :-offset], cut[:, offset:] * shoulder)
    return 10. ** (-expanded / 20.)


def db_ratio(a, b):
    return float(10 * np.log10(max(float(a), 1e-30) / max(float(b), 1e-30)))


def clean_metrics(z, g):
    power = abs(z) ** 2
    return dict(change_energy_fraction=float(np.sum(power * (1-g)**2) / max(power.sum(), 1e-30)),
                attenuated_energy_fraction=float(np.sum(power * (g < .9999)) / max(power.sum(), 1e-30)))


def probe(z, target, rendered_z, start, end, low, high):
    times = (np.arange(len(z)) * 512 - 1024) / 48000
    frequencies = np.arange(z.shape[1]) * 48000 / 3072
    ix = np.ix_((times >= start) & (times < end), (frequencies >= low) & (frequencies <= high))
    a, t, y = z[ix], target[ix], rendered_z[ix]
    return dict(output_energy_delta_db=db_ratio(np.sum(abs(y)**2), np.sum(abs(a)**2)),
                baseline_error_energy=float(np.sum(abs(a-t)**2)),
                output_error_energy=float(np.sum(abs(y-t)**2)),
                target_energy=float(np.sum(abs(t)**2)))


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'audio').mkdir(exist_ok=True)
    shutil.copyfile(__file__, OUT / 'experiment-script.py')
    selection = json.loads((PRIOR / 'selection-development-only.json').read_text())['selected']['params']
    base = json.loads((SOURCE / 'selection-development-only.json').read_text())['selected']['params']
    contract = dict(variants=VARIANTS, detector_settings=selection, base_settings=base,
                    frequency_bin_hz=15.625, widening='triangular dB shoulders, same frame',
                    depth_curve='depth * clip((score-3)/6,0,1)',
                    selection='No automatic winner selection; fixed factorial comparison.',
                    no_neural_training=True, no_new_lookahead=True,
                    reused_benchmark=True, waveform_gain_or_loudness_normalization=False)
    contract['source_sha256'] = {}
    for source in (Path(__file__), Path(temporal.__file__), Path(framing.__file__),
                   Path(temporal.original.__file__), Path(temporal.harmonic.__file__)):
        contract['source_sha256'][source.name] = hashlib.sha256(source.read_bytes()).hexdigest()
        if source != Path(__file__):
            shutil.copyfile(source, OUT / source.name)
    (OUT / 'contract.json').write_text(json.dumps(contract, indent=2))
    results = dict(development={}, clean_controls={}, checks={})
    labels = {
        'test-close-v4-063': {'100Hz': (2.49, 2.58, 80, 125)},
        'test-close-v4-067': {'750Hz-return': (1.315, 1.38, 700, 800),
                              '1000Hz': (1.27, 1.38, 900, 1020)}}
    for ident, regions in labels.items():
        f = load(INITIAL / 'cache' / f'{ident}-f3072.npz')
        z = f['spectra']
        target = load(SOURCE / 'cache' / f'{ident}-target.npz')['spectra']
        score = load(PRIOR / 'cache' / f'{ident}-selected.npz')['combined']
        audio, sr = sf.read(PRIOR / 'audio' / f'{ident}-baseline.wav', dtype='float64')
        target_audio, _ = sf.read(PRIOR / 'audio' / f'{ident}-target.wav', dtype='float64')
        assert sr == 48000
        rows = []
        for v in VARIANTS:
            g = gain(score, v['depth_db'], v['radius_bins'])
            # Frequency expansion must be frame-local, independent of host blocks.
            pieces = np.concatenate([gain(s, v['depth_db'], v['radius_bins']) for s in np.array_split(score, 7)])
            assert np.array_equal(g, pieces)
            y = framing.synthesise(z * g, len(audio), 3072)
            removed = framing.synthesise(z * (1-g), len(audio), 3072)
            np.testing.assert_allclose(y + removed, audio, atol=2e-7, rtol=1e-6)
            if v['name'] == 'd1.5-w0':
                previous, _ = sf.read(PRIOR / 'audio' / f'{ident}-combined-preview.wav', dtype='float32')
                np.testing.assert_allclose(y, previous, atol=2e-7, rtol=1e-6)
            yz = framing.analyse(y, 3072)
            row = dict(**v, probes={name: probe(z, target, yz, *region) for name, region in regions.items()},
                       waveform_error_db=db_ratio(np.sum((y-target_audio)**2), np.sum(target_audio**2)))
            rows.append(row)
            sf.write(OUT / 'audio' / f'{ident}-{v["name"]}-preview.wav', y, 48000, subtype='FLOAT')
            sf.write(OUT / 'audio' / f'{ident}-{v["name"]}-removed.wav', removed, 48000, subtype='FLOAT')
        for suffix in ('baseline', 'target'):
            shutil.copyfile(PRIOR / 'audio' / f'{ident}-{suffix}.wav', OUT / 'audio' / f'{ident}-{suffix}.wav')
        results['development'][ident] = rows
        print(json.dumps(dict(event='development', id=ident)), flush=True)
    canonical = json.loads((PRIOR / 'unique-clean-controls.json').read_text())['canonical_ids']
    all_clean = []
    for index, ident in enumerate(canonical):
        f = load(SOURCE / 'cache' / f'{ident}-target.npz')
        context = load(PRIOR / 'cache' / f'{ident}-target-context.npz')
        score = temporal.process(f, context, selection)['combined']
        row = dict(id=ident, variants={})
        for v in VARIANTS:
            row['variants'][v['name']] = clean_metrics(f['spectra'], gain(score, v['depth_db'], v['radius_bins']))
        all_clean.append(row)
        if index % 20 == 0:
            print(json.dumps(dict(event='clean', done=index+1, total=len(canonical))), flush=True)
    for v in VARIANTS:
        rows = [r['variants'][v['name']] for r in all_clean]
        worst = max(all_clean, key=lambda r: r['variants'][v['name']]['change_energy_fraction'])
        results['clean_controls'][v['name']] = dict(
            mean_change_energy_fraction=float(np.mean([r['change_energy_fraction'] for r in rows])),
            max_change_energy_fraction=worst['variants'][v['name']]['change_energy_fraction'],
            worst_id=worst['id'])
    # Explicit clean-source auditions from the previous detector review.
    for ident in ('test-dry-vctk-094', 'test-wet-jvnv-v4-130'):
        f = load(SOURCE / 'cache' / f'{ident}-target.npz')
        context = load(PRIOR / 'cache' / f'{ident}-target-context.npz')
        score = temporal.process(f, context, selection)['combined']
        audio, sr = sf.read(PRIOR / 'audio' / f'{ident}-clean-source.wav')
        shutil.copyfile(PRIOR / 'audio' / f'{ident}-clean-source.wav', OUT / 'audio' / f'{ident}-clean-source.wav')
        for v in VARIANTS:
            g = gain(score, v['depth_db'], v['radius_bins'])
            for suffix, mask in (('preview', g), ('removed', 1-g)):
                y = framing.synthesise(f['spectra'] * mask, len(audio), 3072)
                sf.write(OUT / 'audio' / f'{ident}-clean-{v["name"]}-{suffix}.wav', y, sr, subtype='FLOAT')
    results['checks'] = dict(original_preview_reproduced=True, frame_partition_exact=True,
                             preview_plus_removed_reconstructs=True,
                             clean_source_crops=len(canonical), added_latency_samples=0)
    (OUT / 'summary.json').write_text(json.dumps(results, indent=2))
    (OUT / 'clean-results.json').write_text(json.dumps(all_clean, indent=2))
    lines = ['# Attenuation strength and width: separate and combined tests', '',
             'The detector is frozen. All nine variants use identical detector scores. No neural training or VST changes.', '',
             'Depth is a maximum, scaled by detector confidence; 6/12 dB versions multiply the original attenuation curve by 4/8. Width adds tapered shoulders at ±15.625 Hz (w1) or ±31.25 Hz (w2). Core attenuation stays unchanged in width-only variants. No time extension or added lookahead.', '',
             'd1.5-w0 reproduces the previous combined preview. Compare d6-w0/d12-w0 for strength only; d1.5-w1/d1.5-w2 for width only; d6-w2/d12-w2 for both.', '',
             '## Realized attenuation in the selected regions', '',
             'These are energy changes measured AFTER overlap-add and reanalysis, relative to the model baseline. They are not the configured maximum gains. Error delta compares against the paired clean source; negative means better.', '',
             '| Variant | 063 100 Hz change | 067 750 Hz change | 067 1000 Hz change | 067 750 Hz error delta | Clean mean change energy |',
             '|---|---:|---:|---:|---:|---:|']
    for index, v in enumerate(VARIANTS):
        a = results['development']['test-close-v4-063'][index]['probes']['100Hz']
        b = results['development']['test-close-v4-067'][index]['probes']
        c = results['clean_controls'][v['name']]
        error_delta = db_ratio(b['750Hz-return']['output_error_energy'], b['750Hz-return']['baseline_error_energy'])
        lines.append(f"| {v['name']} | {a['output_energy_delta_db']:.2f} dB | {b['750Hz-return']['output_energy_delta_db']:.2f} dB | {b['1000Hz']['output_energy_delta_db']:.2f} dB | {error_delta:.2f} dB | {c['mean_change_energy_fraction']:.5%} |")
    lines += ['', 'Clean change energy is the squared complex-STFT difference divided by clean-source energy, averaged equally over 65 distinct reused source crops. It is a distortion proxy, not a percentage of speech lost or a perceptual safety guarantee. Previous clean false activations are included. Detailed per-source maxima are in summary.json. These examples are development cases; no winner is selected automatically.', '', '## Audio', '']
    for ident in labels:
        lines += [f'### {ident}', '', f'[Baseline](audio/{ident}-baseline.wav) · [Clean target](audio/{ident}-target.wav)', '']
        for v in VARIANTS:
            lines.append(f"- {v['name']}: [Preview](audio/{ident}-{v['name']}-preview.wav) · [Removed](audio/{ident}-{v['name']}-removed.wav)")
        lines.append('')
    for ident in ('test-dry-vctk-094', 'test-wet-jvnv-v4-130'):
        lines += [f'### Clean control: {ident}', '', f'[Source](audio/{ident}-clean-source.wav)', '']
        for v in VARIANTS:
            lines.append(f"- {v['name']}: [Preview](audio/{ident}-clean-{v['name']}-preview.wav) · [Removed](audio/{ident}-clean-{v['name']}-removed.wav)")
        lines.append('')
    lines += ['All WAVs share the original level and timing; no separate normalization. Removed stems are unboosted. Source snapshots and fixed settings accompany the results.', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(event='complete', report=str(OUT / 'README.md'))), flush=True)


if __name__ == '__main__':
    main()
