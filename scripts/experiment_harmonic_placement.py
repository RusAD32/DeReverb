#!/usr/bin/env python3
"""Frozen D12-W2 before/after native model inference on matched test clips."""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import experiment_room_postfilters as core
import experiment_room_filter_placement as native
import experiment_harmonic_gain as gain_test
import harmonic_decay as harmonic
import harmonic_temporal as temporal
import wpe_streaming as framing


ROOT = Path(__file__).resolve().parents[2]
V = ROOT / 'DeReverb/validation-output'
SOURCE = V / 'room-postfilter-20261028'
PRIOR = V / 'harmonic-temporal-refinement-20261027'
OUT = V / 'harmonic-inference-placement-20261027'
RENDERER = ROOT / 'DeReverb/build/linux-release-x64/DeReverbRender'


def apply_filter(audio, base, params):
    feature = harmonic.features(audio, 3072)
    # Independent detector state for each signal, receiving its own samples.
    detector = temporal.Temporal(base, **params)
    scores = detector.process_frames(feature['spectra'], feature['f0'], feature['confidence'])['combined']
    gain = gain_test.gain(scores, 12., 2)
    return framing.synthesise(feature['spectra'] * gain, len(audio), 3072)


def averages(groups, dry):
    chosen = [g for name, g in groups.items() if name != 'all' and name.startswith('dry-') == dry]
    return {key: float(np.mean([g[key] for g in chosen if g[key] is not None]))
            for key in ('speech_error_db', 'error_db', 'si_sdr_db', 'tail_db', 'projection_gain_db')}


def main():
    old = json.loads((SOURCE / 'contract.json').read_text())
    assert core.digest(RENDERER) == old['renderer_sha256']
    assert core.digest(ROOT / 'DeReverb/Models/fastenhancer_best_13000.onnx') == old['model_sha256']
    assert core.digest(core.__file__) == old['script_sha256']
    params = json.loads((PRIOR / 'selection-development-only.json').read_text())['selected']['params']
    base = json.loads((PRIOR / 'contract.json').read_text())['base_params']
    metadata = [r for r in json.loads((SOURCE / 'cases.json').read_text()) if r['source']['split'] == 'test']
    OUT.mkdir(exist_ok=True)
    audio_dir = OUT / 'audio'
    audio_dir.mkdir(exist_ok=True)
    hashes = {}
    for source in (Path(__file__), Path(core.__file__), Path(native.__file__), Path(gain_test.__file__),
                   Path(temporal.__file__), Path(harmonic.__file__), Path(temporal.original.__file__), Path(framing.__file__)):
        hashes[source.name] = core.digest(source)
        shutil.copyfile(source, OUT / source.name)
    contract = dict(model_sha256=old['model_sha256'], renderer_sha256=old['renderer_sha256'],
                    model_step=13000, sources=hashes, detector=params, detector_base=base,
                    depth_db=12, radius_bins=2, fft=3072, hop=512, cases=len(metadata),
                    source_contract_sha256=core.digest(SOURCE / 'contract.json'),
                    paths={'pre': 'input -> D12-W2 -> native model', 'post': 'input -> native model -> D12-W2'},
                    model_passes_per_path=1, guided_preprocessing=False, parameter_search=False,
                    reused_benchmark=True, neural_training=False,
                    timing='Known fixed renderer/filter delays compensated for scoring. No signal-dependent alignment.',
                    latency_note='Filter wrapper nominal 3072 samples (64 ms); gain dilation adds zero. Full VST integration latency not measured.')
    if (OUT / 'contract.json').exists():
        assert json.loads((OUT / 'contract.json').read_text()) == contract, 'Use a new output directory'
    core.save(OUT / 'contract.json', contract)
    started = time.monotonic()
    cases, baselines = [], []
    values = {name: [] for name in ('pre', 'post')}
    stats_all, controls, probes = {}, {}, {}
    labels = {'test-close-v4-063': {'100Hz': (2.49, 2.58, 80, 125)},
              'test-close-v4-067': {'750Hz-return': (1.315, 1.38, 700, 800),
                                    '1000Hz': (1.27, 1.38, 900, 1020)}}
    for index, row in enumerate(metadata):
        ident = row['id']
        wet, target, nv, crop = core.prepare(row['source'], old['seconds'])
        previous_input, sr = sf.read(SOURCE / 'audio' / f'{ident}-input.wav', dtype='float32')
        assert sr == 48000 and np.array_equal(wet, previous_input)
        baseline, sr = sf.read(SOURCE / 'audio' / f'{ident}-baseline.wav', dtype='float32')
        assert sr == 48000 and len(baseline) == len(target)
        case = dict(id=ident, group=row['source']['experiment_group'], dry=bool(row['source'].get('identity')),
                    target=target, wet=wet, baseline=baseline, nv=nv)
        core.features(case)
        cases.append(case)
        baselines.append(core.metrics(case, baseline))
        for suffix in ('input', 'target', 'baseline'):
            shutil.copyfile(SOURCE / 'audio' / f'{ident}-{suffix}.wav', audio_dir / f'{ident}-{suffix}.wav')
        # Three native controls verify that the filter's framing alone does not
        # change the model result or create a startup/timing advantage.
        if ident in ('test-close-v4-063', 'test-close-v4-067', 'test-dry-vctk-094'):
            resynth = framing.synthesise(framing.analyse(wet, 3072), len(wet), 3072)
            input_error = float(np.max(abs(resynth-wet)))
            assert input_error < 2e-7
            feed_path = audio_dir / f'{ident}-resynthesis-feed.wav'
            sf.write(feed_path, resynth, 48000, subtype='FLOAT')
            rendered, stats = native.run_model(RENDERER, feed_path, audio_dir / f'{ident}-resynthesis.wav')
            error = float(np.max(abs(rendered-baseline)))
            assert error < 2e-6, f'Native resynthesis control differs: {ident} {error}'
            controls[ident] = dict(input_max_error=input_error, output_max_error=error, stats=stats)
        feed = apply_filter(wet, base, params)
        feed_path = audio_dir / f'{ident}-pre-feed.wav'
        dest = audio_dir / f'{ident}-pre.wav'
        stats_path = OUT / f'{ident}-pre-stats.json'
        if dest.exists() and stats_path.exists():
            old_feed, rate = sf.read(feed_path, dtype='float32')
            assert rate == 48000 and np.array_equal(feed, old_feed)
            pre, rate = sf.read(dest, dtype='float32')
            assert rate == 48000
            stats = json.loads(stats_path.read_text())
        else:
            sf.write(feed_path, feed, 48000, subtype='FLOAT')
            pre, stats = native.run_model(RENDERER, feed_path, dest)
            core.save(stats_path, stats)
        assert len(pre) == len(target)
        stats_all[ident] = stats
        post = apply_filter(baseline, base, params)
        sf.write(audio_dir / f'{ident}-post.wav', post, 48000, subtype='FLOAT')
        outputs = dict(pre=pre, post=post)
        for name, output in outputs.items():
            values[name].append(core.metrics(case, output))
        if ident in labels:
            z, t = framing.analyse(baseline, 3072), framing.analyse(target, 3072)
            probes[ident] = {name: {region: gain_test.probe(z, t, framing.analyse(output, 3072), *bounds)
                                    for region, bounds in labels[ident].items()} for name, output in outputs.items()}
            # The post path must reproduce the previously auditioned D12-W2.
            audition, rate = sf.read(V / 'harmonic-gain-ablation-20261027/audio' / f'{ident}-d12-w2-preview.wav', dtype='float32')
            np.testing.assert_allclose(post, audition, atol=2e-7, rtol=1e-6)
        print(json.dumps(dict(event='comparison', done=index+1, total=len(metadata), id=ident,
                              elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    summary = dict(examples=len(cases), seconds=time.monotonic()-started,
                   baseline=core.summarize(cases, baselines), methods={},
                   controls=controls, development_probes=probes,
                   post_matches_audition=True)
    for name in values:
        assessment = core.assess(cases, values[name], baselines)
        summary['methods'][name] = dict(assessment=assessment, absolute=core.summarize(cases, values[name]),
                                        wet_deltas=averages(assessment['group_deltas'], False),
                                        dry_deltas=averages(assessment['group_deltas'], True))
    assert all(s['missed_hops'] == s['dropped_hops'] == 0 for s in stats_all.values())
    core.save(OUT / 'summary.json', summary)
    core.save(OUT / 'render-stats.json', stats_all)
    core.save(OUT / 'examples.json', [dict(id=c['id'], group=c['group'], baseline=b,
                    variants={n: values[n][i] for n in values}) for i, (c, b) in enumerate(zip(cases, baselines))])
    lines = ['# D12-W2 before versus after model inference', '',
             'Frozen small step-13000 model, fixed D12-W2, same 96 benchmark clips (64 wet, 32 dry). No neural training, new tuning, or VST changes. These are reused development/benchmark examples, not a fresh blind test.', '',
             'Pre: input → independently detected D12-W2 → native model. Post: input → native model → independently detected D12-W2. Both paths need ONE model pass. Pre does not borrow a mask from the model output.', '',
             '## Scores relative to the model alone', '',
             'Negative error changes mean closer to the paired clean reference. Positive SI-SDR changes mean improvement. Each corpus/room group has equal weight. Tail reduction is separate from speech error.', '',
             '| Path | Wet speech error Δ | Wet SI-SDR Δ | Wet tail level Δ | Dry waveform error Δ | Dry SI-SDR Δ | Previous preservation guards |',
             '|---|---:|---:|---:|---:|---:|---|']
    for name, item in summary['methods'].items():
        w, d = item['wet_deltas'], item['dry_deltas']
        lines.append(f"| {name} | {w['speech_error_db']:+.4f} dB | {w['si_sdr_db']:+.4f} dB | {w['tail_db']:+.4f} dB | {d['error_db']:+.4f} dB | {d['si_sdr_db']:+.4f} dB | {item['assessment']['eligible']} |")
    lines += ['', 'The earlier composite score weights 200–400 Hz error at 65% and broadband error at 35%. It is retained in summary.json for continuity, but broadband speech error and SI-SDR are emphasized here because the ringing is not confined to that band.', '',
              '## Selected ringing regions', '', '| Clip / region | Pre energy Δ | Post energy Δ | Pre error Δ | Post error Δ |', '|---|---:|---:|---:|---:|']
    for ident, by_path in probes.items():
        for region in by_path['pre']:
            pre, post = by_path['pre'][region], by_path['post'][region]
            pe = gain_test.db_ratio(pre['output_error_energy'], pre['baseline_error_energy'])
            qe = gain_test.db_ratio(post['output_error_energy'], post['baseline_error_energy'])
            lines.append(f"| {ident} / {region} | {pre['output_energy_delta_db']:+.2f} dB | {post['output_energy_delta_db']:+.2f} dB | {pe:+.2f} dB | {qe:+.2f} dB |")
    lines += ['', '## Preservation details', '']
    for name, item in summary['methods'].items():
        lines += [f'### {name}', '', 'Previous exploratory guard failures: '+('; '.join(item['assessment']['failures']) or 'none'), '',
                  '| Group | N | Speech error Δ | SI-SDR Δ | Waveform error Δ | Nonverbal error Δ |', '|---|---:|---:|---:|---:|---:|']
        for group, d in item['assessment']['group_deltas'].items():
            nv = '—' if d['nv_error_db'] is None else f"{d['nv_error_db']:+.3f} dB"
            lines.append(f"| {group} | {d['examples']} | {d['speech_error_db']:+.3f} dB | {d['si_sdr_db']:+.3f} dB | {d['error_db']:+.3f} dB | {nv} |")
        lines.append('')
    lines += ['## Listen', '', 'All files retain common levels and latency-compensated timing. `pre-feed` is the intermediate signal entering the model, not the final pre-path output.', '']
    for ident in ('test-close-v4-063', 'test-close-v4-067', 'test-dry-vctk-094', 'test-wet-jvnv-v4-130'):
        lines += [f"- {ident}: [Input](audio/{ident}-input.wav) · [Target](audio/{ident}-target.wav) · [Model alone](audio/{ident}-baseline.wav) · [Before inference](audio/{ident}-pre.wav) · [After inference](audio/{ident}-post.wav)"]
    lines += ['', 'Full per-clip metrics are in examples.json; absolute metrics, deltas, controls and regional measurements are in summary.json. Native renderer/model hashes match the original benchmark. Three native zero-filter framing controls must match baseline within 2e-6 peak sample error; the post path must reproduce the previously auditioned D12-W2 on both user clips. All renders must have zero missed/dropped hops.', '',
              'The detector and gain rules use current/past state. This replay uses trailing STFT frames and compensates fixed latency, not whole-clip fitted filters. The filter wrapper alone has nominal latency 3072 samples / 64 ms at 48 kHz; the complete VST chain latency remains a separate integration measurement.', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(event='complete', seconds=summary['seconds'], report=str(OUT / 'README.md'))), flush=True)


if __name__ == '__main__':
    main()
