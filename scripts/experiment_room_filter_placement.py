#!/usr/bin/env python3
"""Compare frozen postfilter combinations and pre-model placement on CPU.

No training, parameter selection, VST edits, or installation. Reuses the exact
test audio and validation-selected parameters of experiment_room_postfilters.
Pre-model temporal shaping uses a first model pass as a guide and MUST NOT be
represented as a standalone, single-pass preprocessing algorithm.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf

import experiment_room_postfilters as core


def run_model(renderer, source, dest):
    r = subprocess.run([str(renderer), str(source), str(dest), '257', '0', '1',
                        '13000', '1', '0', '0', '1'], capture_output=True, text=True, check=True)
    stats = json.loads(r.stdout.strip().splitlines()[-1])
    assert stats['missed_hops'] == stats['dropped_hops'] == 0
    audio, sr = sf.read(dest, dtype='float32')
    assert sr == core.SR and np.isfinite(audio).all()
    return audio, stats


def guide_gain(x, y, params):
    shaped = core.temporal(x, y, **params)
    gain = np.ones(y.shape, dtype=np.float32)
    np.divide(np.abs(shaped), np.abs(y), out=gain, where=np.abs(y) > 1e-12)
    return np.clip(gain, 10**(-params['max_cut_db']/20), 1.)


def write_report(out, result):
    lines = ['# Temporal/residual combinations and filter placement', '',
             'Exploratory follow-up on the same 96 test clips, using the original validation-selected parameters. No parameters were retuned on this test set. Because these examples have now been inspected and listened to, this is not a new blind holdout experiment.', '',
             'All baseline metrics are relative to the original unfiltered-input model output. Negative error changes mean closer to the clean target. Tail level is measured separately and does not drive the wet score.', '',
             '| Suffix | Signal path | Model passes |', '|---|---|---:|',
             '| baseline | Original input → model | 1 |',
             '| temporal | Original input → model → temporal | 1 |',
             '| residual | Original input → model → residual | 1 |',
             '| combined-post | Original input → model → temporal → residual | 1 |',
             '| combined-post-reverse | Original input → model → residual → temporal | 1 |',
             '| pre-resynthesis | STFT/ISTFT of input → model; numerical control | 1 |',
             '| pre-residual | Input → residual → model | 1 |',
             '| pre-guided-temporal | First model pass estimates temporal gain; gain applied to original input → second model pass | 2 |',
             '| pre-guided-combined | First model pass estimates temporal gain; gain applied to original input → residual → second model pass | 2 |',
             '| pre-residual-post-temporal | Input → residual → model → temporal, using the prefiltered input as mask reference | 1 |', '',
             'The guide-pass input shaping is the extra temporal gain from the previous experiment; it does not apply the entire neural mask twice. Future live implementations would require careful matching of stream startup and STFT timing. Offline cost is not a VST CPU benchmark.', '',
             'Files ending in `-feed.wav` contain what entered the final model pass. They are preprocessing diagnostics, not final outputs. `target` is the clean reference and `input` is the unchanged common input. Outputs are not independently normalized.', '',
             '## Aggregate comparison', '',
             '| Method | Wet score Δ dB | Mean dry error Δ dB | Mean dry SI-SDR Δ dB | Mean wet tail level Δ dB | Preservation guards |',
             '|---|---:|---:|---:|---:|---|']
    for name, r in result['methods'].items():
        g = r['assessment']['group_deltas']
        dry = [v for k,v in g.items() if k.startswith('dry-')]
        wet = [v for k,v in g.items() if k != 'all' and not k.startswith('dry-')]
        lines.append(f"| {name} | {r['assessment']['score']:+.4f} | {np.mean([v['error_db'] for v in dry]):+.3f} | {np.mean([v['si_sdr_db'] for v in dry]):+.3f} | {np.mean([v['tail_db'] for v in wet]):+.3f} | {r['assessment']['eligible']} |")
    for name, r in result['methods'].items():
        lines += ['', '## '+name, '',
                  'Exploratory guard failures: '+('; '.join(r['assessment']['failures']) or 'none'), '',
                  '| Group | N | Speech error Δ dB | 200–400 Hz speech error Δ dB | Tail level Δ dB | NV error Δ dB |',
                  '|---|---:|---:|---:|---:|---:|']
        for name2,g in r['assessment']['group_deltas'].items():
            nv = '—' if g['nv_error_db'] is None else f"{g['nv_error_db']:+.3f}"
            lines.append(f"| {name2} | {g['examples']} | {g['speech_error_db']:+.3f} | {g['lowmid_speech_error_db']:+.3f} | {g['tail_db']:+.3f} | {nv} |")
    lines += ['', '## Limits', '',
              'These filters only apply bounded attenuation and retain the complex phase of the signal being filtered. They do not invert an identified early-reflection impulse response. A shorter audible ring can be useful even when waveform error changes little; listening and dry/expressive preservation remain separate considerations.', '',
              'Reference-level masks define speech/quiet regions. Nonverbal checks use available JVNV event annotations and complete JNV event crops, not exhaustive aspiration annotations. Model weights remain unchanged.', '',
              'See `summary.json` for absolute metrics and per-group deltas, `examples.json` for per-clip results, `contract.json` for provenance, `audio/` for all variants, and `render-stats.json` for each native model render.', '']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=root/'DeReverb/validation-output/room-postfilter-20261028')
    p.add_argument('--out', type=Path, default=root/'DeReverb/validation-output/room-filter-placement-20261027')
    p.add_argument('--renderer', type=Path, default=root/'DeReverb/build/linux-release-x64/DeReverbRender')
    args = p.parse_args()
    source, out, renderer = args.source.resolve(), args.out.resolve(), args.renderer.resolve()
    if source == out:
        p.error('Use a separate output directory to preserve the first experiment')
    original_contract = json.loads((source/'contract.json').read_text())
    assert core.digest(core.__file__) == original_contract['script_sha256'], 'postfilter implementation changed'
    assert core.digest(renderer) == original_contract['renderer_sha256'], 'native renderer changed'
    model = root/'DeReverb/Models/fastenhancer_best_13000.onnx'
    assert core.digest(model) == original_contract['model_sha256'], 'model changed'
    selection = json.loads((source/'selected-validation-only.json').read_text())
    temporal_params, residual_params = selection['temporal']['params'], selection['residual']['params']
    metadata = [r for r in json.loads((source/'cases.json').read_text()) if r['source']['split'] == 'test']
    out.mkdir(parents=True, exist_ok=True)
    audio = out/'audio'
    audio.mkdir(exist_ok=True)
    contract = dict(original_experiment=str(source), script_sha256=core.digest(__file__),
                    helper_sha256=core.digest(core.__file__), model_sha256=core.digest(model),
                    renderer_sha256=core.digest(renderer), original_contract_sha256=core.digest(source/'contract.json'),
                    cases_sha256=core.digest(source/'cases.json'), temporal=temporal_params,
                    residual=residual_params, examples=len(metadata),
                    parameter_search=False, neural_training=False,
                    pre_temporal_definition='two-pass guide; apply extra held-mask gain to original input',
                    pre_resynthesis_tolerance=2e-6)
    if (out/'contract.json').exists():
        assert json.loads((out/'contract.json').read_text()) == contract, 'Use a fresh output directory'
    core.save(out/'contract.json', contract)
    shutil.copyfile(__file__, out/'experiment-script.py')
    shutil.copyfile(core.__file__, out/'postfilter-implementation.py')
    variants = ('temporal', 'residual', 'combined-post', 'combined-post-reverse',
                'pre-resynthesis', 'pre-residual', 'pre-guided-temporal',
                'pre-guided-combined', 'pre-residual-post-temporal')
    cases, baselines, results, render_stats, checks = [], [], {n:[] for n in variants}, {}, []
    started = time.monotonic()
    for i, row in enumerate(metadata):
        ident = row['id']
        wet, target, nv, crop = core.prepare(row['source'], original_contract['seconds'])
        old_input, sr = sf.read(source/'audio'/f'{ident}-input.wav', dtype='float32')
        assert sr == core.SR and np.array_equal(old_input, wet), 'source audio changed'
        baseline, sr = sf.read(source/'audio'/f'{ident}-baseline.wav', dtype='float32')
        assert sr == core.SR and len(baseline) == len(target)
        for suffix in ('input', 'target', 'baseline'):
            shutil.copyfile(source/'audio'/f'{ident}-{suffix}.wav', audio/f'{ident}-{suffix}.wav')
        case = dict(id=ident, group=row['source']['experiment_group'], dry=bool(row['source'].get('identity')),
                    target=target, baseline=baseline, wet=wet, nv=nv,
                    X=core.stft(wet), Y=core.stft(baseline))
        core.features(case)
        cases.append(case)
        baselines.append(core.metrics(case, baseline))
        x, y = case['X'], case['Y']
        ty, ry = core.temporal(x, y, **temporal_params), core.residual(y, **residual_params)
        spectra = dict(temporal=ty, residual=ry,
                       **{'combined-post':core.residual(ty, **residual_params),
                          'combined-post-reverse':core.temporal(x, ry, **temporal_params)})
        outputs = {name:core.istft(z, len(target)) for name,z in spectra.items()}
        guided = x*guide_gain(x, y, temporal_params)
        feeds = {'pre-resynthesis':x, 'pre-residual':core.residual(x, **residual_params),
                 'pre-guided-temporal':guided,
                 'pre-guided-combined':core.residual(guided, **residual_params)}
        for name,z in feeds.items():
            feed = core.istft(z, len(wet))
            if name == 'pre-resynthesis':
                error = float(np.max(np.abs(feed-wet)))
                assert error < contract['pre_resynthesis_tolerance']
                checks.append(error)
            feed_path, dest = audio/f'{ident}-{name}-feed.wav', audio/f'{ident}-{name}.wav'
            stats_file = out/f'{ident}-{name}-stats.json'
            if dest.exists() and stats_file.exists():
                old_feed, feed_rate = sf.read(feed_path, dtype='float32')
                assert feed_rate == core.SR and np.array_equal(old_feed, feed), 'cached model input changed'
                output, rate = sf.read(dest, dtype='float32')
                stats = json.loads(stats_file.read_text())
                assert rate == core.SR
            else:
                sf.write(feed_path, feed, core.SR, subtype='FLOAT')
                output, stats = run_model(renderer, feed_path, dest)
                core.save(stats_file, stats)
            assert len(output) == len(target)
            outputs[name] = output
            render_stats[f'{ident}-{name}'] = stats
            if name == 'pre-residual':
                # A modified STFT need not be consistent after overlap-add.
                # Use the spectrum of the actual waveform fed to the model.
                shaped = core.temporal(core.stft(feed), core.stft(output), **temporal_params)
                outputs['pre-residual-post-temporal'] = core.istft(shaped, len(target))
        for name in variants:
            output = outputs[name]
            assert np.isfinite(output).all()
            # Preserve the renderer's original 24-bit result for native paths.
            if name not in feeds:
                sf.write(audio/f'{ident}-{name}.wav', output, core.SR, subtype='FLOAT')
            results[name].append(core.metrics(case, output))
        print(json.dumps(dict(event='comparison', done=i+1, total=len(metadata), case=ident)), flush=True)
    summary = dict(examples=len(cases), seconds=time.monotonic()-started,
                   parameters=dict(temporal=temporal_params, residual=residual_params),
                   pre_resynthesis_max_input_error=max(checks),
                   baseline=core.summarize(cases, baselines), methods={})
    for name in variants:
        summary['methods'][name] = dict(assessment=core.assess(cases, results[name], baselines),
                                        absolute=core.summarize(cases, results[name]))
    # Original variants are regression controls: reproducing them must match.
    old = json.loads((source/'summary.json').read_text())
    for name in ('temporal', 'residual'):
        assert abs(summary['methods'][name]['assessment']['score']-old['methods'][name]['test']['score']) < 1e-7
    assert all(s['missed_hops'] == s['dropped_hops'] == 0 for s in render_stats.values())
    core.save(out/'summary.json', summary)
    core.save(out/'render-stats.json', render_stats)
    core.save(out/'examples.json', [dict(id=c['id'], group=c['group'], baseline=b,
                                        variants={n:results[n][i] for n in variants})
                                  for i,(c,b) in enumerate(zip(cases,baselines))])
    write_report(out, summary)
    print(json.dumps(dict(event='complete', seconds=summary['seconds'], report=str(out/'README.md'))), flush=True)


if __name__ == '__main__':
    main()
