#!/usr/bin/env python3
"""Compare deployed Small/Medium with public checkpoints on retained 48k fixtures."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
import urllib.request

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn.functional as F

from compare_fastenhancer_audio import metrics
from score_fastenhancer_refinement import measures

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'validation-output/fastenhancer-comparison'
EXTENDED = ROOT/'validation-output/fastenhancer-refinement-2026-10-24'
VARIANTS = {'Small-best-3000': 3000, 'Small-latest-7750': 7750,
            'Medium-best-36000': 36000, 'Medium-latest-46750': 46750,
            'DPDFNet-2': 2, 'DPDFNet-8': 8}


def hashfile(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(y, target, wet, sr):
    assert y.shape == target.shape == wet.shape and np.isfinite(y).all()
    result = {**metrics(y, target), **measures(y, target, sr)}
    active_end = np.flatnonzero(np.abs(target) > max(np.max(np.abs(target))*1e-3, 1e-8))[-1]
    tail_start = active_end+int(.08*sr)
    if tail_start < len(target) and np.sum(wet[tail_start:]**2) > max(1e-14, np.sum(wet**2)*1e-6):
        raw = np.sum(y[tail_start:]**2)/np.sum(wet[tail_start:]**2)
        input_gain = metrics(wet, target)['projection_gain']
        result['tail_attenuation_db'] = float(-10*np.log10(max(raw, 1e-20)))
        result['gain_compensated_tail_attenuation_db'] = float(-10*np.log10(max(
            raw*input_gain**2/max(result['projection_gain']**2, 1e-20), 1e-20)))
    # Low-energy loss flags can reveal local attenuation hidden by an average;
    # they do not identify phonemes or prove that a word was deleted.
    frame = round(.04*sr)
    n = len(target)//frame
    tr = np.sqrt(np.mean(target[:n*frame].reshape(n, frame)**2, axis=1))
    yr = np.sqrt(np.mean(y[:n*frame].reshape(n, frame)**2, axis=1))
    active = tr > max(tr.max()*0.01, 1e-7)
    frame_db = 20*np.log10(np.maximum(yr, 1e-12)/np.maximum(tr, 1e-12))
    result['active_frames_attenuated_over_12db'] = int(np.sum(frame_db[active] < -12))
    result['active_frames'] = int(active.sum())
    return result


def summarize(report):
    groups = {}
    for suite in sorted({c['suite'] for c in report['cases']}):
        groups[suite] = {}
        for condition in sorted({c['condition'] for c in report['cases'] if c['suite'] == suite}):
            rows = [c for c in report['cases'] if c['suite'] == suite and c['condition'] == condition]
            common = set.intersection(*(set(c['outputs']) for c in rows))
            models = {}
            for name in sorted(common):
                outputs = [c['outputs'][name] for c in rows]
                entry = {'count': len(rows)}
                for key in ['si_sdr_db', 'stoi', 'snr_db', 'spectral_convergence',
                            'active_log_spectral_distance_db', 'gain_compensated_tail_attenuation_db']:
                    values = [v[key] for v in outputs if key in v]
                    if values: entry['mean_'+key] = float(np.mean(values))
                if not condition.startswith('dry'):
                    entry['si_sdr_improvement_db'] = float(np.mean([
                        c['outputs'][name]['si_sdr_db']-c['input']['si_sdr_db'] for c in rows]))
                entry['stoi_improvement'] = float(np.mean([
                    c['outputs'][name]['stoi']-c['input']['stoi'] for c in rows]))
                models[name] = entry
            groups[suite][condition] = models
    report['summary'] = groups
    # Keep partially completed expensive-model coverage explicit; never average
    # one speaker's RE-USE score beside a three-speaker score without labeling.
    focused = [c for c in report['cases'] if c['suite'] == 'core' and c['source'].startswith('p002_')]
    report['focused_one_speaker'] = {}
    for c in focused:
        report['focused_one_speaker'][c['condition']] = copy.deepcopy(c['outputs'])


def save(report, output):
    summarize(report)
    (output/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')


def native(args):
    manifest = json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())
    for item in manifest['models']:
        assert hashfile(ROOT/'Models'/item['file']) == item['onnx_sha256']
    prior = json.loads((BASE/'comparison.json').read_text())
    report = {'platform': platform.platform(), 'sample_rate': 48000, 'manifest': manifest,
              'cases': [], 'performance': {}, 'sources': prior['sources'],
              'limitations': ['Synthetic-room diagnostic; no subjective listening performed.',
                  'Current expressive training corpus is unavailable: EARS speakers/utterances may overlap training.',
                  'No Acon render available. Cached UVR outputs use exactly the same retained inputs.',
                  'Source and output hashes are recorded; no hidden alignment or gain matching in main scores.']}
    cases = [('core', c, BASE/(Path(c['source']).stem+'-'+c['condition'])) for c in prior['quality']]
    if args.extended:
        extra = json.loads((EXTENDED/'quality-comparison.json').read_text())
        cases += [('extended', c, EXTENDED/'extended'/(Path(c['source']).stem+'-'+c['condition'])) for c in extra['extended']]
        report['sources'] += extra['sources']
    report['fixture_report_sha256'] = hashfile(BASE/'comparison.json')
    for suite, c, source in cases:
        dest = args.output/suite/source.name
        dest.mkdir(parents=True, exist_ok=True)
        for filename in ['input.wav', 'reference.wav']: shutil.copyfile(source/filename, dest/filename)
        target, sr = sf.read(dest/'reference.wav')
        wet, wet_sr = sf.read(dest/'input.wav')
        assert sr == wet_sr == 48000
        row = {'suite': suite, 'source': c['source'], 'condition': c['condition'],
               'folder': str(dest.relative_to(args.output)), 'input_sha256': hashfile(dest/'input.wav'),
               'reference_sha256': hashfile(dest/'reference.wav'), 'input': score(wet, target, wet, sr), 'outputs': {}}
        for name, variant in VARIANTS.items():
            path = dest/(name+'.wav')
            run = subprocess.run([str(args.renderer), str(dest/'input.wav'), str(path), '257', '0', '1',
                                  str(variant), '1', '0', '0', '1'], capture_output=True, text=True, check=True)
            stats = json.loads(run.stdout)
            assert stats['missed_hops'] == stats['dropped_hops'] == 0
            y, out_sr = sf.read(path)
            assert out_sr == sr
            row['outputs'][name] = {**score(y, target, wet, sr), 'render': stats, 'sha256': hashfile(path)}
        if suite == 'core':
            for name in ['UVR-0.7-112', 'UVR-0.7-64']:
                path = dest/(name+'.wav'); shutil.copyfile(source/(name+'.wav'), path)
                y, _ = sf.read(path)
                row['outputs'][name] = {**score(y, target, wet, sr), 'sha256': hashfile(path), 'cached': True}
        report['cases'].append(row)
        save(report, args.output)
        print('native', suite, source.name, flush=True)
    # Controlled short offline throughput measurements, session preparation
    # excluded by the native renderer; useful duration includes PDC flush cost.
    rng = np.random.default_rng(53)
    x = (.08*np.sin(np.arange(3*48000)*.031)+rng.normal(0, .01, 3*48000)).astype('f')
    sf.write(args.output/'performance-input.wav', x, 48000, subtype='FLOAT')
    for name, variant in VARIANTS.items():
        runs = []
        for repeat in range(3):
            run = subprocess.run([str(args.renderer), str(args.output/'performance-input.wav'),
                                  str(args.output/'performance-output.wav'), '257', '0', '1',
                                  str(variant), '1', '0', '0', '1'], capture_output=True, text=True, check=True)
            runs.append(json.loads(run.stdout))
        report['performance'][name] = {'backend': 'native ORT CPU, one thread', 'audio_seconds': 3,
             'cpu_seconds_per_audio_second': statistics.median(r['process_cpu_seconds'] for r in runs)/3,
             'wall_rtf': statistics.median(r['seconds'] for r in runs)/3, 'runs': runs}
    report['historical_uvr_performance'] = {k: v for k, v in prior['native_performance'].items() if k.startswith('UVR')}
    save(report, args.output)


def moss_loader(dither=1.0):
    folder = ROOT/'Dependencies/mossformer-evaluation'
    source = folder/'kaldi-v2.8.0.py'
    if not source.exists():
        source.write_bytes(urllib.request.urlopen('https://raw.githubusercontent.com/pytorch/audio/v2.8.0/src/torchaudio/compliance/kaldi.py', timeout=30).read())
    assert hashfile(source) == '5cbea1a584ddea748f6f68a621d794e13334e88d9faa1d40986f7af32f196d29'
    tree = ast.parse(source.read_text())
    tree.body = [n for n in tree.body if not (isinstance(n, ast.Import) and any(a.name == 'torchaudio' for a in n.names))]
    scope = {}; exec(compile(tree, str(source), 'exec'), scope)
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    file = folder/'mossformer2_se_48k.onnx'
    assert hashfile(file) == 'aae40fc53171d0f35f3b433283a58c1ee03d8a51ba330490d8961b8c7143e7c1'
    session = ort.InferenceSession(str(file), opts, providers=['CPUExecutionProvider'])

    def delta(x):
        padded = F.pad(x.T[None], (2, 2), mode='replicate')[0]
        return ((padded[:, 3:-1]-padded[:, 1:-3])+2*(padded[:, 4:]-padded[:, :-4])).T/10

    def call(x):
        torch.manual_seed(0)
        wave = F.pad(torch.from_numpy(np.asarray(x, dtype='f')), (0, 720000-len(x)))*32768
        bank = scope['fbank'](wave[None], num_mel_bins=60, frame_length=40, frame_shift=8,
                              sample_frequency=48000, window_type='hamming', dither=dither)
        d = delta(bank)
        features = torch.cat([bank, d, delta(d)], dim=1)[None].numpy()
        assert features.shape == (1, 1871, 180)
        mask = session.run(None, {'features': features})[0]
        window = torch.hamming_window(1920, periodic=False)
        spec = torch.stft(wave, 1920, hop_length=384, window=window, center=False, return_complex=True)
        out = torch.istft(spec*torch.from_numpy(mask[0].T.copy()), 1920, hop_length=384,
                          window=window, center=False, length=720000)/32768
        return out.numpy()[:len(x)]
    return call


def moss(args):
    report = json.loads((args.output/'comparison.json').read_text())
    call = moss_loader(args.moss_dither)
    timings = []
    for case in report['cases']:
        if case['suite'] != 'core': continue
        folder = args.output/case['folder']
        wet, sr = sf.read(folder/'input.wav'); target, _ = sf.read(folder/'reference.wav')
        t, c = time.perf_counter(), time.process_time()
        y = call(wet)
        elapsed, cpu = time.perf_counter()-t, time.process_time()-c
        name = 'MossFormer2-48K-15s'+('-stock-dither' if args.moss_dither else '')
        path = folder/(name+'.wav'); sf.write(path, y, sr, subtype='FLOAT')
        case['outputs'][name] = {**score(y, target, wet, sr), 'sha256': hashfile(path)}
        timings.append({'wall_seconds': elapsed, 'cpu_seconds': cpu, 'useful_audio_seconds': len(wet)/sr, 'network_window_seconds': 15})
        report['performance'][name] = {'note': 'Fixed 15s padded window, full frontend; first call excluded from median.', 'runs': timings,
            'cpu_seconds_per_audio_second': float(np.median([t['cpu_seconds']/t['useful_audio_seconds'] for t in timings[1:] or timings])),
            'cpu_seconds_per_15s_window_audio_second': float(np.median([t['cpu_seconds']/15 for t in timings[1:] or timings]))}
        save(report, args.output)
        print('moss', folder.name, elapsed, flush=True)


def reuse(args):
    import benchmark_reuse as reuse_bench
    reuse_bench.SCAN_THREADS = args.threads
    torch.set_num_threads(args.threads)
    report = json.loads((args.output/'comparison.json').read_text())
    mamba = reuse_bench.install_cpu_mamba()
    torch.manual_seed(42)
    report['reuse_scan_validation'] = reuse_bench.validate_scan(mamba)
    model, cfg = reuse_bench.load_model(args.reuse_model)
    realtime = args.reuse_model == 'Real-time_RE-USE'
    folder = reuse_bench.DATA/args.reuse_model
    spec = importlib.util.spec_from_file_location('reuse_author_stfts', folder/'models/stfts.py')
    frontend = importlib.util.module_from_spec(spec); spec.loader.exec_module(frontend)
    # Whole-file inference is an official quality reference. This is not the
    # overlapping 5s-chunk deployment profile, nor a qualified CPU VST backend.
    nfft = cfg['stft_cfg']['n_fft']*6
    hop = cfg['stft_cfg']['hop_size']*6
    compress = cfg['model_cfg']['compress_factor']
    selected = [c for c in report['cases'] if c['suite'] == 'core']
    if args.source:
        selected = [c for c in selected if c['source'].startswith(args.source)]
    for case in selected:
        folder = args.output/case['folder']
        wet, sr = sf.read(folder/'input.wav', dtype='float32'); target, _ = sf.read(folder/'reference.wav')
        t, c = time.perf_counter(), time.process_time()
        mag, pha, _ = frontend.mag_phase_stft(torch.from_numpy(wet)[None], nfft, hop, nfft, compress)
        amp, phase, _ = model(mag, pha, args.exit, 0) if realtime else model(mag, pha)
        zero_portion = (amp.relu().expm1() == 0).float().mean(dim=1)
        amp = amp.clone(); amp[:, :, (zero_portion > .5)[0]] = 0
        y = frontend.mag_phase_istft(amp, phase, nfft, hop, nfft, compress).numpy()[0]
        y = np.pad(y, (0, max(0, len(wet)-len(y))), constant_values=1e-8)[:len(wet)]
        wall, cpu = time.perf_counter()-t, time.process_time()-c
        name = args.reuse_model+(f'-exit{args.exit}' if realtime else '')
        path = folder/(name+'.wav'); sf.write(path, y, sr, subtype='FLOAT')
        case['outputs'][name] = {**score(y, target, wet, sr), 'sha256': hashfile(path),
            'performance': {'wall_seconds': wall, 'cpu_seconds': cpu, 'audio_seconds': len(wet)/sr, 'threads': args.threads}}
        report.setdefault('public_revisions', {})[name] = json.loads((reuse_bench.DATA/args.reuse_model/'metadata.json').read_text())['sha']
        save(report, args.output)
        print('reuse', name, folder.name, wall, cpu, flush=True)


def user(args):
    """Analyze the DAW exports without claiming an anechoic reference exists."""
    from scipy import signal
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from types import SimpleNamespace
    import benchmark_fastenhancer_checkpoints as fast

    dest = args.output/'user'
    dest.mkdir(exist_ok=True)
    names = {'DAW-Bypass': 'snippet_no_dereberb.flac', 'DAW-Acon': 'snippet_deverberate.flac',
             'DAW-Small-best': 'snippet_dereberb_small_best.flac',
             'DAW-Medium-best': 'snippet_dereberb_medium_best.flac'}
    waves = {}
    report = {'note': 'User DAW exports include identical post-slot EQ/compression/de-essing. Public auditions apply dereverb AFTER that processing and are not a controlled Acon comparison. No dry target, no STOI/SDR quality ranking.',
              'user_confirmed_aspiration_interval': [5.72, 5.80], 'files': {}}
    for label, filename in names.items():
        source = args.user_dir/filename
        shutil.copyfile(source, dest/filename)
        x, sr = sf.read(source)
        assert sr == 48000 and x.ndim == 1
        waves[label] = x
        report['files'][label] = {'file': filename, 'sha256': hashfile(source), 'pipeline': 'DAW full chain'}
    x = waves['DAW-Bypass']
    source = dest/'public-after-fx-input.wav'; sf.write(source, x, sr, subtype='FLOAT')
    for name, variant in VARIANTS.items():
        path = dest/('Public-after-FX-'+name+'.wav')
        subprocess.run([str(args.renderer), str(source), str(path), '257', '0', '1', str(variant),
                        '1', '0', '0', '1'], capture_output=True, text=True, check=True)
        waves['After-FX-'+name], _ = sf.read(path)
        report['files']['After-FX-'+name] = {'file': path.name, 'sha256': hashfile(path), 'pipeline': 'Post-chain audition, different processing order'}
        print('user native', name, flush=True)
    legacy = ROOT/'build/DeReverbRender-0.6'
    if legacy.exists():
        path = dest/'Public-after-FX-UVR-112.wav'
        subprocess.run([str(legacy), str(source), str(path), '257', '0', '1', '112',
                        '1', '0', '0', '4'], capture_output=True, text=True, check=True)
        waves['After-FX-UVR-112'], _ = sf.read(path)
        report['files']['After-FX-UVR-112'] = {'file': path.name, 'sha256': hashfile(path), 'pipeline': 'Post-chain audition, same UVR weights via legacy ORT renderer'}
    initial = ROOT/'validation-output/fastenhancer-checkpoints/fastenhancer_s_48khz_denoise_initial_epoch00500.onnx'
    if initial.exists():
        session = ort.InferenceSession(str(initial), fast.options(1), providers=['CPUExecutionProvider'])
        frontend = SimpleNamespace(stft=SimpleNamespace(window=torch.hann_window(1024), n_fft=1024, hop_size=512))
        y = fast.waveform(session, frontend, x, [np.zeros((1, 48, 48), dtype='f') for _ in range(3)])
        path = dest/'Author-initial-denoiser-after-FX.wav'; sf.write(path, y, sr, subtype='FLOAT')
        waves['After-FX-Author-denoiser-initial'] = y
        report['files']['After-FX-Author-denoiser-initial'] = {'file': path.name, 'sha256': hashfile(path), 'pipeline': 'Initialization diagnostic, NOT a dereverb competitor'}
    y = moss_loader()(x)
    path = dest/'Public-after-FX-MossFormer2.wav'; sf.write(path, y, sr, subtype='FLOAT')
    waves['After-FX-MossFormer2'] = y
    report['files']['After-FX-MossFormer2'] = {'file': path.name, 'sha256': hashfile(path), 'pipeline': 'Post-chain audition, fixed 15s window'}

    for label, y in waves.items():
        assert y.shape == x.shape
        row = report['files'][label]
        row['rms_change_db'] = float(20*np.log10(np.linalg.norm(y)/np.linalg.norm(x)))
        row['windows'] = {}
        for a, b in [(0.36, 0.40), (5.72, 5.76), (5.76, 5.80), (3.6, 3.7), (8.96, 9.0)]:
            sl = slice(round(a*sr), round(b*sr))
            row['windows'][f'{a:.2f}-{b:.2f}'] = float(10*np.log10(max(np.sum(y[sl]**2), 1e-20)/max(np.sum(x[sl]**2), 1e-20)))
        sl = slice(round(5.72*sr), round(5.80*sr))
        f, px = signal.welch(x[sl], sr, nperseg=1024)
        _, py = signal.welch(y[sl], sr, nperseg=1024)
        row['aspiration_band_energy_change_db'] = {}
        for low, high in [(50, 300), (300, 1500), (1500, 6000), (6000, 12000), (12000, 20000)]:
            sel = (f >= low) & (f < high)
            row['aspiration_band_energy_change_db'][f'{low}-{high}'] = float(10*np.log10(max(py[sel].sum(), 1e-30)/max(px[sel].sum(), 1e-30)))
    (dest/'analysis.json').write_text(json.dumps(report, indent=2)+'\n')

    colors = {'DAW-Bypass': '#333333', 'DAW-Acon': '#138a36', 'DAW-Small-best': '#dc4b37', 'DAW-Medium-best': '#245fba'}
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    for label, color in colors.items():
        y = waves[label]
        frame = 480
        n = len(y)//frame
        rms = np.sqrt(np.mean(y[:n*frame].reshape(n, frame)**2, axis=1))
        times = (np.arange(n)+.5)*frame/sr
        for ax in axes:
            ax.plot(times, 20*np.log10(np.maximum(rms, 1e-7)), label=label.replace('DAW-', ''), color=color, linewidth=1.2)
    for ax, limits in zip(axes, [(0, len(x)/sr), (5.58, 5.95), (3.45, 3.85)]):
        ax.set_xlim(*limits); ax.set_ylim(-90, -12); ax.grid(alpha=.25); ax.set_ylabel('10 ms RMS, dBFS')
    axes[0].set_title('User DAW renders: same post-effects chain; no dry reference')
    axes[0].legend(ncol=4, loc='lower right')
    axes[1].axvspan(5.72, 5.80, color='#e5b83b', alpha=.2)
    axes[1].set_title('User-confirmed aspiration: Small and Medium attenuate it')
    axes[2].set_title('Quiet interval: energy change alone does not prove reverb removal')
    axes[2].set_xlabel('Time, seconds')
    fig.savefig(dest/'daw-comparison.png', dpi=160)
    fig.savefig(dest/'daw-comparison.svg')
    plt.close(fig)
    print('user PASS', dest/'analysis.json', flush=True)


def finalize(args):
    report = json.loads((args.output/'comparison.json').read_text())
    # Optional phase snapshot permits merging separately measured adapters.
    snapshot = args.output/'moss-stock-phase.json'
    if snapshot.exists():
        old = json.loads(snapshot.read_text())
        by_key = {(c['suite'], c['source'], c['condition']): c for c in old['cases']}
        for c in report['cases']:
            source = by_key.get((c['suite'], c['source'], c['condition']))
            name = 'MossFormer2-48K-15s-stock-dither'
            if source and name in source['outputs']: c['outputs'][name] = source['outputs'][name]
    name = 'MossFormer2-48K-15s-stock-dither'
    measured = args.output/'moss-stock-controlled-performance.json'
    if measured.exists(): report['performance'][name] = json.loads(measured.read_text())
    for c in report['cases']:
        folder = args.output/c['folder']
        target, sr = sf.read(folder/'reference.wav'); wet, _ = sf.read(folder/'input.wav')
        assert hashfile(folder/'input.wav') == c['input_sha256']
        assert hashfile(folder/'reference.wav') == c['reference_sha256']
        end = np.flatnonzero(np.abs(target) > max(np.max(np.abs(target))*1e-3, 1e-8))[-1]+int(.08*sr)
        eligible = end < len(wet) and np.sum(wet[end:]**2) > max(1e-14, np.sum(wet**2)*1e-6)
        for key, v in c['outputs'].items():
            assert hashfile(folder/(key+'.wav')) == v['sha256']
            if not eligible:
                v.pop('tail_attenuation_db', None)
                v.pop('gain_compensated_tail_attenuation_db', None)
    report['tail_metric_note'] = 'Tail begins 80 ms after last target sample above -60 dB relative peak. Exclude tail energy below -60 dB relative full input energy; do not score numerical FFT residuals as reverberation.'
    report['moss_frontend_note'] = 'Primary result uses stock Kaldi dither=1.0 with seed=0. Dither=0 is a separate export-adapter diagnostic. Static 15s export requires padding; this is not author dynamic short-utterance inference.'
    report['user_comparison'] = json.loads((args.output/'user/analysis.json').read_text())
    report['user_level_probe'] = json.loads((args.output/'user/level-probe.json').read_text())
    report['public_model_files'] = {p.name: hashfile(p) for p in [
        ROOT/'Models/dpdfnet2_48khz_hr.onnx', ROOT/'Models/dpdfnet8_48khz_hr.onnx',
        ROOT/'Models/uvr_dereverb_44100_wave.onnx', ROOT/'Dependencies/mossformer-evaluation/mossformer2_se_48k.onnx']}
    report['conclusions'] = {
        'confirmed_user_failure': 'At 5.76–5.80s the user identifies intended aspiration: DAW Small -9.36dB, Medium -5.93dB, Acon -0.78dB relative bypass after the same post-effects. Medium improves preservation versus Small but neither matches Acon there.',
        'quality_cost': 'Medium costs 3.72x Small in the clean one-thread native throughput test. It improves synthetic dereverb and the real aspiration relative to Small. Scores remain incomplete predictors of audible preservation.',
        'public_reference': 'RE-USE-laughter and Real-time RE-USE exit12 improve the one-speaker diagnostic, but the tested CPU research implementations are not qualified plugin backends. No GPU measurement.',
        'cause_not_proven': 'Exact pre-slot input and training implementation for the four current checkpoints are unavailable. Post-FX reprocessing and whole-clip input-gain sweeps do not reproduce the original aspiration loss; no definitive model-versus-runtime diagnosis.',
        'next_steps': ['Reproduce the exact pre-slot signal and pre-roll through direct inference versus loaded plugin before changing training.',
                       'Audit pair targets/alignment/normalization and local loss contributions; adding non-verbal samples alone has already only partly helped.',
                       'Use preservation constraints on annotated aspiration/breaths/cries/grunts/laughs and separately score reverb removal; include quiet sounds inside loud phrases.',
                       'Evaluate a Small-sized student with actual 50–150ms future context and a validated public quality teacher, rather than just more Medium parameters.',
                       'Benchmark 2/4/8-frame sequence inference with carried state to reduce dispatch cost; verify sample agreement and added latency. Gains unknown.']}
    report['official_acon_description'] = {'url': 'https://acondigital.com/products/deverberate/',
        'accessed': '2026-10-26', 'statement': 'Official page describes deep-learning dialogue dereverberation and a separate statistical early-reflections filter. Architecture, training recipe and runtime cost are not disclosed.'}
    save(report, args.output)
    destination = ROOT/'validation/public-model-comparison-2026-10-26.json'
    shutil.copyfile(args.output/'comparison.json', destination)
    print('Verified and saved', destination, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['native', 'moss', 'reuse', 'user', 'finalize'])
    p.add_argument('--output', type=Path, default=ROOT/'validation-output/public-comparison-2026-10-26')
    p.add_argument('--renderer', type=Path, default=ROOT/'build/macos-release-arm64/DeReverbRender')
    p.add_argument('--extended', action='store_true')
    p.add_argument('--reuse-model', default='NVIDIA-NemotronLabs-RE-USE')
    p.add_argument('--exit', type=int, default=12)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--moss-dither', type=float, default=1.0, help='Stock Kaldi dither is 1.0; 0 reproduces the export manifest adapter')
    p.add_argument('--source', help='Optional source filename prefix for explicitly labeled limited coverage')
    p.add_argument('--user-dir', type=Path, default=Path.home()/'Downloads')
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    ort.disable_telemetry_events()
    with torch.inference_mode():
        {'native': native, 'moss': moss, 'reuse': reuse, 'user': user, 'finalize': finalize}[args.phase](args)


if __name__ == '__main__':
    main()
