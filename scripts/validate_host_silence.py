#!/usr/bin/env python3
"""Exercise missing host callbacks after the declared tail; score actual content."""
import json
from pathlib import Path
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from compare_fastenhancer_audio import metrics
from score_fastenhancer_refinement import measures

ROOT = Path(__file__).resolve().parents[1]


def summarize(report):
    pairs = {(r['case'], r['sample_rate'], r['model_selection'], r['silence_mode']): r
             for r in report['rows'] if not r['host_suspend']}
    diffs = []
    for r in report['rows']:
        if r['host_suspend'] and 'quality' in r:
            old = pairs[(r['case'], r['sample_rate'], r['model_selection'], r['silence_mode'])]
            diffs.append({k: r['quality'][k]-old['quality'][k] for k in ['stoi', 'si_sdr_db']})
    report['summary'] = {'native_renders': len(report['rows']),
        'quality_pairs': len(diffs),
        'stoi_delta_range': [min(r['stoi'] for r in diffs), max(r['stoi'] for r in diffs)],
        'si_sdr_delta_db_range': [min(r['si_sdr_db'] for r in diffs), max(r['si_sdr_db'] for r in diffs)],
        'default_mode_aspiration_db': [
            {'sample_rate': r['sample_rate'], 'model_selection': r['model_selection'], 'gain_db': r['aspiration_gain_db'][0]}
            for r in report['rows'] if r['host_suspend'] and r['silence_mode'] == 2 and 'aspiration_gain_db' in r],
        'limitations': ['Simulated callback omission, not actual REAPER on Linux.',
            'The complete pipeline freezes when callbacks are omitted; its analysis phase may differ from continuously clocked processing.',
            'Explicit host resets/reinitialization intentionally reset state.',
            'Forward seeks after drained silence are indistinguishable from auto-bypass without an explicit reset.']}


def validate_paced(report, out, executable):
    report['paced'] = []
    source = out/'user-extended-48000-input.wav'
    for selection in [0, 2]:
        dest = out/f'user-paced-model{selection}.wav'
        run = subprocess.run([str(executable), '--render-input', str(source), str(dest), str(selection),
            '257', '1', '0', '2', '1'], capture_output=True, text=True, check=True)
        stats = json.loads(run.stdout)
        assert 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
        assert stats['host_skipped_samples'] > 48000
        y, _ = sf.read(dest)
        expected, _ = sf.read(out/f'user-extended-48000-model{selection}-silence2-host1.wav')
        error = float(np.max(np.abs(y-expected)))
        assert error < 2e-6
        report['paced'].append({'model_selection': selection, 'peak_error_vs_offline': error, 'processor': stats})
        print('paced', selection, error, flush=True)


def main():
    out = ROOT/'validation-output/host-silence-2026-10-26'; out.mkdir(exist_ok=True)
    base = ROOT/'validation-output/exact-input-2026-10-26'
    x, sr = sf.read(base/'tail-freeze/user-extended-input.wav', dtype='float32')
    cases = [('user-extended', x, None, [(5.76+94*2560/sr, 5.80+94*2560/sr)], [48000, 44100])]
    prefix, _ = sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav', dtype='float32')
    ext = ROOT/'validation-output/fastenhancer-refinement-2026-10-24/extended'
    for case, folder in [('whisper', 'p012_rainbow_05_whisper-dry'), ('early', 'p020_freeform_speech_01-early')]:
        audio, _ = sf.read(ext/folder/'input.wav', dtype='float32')
        clean, _ = sf.read(ext/folder/'reference.wav', dtype='float32')
        gap = 5*sr+137  # Intentionally not aligned to model hops or callback size.
        start = len(prefix)+gap
        cases.append((case, np.r_[prefix, np.zeros(gap, dtype='f'), audio], (start, clean), None, [48000]))
    report = {'note': 'Native 0.8.2. Simulated host omits callbacks only after reported tail, exact-zero input and zero output. Skipped duration can change transform phase; clean targets and annotated aspiration assess quality separately from waveform equality. Not an actual REAPER integration test.', 'rows': []}
    executable = ROOT/'build/macos-release-arm64/DeReverbProcessorTests'
    for case, source48, target, intervals, rates in cases:
        for rate in rates:
            source = source48 if rate == sr else resample_poly(source48, 147, 160).astype('f')
            path = out/f'{case}-{rate}-input.wav'; sf.write(path, source, rate, subtype='FLOAT')
            for selection in range(4):
                for silence in [1, 2]:
                    previous = None
                    for suspend in [0, 1]:
                        dest = out/f'{case}-{rate}-model{selection}-silence{silence}-host{suspend}.wav'
                        run = subprocess.run([str(executable), '--render-input', str(path), str(dest), str(selection), '257', '0', '0', str(silence), str(suspend)], capture_output=True, text=True, check=True)
                        stats = json.loads(run.stdout); y, _ = sf.read(dest)
                        assert np.isfinite(y).all() and len(y) == len(source)
                        assert stats['reported_tail_seconds'] > 2+stats['latency_samples']/rate
                        assert 'Late hops 0' in stats['status'] and 'Dropped 0' in stats['status']
                        assert (stats['host_skipped_samples'] > rate) if suspend else stats['host_skipped_samples'] == 0
                        row = {'case': case, 'sample_rate': rate, 'model_selection': selection, 'silence_mode': silence, 'host_suspend': bool(suspend), 'processor': stats}
                        if intervals:
                            row['aspiration_gain_db'] = []
                            for a, b in intervals:
                                sl = slice(round(a*rate), round(b*rate))
                                row['aspiration_gain_db'].append(float(10*np.log10(max(np.sum(y[sl]**2), 1e-20)/np.sum(source[sl].astype('d')**2))))
                        if target:
                            start, clean = target
                            row['quality'] = {**metrics(y[start:], clean), **measures(y[start:], clean, rate)}
                        if previous is not None:
                            row['peak_change_vs_callbacks'] = float(np.max(np.abs(y-previous)))
                        previous = y
                        report['rows'].append(row)
                        print(case,rate,selection,silence,suspend, row.get('aspiration_gain_db', row.get('quality',{}).get('stoi')), flush=True)
                        (out/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    validate_paced(report, out, executable)
    summarize(report)
    dest = ROOT/'validation/host-silence-0.8.2-macos-arm64.json'; dest.write_text(json.dumps(report, indent=2)+'\n')
    print('PASS',dest)


if __name__ == '__main__': main()
