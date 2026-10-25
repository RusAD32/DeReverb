#!/usr/bin/env python3
"""Evaluate full-cycle weights on the exact retained refinement fixtures."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf
import torch

import benchmark_fastenhancer_checkpoints as bench
import compare_fastenhancer_audio as quality
from check_fastenhancer_refinement import score, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixtures', type=Path, default=bench.ROOT/'validation-output/fastenhancer-refinement-2026-10-24')
    p.add_argument('--output', type=Path, default=bench.ROOT/'validation-output/fastenhancer-full-2026-10-25')
    p.add_argument('--config', type=Path, default=bench.WORK/'initial/config.yaml')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    exports = args.output/'exports'
    models = quality.load_fast(args.config, exports)
    previous = json.loads((args.fixtures/'quality-comparison.json').read_text())
    report = {k: copy.deepcopy(previous[k]) for k in ['note', 'license', 'sources', 'core_sources']}
    report.update(core=[], extended=[], new_checkpoint_metadata=[],
                  preliminary_checkpoint_metadata=previous['new_checkpoint_metadata'],
                  fixture_report_sha256=hashlib.sha256((args.fixtures/'quality-comparison.json').read_bytes()).hexdigest(),
                  labels={'New-best': 'Full-cycle best', 'New-latest': 'Full-cycle latest',
                          'Preliminary-best': 'Step 13000', 'Preliminary-latest': 'Step 15000'},
                  deployment_benchmark=json.loads((exports/'benchmark.json').read_text()))
    for item in report['deployment_benchmark']['models']:
        checkpoint = bench.load_checkpoint(bench.ROOT/item['checkpoint_copy'])
        hashes = set(checkpoint['contract']['audio_file_sha256'].values())
        assert all(s['sha256'] not in hashes for s in report['sources']+report['core_sources'])
        report['new_checkpoint_metadata'].append({
            'file': item['checkpoint'], 'sha256': item['checkpoint_sha256'],
            'step': checkpoint['step'], 'microsteps': checkpoint['microsteps'],
            'best_loss': checkpoint['best'], 'amp_overflows': checkpoint['amp_overflows'],
            'finite_weights': all(torch.isfinite(v).all().item() for v in checkpoint['model'].values()),
            'contract': {k: v for k, v in checkpoint['contract'].items() if k != 'audio_file_sha256'}})
    for section in ['core', 'extended']:
        for case in previous[section]:
            name = Path(case['source']).stem+'-'+case['condition']
            source = args.fixtures/section/name
            dest = args.output/section/name
            dest.mkdir(parents=True, exist_ok=True)
            target, sr = sf.read(source/'reference.wav', dtype='float32')
            wet, wet_sr = sf.read(source/'input.wav', dtype='float32')
            assert sr == wet_sr == 48000 and wet.shape == target.shape
            for filename in ['reference.wav', 'input.wav']:
                shutil.copyfile(source/filename, dest/filename)
            row = {k: copy.deepcopy(case[k]) for k in ['source', 'condition', 'input']}
            row['outputs'] = {}
            for old_name, values in case['outputs'].items():
                tag = old_name.replace('New-', 'Preliminary-')
                row['outputs'][tag] = copy.deepcopy(values)
                if (source/(old_name+'.wav')).exists():
                    shutil.copyfile(source/(old_name+'.wav'), dest/(tag+'.wav'))
            for old_name, (session, model, states) in models.items():
                tag = old_name.replace('Fast-', 'New-')
                y = bench.waveform(session, model, wet, states)
                assert y.shape == target.shape and np.isfinite(y).all()
                sf.write(dest/(tag+'.wav'), y, sr, subtype='FLOAT')
                row['outputs'][tag] = score(y, target, section == 'core')
            report[section].append(row)
            print(section, name, {k: round(v['si_sdr_db'], 2) for k, v in row['outputs'].items() if k.startswith('New-')}, flush=True)
        report[section+'_summary'] = summarize(report[section])
    (args.output/'quality-comparison.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
