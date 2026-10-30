#!/usr/bin/env python3
"""Additional diagnostics for the harmonic-decay experiment, no new fitting.

Exports one explicitly strong preset already present in the validation grid,
compares detector events on the highlighted clean references, and plots matched
band envelopes. Strong preset is diagnostic, not a selected/approved setting.
"""
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import soundfile as sf

import experiment_harmonic_decay as experiment
import experiment_room_postfilters as core
import harmonic_decay as harmonic
import wpe_streaming as framing


def envelope_svg(path,ident,d):
    fft=int(d['fft']);baseline=d['baseline_spectrum'];target=d['target_spectrum'];output=d['output_spectrum']
    frequency=np.arange(baseline.shape[1])*48000/fft
    # Correct frame-centre time for the trailing-window STFT.
    times=(np.arange(len(baseline))*512+512-fft/2)/48000
    duration=max(times[-1],.1)
    w,h=1100,650;left,right=65,1070
    elements=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
              '<rect width="100%" height="100%" fill="#101820"/>',
              f'<text x="20" y="26" fill="white" font-size="18">{ident}: matched band envelopes / strong diagnostic</text>',
              '<text x="20" y="49" fill="#a5b9c8" font-size="13">Blue: clean reference; orange: model baseline; green: harmonic-strong. Same analysis and levels.</text>']
    for panel,(lo,hi) in enumerate([(75,150),(700,1000)]):
        top=90+panel*265;bottom=top+205
        mask=(frequency>=lo)&(frequency<hi)
        powers=[np.sum(abs(z[:,mask])**2,axis=1) for z in (target,baseline,output)]
        reference=max(float(powers[0].max()),1e-20)
        elements.append(f'<text x="{left}" y="{top-14}" fill="white" font-size="15">{lo}–{hi} Hz / dB relative to clean band peak</text>')
        for level in [-60,-40,-20,0]:
            y=bottom-(level+65)/70*(bottom-top)
            elements.append(f'<path d="M {left} {y:.2f} H {right}" stroke="#33404a"/><text x="15" y="{y+4:.2f}" fill="#a5b9c8" font-size="12">{level}</text>')
        for at in np.arange(0,duration+.001,.5):
            x=left+(right-left)*at/duration
            elements.append(f'<path d="M {x:.2f} {top} V {bottom}" stroke="#24333f"/><text x="{x-8:.2f}" y="{bottom+19}" fill="#a5b9c8" font-size="12">{at:.1f}</text>')
        for power,color in zip(powers,['#7aaeff','#ffad4f','#6be6aa']):
            points=[]
            for t,p in zip(times,power):
                if t<0:continue
                level=np.clip(10*np.log10(max(p,1e-20)/reference),-65,5)
                x=left+(right-left)*t/duration;y=bottom-(level+65)/70*(bottom-top)
                points.append(f'{x:.2f},{y:.2f}')
            elements.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.4"/>')
    elements+=['<text x="65" y="631" fill="#a5b9c8" font-size="12">Time in the exported WAV, including its existing 250 ms prefix. Analysis window smooths all curves equally.</text>','</svg>']
    path.write_text('\n'.join(elements))


def main():
    root=Path(__file__).resolve().parents[2]
    out=root/'DeReverb/validation-output/harmonic-decay-20261027'
    source=root/'DeReverb/validation-output/room-postfilter-20261028'
    contract=json.loads((out/'contract.json').read_text())
    assert core.digest(harmonic.__file__)==contract['detector_sha256']
    selection=json.loads((out/'selection-validation-only.json').read_text())
    strong=dict(fft=3072,lag=6,common_db=3.,margin_db=3.,strength=1.,max_cut_db=6.)
    trials=[json.loads(x) for x in (out/'search.jsonl').read_text().splitlines()]
    validation=next(r for r in trials if r['params']==strong)
    core.save(out/'strong-diagnostic-config.json',dict(params=strong,validation=validation,
        rule='explicit strong preset already present in original validation grid; not optimized on test',script_sha256=core.digest(__file__)))
    shutil.copyfile(__file__,out/'diagnostic-export-script.py')
    rows=[r for r in json.loads((source/'cases.json').read_text()) if r['source']['split']=='test']
    cases=[];values=[];baseline_metrics=[];timing={};reference_checks={}
    for i,row in enumerate(rows):
        ident=row['id'];wet,target,nv,_=core.prepare(row['source'],4.)
        baseline=np.load(source/'cache'/f'{ident}.npz')['baseline']
        case=dict(id=ident,group=row['source']['experiment_group'],dry=bool(row['source'].get('identity')),target=target,baseline=baseline,nv=nv)
        experiment.scoring_features(case)
        y,stats=harmonic.render(baseline,**strong);timing[ident]=stats
        values.append(experiment.metrics(case,y));baseline_metrics.append(experiment.metrics(case,baseline));cases.append(case)
        sf.write(out/'audio'/f'{ident}-harmonic-strong.wav',y,48000,subtype='FLOAT')
        alias=out/'audio'/f'{ident}-harmonic-conservative.wav'
        if not alias.exists():os.link(out/'audio'/f'{ident}-harmonic-safe.wav',alias)
        if ident in ('test-close-v4-063','test-close-v4-067'):
            pp={k:v for k,v in strong.items() if k!='fft'}
            f=experiment.feature(case,strong['fft'],out);z,diag=harmonic.filtered(f,pp)
            ft=harmonic.features(target,strong['fft']);zt,dt=harmonic.filtered(ft,pp)
            weak=np.load(out/'diagnostics'/f'{ident}-harmonic-safe.npz')
            weakpp={k:v for k,v in selection['harmonic-safe']['params'].items() if k!='fft'}
            _,dweak_target=harmonic.filtered(ft,weakpp)
            reference_checks[ident]=dict(median_tracked_f0_hz=float(np.median(f['f0'][f['f0']>0])),
                conservative_baseline_outlier_frames=int(np.sum(weak['diagnostics'][:,1]>0)),
                conservative_clean_outlier_frames=int(np.sum(dweak_target[:,1]>0)),
                conservative_simultaneous_outlier_frames=int(np.sum((weak['diagnostics'][:,1]>0)&(dweak_target[:,1]>0))),
                strong_baseline_outlier_frames=int(np.sum(diag[:,1]>0)),strong_clean_outlier_frames=int(np.sum(dt[:,1]>0)),
                strong_simultaneous_outlier_frames=int(np.sum((diag[:,1]>0)&(dt[:,1]>0))))
            data=dict(fft=strong['fft'],baseline_spectrum=f['spectra'],target_spectrum=ft['spectra'],output_spectrum=z,f0=f['f0'],diagnostics=diag)
            np.savez(out/'diagnostics'/f'{ident}-harmonic-strong.npz',**data)
            envelope_svg(out/'diagnostics'/f'{ident}-band-envelopes.svg',ident,data)
            sf.write(out/'audio'/f'{ident}-harmonic-removed.wav',baseline-y,48000,subtype='FLOAT')
        if i%16==0:print(json.dumps(dict(event='strong-diagnostic',done=i+1,total=len(rows))),flush=True)
    result=dict(params=strong,assessment=experiment.assess(cases,values,baseline_metrics),absolute=core.summarize(cases,values))
    core.save(out/'strong-summary.json',result);core.save(out/'strong-timing.json',timing)
    core.save(out/'highlighted-reference-checks.json',reference_checks)
    core.save(out/'strong-examples.json',[dict(id=c['id'],baseline=b,metrics=v) for c,b,v in zip(cases,baseline_metrics,values)])
    guide=['# Harmonic-decay listening examples','','No preservation-passing preset was found. `harmonic-conservative` is the least damaging validation choice, not a safe preset. The older `harmonic-safe` and `harmonic-wet` filenames contain that SAME rejected diagnostic output. `harmonic-strong` is an explicitly stronger, rejected preset from the original validation grid. All outputs retain the common gain; nothing is independently normalized.','']
    for ident in ['test-close-v4-063','test-close-v4-067','test-dry-vctk-092','test-dry-jvnv-108']:
        guide+=['## '+ident,'']
        for suffix in ['target','input','baseline','residual','harmonic-conservative','harmonic-strong']:
            guide.append(f'- [{suffix}](audio/{ident}-{suffix}.wav)')
        if ident in reference_checks:
            guide.append(f'- [What the strong detector removed, unboosted](audio/{ident}-harmonic-removed.wav)')
            guide.append(f'- [Matched clean/baseline/processed band envelopes](diagnostics/{ident}-band-envelopes.svg)')
        guide.append('')
    (out/'LISTENING.md').write_text('\n'.join(guide))
    print(json.dumps(dict(event='complete',score=result['assessment']['score'],eligible=result['assessment']['eligible'])))


if __name__=='__main__':main()
