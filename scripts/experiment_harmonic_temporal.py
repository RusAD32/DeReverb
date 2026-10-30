#!/usr/bin/env python3
"""Compare score smoothing, bounded holds and rebound-aware harmonic detection.

Detector calibration only; no neural training or VST changes. Development uses
the two user examples and clean validation controls. Remaining clips are scored
after settings lock. Exact source snapshots and causal-stream checks accompany
the output. The added preview gain is diagnostic, not quality optimized.
"""
import itertools,json,shutil,time
from pathlib import Path
import numpy as np
import soundfile as sf

import harmonic_temporal as temporal
import harmonic_trails as trails
import harmonic_decay as harmonic
import refine_harmonic_detector as previous
import experiment_room_postfilters as core
import wpe_streaming as framing


def grid():
    return [dict(threshold=3.,dip_db=d,return_db=r,body_down_db=b,hold_ms=h,tone_ratio=p)
            for d,r,b,h,p in itertools.product((25.,35.),(4.,8.,12.),(18.,24.),(20.,40.,80.),(4.,10.))]


def metrics(feature,old,new,threshold):
    power=abs(feature['spectra'])**2;total=max(float(power.sum()),1e-20)
    before=old>=threshold;after=new>=threshold;added=after&~before
    active=power.sum(1)>power.sum(1).max()*1e-6
    go=10**(-np.minimum(1.5,.25*np.maximum(old-threshold,0))/20)
    gn=10**(-np.minimum(1.5,.25*np.maximum(new-threshold,0))/20)
    return dict(added_flagged_energy_fraction=float(power[added].sum()/total),
                added_active_frame_fraction=float(np.mean((after.any(1)&~before.any(1))[active])) if active.any() else 0.,
                extra_removed_preview_energy_fraction=float(np.sum(power*(go-gn)**2)/total),
                previous_flagged_energy_fraction=float(power[before].sum()/total),
                new_flagged_energy_fraction=float(power[after].sum()/total))


def coverage(feature,scores,start,end,low,high,threshold):
    times=(np.arange(len(scores))*512-1024)/48000;freq=np.arange(scores.shape[1])*48000/3072
    tm=(times>=start)&(times<end);fm=(freq>=low)&(freq<=high)
    detected=scores[tm][:,fm].max(1)>=threshold
    power=np.sum(abs(feature['spectra'][tm][:,fm])**2,axis=1)
    return dict(frame_fraction=float(detected.mean()),energy_weighted_fraction=float(power[detected].sum()/max(power.sum(),1e-20)),
                detected_centers=times[np.where(tm)[0][detected]].tolist(),frames=int(tm.sum()))


def main():
    root=Path(__file__).resolve().parents[2]
    source=root/'DeReverb/validation-output/harmonic-detector-refinement-20261027'
    initial=root/'DeReverb/validation-output/harmonic-decay-20261027'
    out=root/'DeReverb/validation-output/harmonic-temporal-refinement-20261027'
    out.mkdir(parents=True,exist_ok=True)
    for d in ('cache','audio','plots'):(out/d).mkdir(exist_ok=True)
    old_contract=json.loads((source/'contract.json').read_text())
    assert core.digest(trails.__file__)==old_contract['detector_sha256']
    base=json.loads((source/'selection-development-only.json').read_text())['selected']['params']
    labels={'063':dict(id='test-close-v4-063',start=2.49,end=2.58,low=80.,high=125.),
            '067-upper':dict(id='test-close-v4-067',start=1.27,end=1.38,low=900.,high=1020.),
            '067-return':dict(id='test-close-v4-067',start=1.315,end=1.38,low=700.,high=800.)}
    # The 750-Hz post-dip window is a derived development probe, not a new user
    # annotation: the user provided the overall 1.27--1.38 s interval.
    contract=dict(script_sha256=core.digest(__file__),temporal_sha256=core.digest(temporal.__file__),
                  base_sha256=core.digest(trails.__file__),features_sha256=core.digest(harmonic.__file__),
                  original_contract_sha256=core.digest(source/'contract.json'),base_params=base,grid=grid(),
                  labels=labels,derived_window_note='067-return starts after the observed dip; exact user window remains 1.27--1.38 s',
                  clean_calibration_ids=old_contract['clean_calibration_ids'],
                  added_clean_energy_guard=.0005,extra_preview_energy_guard=1e-5,
                  neural_training=False,whole_clip_fitting=False)
    if (out/'contract.json').exists():assert json.loads((out/'contract.json').read_text())==contract,'Use a fresh output directory'
    core.save(out/'contract.json',contract)
    for file,name in ((__file__,'experiment-script.py'),(temporal.__file__,'temporal-implementation.py'),(trails.__file__,'previous-detector.py')):shutil.copyfile(file,out/name)
    def load(ident,kind='baseline'):
        path=initial/'cache'/f'{ident}-f3072.npz' if kind=='baseline' else source/'cache'/f'{ident}-target.npz'
        with np.load(path) as data:return {k:data[k] for k in data.files}
    def ctx(ident,kind,f):
        path=out/'cache'/f'{ident}-{kind}-context.npz'
        if path.exists():
            with np.load(path) as data:return {k:data[k] for k in data.files}
        c=temporal.context(f,base);np.savez(path,**c);return c
    dev={i:load(i) for i in previous.REGIONS};contexts={i:ctx(i,'baseline',f) for i,f in dev.items()}
    controls={i:load(i,'target') for i in old_contract['clean_calibration_ids']}
    clean_context={i:ctx(i,'target',f) for i,f in controls.items()}
    # Strict control must reproduce the preceding experiment bit-for-bit.
    for ident,c in contexts.items():
        with np.load(source/'cache'/f'{ident}-selected.npz') as data:assert np.array_equal(c['strict'],data['score'])
    trials=[];started=time.monotonic()
    with (out/'search.jsonl').open('w') as stream:
        for i,params in enumerate(grid()):
            outputs={ident:temporal.process(f,contexts[ident],params) for ident,f in dev.items()}
            cv={name:coverage(dev[label['id']],outputs[label['id']]['combined'],**{k:v for k,v in label.items() if k!='id'},threshold=3.) for name,label in labels.items()}
            clean=[]
            for ident,f in controls.items():
                r=temporal.process(f,clean_context[ident],params)
                clean.append(metrics(f,r['strict'],r['combined'],3.))
            aggregate={k:float(np.mean([v[k] for v in clean])) for k in clean[0]}
            preserves=(cv['063']['frame_fraction']>=.9 and cv['067-upper']['frame_fraction']>=.8)
            recovers=(cv['067-return']['energy_weighted_fraction']>=.8 and cv['067-return']['frame_fraction']>=.5)
            guard=(aggregate['added_flagged_energy_fraction']<=.0005 and aggregate['extra_removed_preview_energy_fraction']<=1e-5)
            cost=aggregate['added_flagged_energy_fraction']+.02*aggregate['added_active_frame_fraction']+aggregate['extra_removed_preview_energy_fraction']
            r=dict(params=params,coverage=cv,clean=aggregate,preserves=preserves,recovers=recovers,clean_guard=guard,cost=cost)
            trials.append(r);stream.write(json.dumps(r)+'\n');stream.flush()
            if i%12==0:print(json.dumps(dict(event='search',candidate=i+1,total=len(grid()),recovers=recovers,clean_guard=guard,seconds=time.monotonic()-started)),flush=True)
    useful=[r for r in trials if r['preserves'] and r['recovers']]
    guarded=[r for r in useful if r['clean_guard']]
    chosen=min(guarded or useful or trials,key=lambda r:r['cost'])
    selection=dict(selected=chosen,useful_candidates=len(useful),guarded_candidates=len(guarded),candidates=len(trials))
    core.save(out/'selection-development-only.json',selection);params=chosen['params']
    # Further test clips are never consulted for parameter selection.
    separate=json.loads((source/'separate-clips.json').read_text());holdout=[]
    for i,row in enumerate(separate):
        ident=row['id'];f=load(ident,'target');c=ctx(ident,'target',f);r=temporal.process(f,c,params)
        holdout.append(dict(id=ident,group=row['group'],**metrics(f,r['strict'],r['combined'],3.)))
        if i%24==0:print(json.dumps(dict(event='separate-clean',done=i+1,total=len(separate))),flush=True)
    core.save(out/'separate-clean.json',holdout)
    result=dict(selection=selection,development={},checks={},separate_clean={k:float(np.mean([v[k] for v in holdout])) for k in holdout[0] if k not in ('id','group')})
    for ident,f in dev.items():
        replay=temporal.process(f,contexts[ident],params)
        audio,rate=sf.read(source/'audio'/f'{ident}-baseline.wav',dtype='float64');assert rate==48000
        feed=np.pad(audio,(0,3072));live=temporal.Stream(base,**params);records=[]
        for at in range(0,len(feed),257):records.extend(live.process_block(feed[at:at+257]))
        actual=np.asarray([r['combined'] for r in records])[:len(f['f0'])]
        np.testing.assert_allclose(actual,replay['combined'],rtol=0,atol=2e-5)
        other=temporal.Stream(base,**params);other_records=[]
        for at in range(0,len(feed),4097):other_records.extend(other.process_block(feed[at:at+4097]))
        assert np.array_equal(actual,np.asarray([r['combined'] for r in other_records])[:len(actual)])
        changed=audio.copy();changed[48000:]*=.1;future=harmonic.features(changed,3072)
        state=temporal.Temporal(base,**params);fr=state.process_frames(future['spectra'],future['f0'],future['confidence'])
        available=(np.arange(len(actual))+1)*512<=48000
        assert np.array_equal(actual[available],fr['combined'][available])
        clean=load(ident,'target');clean_result=temporal.process(clean,ctx(ident,'target',clean),params)
        for mode in ('strict','ema','hold','combined'):
            score=replay[mode];gain=10**(-np.minimum(1.5,.25*np.maximum(score-3.,0.))/20)
            y=framing.synthesise(f['spectra']*gain,len(audio),3072)
            removed=framing.synthesise(f['spectra']*(1-gain),len(audio),3072)
            sf.write(out/'audio'/f'{ident}-{mode}-preview.wav',y,48000,subtype='FLOAT')
            sf.write(out/'audio'/f'{ident}-{mode}-removed.wav',removed,48000,subtype='FLOAT')
        old_gain=10**(-np.minimum(1.5,.25*np.maximum(replay['strict']-3.,0.))/20)
        new_gain=10**(-np.minimum(1.5,.25*np.maximum(replay['combined']-3.,0.))/20)
        extra=framing.synthesise(f['spectra']*(old_gain-new_gain),len(audio),3072)
        sf.write(out/'audio'/f'{ident}-extra-removed.wav',extra,48000,subtype='FLOAT')
        for suffix in ('baseline','target','input'):shutil.copyfile(source/'audio'/f'{ident}-{suffix}.wav',out/'audio'/f'{ident}-{suffix}.wav')
        previous.plot(out/'plots'/f'{ident}-temporal.svg',ident,
            {'Previous detector':f['spectra'],'Hold only':f['spectra'],'Rebound + hold':f['spectra'],'Clean source + rebound detector':clean['spectra']},
            {'Previous detector':replay['strict'],'Hold only':replay['hold'],'Rebound + hold':replay['combined'],'Clean source + rebound detector':clean_result['combined']},3.,previous.REGIONS[ident])
        specific={}
        for name,label in labels.items():
            if label['id']!=ident:continue
            kw={k:v for k,v in label.items() if k!='id'}
            specific[name]={mode:coverage(f,replay[mode],**kw,threshold=3.) for mode in ('strict','ema','hold','combined')}
            specific[name]['clean_combined']=coverage(clean,clean_result['combined'],**kw,threshold=3.)
        result['development'][ident]=dict(regions=specific,added_clean=metrics(clean,clean_result['strict'],clean_result['combined'],3.),
            hop_p99_ms=float(np.percentile([r['seconds']*1000 for r in records],99)))
        result['checks'][ident]=dict(replay_max_error=float(np.max(abs(actual-replay['combined']))),block_partition_exact=True,future_prefix_exact=True)
        np.savez(out/'cache'/f'{ident}-selected.npz',**replay,clean_combined=clean_result['combined'])
    result['seconds']=time.monotonic()-started;core.save(out/'summary.json',result)
    lines=['# Harmonic detector: smoothing, holds and rebounds','','This is a detector experiment with diagnostic gain only. Neural weights and the VST remain unchanged. All processing is causal and stateful; no future clip statistics or whole-clip fitting.','',
           '## Why smoothing alone is insufficient','','The preceding ~750 Hz detector score stays below its threshold even before the discontinuity. A convex temporal smoother cannot make that frequency cross threshold. A new cue is therefore needed, rather than only prolonging an existing positive detection.','',
           'The new cue requires a frequency previously excited during reliable voicing, a deep dip, a tonal return above that minimum, and a broader harmonic body that remains substantially down. It does not require the returning component to continue falling. New voiced excitation and broad onsets reset the added memory. A bounded hold bridges a short dropout; an audibility floor stops painting absent energy.','',
           '## Selection','','Two user clips are development examples. The additional 750 Hz post-dip probe uses 1.315–1.38 s, derived from the observed return inside the user-supplied 1.27–1.38 s interval. Twelve clean validation examples constrain added activation and preview changes. Parameters were locked before inspecting the 94 other clean source controls. These are reused benchmark clips, not a new unseen-room study.','',
           'Selected: `'+json.dumps(params)+'`','',
           'The nominal hold is rounded to whole 512-sample hops. It retains past detector state and adds no new lookahead or playback buffering. The prior 3072-point wrapper/FFT topology remains unchanged.','',
           '| Development probe | Previous | EMA only | Hold only | Rebound + hold | Same clean region |','|---|---:|---:|---:|---:|---:|']
    for ident,data in result['development'].items():
        for name,r in data['regions'].items():lines.append(f"| {name} | {r['strict']['frame_fraction']:.0%} | {r['ema']['frame_fraction']:.0%} | {r['hold']['frame_fraction']:.0%} | {r['combined']['frame_fraction']:.0%} | {r['clean_combined']['frame_fraction']:.0%} |")
    lines+=['','Coverage counts analysis-frame centres with any detection inside the indicated band, not sample-level accuracy. The 750 Hz return occupies only part of the original selection, so its energy-weighted coverage is also recorded in summary.json.','',
            f"On 94 separate clean clips, added flagged energy averages {result['separate_clean']['added_flagged_energy_fraction']:.4%}; extra energy removed by the fixed diagnostic preview averages {result['separate_clean']['extra_removed_preview_energy_fraction']:.6%} of source energy. These are changes relative to the previous detector, not a claim that its existing false detections are fixed.",'',
            '## View and listen','','Magenta boxes retain the user selections. Green is the unrestricted detector; the 067 box contains both the ~750 Hz and ~1000 Hz components.','']
    for ident in dev:
        lines+=['### '+ident,'',f'- [Previous / hold / rebound / clean-source overlay](plots/{ident}-temporal.svg)',
                f'- [Baseline](audio/{ident}-baseline.wav)',f'- [Previous preview](audio/{ident}-strict-preview.wav)',
                f'- [Rebound preview](audio/{ident}-combined-preview.wav)',f'- [Everything removed by the new preview](audio/{ident}-combined-removed.wav)',
                f'- [Only the additional removed component](audio/{ident}-extra-removed.wav)']
    lines+=['','Preview attenuation is capped at 1.5 dB and is not sound-quality optimized. Removed stems are unboosted; no outputs are independently normalized. A fresh isolated voiced event can resemble a room rebound, so this remains a prototype. The pre-existing 063 detection on clean source audio remains a separate issue.','',
            'Actual 257-sample streaming output matched context replay and 4097-sample blocks, and passed real future-audio perturbation checks. NumPy/Numba timing is not a C++ audio-thread certification. Complete settings, selection criteria, causal checks and controls are in contract.json, search.jsonl, selection-development-only.json, separate-clean.json and summary.json.','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(event='complete',seconds=result['seconds'],report=str(out/'README.md'))),flush=True)


if __name__=='__main__':main()
