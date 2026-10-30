#!/usr/bin/env python3
"""Frame-online WPE benchmark: bounded-state DSP, causal PSD, no clip fitting.

Validation uses an equivalent causal frame replay for speed. Every selected
test WPE path runs through a sample-scheduled AudioStream in 257-sample blocks.
Residual combinations share that causal spectral grid. No VST installation or
neural training. Reported stage buffering is measured separately from VST PDC.
"""
import argparse
import itertools
import json
from pathlib import Path
import shutil
import time

import numpy as np
import soundfile as sf

import experiment_room_postfilters as core
import experiment_selective_residual as selective
from experiment_room_filter_placement import run_model
import wpe_streaming as online


def geometries():
    return [dict(fft=f,taps=k,delay=d,alpha=.99,psd_ms=40.)
            for f,k,d in itertools.product((1024,2048),(8,16),(1,3))]


def adaptive_frames(x,y,fft,params):
    frequency=np.arange(fft//2+1)*48000/fft
    band=np.clip(np.searchsorted(selective.EDGES,frequency,side='right')-1,0,9)
    focus=np.exp(-.5*(np.log(np.maximum(frequency,1)/300)/.65)**2).astype(np.float32)
    evidence,decays,adaptive,fixed=selective.estimates(x,y,band)
    assert params['adaptive_decay'] # fixed bank in this helper uses a 1024 grid
    kw={k:v for k,v in params.items() if k!='adaptive_decay'}
    return selective.selective(y,adaptive,evidence,band,focus,**kw)


def checks(reference):
    text=(reference/'wpe.py').read_text().split('\n@click.command()')[0].replace('\nimport click\n','\n')
    scope={};exec(compile(text,str(reference/'wpe.py'),'exec'),scope)
    rng=np.random.default_rng(271027)
    frames=rng.normal(size=(60,7))+1j*rng.normal(size=(60,7))
    state=online.OnlineWPE(7,taps=8,delay=3)
    maximum=0.
    for t,current in enumerate(frames):
        # NARA online_wpe_step's delay argument skips delay+1 frames.
        # Our parameter explicitly means t-delay; map it accordingly.
        buffer=np.zeros((state.taps+state.delay,7,1),np.complex128)
        for i in range(len(buffer)):
            at=t-(len(buffer)-1)+i
            if at>=0:buffer[i,:,0]=frames[at]
        power=state.beta*state.power+(1-state.beta)*abs(current)**2
        pred,inv,g=scope['online_wpe_step'](buffer,power,state.inverse.copy(),state.filters[:,:,None].copy(),
                                           state.alpha,state.taps,state.delay-1)
        actual=state.process_frames(current[None,:])[0]
        maximum=max(maximum,float(np.max(abs(actual-pred[:,0]))),float(np.max(abs(state.inverse-inv))),
                    float(np.max(abs(state.filters-g[:,:,0]))))
    assert maximum<1e-9
    x=rng.normal(0,.03,16000).astype(np.float32)
    cut=7813
    changed=x.copy();changed[cut:]=rng.normal(0,.1,len(x)-cut)
    results={}
    for fft in (1024,2048):
        a,stats=online.render(x,fft=fft,block_size=257)
        b,_=online.render(x,fft=fft,block_size=4097)
        c,_=online.render(changed,fft=fft,block_size=113)
        replay,_=online.process(x,fft=fft)
        assert np.array_equal(a,b),'host block partition changes output'
        assert np.array_equal(a[:cut-fft],c[:cut-fft]),'future input changes already emitted output'
        assert np.max(abs(a-replay))<1e-7,'frame replay differs from actual stream'
        impulse=np.zeros(12000,np.float32);impulse[1234]=1
        raw,_=online.process(impulse,fft=fft,amount=0,raw=True)
        delay=int(np.argmax(abs(raw)))-1234
        assert delay==fft
        bypass,_=online.render(x,fft=fft,amount=0)
        assert np.max(abs(bypass-x))<1e-7
        # Combined postfilters must likewise be causal in their frame domain.
        spectra=online.analyse(x,fft);w=online.OnlineWPE(fft//2+1).process_frames(spectra)
        altered=w.copy();altered[12:]*=.2
        rp=dict(decay_ms=400.,strength=.02,max_cut_db=3.,lowmid_multiplier=2.)
        ra=online.residual_frames(w,fft,**rp);rb=online.residual_frames(altered,fft,**rp)
        assert np.array_equal(ra[:12],rb[:12])
        ap=dict(adaptive_decay=True,strength=.2,focus=0.,threshold=.02,max_cut_db=6.)
        aa=adaptive_frames(spectra,w,fft,ap);ab=adaptive_frames(spectra,altered,fft,ap)
        assert np.array_equal(aa[:12],ab[:12])
        results[str(fft)]=dict(measured_delay_samples=delay,delay_ms=delay/48,
                                block_partition_exact=True,future_change_prefix_exact=True,
                                replay_max_error=float(np.max(abs(a-replay))),warm_timing=stats)
    # State survives a long exact-silence pause without covariance explosion.
    state=online.OnlineWPE(17)
    probe=np.vstack([frames[:,:1]*np.ones((1,17)),np.zeros((6000,17)),frames[:,:1]*np.ones((1,17))])
    assert np.isfinite(state.process_frames(probe)).all() and state.resets==0
    return dict(reference_max_absolute_error=maximum,nara_delay_mapping='reference delay = mathematical prediction delay - 1',
                causal_psd=True,whole_clip_fitting=False,checks=results,long_silence_resets=state.resets)


def cached(case,family,geom,out):
    key=f"{case['id']}-{family}-f{geom['fft']}-k{geom['taps']}-d{geom['delay']}"
    path=out/'cache'/f'{key}.npy';stats_file=out/'cache'/f'{key}.json'
    if path.exists() and stats_file.exists():
        return np.load(path),json.loads(stats_file.read_text())
    audio=case['wet'] if family=='input' else case['baseline']
    y,stats=online.process(audio,**geom)
    np.save(path,y);core.save(stats_file,stats)
    return y,stats


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=root/'DeReverb/validation-output/streaming-wpe-20261027')
    p.add_argument('--source',type=Path,default=root/'DeReverb/validation-output/room-postfilter-20261028')
    p.add_argument('--selective-source',type=Path,default=root/'DeReverb/validation-output/room-selective-residual-20261027')
    p.add_argument('--reference',type=Path,default=root/'DeReverb/validation-output/wpe-residual-20261027/reference')
    p.add_argument('--renderer',type=Path,default=root/'DeReverb/build/linux-release-x64/DeReverbRender')
    args=p.parse_args();out=args.out.resolve();source=args.source.resolve()
    assert out not in (source,args.selective_source.resolve())
    out.mkdir(parents=True,exist_ok=True)
    for sub in ('audio','cache'):(out/sub).mkdir(exist_ok=True)
    old=json.loads((source/'contract.json').read_text())
    assert core.digest(core.__file__)==old['script_sha256']
    assert core.digest(args.renderer)==old['renderer_sha256']
    sc=json.loads((args.selective_source/'contract.json').read_text())
    assert core.digest(selective.__file__)==sc['script_sha256']
    contract=dict(script_sha256=core.digest(__file__),streaming_sha256=core.digest(online.__file__),
                  core_sha256=core.digest(core.__file__),selective_sha256=core.digest(selective.__file__),
                  original_contract_sha256=core.digest(source/'contract.json'),renderer_sha256=core.digest(args.renderer),
                  model_sha256=old['model_sha256'],geometries=geometries(),amounts=[.25,.5,1.],
                  guards=old['guards'],neural_training=False,whole_clip_fitting=False,psd='causal 40 ms EMA',
                  validation='equivalent causal frame replay',test='sample-scheduled stream, 257-sample host blocks')
    if (out/'contract.json').exists():assert json.loads((out/'contract.json').read_text())==contract,'Use a fresh output directory'
    core.save(out/'contract.json',contract)
    for file,name in ((__file__,'experiment-script.py'),(online.__file__,'streaming-implementation.py'),
                      (core.__file__,'postfilter-implementation.py'),(selective.__file__,'selective-implementation.py')):
        shutil.copyfile(file,out/name)
    core.save(out/'streaming-checks.json',checks(args.reference))
    started=time.monotonic();cases=[]
    for row in json.loads((source/'cases.json').read_text()):
        wet,target,nv,_=core.prepare(row['source'],old['seconds'])
        baseline=np.load(source/'cache'/f"{row['id']}.npz")['baseline']
        c=dict(id=row['id'],split=row['source']['split'],group=row['source']['experiment_group'],dry=bool(row['source'].get('identity')),
               wet=wet,target=target,nv=nv,baseline=baseline)
        core.features(c);cases.append(c)
    valid=[c for c in cases if c['split']=='valid'];test=[c for c in cases if c['split']=='test']
    base_valid=[core.metrics(c,c['baseline']) for c in valid];base_test=[core.metrics(c,c['baseline']) for c in test]
    trials=[]
    with (out/'validation-search.jsonl').open('w') as stream:
        for i,geom in enumerate(geometries()):
            values={(f,a):[] for f,a in itertools.product(('input','model-post'),(.25,.5,1.))};resets=0
            for j,c in enumerate(valid):
                for family in ('input','model-post'):
                    full,stats=cached(c,family,geom,out);resets+=stats['resets']
                    original=c['wet'] if family=='input' else c['baseline']
                    for amount in (.25,.5,1.):
                        values[family,amount].append(core.metrics(c,original+amount*(full-original)))
                if j%20==0:print(json.dumps(dict(event='validation',geometry=i+1,total=8,case=j+1,cases=len(valid))),flush=True)
            for (family,amount),rows in values.items():
                assessment=core.assess(valid,rows,base_valid)
                if resets:assessment['eligible']=False;assessment['failures'].append('numerical WPE reset')
                record=dict(family=family,params=dict(geom,amount=amount),resets=resets,**assessment)
                trials.append(record);stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush()
            print(json.dumps(dict(event='geometry-complete',geometry=i+1,seconds=time.monotonic()-started)),flush=True)
    selection={}
    for family in ('input','model-post'):
        subset=[r for r in trials if r['family']==family];eligible=[r for r in subset if r['eligible']]
        best=min(eligible or subset,key=lambda r:r['score'])
        selection[family]=dict(params=best['params'],valid=best,eligible_candidates=len(eligible),total_candidates=len(subset),selected_with_guards=bool(eligible))
    core.save(out/'selection-validation-only.json',selection)
    rp=json.loads((source/'selected-validation-only.json').read_text())['residual']['params']
    ap=json.loads((args.selective_source/'selection-validation-only.json').read_text())['selective-adaptive']['params']
    names=('online-wpe','online-wpe-residual','model-online-wpe','model-online-wpe-residual',
           'model-online-wpe-adaptive','online-wpe-model','online-wpe-model-residual','online-wpe-model-adaptive')
    values={n:[] for n in names};peaks={n:[] for n in names};timing={};native_stats={}
    for i,c in enumerate(test):
        outputs={};feeds={}
        for family in ('input','model-post'):
            params=selection[family]['params'];fft=params['fft']
            audio=c['wet'] if family=='input' else c['baseline']
            recorded=[]
            y,stats=online.render(audio,observer=recorded.append,**params)
            timing[c['id']+'-'+family]=stats
            x=online.analyse(audio,fft)
            z=np.asarray(recorded)[:len(x)]
            assert len(z)==len(x)
            np.testing.assert_allclose(y,online.synthesise(z,len(audio),fft),rtol=0,atol=1e-7)
            prefix='online-wpe' if family=='input' else 'model-online-wpe'
            outputs[prefix]=y
            outputs[prefix+'-residual']=online.synthesise(online.residual_frames(z,fft,**rp),len(y),fft)
            if family=='model-post':
                wet_spectrum=online.analyse(c['wet'],fft)
                outputs[prefix+'-adaptive']=online.synthesise(adaptive_frames(wet_spectrum,z,fft,ap),len(y),fft)
            else:feeds['input']=y
        ident=c['id'];feed=out/'audio'/f'{ident}-online-wpe-model-feed.wav';dest=out/'audio'/f'{ident}-online-wpe-model.wav'
        sf.write(feed,feeds['input'],48000,subtype='FLOAT')
        model,stats=run_model(args.renderer.resolve(),feed,dest);native_stats[ident]=stats
        outputs['online-wpe-model']=model
        z=online.analyse(model,1024);x=online.analyse(feeds['input'],1024)
        outputs['online-wpe-model-residual']=online.synthesise(online.residual_frames(z,1024,**rp),len(model),1024)
        outputs['online-wpe-model-adaptive']=online.synthesise(adaptive_frames(x,z,1024,ap),len(model),1024)
        for name,y in outputs.items():
            assert len(y)==len(c['target']) and np.isfinite(y).all()
            values[name].append(core.metrics(c,y));peaks[name].append(float(np.max(abs(y))))
            if name!='online-wpe-model':sf.write(out/'audio'/f'{ident}-{name}.wav',y,48000,subtype='FLOAT')
        for suffix in ('input','target','baseline','residual'):
            shutil.copyfile(source/'audio'/f'{ident}-{suffix}.wav',out/'audio'/f'{ident}-{suffix}.wav')
        shutil.copyfile(args.selective_source/'audio'/f'{ident}-selective-adaptive.wav',out/'audio'/f'{ident}-selective-adaptive.wav')
        print(json.dumps(dict(event='test',case=i+1,total=len(test),id=ident)),flush=True)
    summary=dict(counts=dict(valid=len(valid),test=len(test)),trials=len(trials),methods={},
                 selection=selection,baseline=core.summarize(test,base_test),seconds=time.monotonic()-started)
    for name in names:
        summary['methods'][name]=dict(assessment=core.assess(test,values[name],base_test),absolute=core.summarize(test,values[name]),
                                       max_peak=max(peaks[name]),clips_above_full_scale=sum(v>1 for v in peaks[name]))
    assert all(s['resets']==0 for s in timing.values())
    assert all(s['missed_hops']==s['dropped_hops']==0 for s in native_stats.values())
    core.save(out/'summary.json',summary);core.save(out/'stream-timing.json',timing);core.save(out/'native-render-stats.json',native_stats)
    core.save(out/'examples.json',[dict(id=c['id'],group=c['group'],baseline=b,variants={n:values[n][j] for n in names}) for j,(c,b) in enumerate(zip(test,base_test))])
    lines=['# Frame-online WPE: streaming comparison','','Every selected test WPE output was emitted by the sample-scheduled stream in 257-sample host blocks. PSD and inverse filters update causally; no full-clip fit, future power statistics or repeated passes are used. Bulk validation replay was checked against actual stream output. Neural weights and the VST remain unchanged.','',
           'The model baseline is the existing native Small Best step 13,000. Test clips remain reused exploratory material, not a new blind holdout. WPE starts cold on every clip; this is not a steady-state long-recording quality test.','',
           '## Fixed buffering and latency','','Hop = 512 samples = 10.6667 ms at 48 kHz. The standalone sample-scheduled stage has measured nominal PDC equal to FFT size: 1024 samples = 21.3333 ms or 2048 samples = 42.6667 ms. The larger analysis window therefore adds exactly 1024 samples = 21.3333 ms = two hops relative to the smaller window. Prediction delay/taps retain past frames and add no waiting for future frames.','',
           'These figures are for this standalone scheduler, not a measured final VST latency. A native integration might share the model FFT/queue. Independent stages would add their buffering; sharing the WPE spectral grid with a residual filter adds no further analysis window. In the WPE→model→residual prototypes, the final residual stage is separate and uses a 1024-sample scheduler. Native model latency for the renderer is recorded in native-render-stats.json. Full plugin/host latency must be calculated and measured for the chosen topology.','',
           '## Selected settings','']
    for family,r in selection.items():lines.append(f"- {family}: `{json.dumps(r['params'])}`. Validation preservation-eligible: {r['eligible_candidates']}/{r['total_candidates']}. Selected with guards: {r['selected_with_guards']}.")
    lines+=['','When none pass preservation guards, the lowest-wet-error result is exported as a diagnostic, not an approved setting. Residual parameters are unchanged from prior experiments.','',
            '| Audio suffix | Wet error score Δ dB | Mean dry error Δ dB | Mean wet quiet-tail Δ dB | Test preservation guards |','|---|---:|---:|---:|---|']
    for n,r in summary['methods'].items():
        g=r['assessment']['group_deltas'];dry=[v for k,v in g.items() if k.startswith('dry-')];wet=[v for k,v in g.items() if k!='all' and not k.startswith('dry-')]
        lines.append(f"| {n} | {r['assessment']['score']:+.4f} | {np.mean([v['error_db'] for v in dry]):+.3f} | {np.mean([v['tail_db'] for v in wet]):+.3f} | {r['assessment']['eligible']} |")
    lines+=['','All deltas are against the native model baseline. Lower error is better; dB error changes are not output-volume changes. Low-mid/broadband within-speech error drives the unchanged selection objective, not tail suppression. See summary.json for absolute group metrics and preservation failures.','',
            '## Suffixes','','- online-wpe: streaming WPE on the original input, no neural model.','- model-online-wpe: native model followed by streaming WPE.','- online-wpe-model: streaming WPE followed by the native model.','- residual: original decay-based postfilter; when appended to another suffix it follows that path.','- adaptive: previous selective-adaptive filter following that path.','- feed: intermediate audio sent to the native model, not a final output.','- input/target/baseline/residual/selective-adaptive: unchanged references from previous experiments.','',
            'No independent output normalization is applied. Most WAVs are float; native renderer outputs retain its 24-bit format. Peaks are recorded in summary.json. Any full-scale overshoot is not silently clipped by the Python DSP.','',
            '## Verification and limits','','streaming-checks.json records reference agreement against the NARA online update, a measured impulse delay, exact host-block partition equality, future-input prefix invariance, zero/bypass reconstruction, frame replay equivalence, postfilter frame causality and a long-silence stability probe. NARA online_wpe_step uses an offset delay convention, explicitly mapped in the test.','',
            'stream-timing.json records actual per-hop timing, state bytes and resets. NumPy/Numba timing indicates algorithm feasibility on this machine; it does not certify an allocation-free C++ audio-thread implementation or host scheduling deadlines. Neural model timing is separate. WPE inference state is bounded; diagnostic spectrum/output recordings are external observers and never read by DSP.','',
            'Residual/adaptive combinations are calculated on trailing-window spectra, using causal state updates. Post-WPE combinations share its spectral grid; the pre-WPE/model combinations use a separate causal postfilter stage. There is no clip-wide decay/PSD normalization. Only model-independent validation metrics use clean targets or event annotations.','',
            'Artifacts: LISTENING.md, summary.json, streaming-checks.json, stream-timing.json, contract.json, validation-search.jsonl, selection-validation-only.json, examples.json and audio/.','']
    (out/'README.md').write_text('\n'.join(lines))
    links=['# Streaming WPE listening comparisons','','All WPE paths are frame-online, bounded-state versions. Previous whole-clip WPE files are not reused. Compare baseline and selective-adaptive with model-online-wpe-adaptive and online-wpe-model-adaptive. Also compare input, online-wpe and online-wpe-residual to hear the non-neural path.','']
    for title,ident in [('Short room','test-close-v4-060'),('Low-mid room','test-lowmid-v5-068'),('Dry speech','test-dry-vctk-092'),('Dry expressive voice','test-dry-jvnv-108')]:
        links+=['## '+title,'']
        for suffix in ('input','target','baseline','residual','selective-adaptive')+names:links.append(f'- [{suffix}](audio/{ident}-{suffix}.wav)')
        links.append('')
    (out/'LISTENING.md').write_text('\n'.join(links))
    print(json.dumps(dict(event='complete',seconds=summary['seconds'],report=str(out/'README.md'))),flush=True)


if __name__=='__main__':main()
