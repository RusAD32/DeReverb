#!/usr/bin/env python3
"""Offline WPE, WPE+residual, and WPE/model placement benchmark. CPU only.

No neural training or VST changes. Validation chooses WPE settings independently
for raw-input and model-output applications; reused test audio is scored only
after selections are frozen. WPE uses whole-clip statistics, not causal fitting.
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
import wpe_offline


def geometries():
    return [dict(fft=f,taps=t,delay=d,iterations=3,loading=1e-6)
            for f,t,d in itertools.product((1024,2048),(8,16),(1,3,5))]


def check_reference(reference):
    # Only the optional Click CLI/import is excluded; numerical reference
    # functions are executed unchanged, without installing new dependencies.
    source=(reference/'wpe.py').read_text().split('\n@click.command()')[0].replace('\nimport click\n','\n')
    scope={}
    exec(compile(source,str(reference/'wpe.py'),'exec'),scope)
    rng=np.random.default_rng(20261027)
    max_error=0.
    for taps,delay in ((4,1),(8,3),(16,5)):
        x=rng.normal(size=(192,7))+1j*rng.normal(size=(192,7))
        actual=wpe_offline.wpe(x,taps=taps,delay=delay,loading=0)
        expected=scope['wpe_v6'](x.T[:,None,:],taps=taps,delay=delay,iterations=3)[:,0,:].T
        error=float(np.max(np.abs(actual-expected)))
        # Iterative inverse-power weights amplify harmless double-precision
        # rounding on the 16-tap random probe; demand <1e-8 absolute agreement.
        assert error<1e-8
        max_error=max(max_error,error)
        np.testing.assert_allclose(actual[:delay],x[:delay],rtol=0,atol=0)
    zeros=np.zeros((80,33),dtype=np.complex128)
    assert np.array_equal(wpe_offline.wpe(zeros),zeros)
    probe=rng.normal(0,.01,size=48000).astype(np.float32)
    errors={}
    for fft in (1024,2048):
        reconstructed=wpe_offline.istft(wpe_offline.stft(probe,fft),len(probe),fft)
        errors[str(fft)]=float(np.max(np.abs(reconstructed-probe)))
        assert errors[str(fft)]<1e-7
    assert np.array_equal(wpe_offline.process(probe,amount=0),probe)
    return dict(nara_wpe_max_absolute_error=max_error,stft_roundtrip_max_errors=errors,
                zero_input_preserved=True,prediction_guard_prefix_preserved=True,
                fitting='offline whole-clip; future observations affect fitted filter')


def full_wpe(case,family,params,out):
    # Geometry cache is independent of the dry/wet blend amount.
    ident=case['id']
    key=f"{ident}-{family}-f{params['fft']}-k{params['taps']}-d{params['delay']}"
    path=out/'cache'/f'{key}.npy'
    if path.exists():
        value=np.load(path)
    else:
        audio=case['wet'] if family=='input' else case['baseline']
        value=wpe_offline.process(audio,**params)
        assert np.isfinite(value).all() and len(value)==len(audio)
        np.save(path,value)
    return value


def blend(case,family,full,amount):
    original=case['wet'] if family=='input' else case['baseline']
    return (original+amount*(full-original)).astype(np.float32)


def post_residual(audio,params):
    return core.istft(core.residual(core.stft(audio),**params),len(audio))


def post_selective(wet,audio,params):
    x,y=core.stft(wet),core.stft(audio)
    evidence,decays,adaptive,fixed=selective.estimates(x,y,selective.BAND)
    case=dict(target=audio,Y=y,evidence=evidence,adaptive_memory=adaptive,fixed_memory=fixed)
    return selective.apply(case,params)


def write_report(out,summary,selection):
    paths={
        'residual':'Input → model → original residual filter',
        'selective-adaptive':'Input → model → previous selective-adaptive filter',
        'wpe-only':'Input → selected/blended WPE; no neural model',
        'wpe-full':'Input → full-strength WPE with selected standalone geometry; no neural model',
        'wpe-only-residual':'Input → selected/blended WPE → original residual; no neural model',
        'model-wpe':'Input → model → selected/blended WPE',
        'model-wpe-residual':'Input → model → selected/blended WPE → original residual',
        'model-wpe-adaptive':'Input → model → selected/blended WPE → selective-adaptive',
        'wpe-model':'Input → selected/blended WPE → model',
        'wpe-model-residual':'Input → selected/blended WPE → model → original residual',
        'wpe-model-adaptive':'Input → selected/blended WPE → model → selective-adaptive',
    }
    lines=['# WPE and residual filtering: offline comparison','','This is iterative single-channel WPE fitted using whole-clip statistics. It is NOT a live/causal WPE implementation. Its filters depend on future observations, even though prediction uses delayed previous STFT frames. No neural training or VST changes were made.','',
           'The implementation was checked against [NARA-WPE](https://github.com/fgnt/nara_wpe), with the pinned MIT reference source, license and provenance retained in `reference/`. Own regularized fitting uses relative diagonal loading 1e-6. Reference equivalence checks disable loading on nonsingular random probes.','',
           f"Parameter search used {summary['counts']['valid']} validation clips, then locked standalone and model-post settings before evaluating {summary['counts']['test']} reused test clips. These are exploratory comparisons, not a newly collected blind test set.",'',
           'Search: FFT sizes 1024/2048, hop 512, prediction delays 1/3/5 frames (10.7/32/53.3 ms), taps 8/16, three WPE iterations and processing amounts 0.25/0.5/1.0. Short delays can also predict legitimate speech; dry and expressive controls are included.','',
           '## Selected settings','']
    for family,r in selection.items():
        lines += [f"- **{family}:** `{json.dumps(r['params'])}`. {r['eligible_candidates']}/{r['total_candidates']} validation settings passed the original preservation guards. Selected with guards: {r['selected_with_guards']}."]
    lines += ['','When no validation settings pass, the lowest wet-error candidate is exported as an explicitly unsafe diagnostic, not approved for use. The residual and selective filter parameters are unchanged from their earlier validation selections; combinations are not separately retuned. Pre-model WPE uses the standalone-selected parameters.','',
              '## Audio suffixes','','`input`, `target` and `baseline` retain their earlier meanings. `baseline` is the current native Small Best step 13,000 output. Every final output is aligned to the same clean target and uses matched common gains. Files ending `-feed` are intermediate WPE model inputs, not final outputs.','',
              '| Suffix | Signal path |','|---|---|']
    for k,v in paths.items():
        lines.append(f'| {k} | {v} |')
    lines += ['','## Aggregate metrics','','All deltas are relative to the original native MODEL baseline, including standalone WPE. Negative error changes mean closer to the clean target, not a reduction in volume. Wet score is the unchanged equal-group average of 65% low-mid speech error and 35% broadband speech error. Tail level is separate and does not select parameters.','',
              '| Suffix | Wet score Δ dB | Mean dry error Δ dB | Mean dry SI-SDR Δ dB | Mean wet tail Δ dB | Preservation guards |','|---|---:|---:|---:|---:|---|']
    for name,r in summary['methods'].items():
        g=r['assessment']['group_deltas']
        dry=[v for k,v in g.items() if k.startswith('dry-')]
        wet=[v for k,v in g.items() if k!='all' and not k.startswith('dry-')]
        lines.append(f"| {name} | {r['assessment']['score']:+.4f} | {np.mean([v['error_db'] for v in dry]):+.3f} | {np.mean([v['si_sdr_db'] for v in dry]):+.3f} | {np.mean([v['tail_db'] for v in wet]):+.3f} | {r['assessment']['eligible']} |")
    for name,r in summary['methods'].items():
        lines += ['','## '+name,'','Test guard failures: '+('; '.join(r['assessment']['failures']) or 'none'),'','| Group | N | Speech error Δ dB | 200–400 Hz speech error Δ dB | SI-SDR Δ dB | Tail Δ dB | NV error Δ dB |','|---|---:|---:|---:|---:|---:|---:|']
        for group,g in r['assessment']['group_deltas'].items():
            nv='—' if g['nv_error_db'] is None else f"{g['nv_error_db']:+.3f}"
            lines.append(f"| {group} | {g['examples']} | {g['speech_error_db']:+.3f} | {g['lowmid_speech_error_db']:+.3f} | {g['si_sdr_db']:+.3f} | {g['tail_db']:+.3f} | {nv} |")
    lines += ['','## Limits','','WPE inverses are estimated from short 4-second speech crops, often containing highly periodic single-channel speech. Performance is not a statement about all WPE variants, microphone arrays, neural-assisted WPE, or longer-recording fitting. Clips and references have the same limitations documented in the preceding experiments. Group-level preservation guards do not guarantee every event is unchanged.','',
              'Audio outputs use float WAV and are not independently normalized or clipped by this experiment; peak values are recorded per output. Pre-model neural outputs use the existing native renderer’s 24-bit WAV format. Offline WPE runtime is not a VST realtime CPU benchmark.','',
              'Artifacts: `LISTENING.md`, `summary.json`, `examples.json`, `validation-search.jsonl`, `selection-validation-only.json`, `numeric-checks.json`, `contract.json`, `render-stats.json`, `audio/` and `reference/`.','']
    (out/'README.md').write_text('\n'.join(lines))


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=root/'DeReverb/validation-output/room-postfilter-20261028')
    p.add_argument('--selective-source',type=Path,default=root/'DeReverb/validation-output/room-selective-residual-20261027')
    p.add_argument('--out',type=Path,default=root/'DeReverb/validation-output/wpe-residual-20261027')
    p.add_argument('--reference',type=Path,default=root/'DeReverb/validation-output/wpe-residual-20261027/reference')
    p.add_argument('--renderer',type=Path,default=root/'DeReverb/build/linux-release-x64/DeReverbRender')
    args=p.parse_args()
    source,out,renderer=args.source.resolve(),args.out.resolve(),args.renderer.resolve()
    if out in (source,args.selective_source.resolve()):
        p.error('Use a separate output directory')
    original=json.loads((source/'contract.json').read_text())
    assert core.digest(core.__file__)==original['script_sha256']
    assert core.digest(renderer)==original['renderer_sha256']
    assert core.digest(root/'DeReverb/Models/fastenhancer_best_13000.onnx')==original['model_sha256']
    sc=json.loads((args.selective_source/'contract.json').read_text())
    assert core.digest(selective.__file__)==sc['script_sha256']
    out.mkdir(parents=True,exist_ok=True)
    for sub in ('audio','cache'):
        (out/sub).mkdir(exist_ok=True)
    reference=args.reference.resolve()
    if reference!=out/'reference':
        shutil.copytree(reference,out/'reference',dirs_exist_ok=True)
    contract=dict(script_sha256=core.digest(__file__),wpe_sha256=core.digest(wpe_offline.__file__),
                  core_sha256=core.digest(core.__file__),selective_sha256=core.digest(selective.__file__),
                  model_sha256=original['model_sha256'],renderer_sha256=core.digest(renderer),
                  source_contract_sha256=core.digest(source/'contract.json'),
                  cases_sha256=core.digest(source/'cases.json'),
                  nara_source_sha256=core.digest(reference/'wpe.py'),
                  nara_provenance=json.loads((reference/'provenance.json').read_text()),
                  geometries=geometries(),amounts=[.25,.5,1.],guards=original['guards'],
                  fitting='offline whole-clip',hop_samples=512,neural_training=False)
    if (out/'contract.json').exists():
        assert json.loads((out/'contract.json').read_text())==contract,'Use a fresh output directory'
    core.save(out/'contract.json',contract)
    for file,name in ((__file__,'experiment-script.py'),(wpe_offline.__file__,'wpe-implementation.py'),
                      (core.__file__,'postfilter-implementation.py'),(selective.__file__,'selective-implementation.py')):
        shutil.copyfile(file,out/name)
    core.save(out/'numeric-checks.json',check_reference(reference))
    started=time.monotonic()
    cases=[]
    for row in json.loads((source/'cases.json').read_text()):
        wet,target,nv,_=core.prepare(row['source'],original['seconds'])
        baseline=np.load(source/'cache'/f"{row['id']}.npz")['baseline']
        case=dict(id=row['id'],split=row['source']['split'],group=row['source']['experiment_group'],
                  dry=bool(row['source'].get('identity')),target=target,wet=wet,baseline=baseline,nv=nv)
        core.features(case);cases.append(case)
    valid=[c for c in cases if c['split']=='valid']
    test=[c for c in cases if c['split']=='test']
    base_valid=[core.metrics(c,c['baseline']) for c in valid]
    base_test=[core.metrics(c,c['baseline']) for c in test]
    trials=[]
    with (out/'validation-search.jsonl').open('w') as stream:
        for gi,geom in enumerate(geometries()):
            values={(family,amount):[] for family,amount in itertools.product(('input','model-post'),(.25,.5,1.))}
            for i,c in enumerate(valid):
                for family in ('input','model-post'):
                    full=full_wpe(c,family,geom,out)
                    for amount in (.25,.5,1.):
                        values[family,amount].append(core.metrics(c,blend(c,family,full,amount)))
                if i%20==0:
                    print(json.dumps(dict(event='validation',geometry=gi+1,total_geometries=len(geometries()),case=i+1,total_cases=len(valid))),flush=True)
            for (family,amount),rows in values.items():
                assessment=core.assess(valid,rows,base_valid)
                record=dict(family=family,params=dict(geom,amount=amount),**assessment)
                trials.append(record);stream.write(json.dumps(record,allow_nan=False)+'\n');stream.flush()
            print(json.dumps(dict(event='geometry-complete',geometry=gi+1,params=geom,seconds=time.monotonic()-started)),flush=True)
    selections={}
    for family in ('input','model-post'):
        subset=[r for r in trials if r['family']==family]
        eligible=[r for r in subset if r['eligible']]
        best=min(eligible or subset,key=lambda r:r['score'])
        selections[family]=dict(params=best['params'],valid=best,eligible_candidates=len(eligible),
                                 total_candidates=len(subset),selected_with_guards=bool(eligible))
    core.save(out/'selection-validation-only.json',selections)
    legacy=json.loads((source/'selected-validation-only.json').read_text())['residual']['params']
    adaptive=json.loads((args.selective_source/'selection-validation-only.json').read_text())['selective-adaptive']['params']
    names=('residual','selective-adaptive','wpe-only','wpe-full','wpe-only-residual',
           'model-wpe','model-wpe-residual','model-wpe-adaptive',
           'wpe-model','wpe-model-residual','wpe-model-adaptive')
    results={name:[] for name in names};peaks={name:[] for name in names};render_stats={}
    for i,c in enumerate(test):
        pin=dict(selections['input']['params']);ain=pin.pop('amount')
        ppost=dict(selections['model-post']['params']);apost=ppost.pop('amount')
        fullin=full_wpe(c,'input',pin,out);fullpost=full_wpe(c,'model-post',ppost,out)
        before=blend(c,'input',fullin,ain);after=blend(c,'model-post',fullpost,apost)
        ident=c['id']
        feed,dest=out/'audio'/f'{ident}-wpe-model-feed.wav',out/'audio'/f'{ident}-wpe-model.wav'
        stats_file=out/'cache'/f'{ident}-native-render.json'
        if stats_file.exists() and dest.exists():
            oldfeed,rate=sf.read(feed,dtype='float32');assert rate==core.SR and np.array_equal(oldfeed,before)
            premodel,rate=sf.read(dest,dtype='float32');assert rate==core.SR
            stats=json.loads(stats_file.read_text())
        else:
            sf.write(feed,before,core.SR,subtype='FLOAT')
            premodel,stats=run_model(renderer,feed,dest);core.save(stats_file,stats)
        assert len(premodel)==len(c['target'])
        render_stats[ident]=stats
        outputs={
            'residual':post_residual(c['baseline'],legacy),
            'selective-adaptive':post_selective(c['wet'],c['baseline'],adaptive),
            'wpe-only':before,'wpe-full':fullin,'wpe-only-residual':post_residual(before,legacy),
            'model-wpe':after,'model-wpe-residual':post_residual(after,legacy),
            'model-wpe-adaptive':post_selective(c['wet'],after,adaptive),
            'wpe-model':premodel,'wpe-model-residual':post_residual(premodel,legacy),
            'wpe-model-adaptive':post_selective(before,premodel,adaptive),
        }
        for name,y in outputs.items():
            assert len(y)==len(c['target']) and np.isfinite(y).all()
            results[name].append(core.metrics(c,y));peaks[name].append(float(np.max(np.abs(y))))
            if name!='wpe-model':
                sf.write(out/'audio'/f'{ident}-{name}.wav',y,core.SR,subtype='FLOAT')
        for suffix in ('input','target','baseline'):
            shutil.copyfile(source/'audio'/f'{ident}-{suffix}.wav',out/'audio'/f'{ident}-{suffix}.wav')
        print(json.dumps(dict(event='test',case=i+1,total=len(test),id=ident)),flush=True)
    summary=dict(counts=dict(valid=len(valid),test=len(test)),trials=len(trials),methods={},
                 parameters=dict(wpe=selections,residual=legacy,selective_adaptive=adaptive),
                 baseline=core.summarize(test,base_test),seconds=time.monotonic()-started)
    for name in names:
        summary['methods'][name]=dict(assessment=core.assess(test,results[name],base_test),
                                       absolute=core.summarize(test,results[name]),
                                       max_peak=max(peaks[name]),clips_peak_above_one=sum(p>1 for p in peaks[name]))
    old=json.loads((source/'summary.json').read_text())
    assert abs(summary['methods']['residual']['assessment']['score']-old['methods']['residual']['test']['score'])<1e-7
    old_adaptive=json.loads((args.selective_source/'summary.json').read_text())
    assert abs(summary['methods']['selective-adaptive']['assessment']['score']-old_adaptive['methods']['selective-adaptive']['assessment']['score'])<1e-7
    assert all(v['missed_hops']==v['dropped_hops']==0 for v in render_stats.values())
    assert core.digest(renderer)==contract['renderer_sha256']
    core.save(out/'summary.json',summary)
    core.save(out/'render-stats.json',render_stats)
    core.save(out/'examples.json',[dict(id=c['id'],group=c['group'],baseline=b,
                                       variants={name:dict(metrics=results[name][i],peak=peaks[name][i]) for name in names})
                                  for i,(c,b) in enumerate(zip(test,base_test))])
    write_report(out,summary,selections)
    links=['# Matched WPE listening comparisons','','Start with input, baseline, wpe-only and wpe-only-residual to hear standalone WPE. Then compare baseline, model-wpe and model-wpe-residual. Your preferred selective-adaptive comparison and combinations are included too.','','WPE is OFFLINE and fitted using the entire clip. `wpe-only` uses validation-selected blending; `wpe-full` uses full WPE at the same filter geometry. No outputs are independently normalized. See README for exact paths and preservation results.','']
    for title,ident in [('Short room','test-close-v4-060'),('Low-mid room','test-lowmid-v5-068'),('Dry speech','test-dry-vctk-092'),('Dry expressive voice','test-dry-jvnv-108')]:
        links+=['## '+title,'']
        for suffix in ('target','input','baseline')+names:
            links.append(f'- [{suffix}](audio/{ident}-{suffix}.wav)')
        links.append('')
    (out/'LISTENING.md').write_text('\n'.join(links))
    print(json.dumps(dict(event='complete',seconds=summary['seconds'],report=str(out/'README.md'))),flush=True)


if __name__=='__main__':
    main()
