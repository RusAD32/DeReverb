#!/usr/bin/env python3
"""Stricter occupancy-gated follow-up; validation selection, causal processing."""
import itertools,json,shutil
from pathlib import Path
import numpy as np
import soundfile as sf
import harmonic_decay as harmonic
import harmonic_isolated as isolated
import experiment_harmonic_decay as experiment
import experiment_room_postfilters as core
import wpe_streaming as framing


def main():
    root=Path(__file__).resolve().parents[2]
    out=root/'DeReverb/validation-output/harmonic-decay-20261027'
    source=root/'DeReverb/validation-output/room-postfilter-20261028'
    params=[dict(fft=3072,lag=l,quiet_db=q,survivor_fraction=f,strength=s,max_cut_db=c)
            for l,q,f,s,c in itertools.product((3,6),(9.,15.,21.),(.25,.4),(.5,1.),(1.5,3.))]
    contract=dict(grid=params,script_sha256=core.digest(__file__),isolated_sha256=core.digest(isolated.__file__),
                  harmonic_sha256=core.digest(harmonic.__file__),rule='at least 60% of previously active harmonics drop by quiet_db; at least one but at most survivor_fraction remain within 6 dB of old level',
                  scoring='same full-band objective and preservation guards as main harmonic experiment',
                  test_is_reused_exploratory_material=True,whole_clip_fitting=False)
    if (out/'isolated-contract.json').exists():assert json.loads((out/'isolated-contract.json').read_text())==contract
    core.save(out/'isolated-contract.json',contract)
    shutil.copyfile(__file__,out/'isolated-experiment-script.py');shutil.copyfile(isolated.__file__,out/'isolated-implementation.py')
    # Host-block equality, prefix causality and replay for this additional gate.
    t=np.arange(18000)/48000;x=(.04*sum(np.sin(2*np.pi*k*100*t)/k for k in range(1,15))).astype(np.float32)
    probe=params[0];a,_=isolated.render(x,**probe);b,_=isolated.render(x,block_size=4097,**probe)
    assert np.array_equal(a,b)
    cut=11213;changed=x.copy();changed[cut:]=np.random.default_rng(33).normal(0,.05,len(x)-cut)
    c,_=isolated.render(changed,**probe);assert np.array_equal(a[:cut-3072],c[:cut-3072])
    f=harmonic.features(x,3072);z,gate,_=isolated.filtered(f,{k:v for k,v in probe.items() if k!='fft'})
    assert np.max(abs(a-framing.synthesise(z,len(x),3072)))<1e-7
    core.save(out/'isolated-checks.json',dict(block_partition_exact=True,future_prefix_exact=True,replay_max_error=float(np.max(abs(a-framing.synthesise(z,len(x),3072))))))
    cases=[]
    for row in json.loads((source/'cases.json').read_text()):
        wet,target,nv,_=core.prepare(row['source'],4.);baseline=np.load(source/'cache'/f"{row['id']}.npz")['baseline']
        c=dict(id=row['id'],split=row['source']['split'],group=row['source']['experiment_group'],dry=bool(row['source'].get('identity')),target=target,baseline=baseline,nv=nv)
        experiment.scoring_features(c);cases.append(c)
    valid=[c for c in cases if c['split']=='valid'];test=[c for c in cases if c['split']=='test']
    base_valid=[experiment.metrics(c,c['baseline']) for c in valid];base_test=[experiment.metrics(c,c['baseline']) for c in test]
    features=[experiment.feature(c,3072,out) for c in valid];trials=[]
    with (out/'isolated-search.jsonl').open('w') as stream:
        for i,p in enumerate(params):
            pp={k:v for k,v in p.items() if k!='fft'};values=[];gates=0
            for c,f in zip(valid,features):
                z,g,_=isolated.filtered(f,pp);gates+=int(np.sum(g>.1))
                values.append(experiment.metrics(c,framing.synthesise(z,len(c['target']),3072)))
            r=dict(params=p,gate_frames=gates,**experiment.assess(valid,values,base_valid));trials.append(r)
            stream.write(json.dumps(r,allow_nan=False)+'\n');stream.flush()
            if i%8==0:print(json.dumps(dict(event='isolated-search',trial=i+1,total=len(params),score=r['score'],eligible=r['eligible'],gate_frames=gates)),flush=True)
    eligible=[r for r in trials if r['eligible']];best=min(eligible or trials,key=lambda r:r['score'])
    selection=dict(params=best['params'],valid=best,eligible_candidates=len(eligible),total_candidates=len(params),selected_with_guards=bool(eligible))
    core.save(out/'isolated-selection-validation-only.json',selection)
    pp={k:v for k,v in best['params'].items() if k!='fft'};values=[];diagnostics={};timing={}
    for i,c in enumerate(test):
        f=experiment.feature(c,3072,out);z,gate,diag=isolated.filtered(f,pp)
        y,stats=isolated.render(c['baseline'],**best['params']);timing[c['id']]=stats
        np.testing.assert_allclose(y,framing.synthesise(z,len(y),3072),rtol=0,atol=1e-7)
        values.append(experiment.metrics(c,y));sf.write(out/'audio'/f"{c['id']}-harmonic-isolated.wav",y,48000,subtype='FLOAT')
        diagnostics[c['id']]=dict(gate_open_frames=int(np.sum(gate>.1)),frames=len(gate),peak_gate=float(gate.max()),changed_samples=int(np.sum(abs(y-c['baseline'])>1e-7)))
        if c['id'] in ('test-close-v4-063','test-close-v4-067'):
            ft=harmonic.features(c['target'],3072);zt,gt,_=isolated.filtered(ft,pp)
            diagnostics[c['id']]['clean_gate_frames']=int(np.sum(gt>.1))
            diagnostics[c['id']]['simultaneous_clean_gates']=int(np.sum((gt>.1)&(gate>.1)))
            np.savez(out/'diagnostics'/f"{c['id']}-harmonic-isolated.npz",f0=f['f0'],gate=gate,baseline_spectrum=f['spectra'],output_spectrum=z,target_spectrum=ft['spectra'],fft=3072)
        if i%24==0:print(json.dumps(dict(event='isolated-test',done=i+1,total=len(test))),flush=True)
    summary=dict(selection=selection,assessment=experiment.assess(test,values,base_test),absolute=core.summarize(test,values))
    core.save(out/'isolated-summary.json',summary);core.save(out/'isolated-timing.json',timing);core.save(out/'isolated-events.json',diagnostics)
    core.save(out/'isolated-examples.json',[dict(id=c['id'],baseline=b,metrics=v) for c,b,v in zip(test,base_test,values)])
    guide=(out/'LISTENING.md').read_text().split('\n## Stricter isolated-tail variant\n')[0]
    links=['','## Stricter isolated-tail variant','','`harmonic-isolated` adds the requirement that most prior harmonics have faded substantially while only a few remain. Its validation selection and test guard outcomes are in isolated-summary.json.','']
    for ident in ['test-close-v4-063','test-close-v4-067','test-dry-vctk-092','test-dry-jvnv-108']:links.append(f'- [{ident}: harmonic-isolated](audio/{ident}-harmonic-isolated.wav)')
    (out/'LISTENING.md').write_text(guide+'\n'.join(links)+'\n')
    print(json.dumps(dict(event='complete',score=summary['assessment']['score'],eligible=summary['assessment']['eligible'],validation_eligible=len(eligible))))


if __name__=='__main__':main()
