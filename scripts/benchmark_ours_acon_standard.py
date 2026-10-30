#!/usr/bin/env python3
"""Four-way frozen comparison with an audited original Acon temporal ablation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Dependencies/standard-metrics'))
import numpy as np
import scipy
from scipy import signal
import soundfile as sf
from pystoi import stoi
from pesq import pesq

import experiment_room_postfilters as core
import experiment_residual_harmonic_order as residual_order

SOURCE=ROOT/'validation-output/room-postfilter-20261028'
RESIDUAL=ROOT/'validation-output/room-selective-residual-20261027'
OUT=ROOT/'validation-output/standard-model-comparison-20261027'
RENDER=ROOT/'build/linux-release-x64/DeReverbRender'
ACON=OUT/'acon-temporal-ablation'
ORIGINAL=Path('/home/rusad/DeVerberate3Linux')
METHODS=('ours','ours-residual','acon-neural','acon-temporal')
PROFILE=['0=0','1=0.5','4=0','14=0','27=0','10=1','11=0.8','12=0','28=0']
SPEECH_GROUPS={'close-v4','lowmid-v5','measured','edinburgh','dry-vctk','dry-hifi'}


def run_acon(input_path,output_path,bypass,dump=None,extra=()):
    env=dict(os.environ)
    if dump is not None: env['ACON_ABLATION_MASK_DUMP']=str(dump)
    p=subprocess.run([str(ACON),str(input_path),str(output_path),'48000','256',str(int(bypass)),*PROFILE,*extra],
                     capture_output=True,text=True,env=env,check=True,timeout=60)
    stats=json.loads(p.stdout)
    assert stats['latency']==6144
    return stats


def measure(y,t,speech):
    assert y.shape==t.shape and y.ndim==1 and np.isfinite(y).all()
    y,t=np.asarray(y,dtype='float64'),np.asarray(t,dtype='float64')
    yc,tc=y-y.mean(),t-t.mean()
    gain=float(np.dot(yc,tc)/max(np.dot(tc,tc),1e-30))
    projected=gain*tc
    e=y-t
    power=max(float(np.dot(t,t)),1e-30)
    def db(a,b): return float(10*np.log10(max(float(a),1e-30)/max(float(b),1e-30)))
    # Explicitly penalize degenerate all-zero predictions.
    sisdr=-100. if np.dot(yc,yc)<1e-25 else db(np.dot(projected,projected),np.dot(yc-projected,yc-projected))
    result=dict(si_sdr_db=sisdr,snr_db=db(power,np.dot(e,e)),
                projection_gain_db=float(20*np.log10(max(abs(gain),1e-15))),
                rms_gain_db=db(np.dot(y,y),power),waveform_mae=float(np.mean(abs(e))))
    _,_,a=signal.stft(y,48000,nperseg=1024,noverlap=512)
    _,_,b=signal.stft(t,48000,nperseg=1024,noverlap=512)
    a,b=abs(a),abs(b)
    floor=max(float(b.max())*1e-4,1e-10)
    log_difference=20*np.log10(np.maximum(a,floor))-20*np.log10(np.maximum(b,floor))
    per_frame=np.sqrt(np.mean(log_difference**2,axis=0))
    active=np.sum(b*b,axis=0)>max(float(np.max(np.sum(b*b,axis=0)))*1e-4,1e-20)
    result.update(lsd_db=float(np.mean(per_frame)),active_lsd_db=float(np.mean(per_frame[active])),
                  spectral_convergence=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20)))
    if speech:
        # All methods use exactly the same metric-only resampling and levels.
        # PESQ and STOI internally perform their defined normalization steps.
        t16=signal.resample_poly(t,1,3).astype('float32')
        y16=signal.resample_poly(y,1,3).astype('float32')
        with warnings.catch_warnings(record=True) as seen:
            result['stoi']=float(stoi(t16,y16,16000,extended=False))
            result['estoi']=float(stoi(t16,y16,16000,extended=True))
        result['metric_warnings']=[str(w.message) for w in seen]
        result['pesq_wb']=float(pesq(16000,t16,y16,'wb'))
    return result


def summarize(rows):
    sets={'wet-speech':lambda c: not c['dry'] and c['speech_metrics'],
          'dry-speech':lambda c: c['dry'] and c['speech_metrics'],
          'wet-expressive':lambda c: not c['dry'] and not c['speech_metrics'],
          'dry-expressive':lambda c: c['dry'] and not c['speech_metrics'],
          'wet-all':lambda c: not c['dry'], 'dry-all':lambda c:c['dry']}
    sets.update({g:(lambda c,g=g:c['group']==g) for g in sorted({r['group'] for r in rows})})
    result={}
    for name,predicate in sets.items():
        selected=[r for r in rows if predicate(r)]
        result[name]={}
        if not selected: continue
        for method in ('input',*METHODS):
            records=[r[method] for r in selected]
            numeric=[k for k,v in records[0].items() if isinstance(v,(int,float)) and all(k in r for r in records)]
            item=dict(examples=len(selected),**{k:float(np.mean([v[k] for v in records])) for k in numeric})
            if not name.startswith('dry'):
                item['si_sdr_improvement_db']=float(np.mean([r[method]['si_sdr_db']-r['input']['si_sdr_db'] for r in selected]))
            result[name][method]=item
    return result


def main():
    for d in ('audio','scratch','logs'): (OUT/d).mkdir(parents=True,exist_ok=True)
    old=json.loads((SOURCE/'contract.json').read_text())
    assert core.digest(ROOT/'Models/fastenhancer_best_13000.onnx')==old['model_sha256']
    rc=json.loads((RESIDUAL/'contract.json').read_text())
    assert core.digest(residual_order.residual.__file__)==rc['script_sha256']
    params=json.loads((RESIDUAL/'selection-validation-only.json').read_text())['selective-adaptive']['params']
    cases=[r for r in json.loads((SOURCE/'cases.json').read_text()) if r['source']['split']=='test']
    contract=dict(script_sha256=core.digest(__file__),renderer_sha256=core.digest(RENDER),acon_renderer_sha256=core.digest(ACON),
        model_sha256=old['model_sha256'],acon_model_sha256=core.digest(ORIGINAL/'artifacts/shared/DeVerberateDialogue.rna'),
        source_cases_sha256=core.digest(SOURCE/'cases.json'),residual_params=params,acon_parameters=PROFILE,
        samples='Exact retained 96 crops: 64 wet / 32 dry; all score the complete original crop, prefix and suffix included',
        context='Append 8192 input zeros to all methods; retain model tails when filtering; compensate fixed 3584/6144 sample delays only',
        metrics=dict(si_sdr='Zero-mean scale-invariant projection; silent predictions penalized -100 dB',
                     snr='10 log10(sum(target²)/sum((output-target)²)), no gain correction',
                     lsd='Mean over frames of RMS across FFT bins of magnitude-log difference, FFT1024/hop512; 80 dB reference-relative floor',
                     active_lsd='Same LSD on target frames above -40 dB peak frame power',
                     stoi_estoi='pystoi 0.4.1; same 16 kHz scipy polyphase inputs; speech groups only',
                     pesq='pesq 0.0.4 wideband at 16 kHz; speech groups only'),
        scipy=scipy.__version__,speech_metric_groups=sorted(SPEECH_GROUPS),
        vocalization_policy='No speech-intelligibility or PESQ scores assigned to expressive/nonverbal benchmark groups',
        retuning=False,neural_training=False,plugin_changes=False,reused_benchmark=True,
        source_hashes={Path(p).name:core.digest(p) for p in (core.__file__,residual_order.__file__,residual_order.residual.__file__)})
    if (OUT/'contract.json').exists():
        prior=json.loads((OUT/'contract.json').read_text())
        assert {k:v for k,v in prior.items() if k!='script_sha256'}=={k:v for k,v in contract.items() if k!='script_sha256'},'Use a new output folder for changed parameters/dependencies'
        if prior['script_sha256']!=contract['script_sha256']:
            shutil.copyfile(OUT/'contract.json',OUT/f"contract-history-{prior['script_sha256'][:12]}.json")
            shutil.copyfile(OUT/'benchmark-script.py',OUT/f"script-history-{prior['script_sha256'][:12]}.py")
    core.save(OUT/'contract.json',contract)
    shutil.copyfile(__file__,OUT/'benchmark-script.py')
    records=json.loads((OUT/'examples.json').read_text()) if (OUT/'examples.json').exists() else []
    for i,r in enumerate(records):
        assert r['id']==cases[i]['id'] and r['queued_masks_byte_identical']
        for method in METHODS: assert core.digest(OUT/'audio'/f"{r['id']}-{method}.wav")==r[method]['audio_sha256']
    started=time.monotonic()
    for index,row in enumerate(cases):
        if index<len(records): continue
        ident=row['id'];folder=OUT/'audio';scratch=OUT/'scratch'
        wet,target,nv,crop=core.prepare(row['source'],old['seconds'])
        existing,sr=sf.read(SOURCE/'audio'/f'{ident}-input.wav',dtype='float32')
        assert sr==48000 and np.array_equal(wet,existing)
        extended=np.pad(wet,(0,8192))
        feed=scratch/'ours-input.wav';dest=scratch/'ours-output.wav'
        sf.write(feed,extended,48000,subtype='FLOAT')
        p=subprocess.run([str(RENDER),str(feed),str(dest),'257','0','1','13000','1','0','0','1','-1','1'],
                         capture_output=True,text=True,check=True,timeout=60)
        ours_stats=json.loads(p.stdout.strip().splitlines()[-1])
        assert ours_stats['missed_hops']==ours_stats['dropped_hops']==0 and ours_stats['latency_samples']==3584
        ours,sr=sf.read(dest,dtype='float32');assert sr==48000 and ours.shape==extended.shape
        outputs={'ours':ours[:len(wet)],'ours-residual':residual_order.apply_residual(extended,ours,params)[:len(wet)]}
        padded=np.pad(extended,(0,6144)).astype('<f4')
        input_file=scratch/'acon-input.f32';np.column_stack((padded,padded)).tofile(input_file)
        acon_stats={};dumps=[]
        for method,bypass in [('acon-neural',True),('acon-temporal',False)]:
            output_file=scratch/f'{method}.f32';dump=scratch/f'{method}-masks.bin';dumps.append(dump)
            stats=run_acon(input_file,output_file,bypass,dump)
            core.save(OUT/'logs'/f'{ident}-{method}.json',stats)
            rendered=np.fromfile(output_file,dtype='<f4').reshape(-1,2)
            assert rendered.shape==(len(padded),2) and np.isfinite(rendered).all()
            assert np.array_equal(rendered[:,0],rendered[:,1])
            outputs[method]=rendered[6144:6144+len(wet),0].copy();acon_stats[method]=stats
        assert dumps[0].read_bytes()==dumps[1].read_bytes(),f'Queued neural masks changed: {ident}'
        mask_hash=core.digest(dumps[0])
        for d in dumps: d.unlink()
        extra_checks={}
        if ident in ('test-close-v4-063','test-close-v4-067','test-dry-vctk-094'):
            unity_file=scratch/'acon-unity.f32';run_acon(input_file,unity_file,False,extra=['12=1','13=0.8'])
            unity=np.fromfile(unity_file,dtype='<f4').reshape(-1,2)[6144:6144+len(wet),0]
            unity_error=float(np.max(abs(unity-wet)));assert unity_error<2e-6
            original_file=scratch/'acon-original-control.f32'
            subprocess.run([str(ORIGINAL/'engine/render'),str(input_file),str(original_file),'48000','256',*PROFILE],
                            capture_output=True,text=True,check=True,timeout=60)
            assert original_file.read_bytes()==(scratch/'acon-temporal.f32').read_bytes()
            extra_checks=dict(unity_max_error=unity_error,original_full_path_bit_exact=True)
        record=dict(id=ident,group=row['source']['experiment_group'],dry=bool(row['source'].get('identity')),
                    speech_metrics=row['source']['experiment_group'] in SPEECH_GROUPS,
                    clean_source=row['source']['clean_path'],crop=crop,queued_masks_sha256=mask_hash,
                    queued_masks_byte_identical=True,acon=acon_stats,ours_render=ours_stats,checks=extra_checks)
        for method,audio in {'input':wet,**outputs}.items():
            record[method]=measure(audio,target,record['speech_metrics'])
            if method!='input':
                sf.write(folder/f'{ident}-{method}.wav',audio,48000,subtype='FLOAT')
                record[method]['audio_sha256']=core.digest(folder/f'{ident}-{method}.wav')
        for suffix in ('input','target'):
            shutil.copyfile(SOURCE/'audio'/f'{ident}-{suffix}.wav',folder/f'{ident}-{suffix}.wav')
        records.append(record)
        core.save(OUT/'examples.json',records)
        core.save(OUT/'summary.json',dict(completed=len(records),total=len(cases),seconds=time.monotonic()-started,sets=summarize(records)))
        print(json.dumps(dict(done=index+1,total=len(cases),id=ident,seconds=round(time.monotonic()-started,1))),flush=True)
    print(json.dumps(dict(event='complete',seconds=time.monotonic()-started,summary=str(OUT/'summary.json'))),flush=True)


if __name__=='__main__': main()
