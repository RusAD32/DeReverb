#!/usr/bin/env python3
"""Compare a refinement run against retained checkpoints, with fixed listening fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

import numpy as np
from scipy import signal
import soundfile as sf
import torch

import compare_fastenhancer_audio as quality
import benchmark_fastenhancer_checkpoints as bench

ROOT=bench.ROOT
EXTRA_SPEECH=['p010_emo_cuteness_sentences.wav','p012_rainbow_05_whisper.wav',
    'p014_rainbow_04_loud.wav','p016_rainbow_03_regular.wav',
    'p017_rainbow_08_fast.wav','p020_freeform_speech_01.wav']


def simulated_room(seed,rt60):
    """First-order image-source echoes plus a colored diffuse decay, direct path at zero."""
    sr=48000;rng=np.random.default_rng(seed)
    room=rng.uniform([3.5,3.5,2.4],[8,7,3.4]);source=room*rng.uniform(.25,.65,3)
    mic=np.clip(source+rng.uniform(-1,1,3),.3,room-.3)
    direct=max(np.linalg.norm(source-mic),.2)
    h=np.zeros(int(1.2*sr));h[0]=1
    for axis in range(3):
        for wall in (0,room[axis]):
            image=source.copy();image[axis]=2*wall-source[axis]
            distance=np.linalg.norm(image-mic);delay=max(1,round((distance-direct)/343*sr))
            h[delay]+=direct/distance*rng.uniform(.5,.85)
    t=np.arange(len(h))/sr
    tail=signal.lfilter([.15,.25,.3,.2,.1],[1],rng.standard_normal(len(h)))*np.exp(-6.9078*t/rt60)
    tail[:int(.08*sr)]=0
    h+=tail/max(np.linalg.norm(tail),1e-10)*(.25 if rt60<.4 else .55)
    return h.astype('f')


def fetch_speech(name):
    folder=bench.WORK/'evaluation-speech';folder.mkdir(exist_ok=True);path=folder/name
    if not path.exists():
        cache=ROOT/'Dependencies/uvr-export/calibration'/name
        if cache.exists():shutil.copyfile(cache,path)
        else:
            url='https://www2.informatik.uni-hamburg.de/sp/audio/publications/interspeech2024-ears/files/ears/'+name
            path.write_bytes(urllib.request.urlopen(url,timeout=60).read())
    return path


def score(y,target,alignment=False):
    result=quality.metrics(y,target)
    if alignment:
        corr=signal.correlate(y,target,mode='full',method='fft')
        lags=signal.correlation_lags(len(y),len(target));select=np.abs(lags)<=2048
        lag=int(lags[select][np.argmax(np.abs(corr[select]))])
        aligned=quality.metrics(y[max(lag,0):len(y)+min(lag,0)],target[max(-lag,0):len(target)-max(lag,0)])
        result.update(diagnostic_lag_samples=lag,diagnostic_aligned_si_sdr_db=aligned['si_sdr_db'])
    return result


def summarize(cases):
    result={}
    for condition in sorted({c['condition'] for c in cases}):
        rows=[c for c in cases if c['condition']==condition]
        result[condition]={}
        for model in rows[0]['outputs']:
            values=[c['outputs'][model] for c in rows]
            result[condition][model]={
                'mean_si_sdr_db':float(np.mean([v['si_sdr_db'] for v in values])),
                'median_si_sdr_db':float(np.median([v['si_sdr_db'] for v in values])),
                'worst_si_sdr_db':min(v['si_sdr_db'] for v in values),
                'mean_snr_db':float(np.mean([v['snr_db'] for v in values])),
                'mean_si_sdr_improvement_db':None if condition.startswith('dry') else float(np.mean([
                    c['outputs'][model]['si_sdr_db']-c['input']['si_sdr_db'] for c in rows]))}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--new-exports',type=Path,default=ROOT/'validation-output/fastenhancer-refinement-2026-10-24/exports')
    p.add_argument('--old-exports',type=Path,default=ROOT/'validation-output/fastenhancer-checkpoints')
    p.add_argument('--baseline',type=Path,default=ROOT/'validation-output/fastenhancer-comparison')
    p.add_argument('--config',type=Path,default=bench.WORK/'initial/config.yaml')
    p.add_argument('--output',type=Path,default=ROOT/'validation-output/fastenhancer-refinement-2026-10-24')
    p.add_argument('--core-only',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    old=quality.load_fast(args.config,args.old_exports);new=quality.load_fast(args.config,args.new_exports)
    models={name.replace('Fast-best','Old-best').replace('Fast-latest','Old-latest').replace('Fast-initial','Initial'):v for name,v in old.items()}
    models.update({name.replace('Fast-','New-'):v for name,v in new.items()})
    report={'note':'Quality smoke tests only. Same published FP32 inference, no assumed training-specific normalization. Main scores use known sample alignment; lag-adjusted scores are separate diagnostics. Three repeated EARS speakers plus six additional demo speakers, all synthetic rooms.','core':[],'extended':[],'sources':[],'new_checkpoint_metadata':[]}
    training_hashes=set()
    for item in json.loads((args.new_exports/'benchmark.json').read_text())['models']:
        path=ROOT/item['checkpoint_copy'];checkpoint=bench.load_checkpoint(path)
        training_hashes.update(checkpoint['contract']['audio_file_sha256'].values())
        report['new_checkpoint_metadata'].append({'file':item['checkpoint'],'sha256':item['checkpoint_sha256'],
            'step':checkpoint['step'],'microsteps':checkpoint['microsteps'],'best_loss':checkpoint['best'],
            'contract':{k:v for k,v in checkpoint['contract'].items() if k!='audio_file_sha256'},
            'finite_weights':all(torch.isfinite(v).all().item() for v in checkpoint['model'].values())})
    baseline=json.loads((args.baseline/'comparison.json').read_text())
    report['core_sources']=baseline['sources']
    assert all(item['sha256'] not in training_hashes for item in report['core_sources'])
    for case in baseline['quality']:
        folder=args.baseline/(case['source'][:-4]+'-'+case['condition'])
        target,sr=sf.read(folder/'reference.wav',dtype='float32');wet,_=sf.read(folder/'input.wav',dtype='float32')
        dest=args.output/'core'/folder.name;dest.mkdir(parents=True,exist_ok=True)
        for name in ['reference.wav','input.wav']:shutil.copyfile(folder/name,dest/name)
        row={'source':case['source'],'condition':case['condition'],'input':case['input'],'outputs':{}}
        for name,(session,model,states) in models.items():
            file=dest/(name+'.wav')
            if name.startswith('New-'):
                y=bench.waveform(session,model,wet,states);sf.write(file,y,sr,subtype='FLOAT')
            else:
                oldname={'Old-best':'Fast-best','Old-latest':'Fast-latest','Initial':'Fast-initial'}[name]
                shutil.copyfile(folder/(oldname+'.wav'),file);y,_=sf.read(file,dtype='float32')
            assert np.isfinite(y).all()
            row['outputs'][name]=score(y,target,True)
        for name in ['UVR-0.7-112','UVR-0.7-64','DPDFNet-2','DPDFNet-8']:
            row['outputs'][name]=case['outputs'][name]
        report['core'].append(row)
        print('core',row['source'],row['condition'],{k:round(v['si_sdr_db'],2) for k,v in row['outputs'].items() if k.startswith('New-')},flush=True)
    if not args.core_only:
        with ThreadPoolExecutor(max_workers=6) as pool:paths=list(pool.map(fetch_speech,EXTRA_SPEECH))
        for index,path in enumerate(paths):
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest not in training_hashes,'Evaluation speech hash occurs in training contract'
            report['sources'].append({'file':path.name,'sha256':digest,'training_contract_hash_match':False})
            dry,sr=sf.read(path,dtype='float32');assert sr==48000
            if dry.ndim==2:dry=dry.mean(axis=1)
            dry=dry[:4*sr].copy();dry*=.18/max(np.max(np.abs(dry)),1e-10)
            fade=min(480,len(dry)//4);dry[:fade]*=np.linspace(0,1,fade);dry[-fade:]*=np.linspace(1,0,fade)
            dry=np.pad(dry,(0,int(1.3*sr)))
            conditions=[('dry',dry),('dry_quiet',dry*(.05/.18)),('dry_loud',dry*(.5/.18)),
                ('early',signal.fftconvolve(dry,quality.rir('early',index))[:len(dry)].astype('f')),
                ('short_room',signal.fftconvolve(dry,simulated_room(913+index,.25))[:len(dry)].astype('f')),
                ('long_room',signal.fftconvolve(dry,simulated_room(1113+index,.9))[:len(dry)].astype('f'))]
            for condition,wet in conditions:
                target=wet if condition.startswith('dry') else dry
                folder=args.output/'extended'/(path.stem+'-'+condition);folder.mkdir(parents=True,exist_ok=True)
                sf.write(folder/'reference.wav',target,sr,subtype='FLOAT');sf.write(folder/'input.wav',wet,sr,subtype='FLOAT')
                row={'source':path.name,'condition':condition,'input':quality.metrics(wet,target),'outputs':{}}
                for name,(session,model,states) in models.items():
                    y=bench.waveform(session,model,wet,states);assert np.isfinite(y).all()
                    sf.write(folder/(name+'.wav'),y,sr,subtype='FLOAT');row['outputs'][name]=score(y,target)
                if condition.startswith('dry'):row['input']['si_sdr_db']=None;row['input']['snr_db']=None
                report['extended'].append(row)
                (args.output/'quality-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
                print('extended',path.stem,condition,{k:round(v['si_sdr_db'],2) for k,v in row['outputs'].items()},flush=True)
    report['core_summary']=summarize(report['core']);report['extended_summary']=summarize(report['extended']) if report['extended'] else {}
    report['license']='EARS demonstration speech, Richter et al., CC BY-NC 4.0. Trimmed, faded, level-adjusted, synthetic rooms applied. https://github.com/facebookresearch/ears_dataset'
    (args.output/'quality-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'core_summary':report['core_summary'],'extended_summary':report['extended_summary']},indent=2),flush=True)


if __name__=='__main__':main()
