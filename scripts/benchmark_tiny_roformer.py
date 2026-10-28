#!/usr/bin/env python3
"""48k CPU sizing only: random weights give NO evidence of dereverb quality."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import types
import urllib.request
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'Dependencies/roformer-sizing'
REV='6fdad13686bb7e84d029ec66f9dbe76e65c93ebf'
FILES=['bs_roformer.py','mel_band_roformer.py','attend.py']
EXPECTED={'bs_roformer.py': 'a6f670325cdb8a7a212914f62602119b23eb888df9bcfe4a85f9be74728b3ef4', 'mel_band_roformer.py': 'a28fce62020faad6461176660e012cf5799ae8a26c76fe4b2bc636f5b44b9fc5', 'attend.py': 'c7abbc40a3fd20ff7f6001fa9f8ee9ad5df6452272712a5e719b8f8468bf2223'}


def load_sources():
    SOURCE.mkdir(exist_ok=True)
    for f in FILES:
        p=SOURCE/('zfturbo-'+f)
        if not p.exists():
            url=f'https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/{REV}/models/bs_roformer/{f}'
            p.write_bytes(urllib.request.urlopen(url,timeout=30).read())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED[f], f'Source hash mismatch: {p}'
    for name in ['models','models.bs_roformer']:
        module=types.ModuleType(name);module.__path__=[];sys.modules[name]=module
    loaded={}
    for f in ['attend.py','bs_roformer.py','mel_band_roformer.py']:
        name='models.bs_roformer.'+Path(f).stem
        spec=importlib.util.spec_from_file_location(name,SOURCE/('zfturbo-'+f))
        m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);loaded[Path(f).stem]=m
    return loaded


def bands(n):
    edges=np.rint(np.expm1(np.linspace(0,np.log(1026),n+1))).astype(int)
    edges[0]=0;edges[-1]=1025
    for i in range(1,n):edges[i]=min(1025-(n-i),max(edges[i],edges[i-1]+1))
    return tuple(int(v) for v in np.diff(edges))


def configs():
    result=[]
    for kind in ['BS','Mel']:
        for label,dim,depth,heads,dh,nb in [('micro',32,2,2,16,24),('tiny',64,2,4,16,32),('small',96,3,4,24,32),('larger',128,4,4,32,32)]:
            result.append(dict(label=f'{kind}-{label}',kind=kind,dim=dim,depth=depth,heads=heads,dim_head=dh,bands=nb,mask_depth=1 if kind=='BS' else 0))
    for dim,depth in [(64,2),(96,3),(128,4)]:
        result.append(dict(label=f'Mel-{dim}-nonlinear-mask',kind='Mel',dim=dim,depth=depth,heads=4,dim_head=dim//4,bands=32,mask_depth=1))
    result.append(dict(label='BS-larger-default-attention',kind='BS',dim=128,depth=4,heads=8,dim_head=64,bands=32,mask_depth=1))
    result.append(dict(label='BS-128x6-62bands',kind='BS',dim=128,depth=6,heads=4,dim_head=32,bands=62,mask_depth=2))
    for kind in ['BS','Mel']:
        for dim,depth in [(64,2),(96,3)]:
            result.append(dict(label=f'{kind}-{dim}-compact-nonlinear-mask',kind=kind,dim=dim,depth=depth,heads=4,
                dim_head=dim//4,bands=32,mask_depth=2 if kind=='BS' else 1,mlp_expansion=2))
    return result


def make_model(mods,cfg):
    common=dict(dim=cfg['dim'],depth=cfg['depth'],stereo=False,num_stems=1,time_transformer_depth=1,freq_transformer_depth=1,
        linear_transformer_depth=0,heads=cfg['heads'],dim_head=cfg['dim_head'],flash_attn=True,
        stft_n_fft=2048,stft_hop_length=512,stft_win_length=2048,attn_dropout=0.,ff_dropout=0.,
        mask_estimator_depth=cfg['mask_depth'],zero_dc=False,mlp_expansion_factor=cfg.get('mlp_expansion',4),use_torch_checkpoint=False,skip_connection=False)
    if cfg['kind']=='BS':
        splits=mods['bs_roformer'].DEFAULT_FREQS_PER_BANDS if cfg['bands']==62 else bands(cfg['bands'])
        return mods['bs_roformer'].BSRoformer(**common,freqs_per_bands=splits)
    return mods['mel_band_roformer'].MelBandRoformer(**common,num_bands=cfg['bands'],sample_rate=48000,match_input_audio_length=True)


def operation_count(model,wave,Attend):
    count={'linear_macs':0,'attention_macs':0}
    def linear(m,args,out): count['linear_macs']+=math.prod(args[0].shape[:-1])*m.in_features*m.out_features
    def attend(m,args,out):
        q,k,v=args
        count['attention_macs']+=math.prod(q.shape[:-2])*q.shape[-2]*k.shape[-2]*(q.shape[-1]+v.shape[-1])
    handles=[]
    for m in model.modules():
        if isinstance(m,torch.nn.Linear):handles.append(m.register_forward_hook(linear))
        if isinstance(m,Attend):handles.append(m.register_forward_hook(attend))
    model(wave)
    for h in handles:h.remove()
    count['total_counted_macs']=sum(count.values())
    return count


def measure(model,wave,reps,seconds,threads):
    torch.set_num_threads(threads)
    model(wave);model(wave) # RoPE caches and kernels warm outside timers
    walls=[];cpus=[]
    for _ in range(reps):
        c,t=time.process_time(),time.perf_counter();y=model(wave)
        walls.append(time.perf_counter()-t);cpus.append(time.process_time()-c)
        assert torch.isfinite(y).all()
    return {'threads':threads,'input_seconds':seconds,'wall_seconds':walls,'process_cpu_seconds':cpus,
        'median_wall_rtf':statistics.median(walls)/seconds,'median_cpu_seconds_per_input_second':statistics.median(cpus)/seconds,
        'rolling_output_step_seconds':.25,'rolling_median_cpu_seconds_per_output_second':statistics.median(cpus)/.25,
        'rolling_median_wall_seconds_per_call':statistics.median(walls)}


def native_baselines():
    import soundfile as sf
    renderer=ROOT/'build/macos-release-arm64/DeReverbRender'
    if not renderer.exists():return []  # CPU-only sizing script also runs on another machine.
    out=ROOT/'validation-output/roformer-sizing-2026-10-28';out.mkdir(exist_ok=True)
    x=(.08*np.sin(np.arange(3*48000)*.031)+np.random.default_rng(53).normal(0,.01,3*48000)).astype('f')
    sf.write(out/'input.wav',x,48000,subtype='FLOAT')
    rows=[]
    for label,variant in [('Small-best',3000),('Medium-best',36000),('DPDFNet-2',2)]:
        runs=[]
        for i in range(4):
            call=subprocess.run([str(renderer),str(out/'input.wav'),str(out/'output.wav'),'257','0','1',str(variant),'1','0','0','1'],capture_output=True,text=True,check=True)
            stats=json.loads(call.stdout);assert stats['missed_hops']==stats['dropped_hops']==0
            if i:runs.append(stats)
        rows.append({'label':label,'audio_seconds':3,'threads':1,'runs':runs,'median_cpu_seconds_per_audio_second':statistics.median(v['process_cpu_seconds'] for v in runs)/3})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=5);p.add_argument('--output',type=Path,default=ROOT/'validation/tiny-roformer-sizing-2026-10-28.json');args=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    mods=load_sources()
    report={'note':'Untrained architecture sizing only. Mono48k FP32, batch1, CPU eager PyTorch, stock noncausal attention, full STFT/network/ISTFT. No audio quality claim, GPU timing or optimized VST implementation. Rolling estimates recompute full context and exclude seam/host overhead; .25s outputs from centered windows require future audio.',
        'platform':platform.platform(),'machine':platform.machine(),'source_revision':REV,'source_repo':'https://github.com/ZFTurbo/Music-Source-Separation-Training',
        'source_sha256':{f:hashlib.sha256((SOURCE/('zfturbo-'+f)).read_bytes()).hexdigest() for f in FILES},
        'versions':{n:importlib.metadata.version(n) for n in ['torch','einops','rotary-embedding-torch','beartype','librosa']},'models':[]}
    args.output.parent.mkdir(exist_ok=True)
    with torch.inference_mode():
        for cfg in configs():
            torch.set_num_threads(1);model=make_model(mods,cfg).eval()
            params=sum(p.numel() for p in model.parameters());row={'config':cfg,'parameters':params,'fp32_weight_bytes':4*params,'runs':[]}
            one=torch.randn(1,48000)*.05
            row['macs_1s']=operation_count(model,one,mods['attend'].Attend)
            for seconds in [.5,1.,2.]:
                wave=torch.randn(1,round(48000*seconds))*.05
                r=measure(model,wave,args.repeats,seconds,1);row['runs'].append(r)
                print(cfg['label'],params,seconds,'CPU RTF',r['median_cpu_seconds_per_input_second'],'rolling',r['rolling_median_cpu_seconds_per_output_second'],flush=True)
            if cfg['label'] in ['BS-tiny','BS-small','BS-larger','Mel-tiny','Mel-small','Mel-larger'] or 'compact-nonlinear' in cfg['label']:
                for threads in [2,4]:row['runs'].append(measure(model,one,args.repeats,1.,threads))
            report['models'].append(row);args.output.write_text(json.dumps(report,indent=2)+'\n')
    # The public config has a deep per-band decoder; count its EXACT shape.
    import yaml
    public_path=SOURCE/'anvuew-dereverb_room_anvuew.yaml'
    if public_path.exists():
        public=yaml.load(public_path.read_text(),Loader=yaml.FullLoader)['model']
        public['use_torch_checkpoint']=False
        model=mods['bs_roformer'].BSRoformer(**public)
        report['public_shape_parameter_count']={'config':public,'parameters':sum(p.numel() for p in model.parameters()),'config_sha256':hashlib.sha256(public_path.read_bytes()).hexdigest()}
    report['readout_note']='Mask depth has different semantics in pinned BS and Mel code: BS=1 and Mel=0 both give a linear GLU decoder; Mel=1 adds an expansion-4 hidden layer. Main comparisons use matched linear decoders; extra Mel variants quantify its default nonlinear decoder.'
    report['native_baselines']=native_baselines()
    args.output.write_text(json.dumps(report,indent=2)+'\n');print('PASS',args.output)


if __name__=='__main__':main()
