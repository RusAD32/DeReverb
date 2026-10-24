#!/usr/bin/env python3
"""Compare pilot checkpoints with deployed DPDF/UVR paths on common signals.

Quality fixtures use EARS demonstration speech and deterministic synthetic RIRs.
They are an out-of-corpus smoke test, not the training run's validation set.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import statistics
import urllib.request

import numpy as np
import onnxruntime as ort
from scipy import signal
import soundfile as sf
import torch
import yaml
import benchmark_fastenhancer_checkpoints as bench

ROOT=bench.ROOT


def metrics(y,target):
    y=np.asarray(y,dtype=np.float64);t=np.asarray(target,dtype=np.float64)
    y0=y-y.mean();t0=t-t.mean();energy=t0@t0
    gain=float((y0@t0)/max(energy,1e-20));wanted=gain*t0;error=y0-wanted
    return {'si_sdr_db':float(10*np.log10(max(wanted@wanted,1e-20)/max(error@error,1e-20))),
            'snr_db':float(10*np.log10(max(t@t,1e-20)/max((y-t)@(y-t),1e-20))),
            'projection_gain':gain,'projection_gain_db':float(20*np.log10(max(abs(gain),1e-10)))}


def rir(kind,seed):
    sr=48000
    if kind=='dry':return np.ones(1,dtype=np.float32)
    h=np.zeros(sr,dtype=np.float64);h[0]=1
    for seconds,gain in [(0.017,.48),(0.039,.28),(0.073,.18)]:h[int(sr*seconds)]+=gain
    if kind=='room':
        rng=np.random.default_rng(seed);t=np.arange(sr)/sr
        tail=signal.lfilter([.15,.25,.3,.2,.1],[1],rng.standard_normal(sr))*np.exp(-6.9078*t/.65)
        tail[:int(.09*sr)]=0
        h+=tail/np.linalg.norm(tail)*.55
    return h.astype('f')


def load_fast(config,exports):
    cfg=yaml.safe_load(config.read_text());module=bench.model_module();fast={}
    for item in json.loads((exports/'benchmark.json').read_text())['models']:
        path=ROOT/item.get('checkpoint_copy',str(bench.WORK/'checkpoints'/item['checkpoint']));checkpoint=bench.load_checkpoint(path)
        model=module.Model(**cfg['model_kwargs']).eval();model.load_state_dict(checkpoint['model'],strict=True)
        states=[np.zeros(shape,dtype='f') for shape in item['state_shapes']]
        session=ort.InferenceSession(str(exports/(path.stem+'.onnx')),bench.options(1),providers=['CPUExecutionProvider'])
        tag='Fast-best' if 'best' in path.stem else 'Fast-latest' if 'latest' in path.stem else 'Fast-initial'
        fast[tag]=(session,model,states)
    return fast


def diagnose_dry(report,output,fast):
    diagnostics=[]
    for source in report['sources']:
        folder=output/(source['file'][:-4]+'-dry')
        target,sr=sf.read(folder/'reference.wav',dtype='float32')
        for tag,(session,model,states) in fast.items():
            actual,_=sf.read(folder/(tag+'.wav'))
            c=signal.correlate(actual,target,mode='full',method='fft')
            lags=signal.correlation_lags(len(actual),len(target));select=np.abs(lags)<=2048
            lag=int(lags[select][np.argmax(np.abs(c[select]))])
            aligned=metrics(actual[max(lag,0):len(actual)+min(lag,0)],target[max(-lag,0):len(target)-max(lag,0)])
            row={'source':source['file'],'model':tag,'best_lag_samples':lag,'aligned_si_sdr_db':aligned['si_sdr_db'],'level_sweep':[]}
            for peak in [.05,.18,.5]:
                scaled=target*(peak/.18);got=bench.waveform(session,model,scaled,states)
                row['level_sweep'].append({'peak':peak,**metrics(got,scaled)})
            row['rms_sweep']=[]
            for rms in [.03,.1,.2]:
                factor=rms/max(float(np.sqrt(np.mean(target[:4*sr].astype(np.float64)**2))),1e-10)
                scaled=target*factor;got=bench.waveform(session,model,scaled,states)
                row['rms_sweep'].append({'speech_rms':rms,'input_peak':float(np.max(np.abs(scaled))),**metrics(got,scaled)})
            diagnostics.append(row)
    report['dry_diagnostics']=diagnostics
    summarize(report)
    (output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')


def summarize(report):
    summary={}
    for condition in ['dry','early','room']:
        rows=[q for q in report['quality'] if q['condition']==condition]
        if condition=='dry':
            for row in rows:
                row['input']['si_sdr_db']=None;row['input']['snr_db']=None
        summary[condition]={'input_si_sdr_db':None if condition=='dry' else float(np.mean([q['input']['si_sdr_db'] for q in rows])),
            'models':{tag:{'si_sdr_db':float(np.mean([q['outputs'][tag]['si_sdr_db'] for q in rows])),
            'si_sdr_improvement_db':None if condition=='dry' else float(np.mean([q['outputs'][tag]['si_sdr_db']-q['input']['si_sdr_db'] for q in rows]))}
            for tag in rows[0]['outputs']}}
    report['quality_summary']=summary
    report['quality_metric_note']='Higher SI-SDR means less waveform error after its standard gain projection; this is not a perceptual score. Identity input SI-SDR is infinite, represented as null. Diagnostic lag alignment is separate from reported main scores.'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--performance-only',action='store_true')
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--config',type=Path,default=bench.WORK/'initial/config.yaml')
    parser.add_argument('--exports',type=Path,default=ROOT/'validation-output/fastenhancer-checkpoints')
    parser.add_argument('--render',type=Path,default=ROOT/'build/macos-release-arm64/DeReverbRender')
    parser.add_argument('--legacy-render',type=Path,default=ROOT/'build/DeReverbRender-0.6')
    parser.add_argument('--output',type=Path,default=ROOT/'validation-output/fastenhancer-comparison')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    ort.disable_telemetry_events();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    report={'note':'CPU FP32, M3 Pro/macOS arm64. Native previous models include their PDC flush. FastEnhancer includes Python frame calls and STFT/ISTFT, but is not integrated into the VST. Synthetic-room quality smoke test, not official held-out validation.',
            'native_performance':{},'quality':[],'sources':[]}
    if args.performance_only: report=json.loads((args.output/'comparison.json').read_text())
    native=[('DPDFNet-2',2,1),('DPDFNet-8',8,1),('UVR-0.7-112',112,2),('UVR-0.7-64',64,2)]
    rng=np.random.default_rng(53)
    test=(.08*np.sin(np.arange(3*48000)*.031)+rng.normal(0,.01,3*48000)).astype('f')
    perf=args.output/'performance-input.wav';sf.write(perf,test,48000,subtype='FLOAT')
    def render(input_file,output_file,variant,threads,executable=args.render):
        run=subprocess.run([str(executable),str(input_file),str(output_file),'257','0','1',str(variant),'1','0','0',str(threads)],
                            capture_output=True,text=True)
        if run.returncode:raise RuntimeError(f'{executable} failed ({run.returncode}): {run.stdout} {run.stderr}')
        return json.loads(run.stdout)
    def repeated(output,variant,threads,executable=args.render):
        runs=[render(perf,output,variant,threads,executable) for _ in range(args.repeats)]
        row=runs[len(runs)//2].copy();row['runs']=runs
        row['seconds']=statistics.median(x['seconds'] for x in runs)
        row['process_cpu_seconds']=statistics.median(x['process_cpu_seconds'] for x in runs)
        row['max_hop_ms']=max(x['max_hop_ms'] for x in runs)
        return row
    for name,variant,threads in native:
        row=repeated(args.output/f'performance-{name}.wav',variant,threads)
        row['cpu_seconds_per_audio_second']=row['process_cpu_seconds']/3
        row['wall_rtf']=row['seconds']/3
        report['native_performance'][name]=row;print(json.dumps({'native':name,**row}),flush=True)
    if args.legacy_render.is_file():
        row=repeated(args.output/'performance-UVR-0.6.wav',112,4,args.legacy_render)
        row['cpu_seconds_per_audio_second']=row['process_cpu_seconds']/3;row['wall_rtf']=row['seconds']/3
        report['native_performance']['UVR-0.6']=row;print(json.dumps({'native':'UVR-0.6',**row}),flush=True)
    report['fastenhancer_performance']=json.loads((args.exports/'benchmark.json').read_text())
    if args.performance_only:
        (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');return
    fast=load_fast(args.config,args.exports)
    names=['p002_emo_adoration_sentences.wav','p008_emo_contentment_sentences.wav','p011_emo_anger_sentences.wav']
    for index,name in enumerate(names):
        source=bench.WORK/'evaluation-speech'/name;source.parent.mkdir(exist_ok=True)
        url='https://www2.informatik.uni-hamburg.de/sp/audio/publications/interspeech2024-ears/files/ears/'+name
        cached=ROOT/'Dependencies/uvr-export/calibration'/name
        if not source.exists():source.write_bytes(cached.read_bytes() if cached.exists() else urllib.request.urlopen(url,timeout=30).read())
        dry,sr=sf.read(source,dtype='float32');dry=dry.mean(axis=1) if dry.ndim==2 else dry
        assert sr==48000
        dry=dry[:sr*4].copy();dry*=.18/max(np.max(np.abs(dry)),1e-10)
        fade=480;dry[:fade]*=np.linspace(0,1,fade);dry[-fade:]*=np.linspace(1,0,fade)
        dry=np.pad(dry,(0,sr))
        report['sources'].append({'file':name,'url':url,'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'license':'CC BY-NC 4.0, EARS; local evaluation only'})
        for kind in ['dry','early','room']:
            folder=args.output/f'{name[:-4]}-{kind}';folder.mkdir(exist_ok=True)
            wet=signal.fftconvolve(dry,rir(kind,200+index))[:len(dry)].astype('f')
            reference=folder/'reference.wav';input_file=folder/'input.wav'
            sf.write(reference,dry,sr,subtype='FLOAT');sf.write(input_file,wet,sr,subtype='FLOAT')
            original=metrics(wet,dry);row={'source':name,'condition':kind,'input':original,'outputs':{}}
            for tag,(session,model,states) in fast.items():
                y=bench.waveform(session,model,wet,states)
                assert np.isfinite(y).all()
                sf.write(folder/(tag+'.wav'),y,sr,subtype='FLOAT');row['outputs'][tag]=metrics(y,dry)
            for tag,variant,threads in native:
                file=folder/(tag+'.wav');render(input_file,file,variant,threads);y,_=sf.read(file)
                row['outputs'][tag]=metrics(y,dry)
            report['quality'].append(row)
            (args.output/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
            print(json.dumps({'quality':name,'condition':kind,'si_sdr_db':{tag:round(m['si_sdr_db'],2) for tag,m in row['outputs'].items()},'input_si_sdr_db':round(original['si_sdr_db'],2)}),flush=True)
    diagnose_dry(report,args.output,fast)
    (args.output/'SOURCES.txt').write_text('EARS demonstration speech by Richter et al., CC BY-NC 4.0.\nhttps://github.com/facebookresearch/ears_dataset\nThese local listening fixtures are not packaged with the plugin.\nSynthetic room responses generated by this script.\n')


if __name__=='__main__':main()
