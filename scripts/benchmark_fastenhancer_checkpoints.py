#!/usr/bin/env python3
"""Export and benchmark user-trained 48 kHz FastEnhancer with recurrent state.

Checkpoint paths stay local. This script does not install or modify the VST.
The pinned author's spec-to-spec model is used without architectural changes.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
import types
import io
import tarfile
import urllib.request
import platform

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
import yaml

ROOT=Path(__file__).resolve().parents[1]
REV='85d98a689a85b956dec384f258b075859ca50263'
WORK=ROOT/'Dependencies/fastenhancer-evaluation'
SOURCE=WORK/f'fastenhancer-{REV}'


def load_checkpoint(path):
    safe=[np._core.multiarray._reconstruct,np.ndarray,np.dtype,
          type(np.dtype('uint32')),type(np.dtype('float64'))]
    with torch.serialization.safe_globals(safe):
        return torch.load(path,map_location='cpu',weights_only=True)


def model_module():
    if not (SOURCE/'models/fastenhancer/default/model.py').is_file():
        WORK.mkdir(parents=True,exist_ok=True)
        data=urllib.request.urlopen(f'https://codeload.github.com/aask1357/fastenhancer/tar.gz/{REV}',timeout=120).read()
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(WORK,filter='data')
    # Import only the author's tensor/STFT code; unused mel helpers require
    # librosa, which is not needed by this architecture or its deployment.
    functional=types.ModuleType('functional');functional.__path__=[str(SOURCE/'functional')]
    sys.modules['functional']=functional
    from functional.audio_modules import ONNXSTFT,CompressedSTFT
    functional.ONNXSTFT=ONNXSTFT;functional.CompressedSTFT=CompressedSTFT
    spec=importlib.util.spec_from_file_location('fastenhancer_author',SOURCE/'models/fastenhancer/default/model.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def options(threads):
    opts=ort.SessionOptions();opts.intra_op_num_threads=threads;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    opts.add_session_config_entry('session.inter_op.allow_spinning','0')
    return opts


def stream_spectra(session,spec,states):
    inputs={f'cache_in_{i}':x.copy() for i,x in enumerate(states)}
    result=[];durations=[]
    for i in range(spec.shape[2]):
        inputs['spec_in']=np.ascontiguousarray(spec[:,:,i:i+1])
        begin=time.perf_counter();out=session.run(None,inputs);durations.append(time.perf_counter()-begin)
        result.append(out[0])
        for j,x in enumerate(out[1:]):inputs[f'cache_in_{j}']=x
    return np.concatenate(result,axis=2),durations


def waveform(session,model,x,states):
    x=np.asarray(x,dtype=np.float32)
    nfft,hop=model.stft.n_fft,model.stft.hop_size
    pad=(-len(x))%hop+((nfft//2+hop-1)//hop)*hop
    wave=F.pad(torch.from_numpy(x)[None],(0,pad))
    spec=torch.view_as_real(torch.stft(wave,nfft,hop_length=hop,window=model.stft.window,
        normalized=False,return_complex=True)).numpy()
    out,_=stream_spectra(session,spec,states)
    output=torch.istft(torch.view_as_complex(torch.from_numpy(out).contiguous()),nfft,
        hop_length=hop,window=model.stft.window,normalized=False)
    return output.numpy()[0,:len(x)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'validation-output/fastenhancer-checkpoints')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    ort.disable_telemetry_events();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=yaml.safe_load(args.config.read_text());mod=model_module()
    assert cfg['model']=='fastenhancer.default' and cfg['data']['sampling_rate']==48000
    assert cfg['model_kwargs']['n_fft']==1024 and cfg['model_kwargs']['hop_size'] in (320,512)
    rng=np.random.default_rng(53)
    signal=(.08*np.sin(np.arange(3*48000)*.031)+rng.normal(0,.01,3*48000)).astype('f')
    hop=cfg['model_kwargs']['hop_size']
    input_pad=F.pad(torch.from_numpy(signal)[None],(0,(-len(signal))%hop+((1024//2+hop-1)//hop)*hop))
    rows=[]
    for path in args.checkpoints:
        checkpoint=load_checkpoint(path)
        if 'contract' in checkpoint:
            contract=checkpoint['contract']
            assert contract['source_commit']==REV
            assert contract['config']['sample_rate']==48000
            if hashlib.sha256(args.config.read_bytes()).hexdigest()!=contract['architecture_sha256']:
                raise RuntimeError('Architecture configuration hash does not match the training contract')
            state=checkpoint['model'];step=checkpoint['step']
        else:
            state=checkpoint.get('model',checkpoint);step=None
        model=mod.Model(**cfg['model_kwargs']).eval();model.load_state_dict(state,strict=True)
        parameters=sum(p.numel() for p in model.parameters())
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
        with torch.inference_mode():reference=model(input_pad)[0].numpy()[0,:len(signal)]
        deployed=mod.ONNXModel(**cfg['model_kwargs']).eval();deployed.load_state_dict(state,strict=True)
        deployed.remove_weight_reparameterizations()
        with torch.inference_mode():
            states=deployed.initialize_cache(torch.zeros(1))
            spec=torch.view_as_real(torch.stft(input_pad,1024,hop_length=hop,window=model.stft.window,
                return_complex=True))
            output=deployed(spec,*states)
            file=args.output/(path.stem+'.onnx')
            torch.onnx.export(deployed,(spec[:,:,:1].contiguous(),*states),str(file),
                input_names=['spec_in']+[f'cache_in_{i}' for i in range(len(states))],
                output_names=['spec_out']+[f'cache_out_{i}' for i in range(len(states))],
                opset_version=17,dynamo=False)
        onnx.checker.check_model(onnx.load(file))
        arrays=[x.numpy() for x in states]
        row={'checkpoint':path.name,'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
             'checkpoint_copy':str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve()),
             'step':step,'parameters':parameters,'trainable_parameters':trainable,
             'deployment_parameters':sum(p.numel() for p in deployed.parameters()),'checkpoint_bytes':path.stat().st_size,'onnx_bytes':file.stat().st_size,
             'sample_rate':48000,'fft_size':1024,'hop_size':hop,'state_shapes':[list(x.shape) for x in arrays],
             'source_commit':REV,'config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),'timings':[]}
        for threads in (1,2,4):
            session=ort.InferenceSession(str(file),options(threads),providers=['CPUExecutionProvider'])
            actual,hops=stream_spectra(session,spec.numpy(),arrays)
            error=float(np.max(np.abs(actual-output[0].numpy())))
            np.testing.assert_allclose(actual,output[0].numpy(),atol=3e-5,rtol=3e-4)
            got=waveform(session,model,signal,arrays)
            waveform_error=float(np.max(np.abs(got-reference)))
            np.testing.assert_allclose(got,reference,atol=3e-5,rtol=3e-4)
            walls=[];cpus=[]
            for _ in range(3):
                t=time.perf_counter();c=time.process_time()
                got=waveform(session,model,signal,arrays)
                walls.append(time.perf_counter()-t);cpus.append(time.process_time()-c)
            measurement={'threads':threads,'audio_seconds':len(signal)/48000,
                'wall_seconds':statistics.median(walls),'cpu_seconds':statistics.median(cpus),
                'wall_rtf':statistics.median(walls)/(len(signal)/48000),
                'cpu_seconds_per_audio_second':statistics.median(cpus)/(len(signal)/48000),
                'network_frame_p50_ms':float(np.median(hops)*1000),
                'network_frame_p95_ms':float(np.percentile(hops,95)*1000),
                'network_frame_max_ms':max(hops)*1000,'spectrum_peak_error':error,'waveform_peak_error':waveform_error}
            row['timings'].append(measurement);print(json.dumps({'model':path.stem,**measurement}),flush=True)
        rows.append(row)
    result={'note':'M3 Pro macOS, CPU FP32, mono. Framewise ONNX with carried GRU states; waveform reference includes STFT/ISTFT and Python call overhead. No plugin PDC or integration claim. Not a quality test.', 'models':rows,'versions':{'torch':str(torch.__version__),'onnx':onnx.__version__,'onnxruntime':ort.__version__,'numpy':np.__version__},'platform':platform.platform()}
    (args.output/'benchmark.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
