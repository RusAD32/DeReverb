#!/usr/bin/env python3
"""FP32 deployment experiments preserving the BS pilot's emitted samples.

Spectral graph avoids complex tensors in ONNX. Exact final-query pruning
retains the full context as attention keys/values; it is not shorter context.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'build/bs-inductor-cache'))
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    ort=None
import torch
from torch import nn
import torch.nn.functional as F
import benchmark_tiny_roformer as sizing


class DirectAttend(nn.Module):
    def forward(self,q,k,v):
        # CPU default SDPA enables the same backends as the upstream wrapper,
        # without its deprecated CUDA context manager (Dynamo cannot trace it).
        return F.scaled_dot_product_attention(q,k,v,dropout_p=0.)


class SpectralGraph(nn.Module):
    def __init__(self,model,frames,first=0,last=None,prune=False):
        super().__init__();self.model=model;self.frames=frames;self.first=first;self.last=frames if last is None else last;self.prune=prune

    def final_time(self,transformer,x):
        # All earlier sublayers would require full outputs; the final sublayer
        # needs only emitted-region queries, while its keys/values stay full.
        assert len(transformer.layers)==1
        attn,ff=transformer.layers[0]
        z=attn.norm(x)
        n,t,_=z.shape;heads=attn.heads
        selected=z[:,self.first:self.last]
        inner=attn.to_qkv.out_features//3
        # Keep all K/V, but avoid projecting/rotating unused queries.
        q=F.linear(selected,attn.to_qkv.weight[:inner]).reshape(n,self.last-self.first,heads,-1).transpose(1,2)
        k,v=F.linear(z,attn.to_qkv.weight[inner:]).reshape(n,t,2,heads,-1).permute(2,0,3,1,4).unbind(0)
        q=attn.rotary_embed.rotate_queries_or_keys(q,offset=self.first)
        k=attn.rotary_embed.rotate_queries_or_keys(k)
        out=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        selected=z[:,self.first:self.last]
        gates=attn.to_gates(selected).sigmoid().transpose(1,2).unsqueeze(-1)
        out=(out*gates).transpose(1,2).reshape(n,self.last-self.first,-1)
        x=x[:,self.first:self.last]+attn.to_out(out)
        return transformer.norm(x+ff(x))

    def forward(self,spec):
        # spec B,T,(frequency*real/imag), mono and one output head.
        x=self.model.band_split(spec)
        b,t,bands,dim=x.shape
        for i,block in enumerate(self.model.layers):
            assert len(block)==2
            temporal,frequency=block
            x=x.permute(0,2,1,3).reshape(b*bands,t,dim)
            if self.prune and i==len(self.model.layers)-1:
                x=self.final_time(temporal,x);t=self.last-self.first
            else:x=temporal(x)
            x=x.reshape(b,bands,t,dim).permute(0,2,1,3).reshape(b*t,bands,dim)
            x=frequency(x).reshape(b,t,bands,dim)
        x=self.model.final_norm(x)
        mask=self.model.mask_estimators[0](x).reshape(b,t,1025,2)
        original=spec[:,self.first:self.last] if self.prune else spec
        original=original.reshape(b,t,1025,2)
        re=original[...,0]*mask[...,0]-original[...,1]*mask[...,1]
        im=original[...,0]*mask[...,1]+original[...,1]*mask[...,0]
        return torch.stack((re,im),dim=-1).permute(0,2,1,3).contiguous()


class Frontend:
    def __init__(self,past,step=.25,future=.125):
        self.n=round((past+step+future)*48000);self.a=round(past*48000);self.emit=round(step*48000)
        self.frames=self.n//512+1
        # Extra guard frame on each side beyond complete Hann support.
        self.first=max(0,(self.a-1024)//512-1)
        self.last=min(self.frames,math.ceil((self.a+self.emit+1024)/512)+1)
        self.window=torch.hann_window(2048)
    def analysis(self,wave):
        s=torch.stft(wave,2048,hop_length=512,window=self.window,return_complex=True)
        return torch.view_as_real(s).permute(0,2,1,3).reshape(1,self.frames,2050).contiguous()
    def synthesis(self,result,prune):
        first=self.first if prune else 0
        length=(self.last-self.first-1)*512 if prune else self.n
        y=torch.istft(torch.view_as_complex(result.contiguous()),2048,hop_length=512,window=self.window,length=length)
        start=self.a-first*512
        return y[:,start:start+self.emit].clone()


def agreement(y,ref):
    a=y.detach().numpy().astype('d');b=ref.detach().numpy().astype('d');e=a-b
    energy=float(np.sum(b*b));noise=float(np.sum(e*e))
    return {'peak_error':float(np.max(np.abs(e))),'agreement_snr_db':None if noise==0 else float(10*np.log10(max(energy,1e-30)/noise))}


def timing(call,waves,emit,period):
    call(waves[0]);call(waves[0]);wall=[];cpu=[]
    for wave in waves:
        c,t=time.process_time(),time.perf_counter();y=call(wave)
        wall.append(time.perf_counter()-t);cpu.append(time.process_time()-c)
        assert y.shape[-1]==emit and torch.isfinite(y).all()
    return {'wall_seconds':wall,'cpu_seconds':cpu,'median_wall_ms':statistics.median(wall)*1000,
        'p95_wall_ms':float(np.percentile(wall,95))*1000,'median_cpu_seconds_per_output_second':statistics.median(cpu)/period}


def main():
    p=argparse.ArgumentParser();p.add_argument('--past',type=float,nargs='+',default=[1.2,2.,3.,4.]);p.add_argument('--calls',type=int,default=30)
    p.add_argument('--onnx',action='store_true');p.add_argument('--compile',action='store_true');p.add_argument('--jit',action='store_true')
    p.add_argument('--validation-only',action='store_true')
    p.add_argument('--pruned-only',action='store_true')
    p.add_argument('--output-ms',type=float,default=250.);p.add_argument('--lookahead-ms',type=float,default=125.)
    p.add_argument('--report',type=Path,default=ROOT/'validation-output/bs-optimization-2026-10-28/single-run.json')
    args=p.parse_args()
    if args.onnx and ort is None:p.error('--onnx requires onnxruntime')
    if args.calls<3 or min(args.past)<0 or args.output_ms<=0:p.error('Use at least 3 calls, nonnegative past and positive output duration')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    if ort is not None:ort.disable_telemetry_events()
    mods=sizing.load_sources();cfg=next(c for c in sizing.configs() if c['label']=='BS-64-compact-nonlinear-mask');model=sizing.make_model(mods,cfg).eval()
    dest=ROOT/'validation-output/bs-optimization-2026-10-28';dest.mkdir(exist_ok=True)
    report={'note':'Untrained 1.13M BS pilot, mono48k FP32 one CPU thread, output/lookahead specified below, full noncausal context. Exact final-query/frequency/decoder pruning and partial ISTFT. No weights changed. Quality claims only through FP32 equivalence, not trained dereverb scoring.',
        'source_revision':sizing.REV,'config':cfg,'torch':torch.__version__,'ort':ort.__version__ if ort is not None else None,
        'output_ms':args.output_ms,'lookahead_ms':args.lookahead_ms,'rows':[],'errors':[]}
    report_path=args.report;report_path.parent.mkdir(exist_ok=True,parents=True)
    def save():report_path.write_text(json.dumps(report,indent=2)+'\n')
    with torch.inference_mode():
        for past in args.past:
            front=Frontend(past,args.output_ms/1000,args.lookahead_ms/1000);waves=[torch.randn(1,front.n)*.05 for _ in range(args.calls)]
            stock=lambda w:model(w)[...,front.a:front.a+front.emit].reshape(1,-1).clone()
            refs=[stock(w) for w in waves[:3]]
            checks=[(f'random-{i}',wave,ref) for i,(wave,ref) in enumerate(zip(waves[:3],refs))]
            generator=torch.Generator().manual_seed(985)
            for name,level in [('silence',0.),('very-quiet',.0001),('loud',.5)]:
                wave=torch.randn(1,front.n,generator=generator)*level
                checks.append((name,wave,stock(wave)))
            source=ROOT/'validation-output/exact-input-2026-10-26/snippet_clean.flac'
            if source.exists():
                import soundfile as sf
                samples,rate=sf.read(source,dtype='float32');assert rate==48000
                start=round(5.6*48000)-front.a
                if start>=0 and start+front.n<=len(samples):
                    wave=torch.from_numpy(samples[start:start+front.n].copy())[None]
                    checks.append(('user-aspiration-context',wave,stock(wave)))
                    report['user_input_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
            candidates={'stock':stock}
            for prune in ([True] if args.pruned_only else [False,True]):
                graph=SpectralGraph(model,front.frames,front.first,front.last,prune).eval()
                label='pruned' if prune else 'full'
                run=lambda w,g=graph,p=prune:front.synthesis(g(front.analysis(w)),p)
                candidates['torch-'+label]=run
                if args.jit:
                    sample=front.analysis(waves[0]);graph(sample)
                    traced=torch.jit.freeze(torch.jit.trace(graph,sample,check_trace=False))
                    candidates['jit-'+label]=lambda w,g=traced,p=prune:front.synthesis(g(front.analysis(w)),p)
                if args.onnx:
                    sample=front.analysis(waves[0]);graph(sample);path=dest/f'past{past}-{label}.onnx'
                    torch.onnx.export(graph,(sample,),str(path),input_names=['spec'],output_names=['enhanced'],opset_version=18,dynamo=False)
                    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
                    options.add_session_config_entry('session.intra_op.allow_spinning','0');options.add_session_config_entry('session.inter_op.allow_spinning','0')
                    session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
                    candidates['ort-'+label]=lambda w,s=session,p=prune:front.synthesis(torch.from_numpy(s.run(None,{'spec':front.analysis(w).numpy()})[0]),p)
                if args.compile:
                    try:
                        compile_graph=copy.deepcopy(graph)
                        for module in compile_graph.modules():
                            if hasattr(module,'attend') and hasattr(module,'to_qkv'):
                                module.attend=DirectAttend()
                        torch._dynamo.reset()
                        compiled=torch.compile(compile_graph,fullgraph=True,dynamic=False)
                        print('compiling',past,label,flush=True)
                        compiled(front.analysis(waves[0]))
                        candidates['compiled-'+label]=lambda w,g=compiled,p=prune:front.synthesis(g(front.analysis(w)),p)
                    except Exception as error:
                        report['errors'].append({'past_seconds':past,'variant':'compiled-'+label,'error':str(error)})
                        print('compile failed',past,label,type(error).__name__,str(error)[:300],flush=True)
                        save()
            for label,call in candidates.items():
                row={'past_seconds':past,'variant':label,'frames':front.frames,'needed_frames':front.last-front.first,'agreement':[]}
                for name,wave,ref in checks:
                    y=call(wave);m={'case':name,**agreement(y,ref)};row['agreement'].append(m)
                    assert m['peak_error']<2e-6 and (m['agreement_snr_db'] is None or m['agreement_snr_db']>95),(label,m)
                if not args.validation_only:
                    row['timing']=timing(call,waves,front.emit,args.output_ms/1000)
                report['rows'].append(row);save()
                print(past,label,row.get('timing',{}).get('median_wall_ms'),row.get('timing',{}).get('median_cpu_seconds_per_output_second'),row['agreement'][0],flush=True)
    save();print('PASS',report_path)


if __name__=='__main__':main()
