#!/usr/bin/env python3
"""Exact cached versus dependency-pruned uncached chunk-causal BS CPU cost."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'build/cached-roformer-inductor-cache'))
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
import torch
from torch import nn
from dereverb_roformer.cached import CachedBSPrototype,CacheLayout,CausalWOLA


class RecomputeGraph(nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,spec):return self.model.sequence(spec,last_chunk_only=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--past',type=int,nargs='+',default=[94,188,376])
    p.add_argument('--chunks',type=int,nargs='+',default=[24])
    p.add_argument('--calls',type=int,default=100)
    p.add_argument('--compile',action='store_true')
    p.add_argument('--report',type=Path,default=ROOT/'validation/cached-roformer-benchmark-2026-10-29.json')
    args=p.parse_args()
    if args.calls<5:p.error('At least five timed calls required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    report={'purpose':'Untrained cost and exact cache/reference validation; no trained quality, Intel, CUDA or VST claim',
            'platform':platform.platform(),'torch':torch.__version__,'threads':1,'sample_rate':48000,
            'included':'Current causal FFT, model, cache/history update, continuous WOLA and output. Compile, warmup, checks and raw source slicing excluded. Recompute baseline caches input spectra and prunes unused outputs at every neural stage.',
            'prototype_sha256':hashlib.sha256((ROOT/'dereverb_roformer/cached.py').read_bytes()).hexdigest(),
            'calls':args.calls,'rows':[],'errors':[]}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    def save():args.report.write_text(json.dumps(report,indent=2)+'\n')
    with torch.inference_mode():
        for chunk in args.chunks:
            for past in args.past:
                torch.manual_seed(42)
                layout=CacheLayout(past,chunk);model=CachedBSPrototype(layout=layout).eval();front=CausalWOLA(layout)
                history=model.recompute_past_frames
                warmup=max(12,math.ceil(history/chunk)+2)
                waves=torch.randn(1,(args.calls+warmup)*layout.output_samples)*.05
                runners={'cached':model,'recompute':RecomputeGraph(model).eval()}
                # Prime rotary buffers before compilation.
                state=model.initial_state(1);audio_state=front.initial_state(1)
                spec,_=front.analyze(waves[:,:layout.output_samples],audio_state)
                runners['cached'](spec,state)
                runners['recompute'](torch.randn(1,history+chunk,2050)*.05)
                for strategy,graph in runners.items():
                    backends={'eager':graph}
                    if args.compile:
                        try:
                            torch._dynamo.reset()
                            compiled=torch.compile(graph,fullgraph=True,dynamic=False)
                            print('compiling',chunk,past,strategy,flush=True);started=time.perf_counter()
                            if strategy=='cached':compiled(spec,state)
                            else:compiled(torch.randn(1,history+chunk,2050)*.05)
                            print('compiled seconds',round(time.perf_counter()-started,2),flush=True)
                            backends['compiled']=compiled
                        except Exception as error:
                            report['errors'].append({'chunk':chunk,'past':past,'strategy':strategy,'error':str(error)})
                            print('compile error',str(error)[:180],flush=True)
                    for backend,runner in backends.items():
                        state=model.initial_state(1);audio_state=front.initial_state(1)
                        spectra=torch.zeros(1,history,2050);cpu=[];wall=[];checks=[]
                        for i,raw in enumerate(waves.split(layout.output_samples,dim=-1)):
                            started,used=time.perf_counter(),time.process_time()
                            spec,analysis=front.analyze(raw,audio_state)
                            if strategy=='cached':
                                enhanced,new_state=runner(spec,state)
                            else:
                                window=torch.cat((spectra,spec),dim=1)
                                enhanced=runner(window)
                                spectra=window[:,-history:].contiguous() if history else window[:,:0]
                            audio,new_audio=front.synthesize(enhanced,analysis,audio_state)
                            elapsed,cost=time.perf_counter()-started,time.process_time()-used
                            if i>=warmup:cpu.append(cost);wall.append(elapsed)
                            assert torch.isfinite(audio).all()
                            if i in [warmup,warmup+args.calls-1]:
                                if strategy=='cached':
                                    expected,expected_state=model(spec,state)
                                    error=max(float((a-b).abs().max()) for a,b in zip((*new_state.keys,*new_state.values),(*expected_state.keys,*expected_state.values))) if past else 0.
                                else:
                                    expected=runners['recompute'](window);error=0.
                                peak=float((enhanced-expected).abs().max())
                                assert peak<3e-5 and error<3e-5
                                checks.append({'block':i,'same_state_spec_peak_error':peak,'cache_peak_error':error})
                            if strategy=='cached':state=new_state
                            audio_state=new_audio
                        period=layout.output_samples/48000
                        row={'strategy':strategy,'backend':backend,'layout':layout.contract(),'past_seconds':past*512/48000,
                             'parameters':sum(p.numel() for p in model.parameters()),'cache_bytes_per_stream':model.initial_state(1).bytes(),
                             'recompute_past_frames':history,'warmup_blocks':warmup,'cpu_seconds':cpu,'wall_seconds':wall,
                             'median_cpu_percent_one_core':100*statistics.median(cpu)/period,
                             'mean_cpu_percent_one_core':100*statistics.mean(cpu)/period,
                             'median_call_wall_ms':statistics.median(wall)*1000,'max_call_wall_ms':max(wall)*1000,
                             'calls_exceeding_output_period':sum(x>period for x in wall),'checks':checks}
                        report['rows'].append(row);save()
                        print(chunk,past,strategy,backend,round(row['median_cpu_percent_one_core'],3),round(row['median_call_wall_ms'],3),flush=True)
                # Compare genuinely different execution strategies on a coherent
                # sufficiently warmed sequence, not only compiler versus eager.
                state=model.initial_state(1);audio_state=front.initial_state(1)
                spectra=torch.zeros(1,history,2050)
                for i,raw in enumerate(waves[:,:warmup*layout.output_samples].split(layout.output_samples,dim=-1)):
                    spec,analysis=front.analyze(raw,audio_state);a,state=model(spec,state)
                    window=torch.cat((spectra,spec),dim=1)
                    spectra=window[:,-history:].contiguous() if history else window[:,:0]
                    _,audio_state=front.synthesize(a,analysis,audio_state)
                b=runners['recompute'](window)
                peak=float((a-b).abs().max());assert peak<3e-5
                report.setdefault('strategy_checks',[]).append({'chunk':chunk,'past':past,'spectral_peak_error':peak})
                save()
    save();print('PASS',args.report)


if __name__=='__main__':main()
