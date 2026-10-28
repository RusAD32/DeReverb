#!/usr/bin/env python3
"""Probe CPU SDPA kernel choice on the exact pruned spectral graph."""
import argparse,copy,json
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
import benchmark_bs_optimization as opt
import benchmark_tiny_roformer as sizing


def main():
 p=argparse.ArgumentParser();p.add_argument('--past',type=float,nargs='+',default=[2.]);p.add_argument('--calls',type=int,default=12);p.add_argument('--compile',action='store_true');args=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
 model=sizing.make_model(sizing.load_sources(),next(c for c in sizing.configs() if c['label']=='BS-64-compact-nonlinear-mask')).eval()
 report={'note':'FP32 one-thread kernel-choice probe, full context retained, 250ms output/125ms future. Untrained weights.','rows':[]}
 with torch.inference_mode():
  for past in args.past:
   front=opt.Frontend(past);waves=[torch.randn(1,front.n)*.05 for _ in range(args.calls)]
   stock=lambda w:model(w)[...,front.a:front.a+front.emit].reshape(1,-1).clone()
   graph=opt.SpectralGraph(model,front.frames,front.first,front.last,True)
   direct=copy.deepcopy(graph)
   for m in direct.modules():
    if hasattr(m,'attend') and hasattr(m,'to_qkv'):m.attend=opt.DirectAttend()
   def math_call(w,g=direct):
    with sdpa_kernel(SDPBackend.MATH):return front.synthesis(g(front.analysis(w)),True)
   variants={'stock':stock,'pruned-default':lambda w:front.synthesis(graph(front.analysis(w)),True),'pruned-math':math_call}
   if args.compile:
    torch._dynamo.reset()
    with sdpa_kernel(SDPBackend.MATH):
     compiled=torch.compile(direct,fullgraph=True,dynamic=False)
     print('compiling math',past,flush=True);compiled(front.analysis(waves[0]))
    def compiled_call(w,g=compiled):
     with sdpa_kernel(SDPBackend.MATH):return front.synthesis(g(front.analysis(w)),True)
    variants['compiled-pruned-math']=compiled_call
   for name,call in variants.items():
    comparisons=[opt.agreement(call(w),stock(w)) for w in waves[:3]]
    assert all(c['peak_error']<2e-6 and(c['agreement_snr_db'] is None or c['agreement_snr_db']>95) for c in comparisons)
    row={'past_seconds':past,'variant':name,'agreement':comparisons,'timing':opt.timing(call,waves,12000,.25)};report['rows'].append(row)
    print(past,name,row['timing']['median_wall_ms'],row['timing']['median_cpu_seconds_per_output_second'],comparisons[0],flush=True)
    (opt.ROOT/'validation-output/bs-optimization-2026-10-28/math-probe.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
