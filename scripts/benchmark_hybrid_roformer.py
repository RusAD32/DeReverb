#!/usr/bin/env python3
"""Compare regular and live recurrent-memory BS prototypes on one CPU thread."""
import argparse
import hashlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('TORCHINDUCTOR_CACHE_DIR',str(ROOT/'build/hybrid-inductor-cache'))
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','1')
import torch
import numpy as np
from dereverb_roformer import BSPrototype, ChunkFrontend, ChunkLayout, PredictionGraph
from dereverb_roformer.checkpoint import initialize_hybrid


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calls',type=int,default=40)
    parser.add_argument('--warmup-blocks',type=int,default=12)
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--kinds',nargs='+',choices=['regular','hybrid','stage-hybrid'],
                        default=['regular','hybrid','stage-hybrid'])
    parser.add_argument('--regular-past',type=int,nargs='+',default=[28,56,112,150,188])
    parser.add_argument('--hybrid-past',type=int,nargs='+',default=[0,28,56])
    parser.add_argument('--report',type=Path,default=ROOT/'validation/hybrid-roformer-benchmark-2026-10-28.json')
    args=parser.parse_args()
    if args.calls<5 or args.warmup_blocks<1:parser.error('At least five timed calls and one warmup block required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(42)
    regular=BSPrototype().eval();hybrid=BSPrototype(hybrid=True).eval()
    staged=BSPrototype(hybrid=True,stage_memory=True).eval()
    # Cost must include an ACTIVE memory read, not an optimized-away zero gate.
    for model in [hybrid,staged]:
        initialize_hybrid(model,regular)
        for reader in model.memory_reads:reader.gate.data.fill_(.25)
    models={'regular':regular,'hybrid':hybrid,'stage-hybrid':staged}
    cases=[(kind,p) for kind in args.kinds for p in
           (args.regular_past if kind=='regular' else args.hybrid_past)]
    frontend=ChunkFrontend()
    max_past=max(p for _,p in cases)
    source=torch.randn(1,(args.calls+args.warmup_blocks+3)*24*512+(max_past+16)*512)*.05
    report={'note':'Untrained live-memory prototype CPU benchmark. One thread, mono48k FP32, global hop clock, 256ms outputs/128ms strict raw lookahead. FFT, optimized prediction, native FP32 GRU update and cropped reconstruction included. Compilation/warmup and raw-window view assembly excluded. No trained quality, VST integration or Intel claim.',
            'torch':torch.__version__,'platform':platform.platform(),
            'versions':{n:importlib.metadata.version(n) for n in ['torch','einops','rotary-embedding-torch','beartype']},
            'prototype_sha256':{f:hashlib.sha256((ROOT/'dereverb_roformer'/f).read_bytes()).hexdigest() for f in ['model.py','framing.py','source.py']},'threads':1,'sample_rate':48000,'seed':42,
            'nominal_buffering_ms':384.,'calls':args.calls,'warmup_blocks':args.warmup_blocks,
            'parameters':{k:sum(p.numel() for p in m.parameters()) for k,m in models.items()},
            'contracts':{k:m.contract() for k,m in models.items()},
            'hybrid_state_bytes_per_stream':32*64*4,'benchmark_memory_gate_parameter':.25,
            'state_bytes_per_stream':{k:0 if not m.hybrid else m.initial_state(1).numel()*4 for k,m in models.items()},
            'rows':[],'errors':[]}
    args.report.parent.mkdir(parents=True,exist_ok=True)
    def save():args.report.write_text(json.dumps(report,indent=2)+'\n')
    with torch.inference_mode():
        for kind,past in cases:
            model=models[kind];layout=ChunkLayout(past)
            windows=[frontend.raw_window(source,i*layout.output_frames,layout)
                     for i in range(args.calls+args.warmup_blocks)]
            graph=PredictionGraph(model,layout).eval()
            runners={'eager':graph}
            if args.compile:
                try:
                    torch._dynamo.reset()
                    print('compiling',kind,past,flush=True)
                    runner=torch.compile(graph,fullgraph=True,dynamic=False)
                    sample=frontend.analyze_window(windows[0],layout)
                    started=time.perf_counter();runner(sample,model.initial_state(1))
                    runners['compiled']=runner
                    print('compiled',kind,past,'seconds',round(time.perf_counter()-started,2),flush=True)
                except Exception as error:
                    report['errors'].append({'kind':kind,'past_frames':past,'error':str(error)})
                    print('compile error',kind,past,str(error)[:200],flush=True)
            for backend,runner in runners.items():
                state=model.initial_state(1)
                cpu,wall=[],[]
                checks=[]
                for i,wave in enumerate(windows):
                    t,c=time.perf_counter(),time.process_time()
                    spec=frontend.analyze_window(wave,layout)
                    enhanced,committed=runner(spec,state)
                    new_state=model.advance_memory(committed,state) if model.hybrid else None
                    audio=frontend.synthesize(enhanced,layout)
                    elapsed,used=time.perf_counter()-t,time.process_time()-c
                    if i>=args.warmup_blocks:
                        wall.append(elapsed);cpu.append(used)
                    assert torch.isfinite(audio).all()
                    if state is not None:assert torch.isfinite(new_state).all()
                    if backend=='compiled' and i in [0,args.warmup_blocks,len(windows)-1]:
                        reference,reference_committed=graph(spec,state)
                        reference_audio=frontend.synthesize(reference,layout)
                        reference_state=model.advance_memory(reference_committed,state) if model.hybrid else None
                        peak=float((audio-reference_audio).abs().max())
                        state_peak=0. if state is None else float((new_state-reference_state).abs().max())
                        assert peak<3e-6 and state_peak<3e-6
                        checks.append({'block':i,'waveform_peak_error':peak,'state_peak_error':state_peak})
                    state=new_state
                period=layout.output_samples/48000
                report['rows'].append({'kind':kind,'past_frames':past,'past_seconds':past*512/48000,
                    'layout':layout.contract(),'backend':backend,'cpu_seconds':cpu,'wall_seconds':wall,
                    'median_cpu_percent_one_core':100*statistics.median(cpu)/period,
                    'mean_cpu_percent_one_core':100*sum(cpu)/(len(cpu)*period),
                    'median_call_wall_ms':statistics.median(wall)*1000,
                    'p95_call_wall_ms':float(np.percentile(wall,95))*1000,
                    'max_call_wall_ms':max(wall)*1000,'calls_exceeding_output_period':sum(t>period for t in wall),
                    'compiled_checks':checks,'final_state_rms':None if state is None else float(state.square().mean().sqrt())})
                save()
                print(kind,past,backend,round(report['rows'][-1]['median_cpu_percent_one_core'],3),round(report['rows'][-1]['median_call_wall_ms'],3),flush=True)
    save();print('PASS',args.report)


if __name__=='__main__':main()
