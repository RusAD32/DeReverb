#!/usr/bin/env python3
"""Synthetic wiring/restore only; does not substitute for the existing training recipe."""
from pathlib import Path
import argparse
import json
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from dereverb_roformer.cached import CachedBSPrototype,CacheLayout,initialize_cached
from dereverb_roformer import BSPrototype
from dereverb_roformer.cached_training import optimize_cached_sequence,render_cached_recording
from dereverb_roformer.checkpoint import save_checkpoint,load_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out',type=Path,default=ROOT/'validation-output/cached-roformer-training-smoke')
    p.add_argument('--no-amp',action='store_true')
    args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    torch.manual_seed(42);torch.set_num_threads(1)
    layout=CacheLayout(94,24);model=CachedBSPrototype(layout=layout).to(args.device)
    initialize_cached(model,BSPrototype().to(args.device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,1,gamma=.99)
    use_amp=args.device=='cuda' and not args.no_amp
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    wave=torch.randn(1,9*layout.output_samples,device=args.device)*.05
    noisy=wave+.3*torch.nn.functional.pad(wave[:,:-1920],(1920,0))
    kwargs=dict(warmup_blocks=4,supervised_blocks=4,tbptt_blocks=3,max_grad_norm=5,
                autocast_dtype=torch.float16 if use_amp else None,scaler=scaler if use_amp else None,
                on_optimizer_step=scheduler.step)
    runs=[]
    for _ in range(2):
        result=optimize_cached_sequence(model,noisy,wave,optimizer,torch.nn.functional.l1_loss,**kwargs)
        runs.append({k:v for k,v in result.items() if not k.startswith('final_')})
    args.out.mkdir(parents=True,exist_ok=True);path=args.out/'SMOKE_ONLY_chunk_cached.pt'
    save_checkpoint(path,model,optimizer=optimizer,step=sum(r['optimizer_updates'] for r in runs),
                    components={'scheduler':scheduler,'scaler':scaler},extra={'purpose':'synthetic smoke only'})
    restored=CachedBSPrototype(layout=layout).to(args.device);opt=torch.optim.AdamW(restored.parameters())
    sched=torch.optim.lr_scheduler.StepLR(opt,1,gamma=.99);other_scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    load_checkpoint(path,restored,optimizer=opt,components={'scheduler':sched,'scaler':other_scaler})
    assert scheduler.state_dict()==sched.state_dict() and scaler.state_dict()==other_scaler.state_dict()
    a,_=render_cached_recording(model,noisy);b,_=render_cached_recording(restored,noisy)
    peak=float((a-b).abs().max());assert peak==0.
    report={'purpose':'Synthetic wiring and checkpoint restoration only; not trained quality',
            'device':args.device,'amp':use_amp,'contract':model.contract(),'runs':runs,
            'render_roundtrip_peak_error':peak,'checkpoint':str(path)}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
