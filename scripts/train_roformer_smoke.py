#!/usr/bin/env python3
"""Synthetic wiring test ONLY. Real training reuses the user's existing data and loss."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from dereverb_roformer import BSPrototype, ChunkLayout
from dereverb_roformer.checkpoint import initialize_hybrid,save_checkpoint,load_checkpoint
from dereverb_roformer.training import optimize_sequence


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['regular','hybrid','stage-hybrid'],default='regular')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--init-from',type=Path)
    p.add_argument('--no-amp',action='store_true',help='Disable CUDA autocast for isolation')
    p.add_argument('--steps',type=int,default=2)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--past-frames',type=int,default=28)
    p.add_argument('--out',type=Path,default=ROOT/'validation-output/roformer-training-smoke')
    args=p.parse_args()
    if args.steps<1 or args.batch<1:p.error('Positive steps/batch required')
    if args.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    if args.init_from is not None and args.mode=='regular':p.error('--init-from is regular-to-hybrid weights initialization')
    torch.set_num_threads(1);torch.manual_seed(42)
    model=BSPrototype(hybrid=args.mode!='regular',stage_memory=args.mode=='stage-hybrid').to(args.device)
    if args.init_from is not None:initialize_hybrid(model,args.init_from)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    layout=ChunkLayout(args.past_frames)
    amp_enabled=args.device=='cuda' and not args.no_amp
    scaler=torch.amp.GradScaler('cuda',enabled=amp_enabled)
    length=8*layout.output_samples+layout.lookahead_frames*512
    time_axis=torch.arange(length,device=args.device)/48000
    # Source noise is part of the intended dry signal, not a denoising target.
    clean=(.05*torch.sin(2*torch.pi*150*time_axis)[None].expand(args.batch,-1)
           +.01*torch.randn(args.batch,length,device=args.device))
    delay=1920
    noisy=clean+.3*F.pad(clean[:,:-delay],(delay,0))
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    results=[]
    for step in range(args.steps):
        if args.device=='cuda':torch.cuda.synchronize()
        t=time.perf_counter()
        result=optimize_sequence(model,noisy,clean,layout,optimizer,F.l1_loss,warmup_blocks=4,tbptt_blocks=2,
            max_grad_norm=5,supervised_blocks=4,autocast_dtype=torch.float16 if amp_enabled else None,
            scaler=scaler if amp_enabled else None)
        if args.device=='cuda':torch.cuda.synchronize()
        results.append({'sequence_step':step+1,'losses':result['losses'],'optimizer_updates':result['optimizer_updates'],
                        'seconds':time.perf_counter()-t})
    args.out.mkdir(parents=True,exist_ok=True)
    path=args.out/f'SMOKE_ONLY_{args.mode}.pt'
    save_checkpoint(path,model,optimizer=optimizer,step=sum(r['optimizer_updates'] for r in results),
                    extra={'purpose':'synthetic-smoke-only-not-real-trained-weights','layout':layout.contract()},
                    components={'scaler':scaler})
    restored=BSPrototype(hybrid=model.hybrid,stage_memory=model.stage_memory).to(args.device)
    restored_opt=torch.optim.AdamW(restored.parameters(),lr=1e-4)
    restored_scaler=torch.amp.GradScaler('cuda',enabled=amp_enabled)
    payload=load_checkpoint(path,restored,optimizer=restored_opt,components={'scaler':restored_scaler})
    assert scaler.state_dict()==restored_scaler.state_dict()
    assert payload['step']==sum(r['optimizer_updates'] for r in results)
    report={'purpose':'Wiring test only, not quality validation or the recommended real loss',
            'mode':args.mode,'device':args.device,'amp_enabled':amp_enabled,'contract':model.contract(),'layout':layout.contract(),
            'parameters':sum(p.numel() for p in model.parameters()),'runs':results,
            'checkpoint':str(path),'checkpoint_roundtrip':True,
            'peak_cuda_bytes':torch.cuda.max_memory_allocated() if args.device=='cuda' else None}
    (args.out/f'{args.mode}-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
