"""Paired-audio TBPTT adapter for the cacheable prototype; existing data/loss retained."""
from contextlib import nullcontext
import math
import torch
from .cached import CausalWOLA
from .framing import FFT_SIZE,HOP


def optimize_cached_sequence(model,noisy,target,optimizer,loss_fn,*,warmup_blocks=8,
                             supervised_blocks=8,tbptt_blocks=4,gradient_accumulation=1,
                             max_grad_norm=None,autocast_dtype=None,scaler=None,on_optimizer_step=None):
    if noisy.ndim!=2 or noisy.shape!=target.shape or noisy.device!=target.device:
        raise ValueError('Aligned mono [batch,samples] pair required')
    if warmup_blocks<0 or min(supervised_blocks,tbptt_blocks,gradient_accumulation)<1:
        raise ValueError('Invalid sequence lengths')
    n=model.layout.output_samples;delay=FFT_SIZE-HOP
    # Real right context drains WOLA to the exact end of the supervised interval.
    right_blocks=math.ceil(delay/n)
    blocks=warmup_blocks+supervised_blocks+right_blocks
    if noisy.shape[-1]<blocks*n:
        raise ValueError('Sequence needs complete warmup/scored blocks and real WOLA right context')
    model.train();front=CausalWOLA(model.layout).to(noisy.device)
    cache=model.initial_state(noisy.shape[0],device=noisy.device)
    audio_state=front.initial_state(noisy.shape[0],device=noisy.device)
    amp=lambda:torch.autocast(device_type=noisy.device.type,dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
    for i in range(warmup_blocks):
        with torch.no_grad(),amp():
            spec,analysis=front.analyze(noisy[:,i*n:(i+1)*n],audio_state)
            enhanced,cache=model(spec,cache)
            _,audio_state=front.synthesize(enhanced,analysis,audio_state)
    score_start=warmup_blocks*n;score_end=(warmup_blocks+supervised_blocks)*n
    starts=list(range(warmup_blocks,blocks,tbptt_blocks))
    losses=[];updates=0;samples=0
    for group,first in enumerate(starts):
        bucket_start=(group//gradient_accumulation)*gradient_accumulation
        bucket_size=min(gradient_accumulation,len(starts)-bucket_start)
        if group==bucket_start:optimizer.zero_grad(set_to_none=True)
        last=min(blocks,first+tbptt_blocks);outputs=[]
        with amp():
            for i in range(first,last):
                spec,analysis=front.analyze(noisy[:,i*n:(i+1)*n],audio_state)
                enhanced,cache=model(spec,cache)
                out,audio_state=front.synthesize(enhanced,analysis,audio_state)
                outputs.append(out)
        timeline_start=first*n-delay
        lo=max(score_start,timeline_start);hi=min(score_end,last*n-delay)
        if hi<=lo:
            raise ValueError('TBPTT group contains no scored samples; increase tbptt_blocks for this chunk size')
        prediction=torch.cat(outputs,dim=-1)[:,lo-timeline_start:hi-timeline_start]
        with torch.autocast(device_type=noisy.device.type,enabled=False):
            loss=loss_fn(prediction.float(),target[:,lo:hi].float())
        if loss.ndim!=0 or not torch.isfinite(loss):raise ValueError('Finite scalar loss required')
        scaled=loss/bucket_size
        if scaler is None:scaled.backward()
        else:scaler.scale(scaled).backward()
        cache=cache.detach();audio_state=audio_state.detach()
        if group==bucket_start+bucket_size-1:
            if scaler is not None:scaler.unscale_(optimizer)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_grad_norm,error_if_nonfinite=scaler is None)
            updated=True
            if scaler is None:optimizer.step()
            else:
                previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
                updated=scaler.get_scale()>=previous
            if updated:
                updates+=1
                if on_optimizer_step is not None:on_optimizer_step()
        losses.append(float(loss.detach()));samples+=(hi-lo)*noisy.shape[0]
    return {'losses':losses,'optimizer_updates':updates,'supervised_samples':samples,
            'final_cache':cache,'final_audio_state':audio_state,'right_context_blocks':right_blocks}


@torch.no_grad()
def render_cached_recording(model,wave):
    """Offline chronological stream, zero-padded EOF drain, PDC prefix removed."""
    if wave.ndim!=2 or wave.shape[-1]<1:raise ValueError('Nonempty mono [batch,samples] audio required')
    model.eval();n=model.layout.output_samples;delay=FFT_SIZE-HOP
    total=math.ceil((wave.shape[-1]+delay)/n)*n
    source=torch.nn.functional.pad(wave,(0,total-wave.shape[-1]))
    front=CausalWOLA(model.layout).to(wave.device);cache=None;audio_state=front.initial_state(wave.shape[0],device=wave.device)
    outputs=[]
    for raw in source.split(n,dim=-1):
        spec,analysis=front.analyze(raw,audio_state);enhanced,cache=model(spec,cache)
        audio,audio_state=front.synthesize(enhanced,analysis,audio_state);outputs.append(audio)
    return torch.cat(outputs,dim=-1)[:,delay:delay+wave.shape[-1]],cache
