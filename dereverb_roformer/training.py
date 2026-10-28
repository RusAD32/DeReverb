"""Adapter for the existing paired-data generator, loss and optimizer.

No replacement dataset, RIR policy, denoising target, or objective is introduced.
"""
from __future__ import annotations
from contextlib import nullcontext
import math
import torch
from .framing import HOP, ChunkFrontend, ChunkLayout


def optimize_sequence(model, noisy, target, layout: ChunkLayout, optimizer, loss_fn, *,
                      warmup_blocks=8, tbptt_blocks=4, max_grad_norm=None,
                      autocast_dtype=None, scaler=None, supervised_blocks=None,
                      on_optimizer_step=None, gradient_accumulation=1):
    """Optimize complete TBPTT groups; concatenate emitted chunks for existing loss.

    Input is an aligned 48k mono pair [batch,samples], same recording per lane.
    A new call starts new streams. State carries through blocks, detaches at
    optimizer updates, and is never carried between unrelated shuffled examples.
    The caller controls the existing scheduler/EMA using returned update counts.
    """
    if noisy.ndim != 2 or noisy.shape != target.shape or noisy.device != target.device:
        raise ValueError('Expected aligned mono [batch,samples] input/target on the same device')
    if warmup_blocks < 0 or tbptt_blocks < 1 or gradient_accumulation < 1:
        raise ValueError('Invalid warmup/TBPTT length')
    blocks = math.ceil(noisy.shape[-1]/layout.output_samples)
    if supervised_blocks is not None:
        if supervised_blocks < 1:
            raise ValueError('supervised_blocks must be positive')
        required = (warmup_blocks+supervised_blocks)*layout.output_samples+layout.lookahead_frames*HOP
        if noisy.shape[-1] < required:
            raise ValueError('Sequence must include warmup, supervised blocks and real right lookahead')
        blocks = warmup_blocks+supervised_blocks
    if blocks <= warmup_blocks:
        raise ValueError('Recording contains no supervised samples after warmup')
    model.train()
    frontend = ChunkFrontend().to(noisy.device)
    # Analysis of data only is shared; trainable encoder operations stay in each chunk graph.
    spectrum = frontend.analyze_recording(noisy.detach(), layout)
    state = model.initial_state(noisy.shape[0], device=noisy.device)
    losses, updates, supervised, attempted = [], 0, 0, 0
    amp = lambda: torch.autocast(device_type=noisy.device.type, dtype=autocast_dtype) if autocast_dtype is not None else nullcontext()
    for block in range(warmup_blocks):
        if model.hybrid:
            window = frontend.spectral_window(spectrum, block*layout.output_frames, layout)
            with amp():
                state = model.warmup_chunk(window, state, layout)
    group_starts = list(range(warmup_blocks, blocks, tbptt_blocks))
    for group_index, first in enumerate(group_starts):
        bucket_start = (group_index//gradient_accumulation)*gradient_accumulation
        bucket_size = min(gradient_accumulation, len(group_starts)-bucket_start)
        if group_index == bucket_start:
            optimizer.zero_grad(set_to_none=True)
        predictions = []
        with amp():
            for block in range(first, min(blocks, first+tbptt_blocks)):
                window = frontend.spectral_window(spectrum, block*layout.output_frames, layout)
                enhanced, state = model(window, state, layout)
                predictions.append(frontend.synthesize(enhanced, layout))
        start = first*layout.output_samples
        end = min(noisy.shape[-1], min(blocks, first+tbptt_blocks)*layout.output_samples)
        prediction = torch.cat(predictions, dim=-1)[:, :end-start]
        # Keep spectral/loudness losses in FP32; retain the user's actual loss_fn.
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            loss = loss_fn(prediction.float(), target[:, start:end].float())
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError('Existing loss must return a finite scalar')
        scaled_loss = loss/bucket_size
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()
        # Truncate history independently of optimizer accumulation frequency.
        if state is not None:
            state = state.detach()
        attempted += 1
        if group_index == bucket_start+bucket_size-1:
            if scaler is not None:
                scaler.unscale_(optimizer)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=scaler is None)
            did_update = True
            if scaler is not None:
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                did_update = scaler.get_scale() >= previous_scale
            else:
                optimizer.step()
            if did_update:
                updates += 1
                if on_optimizer_step is not None:
                    on_optimizer_step()
        losses.append(float(loss.detach()))
        supervised += (end-start)*noisy.shape[0]
    return {'losses': losses, 'optimizer_updates': updates,
            'attempted_groups': attempted, 'supervised_samples': supervised, 'final_state': state}


@torch.no_grad()
def render_recording(model, wave, layout: ChunkLayout, *, use_memory=True, reset_every_block=False):
    """Chronological evaluation with preserved global phase and optional memory ablations."""
    model.eval()
    frontend = ChunkFrontend().to(wave.device)
    spectrum = frontend.analyze_recording(wave, layout)
    state = model.initial_state(wave.shape[0], device=wave.device)
    results = []
    for block in range(math.ceil(wave.shape[-1]/layout.output_samples)):
        if reset_every_block:
            state = model.initial_state(wave.shape[0], device=wave.device)
        window = frontend.spectral_window(spectrum, block*layout.output_frames, layout)
        enhanced, state = model(window, state, layout, use_memory=use_memory)
        results.append(frontend.synthesize(enhanced, layout))
    return torch.cat(results, dim=-1)[:, :wave.shape[-1]], state
