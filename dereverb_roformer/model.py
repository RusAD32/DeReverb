"""Regular BS pilot and a gated recurrent-memory hybrid, with explicit stream state."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F
from .source import REVISION, load_backbone
from .framing import BINS, HOP, SAMPLE_RATE, ChunkLayout


def frequency_split(count: int):
    if not 2 <= count <= BINS:
        raise ValueError('Unsupported number of bands')
    edges = [round(math.expm1(i*math.log(BINS+1)/count)) for i in range(count+1)]
    edges[0], edges[-1] = 0, BINS
    for i in range(1, count):
        edges[i] = min(BINS-(count-i), max(edges[i], edges[i-1]+1))
    return tuple(b-a for a, b in zip(edges[:-1], edges[1:]))


@dataclass(frozen=True)
class ModelConfig:
    dim: int = 64
    depth: int = 2
    bands: int = 32
    heads: int = 4
    dim_head: int = 16
    mask_depth: int = 2
    mlp_expansion: int = 2
    memory_dim: int = 64
    memory_slots: int = 4
    memory_min_tau: float = .25
    memory_max_tau: float = 4.

    def __post_init__(self):
        dimensions = [v for k,v in asdict(self).items() if k not in ['memory_min_tau','memory_max_tau']]
        if any(not isinstance(v,int) or isinstance(v,bool) or v<1 for v in dimensions) or self.dim_head % 2:
            raise ValueError('Positive integer sizes and an even rotary head dimension required')
        if not all(math.isfinite(t) and t>0 for t in [self.memory_min_tau,self.memory_max_tau]):
            raise ValueError('Positive finite memory timescales required')
        if self.memory_max_tau < self.memory_min_tau:
            raise ValueError('Memory timescale bounds reversed')


class DirectAttend(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.)


class MemoryRead(nn.Module):
    """Separate gated cross-attention makes gate zero exactly preserve the backbone."""
    def __init__(self, config: ModelConfig, norm):
        super().__init__()
        d, h, slots = config.dim, config.memory_dim, config.memory_slots
        self.heads, self.slots = config.heads, slots
        self.query_norm = norm(d)
        self.memory_norm = norm(h)
        self.to_tokens = nn.Linear(h, slots*d, bias=False)
        self.slot_embeddings = nn.Parameter(torch.randn(slots, d)*.02)
        self.to_q = nn.Linear(d, config.heads*config.dim_head, bias=False)
        self.to_kv = nn.Linear(d, 2*config.heads*config.dim_head, bias=False)
        self.to_out = nn.Linear(config.heads*config.dim_head, d, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, state):
        b, bands, h = state.shape
        n, frames, dim = x.shape
        memory = self.to_tokens(self.memory_norm(state)).reshape(b*bands, self.slots, dim)
        memory = memory+self.slot_embeddings
        q = self.to_q(self.query_norm(x)).reshape(n, frames, self.heads, -1).transpose(1, 2)
        k, v = self.to_kv(memory).reshape(n, self.slots, 2, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        out = self.to_out(out.transpose(1, 2).reshape(n, frames, -1))
        return x+self.gate.tanh().to(x.dtype)*out


class BSPrototype(nn.Module):
    def __init__(self, config: ModelConfig | None = None, *, hybrid=False, stage_memory=False):
        super().__init__()
        self.config = config or ModelConfig()
        self.hybrid = hybrid
        if stage_memory and not hybrid:
            raise ValueError('Stage memory requires a hybrid')
        self.stage_memory = stage_memory
        c, source = self.config, load_backbone()
        self.backbone = source.BSRoformer(
            dim=c.dim, depth=c.depth, stereo=False, num_stems=1,
            time_transformer_depth=1, freq_transformer_depth=1, linear_transformer_depth=0,
            freqs_per_bands=frequency_split(c.bands), heads=c.heads, dim_head=c.dim_head,
            flash_attn=True, attn_dropout=0., ff_dropout=0., zero_dc=False,
            stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048,
            mask_estimator_depth=c.mask_depth, mlp_expansion_factor=c.mlp_expansion,
            use_torch_checkpoint=False, skip_connection=False)
        # Same CPU/CUDA SDPA math, without the deprecated CUDA context wrapper.
        for module in self.backbone.modules():
            if hasattr(module, 'attend') and hasattr(module, 'to_qkv'):
                module.attend = DirectAttend()
        if hybrid:
            memories = [nn.GRU(c.dim, c.memory_dim, batch_first=True)
                        for _ in range(c.depth if stage_memory else 1)]
            if stage_memory:
                self.stage_memories = nn.ModuleList(memories)
            else:
                self.memory = memories[0]
            # Seed several retention timescales, rather than a default z~0.5
            # which initially forgets in a few 10.67ms spectral frames. Gates
            # remain learned and input-dependent; these are NOT guaranteed
            # effective memory durations after training.
            taus = torch.logspace(math.log10(c.memory_min_tau), math.log10(c.memory_max_tau), c.memory_dim)
            update_bias = torch.logit(torch.exp(-(HOP/SAMPLE_RATE)/taus))
            with torch.no_grad():
                for memory in memories:
                    memory.bias_ih_l0[c.memory_dim:2*c.memory_dim].copy_(update_bias)
                    memory.bias_hh_l0[c.memory_dim:2*c.memory_dim].zero_()
            self.memory_reads = nn.ModuleList([MemoryRead(c, source.RMSNorm) for _ in range(c.depth)])

    def contract(self):
        contract = {'format': 1, 'kind': 'hybrid' if self.hybrid else 'regular',
                'source_revision': REVISION, 'config': asdict(self.config),
                'sample_rate': 48000, 'fft_size': 2048, 'hop': 512,
                'memory_update': 'once per newly emitted spectral frame, pre-attention features',
                'state_dtype': 'float32', 'analysis_padding': 'global-clock constant-zero boundaries'}
        if self.stage_memory:
            contract.update(memory_topology='independent GRU per stage',
                            memory_update='once per newly emitted spectral frame, input features of each stage')
        return contract

    def state_shape(self, batch):
        return ((batch, self.config.depth, self.config.bands, self.config.memory_dim)
                if self.stage_memory else (batch, self.config.bands, self.config.memory_dim))

    def initial_state(self, batch, *, device=None):
        if not self.hybrid:
            return None
        device = device if device is not None else next(self.parameters()).device
        return torch.zeros(self.state_shape(batch), device=device, dtype=torch.float32)

    @staticmethod
    def reset_lanes(state, reset_mask):
        if state is None or reset_mask is None:
            return state
        if reset_mask.ndim != 1 or reset_mask.shape[0] != state.shape[0]:
            raise ValueError('reset_mask must have one flag per batch lane')
        return state.masked_fill(reset_mask.to(device=state.device, dtype=torch.bool).reshape(
            state.shape[0], *([1]*(state.ndim-1))), 0.)

    @staticmethod
    def _selected_temporal(transformer, x, first, last):
        # The only temporal sublayer can omit unused queries/FFN outputs.
        if len(transformer.layers) != 1:
            raise ValueError('Prototype requires one temporal sublayer')
        attn, ff = transformer.layers[0]
        z = attn.norm(x)
        n, frames, _ = z.shape
        selected = z[:, first:last]
        inner = attn.to_qkv.out_features//3
        q = F.linear(selected, attn.to_qkv.weight[:inner]).reshape(n, last-first, attn.heads, -1).transpose(1, 2)
        k, v = F.linear(z, attn.to_qkv.weight[inner:]).reshape(n, frames, 2, attn.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q = attn.rotary_embed.rotate_queries_or_keys(q, offset=first)
        k = attn.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        out = out*attn.to_gates(selected).sigmoid().transpose(1, 2).unsqueeze(-1)
        out = attn.to_out(out.transpose(1, 2).reshape(n, last-first, -1))
        x = x[:, first:last]+out
        return transformer.norm(x+ff(x))

    def prediction(self, spec, state, layout: ChunkLayout, *, prune=True, use_memory=True):
        if spec.ndim != 3 or spec.shape[1] != layout.frames or spec.shape[2] != BINS*2:
            raise ValueError('Expected [batch, layout.frames, 2050] spectral window')
        if self.hybrid and (state is None or state.shape != self.state_shape(spec.shape[0])):
            raise ValueError('Hybrid prediction requires matching explicit state')
        x = self.backbone.band_split(spec)
        committed = x[:, layout.past_frames:layout.past_frames+layout.output_frames]
        b, frames, bands, dim = x.shape
        stage_committed = []
        for i, (temporal, frequency) in enumerate(self.backbone.layers):
            if self.stage_memory:
                # Capture only new centers, before query pruning. Deeper inputs
                # include the previous stage's contextual processing, within the
                # same bounded raw lookahead as prediction. Never commit the
                # overlapping past or the explicit future centers again.
                stage_committed.append(x[:, layout.past_frames:layout.past_frames+layout.output_frames])
            x = x.permute(0, 2, 1, 3).reshape(b*bands, frames, dim)
            if prune and i == self.config.depth-1:
                x = self._selected_temporal(temporal, x, layout.first_needed, layout.last_needed)
                frames = layout.last_needed-layout.first_needed
            else:
                x = temporal(x)
            if self.hybrid and use_memory:
                x = self.memory_reads[i](x, state[:, i] if self.stage_memory else state)
            x = x.reshape(b, bands, frames, dim).permute(0, 2, 1, 3).reshape(b*frames, bands, dim)
            x = frequency(x).reshape(b, frames, bands, dim)
        mask = self.backbone.mask_estimators[0](self.backbone.final_norm(x)).reshape(b, frames, BINS, 2)
        original = spec[:, layout.first_needed:layout.last_needed] if prune else spec
        original = original.reshape(b, frames, BINS, 2)
        real = original[..., 0]*mask[..., 0]-original[..., 1]*mask[..., 1]
        imag = original[..., 0]*mask[..., 1]+original[..., 1]*mask[..., 0]
        enhanced = torch.stack((real, imag), dim=-1).permute(0, 2, 1, 3).contiguous()
        return enhanced, torch.stack(stage_committed, dim=1) if self.stage_memory else committed

    def advance_memory(self, committed, state):
        if not self.hybrid:
            return None
        if self.stage_memory:
            if committed.ndim != 5 or committed.shape[1] != self.config.depth or state.shape != self.state_shape(committed.shape[0]):
                raise ValueError('Incorrect stage features or memory state shape')
            return torch.stack([self._advance_one(committed[:, i], state[:, i], memory)
                                for i, memory in enumerate(self.stage_memories)], dim=1)
        return self._advance_one(committed, state, self.memory)

    def _advance_one(self, committed, state, memory):
        b, frames, bands, dim = committed.shape
        if state.shape != (b, bands, self.config.memory_dim):
            raise ValueError('Incorrect memory state shape')
        # AMP backbone is allowed; persistent recurrence is deliberately FP32.
        with torch.autocast(device_type=committed.device.type, enabled=False):
            x = committed.float().permute(0, 2, 1, 3).reshape(b*bands, frames, dim)
            initial = state.float().reshape(1, b*bands, self.config.memory_dim).contiguous()
            _, hidden = memory(x, initial)
        return hidden.reshape(b, bands, self.config.memory_dim)

    @torch.no_grad()
    def warmup_chunk(self, spec, state, layout):
        if not self.hybrid:
            return None
        if state is None:
            state = self.initial_state(spec.shape[0], device=spec.device)
        if self.stage_memory:
            _, features = self.prediction(spec, state, layout)
            return self.advance_memory(features, state)
        features = self.backbone.band_split(spec[:, layout.past_frames:layout.past_frames+layout.output_frames])
        return self.advance_memory(features, state)

    def forward(self, spec, state, layout, *, reset_mask=None, prune=True,
                use_memory=True, update_memory=True):
        if self.hybrid and state is None:
            state = self.initial_state(spec.shape[0], device=spec.device)
        state = self.reset_lanes(state, reset_mask)
        enhanced, committed = self.prediction(spec, state, layout, prune=prune, use_memory=use_memory)
        new_state = self.advance_memory(committed, state) if self.hybrid and update_memory else state
        return enhanced, new_state


class PredictionGraph(nn.Module):
    """Compile/export prediction separately; the GRU remains explicit native FP32."""
    def __init__(self, model, layout, *, prune=True, use_memory=True):
        super().__init__()
        self.model, self.layout = model, layout
        self.prune, self.use_memory = prune, use_memory

    def forward(self, spec, state):
        return self.model.prediction(spec, state, self.layout, prune=self.prune, use_memory=self.use_memory)
