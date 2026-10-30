"""Chunk-causal BS-RoFormer with exact, explicit per-stage KV caches.

No recurrent branch. Earlier chunks never attend to later chunks. Training uses
one block-masked sequence; deployment uses the same graph incrementally.
"""
from dataclasses import asdict, dataclass
import math
from typing import NamedTuple
import torch
from torch import nn
import torch.nn.functional as F
from .model import BSPrototype, ModelConfig
from .framing import BINS, FFT_SIZE, HOP, SAMPLE_RATE


@dataclass(frozen=True)
class CacheLayout:
    past_frames: int = 94
    chunk_frames: int = 24

    def __post_init__(self):
        if any(not isinstance(x, int) or isinstance(x, bool) for x in [self.past_frames, self.chunk_frames]):
            raise ValueError('Integer frame counts required')
        if self.past_frames < 0 or self.chunk_frames < 1:
            raise ValueError('Nonnegative history and positive chunk required')

    @property
    def output_samples(self):
        return self.chunk_frames*HOP

    def contract(self):
        return {**asdict(self), 'sample_rate': SAMPLE_RATE, 'fft_size': FFT_SIZE, 'hop': HOP,
                'attention': 'all current chunk and last past_frames of finalized earlier chunks',
                'analysis': 'causal Hann STFT, left prefix fft_size-hop, continuous WOLA',
                'buffering_plus_analysis_ms': 1000*(self.output_samples+FFT_SIZE-HOP)/SAMPLE_RATE}


class KVState(NamedTuple):
    keys: tuple
    values: tuple
    valid: torch.Tensor

    def detach(self):
        return KVState(tuple(x.detach() for x in self.keys),
                       tuple(x.detach() for x in self.values), self.valid)

    def bytes(self):
        return sum(t.numel()*t.element_size() for t in (*self.keys, *self.values, self.valid))


def block_mask(queries, keys, chunk, past):
    start = (queries//chunk)*chunk
    return (keys[None] >= start[:, None]-past) & (keys[None] < start[:, None]+chunk)


class CachedBSPrototype(BSPrototype):
    def __init__(self, config=None, layout=None):
        super().__init__(config or ModelConfig(), hybrid=False)
        self.layout = layout or CacheLayout()

    def contract(self):
        return {**super().contract(), 'kind': 'chunk-cached', 'cache_layout': self.layout.contract(),
                'memory_update': 'append new unrotated per-stage keys/values once; evict oldest',
                'state_dtype': 'float32 KV and boolean validity'}

    def initial_state(self, batch, *, device=None):
        c, p = self.config, self.layout.past_frames
        device = device or next(self.parameters()).device
        shape = (batch*c.bands, c.heads, p, c.dim_head)
        return KVState(tuple(torch.zeros(shape, device=device) for _ in range(c.depth)),
                       tuple(torch.zeros(shape, device=device) for _ in range(c.depth)),
                       torch.zeros(batch, p, device=device, dtype=torch.bool))

    def reset_lanes(self, state, reset_mask):
        if reset_mask is None:
            return state
        if reset_mask.shape != (state.valid.shape[0],):
            raise ValueError('One reset flag required per batch lane')
        reset = reset_mask.to(state.valid.device, dtype=torch.bool)
        rows = reset.repeat_interleave(self.config.bands)[:, None, None, None]
        return KVState(tuple(t.masked_fill(rows, 0.) for t in state.keys),
                       tuple(t.masked_fill(rows, 0.) for t in state.values),
                       state.valid & ~reset[:, None])

    @staticmethod
    def _attend(transformer, x, q, k, v, z, mask, *, query_first=0):
        attn, ff = transformer.layers[0]
        # Store unrotated K, so a fixed relative coordinate system can be reused
        # indefinitely without growing positions or repeated rotation roundoff.
        q = attn.rotary_embed.rotate_queries_or_keys(q, offset=query_first)
        k = attn.rotary_embed.rotate_queries_or_keys(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.)
        y = y*attn.to_gates(z).sigmoid().transpose(1, 2).unsqueeze(-1)
        y = attn.to_out(y.transpose(1, 2).reshape(x.shape))
        x = x+y
        return transformer.norm(x+ff(x))

    def _mask_output(self, x, spec):
        b, t, _, _ = x.shape
        mask = self.backbone.mask_estimators[0](self.backbone.final_norm(x)).reshape(b,t,BINS,2)
        source = spec.reshape(b,t,BINS,2)
        real = source[...,0]*mask[...,0]-source[...,1]*mask[...,1]
        imag = source[...,0]*mask[...,1]+source[...,1]*mask[...,0]
        return torch.stack((real,imag),dim=-1).permute(0,2,1,3).contiguous()

    def forward(self, spec, state=None, *, reset_mask=None, band_features=None):
        c, p = self.config, self.layout.past_frames
        if spec.ndim != 3 or spec.shape[1:] != (self.layout.chunk_frames, BINS*2):
            raise ValueError('Expected exactly one spectral chunk [batch,chunk_frames,2050]')
        b, t, _ = spec.shape
        if state is None:
            state = self.initial_state(b, device=spec.device)
        if state.valid.shape != (b,p) or len(state.keys)!=c.depth or len(state.values)!=c.depth:
            raise ValueError('Cache layout mismatch')
        expected=(b*c.bands,c.heads,p,c.dim_head)
        if any(k.shape!=expected or v.shape!=expected for k,v in zip(state.keys,state.values)):
            raise ValueError('Cache tensor shape mismatch')
        state = self.reset_lanes(state, reset_mask)
        valid = torch.cat((state.valid, torch.ones(b,t,device=spec.device,dtype=torch.bool)),dim=-1)
        allowed = valid.repeat_interleave(c.bands,dim=0)[:,None,None,:]
        x = self.backbone.band_split(spec)
        if band_features is not None:
            if band_features.shape != x.shape:
                raise ValueError('Conditioning must match [batch,frames,bands,dim]')
            x = x+band_features
        new_k, new_v = [], []
        for i,(temporal,frequency) in enumerate(self.backbone.layers):
            x = x.permute(0,2,1,3).reshape(b*c.bands,t,c.dim)
            attn,_ = temporal.layers[0]
            z = attn.norm(x)
            q,k,v = attn.to_qkv(z).reshape(b*c.bands,t,3,c.heads,c.dim_head).permute(2,0,3,1,4).unbind(0)
            k = torch.cat((state.keys[i].to(k.dtype),k),dim=-2)
            v = torch.cat((state.values[i].to(v.dtype),v),dim=-2)
            new_k.append(k[:,:,-p:].float().contiguous() if p else k[:,:,:0].float())
            new_v.append(v[:,:,-p:].float().contiguous() if p else v[:,:,:0].float())
            x = self._attend(temporal,x,q,k,v,z,allowed,query_first=p)
            x = x.reshape(b,c.bands,t,c.dim).permute(0,2,1,3)
            x = frequency(x.reshape(b*t,c.bands,c.dim)).reshape(b,t,c.bands,c.dim)
        next_valid = valid[:,-p:].contiguous() if p else valid[:,:0]
        return self._mask_output(x,spec), KVState(tuple(new_k),tuple(new_v),next_valid)

    def sequence(self, spec, *, last_chunk_only=False, band_features=None):
        """Differentiable, uncached block-masked reference/training path.

        last_chunk_only prunes unused queries/FFNs/frequency processing at EVERY
        stage, recursively retaining only the dependencies of the final chunk.
        A long enough aligned input window reproduces cached current outputs.
        """
        c, layout = self.config, self.layout
        b,t,f = spec.shape
        if f!=BINS*2 or t%layout.chunk_frames:
            raise ValueError('Sequence must contain complete spectral chunks')
        spans = []
        needed = t-layout.chunk_frames if last_chunk_only else 0
        for _ in range(c.depth):
            first = max(0,(needed//layout.chunk_frames)*layout.chunk_frames-layout.past_frames)
            spans.append((first,needed));needed=first
        spans.reverse()
        lo = spans[0][0]
        x = self.backbone.band_split(spec[:,lo:])
        if band_features is not None:
            if band_features.shape != (b,t,c.bands,c.dim):
                raise ValueError('Conditioning must cover the entire spectral sequence')
            x = x+band_features[:,lo:]
        for (temporal,frequency),(key_lo,query_lo) in zip(self.backbone.layers,spans):
            assert key_lo==lo
            frames = t-lo
            x = x.permute(0,2,1,3).reshape(b*c.bands,frames,c.dim)
            attn,_ = temporal.layers[0]
            z = attn.norm(x)
            first = query_lo-lo
            selected = z[:,first:]
            inner = c.heads*c.dim_head
            q = F.linear(selected,attn.to_qkv.weight[:inner]).reshape(b*c.bands,t-query_lo,c.heads,c.dim_head).transpose(1,2)
            k,v = F.linear(z,attn.to_qkv.weight[inner:]).reshape(b*c.bands,frames,2,c.heads,c.dim_head).permute(2,0,3,1,4).unbind(0)
            allowed = block_mask(torch.arange(query_lo,t,device=spec.device),torch.arange(lo,t,device=spec.device),
                                 layout.chunk_frames,layout.past_frames)
            x = self._attend(temporal,x[:,first:],q,k,v,selected,allowed,query_first=first)
            lo=query_lo;frames=t-lo
            x=x.reshape(b,c.bands,frames,c.dim).permute(0,2,1,3)
            x=frequency(x.reshape(b*frames,c.bands,c.dim)).reshape(b,frames,c.bands,c.dim)
        return self._mask_output(x,spec[:,lo:])

    @property
    def recompute_past_frames(self):
        c=self.layout.chunk_frames
        return self.config.depth*math.ceil(self.layout.past_frames/c)*c


class AudioState(NamedTuple):
    analysis: torch.Tensor
    overlap: torch.Tensor
    norm: torch.Tensor
    prefix_remaining: torch.Tensor

    def detach(self):
        return AudioState(*(x.detach() for x in self))


class CausalWOLA(nn.Module):
    """Continuous causal STFT/WOLA, with fft_size-hop samples intrinsic delay.

    Each call consumes/emits exactly chunk_frames*hop samples. It emits the
    delayed signal, including a startup prefix, for an eventual host PDC adapter.
    """
    def __init__(self, layout=None):
        super().__init__()
        self.layout=layout or CacheLayout()
        self.register_buffer('window',torch.hann_window(FFT_SIZE),persistent=False)
        length=self.layout.output_samples+FFT_SIZE-HOP
        index=torch.arange(self.layout.chunk_frames)[:,None]*HOP+torch.arange(FFT_SIZE)[None]
        self.register_buffer('index',index.reshape(-1),persistent=False)
        norm=torch.zeros(length).scatter_add(0,index.reshape(-1),self.window.square().repeat(self.layout.chunk_frames))
        self.register_buffer('block_norm',norm,persistent=False)

    def initial_state(self,batch,*,device=None):
        device=device or self.window.device
        return AudioState(*(torch.zeros(batch,FFT_SIZE-HOP,device=device) for _ in range(3)),
                          torch.full((batch,),FFT_SIZE-HOP,device=device,dtype=torch.long))

    def reset_lanes(self,state,reset_mask):
        if reset_mask.shape!=(state.analysis.shape[0],):
            raise ValueError('One reset flag required per audio lane')
        reset=reset_mask.to(state.analysis.device,dtype=torch.bool)
        return AudioState(*(x.masked_fill(reset[:,None],0.) for x in state[:3]),
                          torch.where(reset,FFT_SIZE-HOP,state.prefix_remaining))

    def analyze(self,wave,state):
        if wave.ndim!=2 or wave.shape[-1]!=self.layout.output_samples:
            raise ValueError('Expected one complete raw-audio chunk')
        raw=torch.cat((state.analysis,wave.float()),dim=-1)
        with torch.autocast(device_type=wave.device.type,enabled=False):
            spec=torch.fft.rfft(raw.unfold(-1,FFT_SIZE,HOP)*self.window.float(),dim=-1)
        analysis=raw[:,-(FFT_SIZE-HOP):].contiguous()
        return torch.view_as_real(spec).flatten(-2),analysis

    def synthesize(self,enhanced,analysis,state):
        b=enhanced.shape[0];n=self.layout.output_samples;tail=FFT_SIZE-HOP
        with torch.autocast(device_type=enhanced.device.type,enabled=False):
            frames=torch.fft.irfft(torch.view_as_complex(enhanced.permute(0,2,1,3).float().contiguous()),n=FFT_SIZE,dim=-1)*self.window.float()
            signal=torch.zeros(b,n+tail,device=frames.device).scatter_add(1,self.index[None].expand(b,-1),frames.flatten(1))
            signal=signal+F.pad(state.overlap,(0,n))
            norm=self.block_norm[None]+F.pad(state.norm,(0,n))
            audio=signal[:,:n]/norm[:,:n].clamp_min(1e-8)
            # Negative-time startup samples are outside the recording. Suppress
            # them explicitly: tiny Hann denominators can otherwise amplify
            # numerical/modified-spectrum energy in this discarded PDC prefix.
            audio=audio.masked_fill(torch.arange(n,device=audio.device)[None]<state.prefix_remaining[:,None],0.)
        return audio,AudioState(analysis,signal[:,n:].contiguous(),norm[:,n:].contiguous(),
                                (state.prefix_remaining-n).clamp_min(0))


def initialize_cached(model, regular):
    """Weights-only transfer; attention and frontend behavior deliberately change."""
    if not isinstance(regular,BSPrototype) or regular.contract()['kind']!='regular':
        raise ValueError('Expected a regular BSPrototype')
    if model.config!=regular.config:
        raise ValueError('Backbone configurations differ')
    model.backbone.load_state_dict(regular.backbone.state_dict(),strict=True)
    return {'optimizer_restored':False,'output_equivalence_to_bidirectional':False}
