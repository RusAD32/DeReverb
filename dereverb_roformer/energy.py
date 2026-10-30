"""Causal, input-only energy/decay conditioning for the cached RoFormer.

BandSplit's RMSNorm removes magnitude within each band. This residual side
channel preserves absolute/relative power and multiscale envelope changes.
It is conditioning, not a suppression rule or an extra training objective.
"""
import math
from typing import NamedTuple
import torch
from torch import nn
from .cached import CachedBSPrototype, KVState
from .model import frequency_split
from .framing import FFT_SIZE, HOP, SAMPLE_RATE


class EnvelopeState(NamedTuple):
    power: torch.Tensor  # [batch,3,bands], EMA power, FP32
    previous_log: torch.Tensor  # [batch,bands], scaled log instantaneous power
    valid: torch.Tensor

    def detach(self):
        return EnvelopeState(*(x.detach() for x in self))


class EnergyKVState(NamedTuple):
    cache: KVState
    envelope: EnvelopeState

    def detach(self):
        return EnergyKVState(self.cache.detach(), self.envelope.detach())

    def bytes(self):
        return self.cache.bytes()+sum(x.numel()*x.element_size() for x in self.envelope)


class BandEnergyFeatures(nn.Module):
    names = ('log_power', 'relative_log_power', 'log_ema_40ms', 'log_ema_200ms',
             'log_ema_800ms', 'log_power_delta', 'fast_minus_medium', 'medium_minus_slow')
    taus = (.040, .200, .800)

    def __init__(self, bands):
        super().__init__()
        self.bands = bands
        sizes = frequency_split(bands)
        self.register_buffer('band_index', torch.repeat_interleave(torch.arange(bands), torch.tensor(sizes)), persistent=False)
        weights = torch.full((FFT_SIZE//2+1,), 2.)
        weights[0] = weights[-1] = 1.
        # Parseval: sum across bands equals window-weighted mean waveform power.
        weights /= FFT_SIZE*torch.hann_window(FFT_SIZE).square().sum()
        self.register_buffer('power_weights', weights, persistent=False)
        self.register_buffer('alpha', torch.tensor([math.exp(-HOP/SAMPLE_RATE/t) for t in self.taus]), persistent=False)

    def initial_state(self, batch, device):
        return EnvelopeState(torch.zeros(batch,3,self.bands,device=device),
                             torch.zeros(batch,self.bands,device=device),
                             torch.zeros(batch,device=device,dtype=torch.bool))

    @staticmethod
    def log(power):
        # One feature unit = 40 dB power. Finite at digital silence; no clip-wise statistics.
        return (10*torch.log10(power.clamp_min(1e-12))).clamp(-120,20)/40

    def forward(self, spec, state=None, reset_mask=None):
        b,t,_ = spec.shape
        if state is None:
            state = self.initial_state(b,spec.device)
        if reset_mask is not None:
            reset = reset_mask.to(device=spec.device,dtype=torch.bool)
            if reset.shape != (b,):
                raise ValueError('One reset flag per lane required')
            state = EnvelopeState(state.power.masked_fill(reset[:,None,None],0),
                                  state.previous_log.masked_fill(reset[:,None],0),state.valid & ~reset)
        with torch.autocast(device_type=spec.device.type,enabled=False):
            power = spec.float().reshape(b,t,-1,2).square().sum(-1)*self.power_weights
            band = power.new_zeros(b,t,self.bands).scatter_add(-1,self.band_index.expand(b,t,-1),power)
            log = self.log(band)
            # Exact causal EMA expressed as a stable lower triangular convolution.
            # No long Python scan and no division by vanishing alpha**time.
            index = torch.arange(t,device=spec.device)
            lag = index[:,None]-index[None,:]
            kernel = (1-self.alpha[:,None,None])*self.alpha[:,None,None].pow(lag.clamp_min(0))
            kernel = kernel.masked_fill(lag[None]<0,0)
            smooth = torch.einsum('kij,bjf->bkif',kernel,band)
            smooth = smooth+state.power[:,:,None,:]*self.alpha[None,:,None,None].pow((index+1)[None,None,:,None])
            logs = self.log(smooth)
            first = torch.where(state.valid[:,None],state.previous_log,log[:,0])
            previous = torch.cat((first[:,None],log[:,:-1]),dim=1)
            relative = log-self.log(band.sum(-1,keepdim=True))
            features = torch.stack((log,relative,logs[:,0],logs[:,1],logs[:,2],
                                    log-previous,logs[:,0]-logs[:,1],logs[:,1]-logs[:,2]),dim=-1)
            next_state = EnvelopeState(smooth[:,:,-1].contiguous(),log[:,-1].contiguous(),torch.ones(b,device=spec.device,dtype=torch.bool))
        return features,next_state


class EnergyCachedBSPrototype(CachedBSPrototype):
    def __init__(self, config=None, layout=None):
        super().__init__(config,layout)
        self.energy = BandEnergyFeatures(self.config.bands)
        # Exact initial cached-backbone behavior; projection gets gradients immediately.
        self.energy_projection = nn.Linear(len(self.energy.names),self.config.dim,bias=False)
        nn.init.zeros_(self.energy_projection.weight)

    def contract(self):
        return {**super().contract(),'kind':'chunk-cached-energy',
                'energy_features':{'version':1,'names':list(self.energy.names),'taus_seconds':list(self.energy.taus),
                                   'injection':'zero-initialized residual linear projection after band RMSNorm',
                                   'power':'Parseval Hann-window-weighted power; log floor -120 dB; scaled by 40 dB',
                                   'normalization':'causal input only; no target, future, or full-recording statistics'}}

    def initial_state(self,batch,*,device=None):
        device = device or next(self.parameters()).device
        return EnergyKVState(super().initial_state(batch,device=device),self.energy.initial_state(batch,device))

    def forward(self,spec,state=None,*,reset_mask=None):
        state = self.initial_state(spec.shape[0],device=spec.device) if state is None else state
        features,envelope = self.energy(spec,state.envelope,reset_mask)
        output,cache = super().forward(spec,state.cache,reset_mask=reset_mask,
                                      band_features=self.energy_projection(features))
        return output,EnergyKVState(cache,envelope)

    def sequence(self,spec,*,last_chunk_only=False):
        if last_chunk_only:
            raise ValueError('Pruned recompute needs the matching explicit envelope state; use full sequence or cached streaming')
        features,_ = self.energy(spec)
        return super().sequence(spec,band_features=self.energy_projection(features))
