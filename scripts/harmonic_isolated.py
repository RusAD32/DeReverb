"""Stricter harmonic-decay variant: require collapse of most harmonics first."""
import time
import numpy as np
from numba import njit
from scipy import fft as sp_fft
import harmonic_decay as base
import wpe_streaming as framing


@njit(cache=True)
def gate_step(powers,f0,reset,history,cursor,age,previous,lag,quiet_db,survivor_fraction):
    if reset or f0<=0:
        history[:]=0.;age=0;previous=0.
    history[cursor]=powers
    old=history[(cursor-lag)%len(history)]
    active=0;quiet=0;surviving=0
    if age>=lag and f0>0:
        peak=np.max(old)
        for h in range(len(powers)):
            if old[h]>max(peak*.001,1e-18):
                active+=1
                ratio=10*np.log10(max(powers[h],1e-20)/old[h])
                if ratio < -quiet_db:quiet+=1
                if ratio > -6.:surviving+=1
    allow=active>=4 and quiet>=.6*active and surviving>0 and surviving<=max(1.,survivor_fraction*active)
    # Smooth opening; close immediately when broad harmonic support returns.
    value=.5*previous+.5 if allow else 0.
    return value,(cursor+1)%len(history),age+1


def filtered(feature,params):
    ordinary=dict(lag=params['lag'],common_db=3.,margin_db=3.,strength=params['strength'],max_cut_db=params['max_cut_db'])
    z,diagnostics=base.filtered(feature,ordinary)
    history=np.zeros((params['lag']+1,base.HARMONICS));cursor=age=0;previous=0.
    gates=np.zeros(len(z))
    for t in range(len(z)):
        previous,cursor,age=gate_step(feature['powers'][t],feature['f0'][t],feature['resets'][t],history,cursor,age,previous,
                                      params['lag'],params['quiet_db'],params['survivor_fraction'])
        gates[t]=previous
    output=feature['spectra']+gates[:,None]*(z-feature['spectra'])
    return output,gates,diagnostics


class Stream(base.Stream):
    def __init__(self,fft=3072,lag=6,quiet_db=15.,survivor_fraction=.25,strength=.5,max_cut_db=1.5):
        super().__init__(fft=fft,lag=lag,common_db=3.,margin_db=3.,strength=strength,max_cut_db=max_cut_db)
        self.quiet_db=quiet_db;self.survivor_fraction=survivor_fraction
        self.gate_history=np.zeros((lag+1,base.HARMONICS));self.gate_cursor=0;self.gate_age=0;self.gate_value=0.

    def process_block(self,audio):
        output=np.empty(len(audio),np.float32)
        for i,sample in enumerate(audio):
            output[i]=self.pending[self.at];self.hop[self.at]=sample;self.at+=1
            if self.at==base.HOP:
                start=time.perf_counter()
                self.input[:-base.HOP]=self.input[base.HOP:];self.input[-base.HOP:]=self.hop
                z=sp_fft.rfft(self.input*self.window)/self.scale
                candidate,q=base.pitch(self.input)
                powers,f0,reset=base.track(z,candidate,q,self.pitch_state,self.fft)
                y,diag,self.cursor,self.age=base.filter_frames(z[None,:],powers[None,:],np.array([f0]),np.array([reset]),
                    self.history,self.cut,self.cursor,self.age,self.fft,**self.params)
                self.gate_value,self.gate_cursor,self.gate_age=gate_step(powers,f0,reset,self.gate_history,self.gate_cursor,self.gate_age,
                    self.gate_value,self.params['lag'],self.quiet_db,self.survivor_fraction)
                result=z+self.gate_value*(y[0]-z)
                frame=sp_fft.irfft(result,n=self.fft)*self.scale
                self.overlap+=frame*self.window;self.weights+=self.window**2
                self.pending[:]=0
                np.divide(self.overlap[:base.HOP],self.weights[:base.HOP],out=self.pending,where=self.weights[:base.HOP]>1e-12)
                self.overlap[:-base.HOP]=self.overlap[base.HOP:];self.weights[:-base.HOP]=self.weights[base.HOP:]
                self.overlap[-base.HOP:]=self.weights[-base.HOP:]=0
                self.at=0;self.timing.append(time.perf_counter()-start)
        return output


def render(audio,block_size=257,**params):
    state=Stream(**params);feed=np.pad(audio,(0,state.fft));output=np.empty(len(feed),np.float32)
    start=time.perf_counter()
    for at in range(0,len(feed),block_size):
        chunk=feed[at:at+block_size];output[at:at+len(chunk)]=state.process_block(chunk)
    times=np.asarray(state.timing)*1000
    stats=dict(seconds=time.perf_counter()-start,latency_samples=state.fft,
               mean_hop_ms=float(times.mean()),p99_hop_ms=float(np.percentile(times,99)),max_hop_ms=float(times.max()))
    return output[state.fft:state.fft+len(audio)],stats
