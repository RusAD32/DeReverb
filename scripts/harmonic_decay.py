"""Experimental causal comparison of harmonic decay rates. Not HERB.

Pitch comes from the current trailing frame only. A robust common decay is
estimated from previously active harmonics. Slowly decaying outliers receive
bounded attenuation; fresh onsets/pitch changes release it. No clean reference,
room parameters, neural disagreement, or whole-recording statistics enter DSP.
"""
from collections import deque
import math
import time
import numpy as np
from numba import njit
from scipy import fft as sp_fft, signal
import wpe_streaming as framing

SR,HOP,HARMONICS=48000,512,24


def pitch(frame):
    """YIN-style normalized difference via autocorrelation, no future smoothing."""
    x=np.asarray(frame,dtype=np.float64)-np.mean(frame)
    if np.dot(x,x)<1e-12:
        return 0.,0.
    n=len(x);maximum=min(n//2,SR//60);minimum=SR//500
    z=sp_fft.rfft(x,n=sp_fft.next_fast_len(2*n-1))
    ac=sp_fft.irfft(abs(z)**2,n=sp_fft.next_fast_len(2*n-1))[:maximum+1]
    cumulative=np.r_[0.,np.cumsum(x*x)]
    lag=np.arange(1,maximum+1)
    difference=np.maximum(0.,cumulative[n-lag]+cumulative[n]-cumulative[lag]-2*ac[1:])
    normalized=difference*lag/np.maximum(np.cumsum(difference),1e-20)
    at=-1
    for i in range(minimum-1,maximum-1):
        if normalized[i]<.18:
            at=i
            while at+1<maximum and normalized[at+1]<normalized[at]:at+=1
            break
    if at<0:
        at=minimum-1+int(np.argmin(normalized[minimum-1:]))
    confidence=float(np.clip(1-normalized[at],0,1))
    if confidence<.60:return 0.,confidence
    offset=0.
    if 0<at<maximum-1:
        denom=normalized[at-1]-2*normalized[at]+normalized[at+1]
        if abs(denom)>1e-12:offset=float(np.clip(.5*(normalized[at-1]-normalized[at+1])/denom,-.5,.5))
    return SR/(at+1+offset),confidence


@njit(cache=True)
def powers_at(spectrum,f0,fft):
    powers=np.zeros(HARMONICS)
    if f0<=0:return powers
    radius=max(1.2*SR/fft,.35*f0)
    for h in range(HARMONICS):
        center=(h+1)*f0
        if center>6000:break
        lo=max(1,int(math.floor((center-radius)*fft/SR)))
        hi=min(len(spectrum)-1,int(math.ceil((center+radius)*fft/SR)))
        for k in range(lo,hi+1):
            weight=max(0.,1-abs(k*SR/fft-center)/radius)
            powers[h]+=weight*abs(spectrum[k])**2
    return powers


@njit(cache=True)
def track(spectrum,candidate,confidence,state,fft):
    # State = held F0, age since reliable voicing, candidate, candidate run,
    # trailing peak spectral energy. Entirely past/current state.
    previous=state[0];reset=False
    energy=np.sum(np.abs(spectrum)**2)
    state[4]=max(energy,.995*state[4])
    candidate_power=powers_at(spectrum,candidate,fft)
    peak=np.max(candidate_power)
    count=np.sum(candidate_power>max(peak*.001,1e-18))
    valid=candidate>0 and confidence>=.70 and count>=4 and energy>state[4]*1e-6
    if valid:
        if previous<=0 or abs(candidate/previous-1)<.15:
            current=candidate if previous<=0 else .65*previous+.35*candidate
            state[0]=current;state[1]=0
            reset=previous<=0 or abs(current/previous-1)>.08
            state[3]=0
        else:
            if state[2]>0 and abs(candidate/state[2]-1)<.05:state[3]+=1
            else:state[3]=1
            state[2]=candidate;state[1]+=1
            if state[3]>=3:
                state[0]=candidate;state[1]=0;reset=True;state[3]=0
    else:state[1]+=1
    # Hold the previous vowel's harmonic locations for up to 120 ms.
    if state[1]*HOP/SR>.120:
        state[0]=0.;reset=True
    f0=state[0]
    return powers_at(spectrum,f0,fft),f0,reset


@njit(cache=True)
def filter_frames(spectra,powers,f0,resets,history,cut,cursor,age,fft,
                  lag,common_db,margin_db,strength,max_cut_db):
    output=spectra.copy()
    diagnostics=np.zeros((len(spectra),3)) # common decay, active harmonics, max cut
    for t in range(len(spectra)):
        if resets[t] or f0[t]<=0:
            history[:]=0.;cut[:]=0.;age=0
        history[cursor]=powers[t]
        old=history[(cursor-lag)%len(history)]
        deltas=np.zeros(HARMONICS);eligible=np.zeros(HARMONICS,np.bool_)
        common=0.;count=0
        if age>=lag and f0[t]>0:
            maximum=np.max(old)
            for h in range(HARMONICS):
                if old[h]>max(maximum*.001,1e-18):
                    deltas[count]=10*math.log10(max(powers[t,h],1e-20)/old[h])
                    eligible[h]=True;count+=1
            if count>=4:
                ordered=np.sort(deltas[:count])
                common=ordered[count//2] if count%2 else .5*(ordered[count//2-1]+ordered[count//2])
        hits=0
        for h in range(HARMONICS):
            desired=0.
            if count>=4 and common < -common_db and eligible[h]:
                change=10*math.log10(max(powers[t,h],1e-20)/max(old[h],1e-20))
                # A growing harmonic is fresh excitation, not a decaying outlier.
                if change<=1.:
                    desired=min(max_cut_db,max(0.,strength*(change-common-margin_db)))
            if common>3.:cut[h]=0. # release on a common new onset
            coefficient=.49 if desired>cut[h] else .70
            cut[h]=coefficient*cut[h]+(1-coefficient)*desired
            if desired>.1:hits+=1
        spectral_cut=np.zeros(spectra.shape[1])
        if f0[t]>0:
            radius=max(1.2*SR/fft,.35*f0[t])
            for h in range(HARMONICS):
                center=(h+1)*f0[t]
                if center>6000:break
                if cut[h]<1e-6:continue
                lo=max(1,int(math.floor((center-radius)*fft/SR)))
                hi=min(spectra.shape[1]-1,int(math.ceil((center+radius)*fft/SR)))
                for k in range(lo,hi+1):
                    weight=max(0.,1-abs(k*SR/fft-center)/radius)
                    spectral_cut[k]=max(spectral_cut[k],weight*cut[h])
        for k in range(spectra.shape[1]):output[t,k]*=10**(-spectral_cut[k]/20)
        diagnostics[t,0]=common;diagnostics[t,1]=hits;diagnostics[t,2]=np.max(spectral_cut)
        age+=1;cursor=(cursor+1)%len(history)
    return output,diagnostics,cursor,age


def features(audio,fft=2048):
    spectra=framing.analyse(audio,fft)
    nblocks=(len(audio)+HOP-1)//HOP
    padded=np.pad(np.asarray(audio,np.float64),(fft-HOP,nblocks*HOP-len(audio)+fft-HOP))
    frames=np.lib.stride_tricks.sliding_window_view(padded,fft)[::HOP]
    assert len(frames)==len(spectra)
    state=np.zeros(5);powers=[];pitches=[];resets=[];confidence=[]
    for raw,z in zip(frames,spectra):
        candidate,q=pitch(raw)
        p,f,r=track(z,candidate,q,state,fft)
        powers.append(p);pitches.append(f);resets.append(r);confidence.append(q)
    return dict(spectra=spectra,powers=np.asarray(powers),f0=np.asarray(pitches),
                resets=np.asarray(resets),confidence=np.asarray(confidence),fft=fft)


def filtered(feature,params):
    lag=params['lag']
    return filter_frames(feature['spectra'],feature['powers'],feature['f0'],feature['resets'],
                         np.zeros((lag+1,HARMONICS)),np.zeros(HARMONICS),0,0,feature['fft'],**params)[:2]


class Stream:
    def __init__(self,fft=2048,lag=3,common_db=3.,margin_db=3.,strength=1.,max_cut_db=3.,observer=None):
        self.fft=fft;self.params=dict(lag=lag,common_db=common_db,margin_db=margin_db,strength=strength,max_cut_db=max_cut_db)
        self.window=signal.windows.hann(fft,sym=False);self.scale=self.window.sum()
        self.input=np.zeros(fft);self.hop=np.zeros(HOP);self.pending=np.zeros(HOP)
        self.overlap=np.zeros(fft);self.weights=np.zeros(fft)
        self.pitch_state=np.zeros(5);self.history=np.zeros((lag+1,HARMONICS));self.cut=np.zeros(HARMONICS)
        self.at=0;self.cursor=0;self.age=0;self.observer=observer
        self.timing=deque(maxlen=8192)

    def process_block(self,audio):
        output=np.empty(len(audio),np.float32)
        for i,sample in enumerate(audio):
            output[i]=self.pending[self.at];self.hop[self.at]=sample;self.at+=1
            if self.at==HOP:
                start=time.perf_counter()
                self.input[:-HOP]=self.input[HOP:];self.input[-HOP:]=self.hop
                z=sp_fft.rfft(self.input*self.window)/self.scale
                candidate,q=pitch(self.input)
                powers,f0,reset=track(z,candidate,q,self.pitch_state,self.fft)
                y,diag,self.cursor,self.age=filter_frames(z[None,:],powers[None,:],np.array([f0]),np.array([reset]),
                    self.history,self.cut,self.cursor,self.age,self.fft,**self.params)
                if self.observer is not None:self.observer((f0,q,diag[0].copy()))
                frame=sp_fft.irfft(y[0],n=self.fft)*self.scale
                self.overlap+=frame*self.window;self.weights+=self.window**2
                self.pending[:]=0
                np.divide(self.overlap[:HOP],self.weights[:HOP],out=self.pending,where=self.weights[:HOP]>1e-12)
                self.overlap[:-HOP]=self.overlap[HOP:];self.weights[:-HOP]=self.weights[HOP:]
                self.overlap[-HOP:]=self.weights[-HOP:]=0
                self.at=0;self.timing.append(time.perf_counter()-start)
        return output


def render(audio,block_size=257,**params):
    state=Stream(**params);feed=np.pad(audio,(0,state.fft));output=np.empty(len(feed),np.float32)
    start=time.perf_counter()
    for at in range(0,len(feed),block_size):
        chunk=feed[at:at+block_size];output[at:at+len(chunk)]=state.process_block(chunk)
    times=np.asarray(state.timing)*1000
    stats=dict(seconds=time.perf_counter()-start,latency_samples=state.fft,
               mean_hop_ms=float(times.mean()),p99_hop_ms=float(np.percentile(times,99)),
               max_hop_ms=float(times.max()),budget_hop_ms=HOP/48)
    return output[state.fft:state.fft+len(audio)],stats
