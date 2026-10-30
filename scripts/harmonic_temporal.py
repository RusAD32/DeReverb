"""Causal hold and rebound evidence on top of the harmonic-trail detector.

A recent voiced excitation arms each frequency. A deep dip followed by a tonal
return, while the wider harmonic body remains down, can re-enter detection even
when a monotonic-decay test fails. Fresh voiced bins and broad onsets reset the
extra memory. No clean targets, labels, whole-clip extrema or future frames.
"""
import math,time
import numpy as np
from numba import njit
from scipy import fft as sp_fft, signal
import harmonic_decay as harmonic
import harmonic_trails as original


@njit(cache=True)
def temporal_step(z,strict,reference,ref_upper,last_seen,clock,upper,upper_peak,all_peak,
                  minimum,anchor_id,held,until,ema,state,
                  fft,threshold,dip_db,return_db,body_down_db,hold_ms,tone_ratio):
    bins=len(z);p=np.abs(z)**2
    combined=strict.copy();hold_only=strict.copy();event=np.zeros(bins,np.float32)
    onset=upper>max(state[0],1e-20)*10**(.6) and upper>upper_peak*.001
    alpha=math.exp(-512/(48000*.04))
    hold_frames=max(1,int(round(hold_ms*48/512)))
    for k in range(bins):
        ema[k]=alpha*ema[k]+(1-alpha)*strict[k]
        refreshed=last_seen[k]==clock
        if anchor_id[k]!=last_seen[k] or refreshed or onset:
            minimum[k]=p[k];anchor_id[k]=last_seen[k]
            held[k]=0.;until[k]=-1
        else:minimum[k]=min(minimum[k],p[k])
        age=clock-last_seen[k]
        frequency=k*48000/fft
        valid=(60<=frequency<=6000 and 2<=age<=int(200*48/512)
               and not refreshed and not onset and reference[k]>1e-18 and ref_upper[k]>1e-18)
        audible=p[k]>max(all_peak*10**(-55/10),1e-18)
        body_quiet=False
        if valid and audible:
            common=10*math.log10(max(upper,1e-20)/ref_upper[k])
            body_quiet=common < -body_down_db
            dip=10*math.log10(max(minimum[k],1e-20)/reference[k])
            rebound=10*math.log10(p[k]/max(minimum[k],1e-20))
            own=10*math.log10(p[k]/reference[k])
            background=.25*(p[max(0,k-3)]+p[max(0,k-4)]+p[min(bins-1,k+3)]+p[min(bins-1,k+4)])
            if common < -body_down_db and dip < -dip_db and rebound>=return_db and -50<own<12 and p[k]>=tone_ratio*background:
                event[k]=min(12.,threshold+rebound-return_db)
        # Hold-only ablation: a convex smoother cannot recover a frequency that
        # never reaches threshold; bounded peak holding likewise needs a seed.
        if strict[k]>=threshold and valid:
            if strict[k]>held[k]:held[k]=strict[k]
            until[k]=clock+hold_frames
        # Store a separate rebound hold so ablations remain uncontaminated.
        if valid and audible and body_quiet and clock<=until[k] and strict[k]<threshold:
            hold_only[k]=max(strict[k],min(held[k],threshold+2.))
        if event[k]>=threshold:
            state[1+2*k]=max(state[1+2*k],event[k]);state[2+2*k]=clock+hold_frames
        if refreshed or onset or not valid:
            state[1+2*k]=0.;state[2+2*k]=-1
        extra=event[k]
        if valid and audible and body_quiet and clock<=state[2+2*k]:extra=max(extra,state[1+2*k])
        combined[k]=max(hold_only[k],extra)
    state[0]=upper
    return combined,hold_only,event,ema.copy()


class Temporal:
    def __init__(self,base_params,threshold=3.,dip_db=25.,return_db=4.,body_down_db=18.,hold_ms=40.,tone_ratio=4.):
        self.base=original.Detector(**base_params);self.fft=base_params['fft'];self.threshold=threshold
        self.params=(threshold,dip_db,return_db,body_down_db,hold_ms,tone_ratio)
        bins=self.fft//2+1
        self.minimum=np.full(bins,np.inf);self.anchor_id=np.full(bins,-100001,np.int64)
        self.held=np.zeros(bins);self.until=np.full(bins,-1,np.int64);self.ema=np.zeros(bins)
        self.state=np.zeros(1+2*bins);self.state[2::2]=-1

    def process_frames(self,spectra,f0,confidence):
        stricts=[];combined=[];held=[];events=[];emas=[]
        for i,z in enumerate(spectra):
            clock=int(self.base.state[3])
            score,diag=self.base.process_frames(spectra[i:i+1],f0[i:i+1],confidence[i:i+1])
            result=temporal_step(z,score[0],self.base.reference,self.base.reference_upper,self.base.last_seen,clock,
                diag[0,2],self.base.state[1],self.base.state[2],self.minimum,self.anchor_id,self.held,self.until,self.ema,self.state,
                self.fft,*self.params)
            stricts.append(score[0]);combined.append(result[0]);held.append(result[1]);events.append(result[2]);emas.append(result[3])
        return dict(strict=np.asarray(stricts),combined=np.asarray(combined),hold=np.asarray(held),event=np.asarray(events),ema=np.asarray(emas))


def context(feature,base_params):
    state=original.Detector(**base_params);n=len(feature['f0']);bins=feature['spectra'].shape[1]
    result=dict(strict=np.empty((n,bins),np.float32),reference=np.empty((n,bins)),ref_upper=np.empty((n,bins)),
                last_seen=np.empty((n,bins),np.int32),upper=np.empty(n),upper_peak=np.empty(n),all_peak=np.empty(n))
    for i in range(n):
        score,diag=state.process_frames(feature['spectra'][i:i+1],feature['f0'][i:i+1],feature['confidence'][i:i+1])
        result['strict'][i]=score[0];result['reference'][i]=state.reference;result['ref_upper'][i]=state.reference_upper
        result['last_seen'][i]=state.last_seen;result['upper'][i]=diag[0,2];result['upper_peak'][i]=state.state[1];result['all_peak'][i]=state.state[2]
    return result


@njit(cache=True)
def replay(z,strict,reference,ref_upper,last_seen,upper,upper_peak,all_peak,fft,
           threshold,dip_db,return_db,body_down_db,hold_ms,tone_ratio):
    n,bins=z.shape
    minimum=np.full(bins,np.inf);anchor_id=np.full(bins,-100001,np.int64)
    held=np.zeros(bins);until=np.full(bins,-1,np.int64);ema=np.zeros(bins);state=np.zeros(1+2*bins);state[2::2]=-1
    combined=np.empty_like(strict);hold=np.empty_like(strict);event=np.empty_like(strict);smoothed=np.empty_like(strict)
    for i in range(n):
        a,b,c,d=temporal_step(z[i],strict[i],reference[i],ref_upper[i],last_seen[i],i,upper[i],upper_peak[i],all_peak[i],
            minimum,anchor_id,held,until,ema,state,fft,threshold,dip_db,return_db,body_down_db,hold_ms,tone_ratio)
        combined[i]=a;hold[i]=b;event[i]=c;smoothed[i]=d
    return combined,hold,event,smoothed


def process(feature,ctx,params):
    a,b,c,d=replay(feature['spectra'],ctx['strict'],ctx['reference'],ctx['ref_upper'],ctx['last_seen'],ctx['upper'],ctx['upper_peak'],ctx['all_peak'],
                   int(feature['fft']),**params)
    return dict(strict=ctx['strict'],combined=a,hold=b,event=c,ema=d)


class Stream:
    def __init__(self,base_params,**params):
        self.fft=base_params['fft'];self.input=np.zeros(self.fft);self.hop=np.zeros(512);self.at=0
        self.window=signal.windows.hann(self.fft,sym=False);self.scale=self.window.sum();self.pitch_state=np.zeros(5)
        self.detector=Temporal(base_params,**params);self.clock=0

    def process_block(self,audio):
        records=[]
        for sample in audio:
            self.hop[self.at]=sample;self.at+=1
            if self.at==512:
                start=time.perf_counter();self.input[:-512]=self.input[512:];self.input[-512:]=self.hop
                z=sp_fft.rfft(self.input*self.window)/self.scale
                candidate,q=harmonic.pitch(self.input);power,f0,reset=harmonic.track(z,candidate,q,self.pitch_state,self.fft)
                out=self.detector.process_frames(z[None,:],np.array([f0]),np.array([q]))
                records.append(dict(frame=self.clock,spectrum=z,**{k:v[0] for k,v in out.items()},seconds=time.perf_counter()-start))
                self.clock+=1;self.at=0
        return records
