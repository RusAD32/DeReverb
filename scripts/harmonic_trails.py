"""Causal detector retaining recently excited harmonic frequencies.

Unlike the first detector, the reference does not move forward every 32 ms or
discard old frequencies when pitch glides. This emits a score, not a claim that
the marked energy is certainly reverb. Paired clean audio is never an input.
"""
import math
import time
import numpy as np
from numba import njit
from scipy import fft as sp_fft, signal
import harmonic_decay as harmonic


@njit(cache=True)
def harmonic_support(z,f0,fft):
    power=np.zeros(24);background=np.zeros(24)
    if f0<=0:return power,background
    radius=max(.8*48000/fft,.22*f0)
    for h in range(24):
        center=(h+1)*f0
        if center>6000:break
        middle=center+.5*f0
        for k in range(max(1,int((center-radius)*fft/48000)),min(len(z),int((center+radius)*fft/48000)+2)):
            weight=max(0.,1-abs(k*48000/fft-center)/radius)
            power[h]+=weight*abs(z[k])**2
        for k in range(max(1,int((middle-radius)*fft/48000)),min(len(z),int((middle+radius)*fft/48000)+2)):
            weight=max(0.,1-abs(k*48000/fft-middle)/radius)
            background[h]+=weight*abs(z[k])**2
    return power,background


@njit(cache=True)
def detect_frames(spectra,f0,confidence,reference,reference_upper,last_seen,previous,smooth,
                  previous_z,phase_vector,phase_weight,log_history,state,
                  fft,common_fall_db,margin_db,min_age_frames,memory_ms,min_support,
                  coherence_min,prominence,salience_exponent,decay_r2_min):
    frames,bins=spectra.shape
    held_f0,upper_peak,all_peak=state[0],state[1],state[2]
    offset=int(state[3])
    scores=np.zeros((frames,bins),np.float32)
    diag=np.zeros((frames,4),np.float32) # used pitch, tonal count, upper, peak score
    for t in range(frames):
        clock=offset+t
        z=spectra[t];p=np.abs(z)**2
        all_peak=max(np.max(p),.995*all_peak)
        current_peak=max(np.max(p),1e-20)
        for k in range(bins):
            log_history[clock%7,k]=10*math.log10(max(p[k],1e-20))
            cross=z[k]*np.conj(previous_z[k]);magnitude=abs(cross)
            if magnitude>1e-20:
                phase_vector[k]=.7*phase_vector[k]+.3*cross/magnitude
                phase_weight[k]=.7*phase_weight[k]+.3
            else:
                phase_vector[k]*=.7;phase_weight[k]*=.7
        candidate=f0[t] if f0[t]>0 else held_f0
        hp,hb=harmonic_support(z,candidate,fft)
        hpeak=np.max(hp);tonal=np.zeros(24,np.bool_);count=0
        for h in range(24):
            if hp[h]>max(hpeak*.002,all_peak*1e-6,1e-18) and hp[h]>3*hb[h]:
                tonal[h]=True;count+=1
        upper=0.
        for h in range(1,16):upper+=max(0.,hp[h]-hb[h])
        upper_peak=max(upper,.98*upper_peak)
        # Presence is relative to the previous voiced body, not to the loudest
        # remaining harmonic: one surviving fundamental must not make weak
        # remnants/noise count as a full new harmonic pattern.
        voiced=(candidate>0 and confidence[t]>=.70 and count>=min_support
                and upper>=upper_peak*.10)
        if voiced:held_f0=candidate
        elif held_f0>0 and candidate!=held_f0:
            candidate=held_f0;hp,hb=harmonic_support(z,candidate,fft)
            upper=0.
            for h in range(1,16):upper+=max(0.,hp[h]-hb[h])
        protected=np.zeros(bins,np.bool_)
        if voiced:
            width=max(.8*48000/fft,.18*candidate)
            for h in range(24):
                if not tonal[h]:continue
                center=(h+1)*candidate
                if center>6000:break
                lo=max(1,int((center-width)*fft/48000))
                hi=min(bins,int((center+width)*fft/48000)+2)
                for k in range(lo,hi):
                    if abs(k*48000/fft-center)>width:continue
                    protected[k]=True
                    # Preserve the last reliable voiced excitation, not the
                    # current room tail/noise. Energy and context are anchored
                    # at the same past instant for each frequency bin.
                    if upper>=upper_peak*.10 and p[k]>max(hp[h]*.02,1e-18):
                        reference[k]=p[k];reference_upper[k]=upper;last_seen[k]=clock
        for k in range(bins):
            age=clock-last_seen[k];frequency=k*48000/fft
            value=0.
            if 60<=frequency<=6000 and min_age_frames<=age and age*512/48<=memory_ms and not protected[k]:
                if p[k]>max(all_peak*10**(-55/10),1e-18) and reference[k]>1e-18 and reference_upper[k]>1e-18:
                    common=10*math.log10(max(upper,1e-20)/reference_upper[k])
                    own=10*math.log10(p[k]/reference[k])
                    growth=10*math.log10(p[k]/max(previous[k],1e-20))
                    coherence=abs(phase_vector[k])/max(phase_weight[k],1e-20)
                    background=.25*(p[max(0,k-3)]+p[max(0,k-4)]+p[min(bins-1,k+3)]+p[min(bins-1,k+4)])
                    slope=0.;fit=0.
                    if clock>=6:
                        mean=0.
                        for i in range(7):mean+=log_history[(clock-6+i)%7,k]/7
                        variance=0.;cross=0.
                        for i in range(7):
                            centered=log_history[(clock-6+i)%7,k]-mean
                            variance+=centered*centered;cross+=(i-3)*centered
                        slope=cross/28
                        fit=cross*cross/max(28*variance,1e-20)
                    if (common < -common_fall_db and -50<own<2 and growth<=2
                        and coherence>=coherence_min and phase_weight[k]>=.65
                        and p[k]>=prominence*background and slope<-.05 and fit>=decay_r2_min):
                        value=max(0.,own-common-margin_db)*(p[k]/current_peak)**salience_exponent
            if protected[k]:smooth[k]=0.
            else:smooth[k]=.5*smooth[k]+.5*value
            scores[t,k]=smooth[k]
        previous[:]=p
        previous_z[:]=z
        diag[t,0]=candidate;diag[t,1]=count;diag[t,2]=upper;diag[t,3]=np.max(scores[t])
    state[0],state[1],state[2],state[3]=held_f0,upper_peak,all_peak,offset+frames
    return scores,diag


class Detector:
    def __init__(self,fft=3072,common_fall_db=6.,margin_db=6.,min_age_frames=2,memory_ms=350.,min_support=4,
                 coherence_min=.65,prominence=1.2,salience_exponent=.25,decay_r2_min=.3):
        self.fft=fft
        self.params=(common_fall_db,margin_db,min_age_frames,memory_ms,min_support,coherence_min,prominence,salience_exponent,decay_r2_min)
        bins=fft//2+1
        self.reference=np.zeros(bins);self.reference_upper=np.zeros(bins)
        self.last_seen=np.full(bins,-100000,np.int64);self.previous=np.zeros(bins);self.smooth=np.zeros(bins)
        self.previous_z=np.zeros(bins,np.complex128);self.phase_vector=np.zeros(bins,np.complex128);self.phase_weight=np.zeros(bins)
        self.log_history=np.zeros((7,bins))
        self.state=np.zeros(4)

    def process_frames(self,spectra,f0,confidence):
        return detect_frames(np.ascontiguousarray(spectra),np.asarray(f0),np.asarray(confidence),
                             self.reference,self.reference_upper,self.last_seen,self.previous,self.smooth,
                             self.previous_z,self.phase_vector,self.phase_weight,self.log_history,self.state,
                             self.fft,*self.params)

    @property
    def state_bytes(self):
        return sum(a.nbytes for a in (self.reference,self.reference_upper,self.last_seen,self.previous,self.smooth,self.previous_z,self.phase_vector,self.phase_weight,self.log_history,self.state))


def detect(spectra,f0,confidence,fft=3072,**params):
    return Detector(fft=fft,**params).process_frames(spectra,f0,confidence)


class Stream:
    """Bounded-state sample-input detector; returns completed-hop observations.

    Completed observations are output records, not retained inference history.
    Timestamps refer to the analysis-window centre; availability is its end.
    """
    def __init__(self,fft=3072,**params):
        self.fft=fft;self.input=np.zeros(fft);self.hop=np.zeros(512);self.at=0
        self.window=signal.windows.hann(fft,sym=False);self.scale=self.window.sum()
        self.pitch_state=np.zeros(5);self.detector=Detector(fft=fft,**params)

    def process_block(self,audio):
        result=[]
        for sample in audio:
            self.hop[self.at]=sample;self.at+=1
            if self.at==512:
                start=time.perf_counter()
                self.input[:-512]=self.input[512:];self.input[-512:]=self.hop
                z=sp_fft.rfft(self.input*self.window)/self.scale
                candidate,q=harmonic.pitch(self.input)
                powers,f0,reset=harmonic.track(z,candidate,q,self.pitch_state,self.fft)
                frame=int(self.detector.state[3])
                scores,diag=self.detector.process_frames(z[None,:],np.array([f0]),np.array([q]))
                result.append(dict(frame=frame,spectrum=z,score=scores[0],diagnostic=diag[0],
                                   center_seconds=(frame*512+512-self.fft/2)/48000,
                                   available_seconds=(frame+1)*512/48000,
                                   seconds=time.perf_counter()-start))
                self.at=0
        return result
