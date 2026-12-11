"""Frame-online single-channel WPE with bounded persistent state.

Each frame is predicted using the PREVIOUS filter, then RLS updates the filter
for subsequent frames. PSD uses a causal EMA or a trailing mean. No utterance fitting, future power
normalization, multiple passes, or lookahead beyond explicit STFT buffering.
The NumPy/Numba harness is for algorithm validation, not audio-thread deployment.
"""
import math
import time
import numpy as np
from numba import njit
from scipy import signal, fft as scipy_fft


@njit(cache=True)
def step_frames(x, covariance_inverse, filters, history, power, position,
                alpha, psd_beta, delay, power_frames=0):
    frames,bins=x.shape
    taps=filters.shape[1]
    capacity=history.shape[1]
    output=np.zeros_like(x)
    resets=0
    for f in range(bins):
        z=np.zeros(taps,np.complex128)
        v=np.zeros(taps,np.complex128)
        for t in range(frames):
            at=(position+t)%capacity
            current=x[t,f]
            history[f,at]=current
            excitation=0.
            prediction=0.+0.j
            for k in range(taps):
                z[k]=history[f,(at-delay-k)%capacity]
                excitation+=abs(z[k])**2
                prediction+=np.conj(filters[f,k])*z[k]
            enhanced=current-prediction
            output[t,f]=enhanced
            if power_frames:
                # Unseen frames at startup are zero in the input history.
                power_sum=abs(current)**2
                for lag in range(1,power_frames):
                    power_sum+=abs(history[f,(at-lag)%capacity])**2
                power[f]=power_sum/power_frames
            else:
                power[f]=psd_beta*power[f]+(1-psd_beta)*abs(current)**2
            # Preserve state during exact silence instead of allowing R^-1
            # to grow exponentially over arbitrarily long transport pauses.
            if excitation<1e-20 and power[f]<1e-16:
                continue
            for i in range(taps):
                v[i]=0.
                for j in range(taps):
                    v[i]+=covariance_inverse[f,i,j]*z[j]
            denominator=alpha*max(power[f],1e-16)
            for k in range(taps):
                denominator+=(np.conj(z[k])*v[k]).real
            denominator=max(denominator,1e-16)
            largest=0.
            invalid=False
            for i in range(taps):
                filters[f,i]+=v[i]/denominator*np.conj(enhanced)
                for j in range(i,taps):
                    value=(covariance_inverse[f,i,j]-v[i]*np.conj(v[j])/denominator)/alpha
                    if i==j:
                        value=value.real+0j
                        largest=max(largest,value.real)
                        if value.real<0 or not math.isfinite(value.real):
                            invalid=True
                    covariance_inverse[f,i,j]=value
                    covariance_inverse[f,j,i]=np.conj(value)
                if not math.isfinite(filters[f,i].real) or not math.isfinite(filters[f,i].imag):
                    invalid=True
            if invalid:
                resets+=1
                output[t,f]=current
                for i in range(taps):
                    filters[f,i]=0.
                    for j in range(taps):
                        covariance_inverse[f,i,j]=1. if i==j else 0.
            elif largest>1e6:
                scale=1e6/largest
                for i in range(taps):
                    for j in range(taps):
                        covariance_inverse[f,i,j]*=scale
    return output,(position+frames)%capacity,resets


class OnlineWPE:
    def __init__(self,bins,taps=16,delay=3,alpha=.99,psd_ms=40.,hop=512,sr=48000,power_frames=0):
        if min(bins,taps,delay)<1 or not 0<alpha<1 or psd_ms<=0:
            raise ValueError('Invalid online WPE parameters')
        if not isinstance(power_frames, (int, np.integer)) or power_frames < 0:
            raise ValueError('power_frames must be zero for EMA or a positive window length')
        self.power_frames=power_frames
        self.taps,self.delay,self.alpha=taps,delay,alpha
        self.beta=math.exp(-hop/(sr*psd_ms*.001))
        self.inverse=np.tile(np.eye(taps,dtype=np.complex128),(bins,1,1))
        self.filters=np.zeros((bins,taps),np.complex128)
        self.history=np.zeros((bins,max(taps+delay,power_frames)),np.complex128)
        self.power=np.zeros(bins,np.float64)
        self.position=0
        self.resets=0

    @property
    def state_bytes(self):
        return sum(a.nbytes for a in (self.inverse,self.filters,self.history,self.power))

    def process_frames(self,x):
        x=np.ascontiguousarray(x,dtype=np.complex128)
        if x.ndim!=2 or x.shape[1]!=len(self.power) or not np.isfinite(x).all():
            raise ValueError('Expected finite (frames,bins) spectrum')
        output,self.position,resets=step_frames(x,self.inverse,self.filters,self.history,self.power,
                                               self.position,self.alpha,self.beta,self.delay,self.power_frames)
        self.resets+=resets
        if not np.isfinite(output).all():
            raise FloatingPointError('Nonfinite online WPE output')
        return output


def analyse(audio,fft=2048,hop=512):
    """Efficient replay of trailing-window frames; frame j needs j+1 hops.

    Right zeros model an explicit end-of-stream flush. They do not affect any
    previously emitted frame. Prefix consists of FFT-hop zero history samples.
    """
    nblocks=(len(audio)+hop-1)//hop
    padded=np.pad(np.asarray(audio,dtype=np.float64),(fft-hop,nblocks*hop-len(audio)+fft-hop))
    window=signal.windows.hann(fft,sym=False)
    return signal.stft(padded,48000,window=window,nperseg=fft,noverlap=fft-hop,
                       boundary=None,padded=False)[2].T.copy()


@njit(cache=True)
def synthesise_frames(time,window,hop):
    fft=len(window)
    overlap=np.zeros(fft,np.float64)
    weights=np.zeros(fft,np.float64)
    # One extra output hop is intentional: a sample-scheduled processor must
    # acquire a complete input hop before making the output hop available.
    output=np.zeros((len(time)+1)*hop,np.float64)
    for t in range(len(time)):
        for i in range(fft):
            overlap[i]+=time[t,i]*window[i]
            weights[i]+=window[i]*window[i]
        for i in range(hop):
            if weights[i]>1e-12:
                output[(t+1)*hop+i]=overlap[i]/weights[i]
        for i in range(fft-hop):
            overlap[i]=overlap[i+hop]
            weights[i]=weights[i+hop]
        for i in range(fft-hop,fft):
            overlap[i]=weights[i]=0.
    return output


def synthesise(spectrum,samples,fft=2048,hop=512,raw=False):
    window=signal.windows.hann(fft,sym=False)
    time=np.fft.irfft(spectrum,n=fft,axis=1)*window.sum()
    output=synthesise_frames(time,window,hop)
    if raw:
        return output.astype(np.float32)
    # Measured standalone sample-scheduled latency is exactly FFT samples.
    return output[fft:fft+samples].astype(np.float32)


def process(audio,fft=2048,hop=512,taps=16,delay=3,alpha=.99,psd_ms=40.,amount=1.,raw=False,power_frames=0):
    spectrum=analyse(audio,fft,hop)
    state=OnlineWPE(fft//2+1,taps,delay,alpha,psd_ms,hop,power_frames=power_frames)
    enhanced=state.process_frames(spectrum)
    blended=spectrum+amount*(enhanced-spectrum)
    return synthesise(blended,len(audio),fft,hop,raw),dict(resets=state.resets,state_bytes=state.state_bytes,
                                                          latency_samples=fft,fft=fft,hop=hop)


class AudioStream:
    """Sample-scheduled streaming harness, invariant to host block boundaries.

    Emits the preceding synthesized hop while acquiring the next input hop.
    This conservative wrapper has exactly FFT samples of nominal PDC. A fused
    native spectral implementation can have a different buffering cost; that
    must be measured in the VST rather than inferred from this wrapper.
    """
    def __init__(self,fft=2048,hop=512,taps=16,delay=3,alpha=.99,psd_ms=40.,amount=1.,observer=None,power_frames=0):
        self.fft,self.hop,self.amount=fft,hop,amount
        self.state=OnlineWPE(fft//2+1,taps,delay,alpha,psd_ms,hop,power_frames=power_frames)
        self.window=signal.windows.hann(fft,sym=False)
        self.window_sum=self.window.sum()
        self.history=np.zeros(fft)
        self.in_hop=np.zeros(hop)
        self.pending=np.zeros(hop)
        self.overlap=np.zeros(fft)
        self.weights=np.zeros(fft)
        self.position=0
        self.hop_seconds=[]
        self.observer=observer

    def process_block(self,block):
        output=np.empty(len(block),np.float32)
        for i,sample in enumerate(block):
            output[i]=self.pending[self.position]
            self.in_hop[self.position]=sample
            self.position+=1
            if self.position==self.hop:
                start=time.perf_counter()
                self.history[:-self.hop]=self.history[self.hop:]
                self.history[-self.hop:]=self.in_hop
                x=scipy_fft.rfft(self.history*self.window)/self.window_sum
                y=self.state.process_frames(x[None,:])[0]
                z=x+self.amount*(y-x)
                if self.observer is not None:
                    # Output recording for analysis only; never read by DSP.
                    self.observer(z.copy())
                frame=scipy_fft.irfft(z,n=self.fft)*self.window_sum
                self.overlap+=frame*self.window
                self.weights+=self.window*self.window
                self.pending.fill(0)
                np.divide(self.overlap[:self.hop],self.weights[:self.hop],out=self.pending,
                          where=self.weights[:self.hop]>1e-12)
                self.overlap[:-self.hop]=self.overlap[self.hop:]
                self.weights[:-self.hop]=self.weights[self.hop:]
                self.overlap[-self.hop:]=self.weights[-self.hop:]=0
                self.position=0
                self.hop_seconds.append(time.perf_counter()-start)
        return output


def render(audio,block_size=257,**params):
    stream=AudioStream(**params)
    # Explicit zeros after the end flush only the fixed analysis/scheduler delay.
    feed=np.pad(audio,(0,stream.fft))
    output=np.empty(len(feed),np.float32)
    start=time.perf_counter()
    for at in range(0,len(feed),block_size):
        block=feed[at:at+block_size]
        output[at:at+len(block)]=stream.process_block(block)
    seconds=time.perf_counter()-start
    timing=np.array(stream.hop_seconds)
    stats=dict(latency_samples=stream.fft,state_bytes=stream.state.state_bytes,
               resets=stream.state.resets,seconds=seconds,real_time_factor=seconds/(len(audio)/48000),
               hop_mean_ms=float(timing.mean()*1000),hop_p99_ms=float(np.percentile(timing,99)*1000),
               hop_max_ms=float(timing.max()*1000),hop_budget_ms=stream.hop/48,
               host_block_size=block_size)
    return output[stream.fft:stream.fft+len(audio)],stats


@njit(cache=True)
def residual_frames(y,fft,decay_ms,strength,max_cut_db,lowmid_multiplier,hop=512):
    """Causal residual rule, expressed on the existing WPE spectral grid."""
    out=y.copy()
    memory=np.zeros(y.shape[1])
    coefficients=np.zeros(y.shape[1])
    floor=10**(-max_cut_db/10)
    for k in range(y.shape[1]):
        frequency=k*48000/fft
        weight=math.exp(-.5*(math.log(max(frequency,1.)/300)/.45)**2)
        rt=decay_ms*.001*(1+(lowmid_multiplier-1)*weight)
        coefficients[k]=math.exp(-math.log(1e6)*hop/(48000*rt))
    for t in range(len(y)):
        for k in range(y.shape[1]):
            p=abs(y[t,k])**2
            g=math.sqrt(max(floor,1-strength*memory[k]/max(p,1e-18)))
            out[t,k]*=g
            a=coefficients[k]
            memory[k]=a*memory[k]+(1-a)*p
    return out
