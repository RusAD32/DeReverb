"""Exploratory reference-based ringing diagnostics; never processing filters.

Keep published conditional bleed/fullness separate from coverage-aware and
reference-floor diagnostics. No metric here is asserted to measure physical
remaining reverb for an arbitrary nonlinear/phase-changing enhancement model.
"""
from functools import lru_cache
import numpy as np
from scipy import signal
import librosa
import torch

SR=48000
RESOLUTIONS=(1024,4096,8192)
REGIONS={
    'test-close-v4-063':[
        dict(name='100Hz',start=2.49,end=2.58,low=80.,high=125.)],
    'test-close-v4-067':[
        dict(name='750Hz',start=1.27,end=1.38,low=700.,high=800.),
        dict(name='1000Hz',start=1.27,end=1.38,low=900.,high=1020.)],
}


@lru_cache(maxsize=16)
def mel_bank(n):
    return torch.from_numpy(librosa.filters.mel(sr=SR,n_fft=n,n_mels=n//8))


def analysis(audio,n):
    x=torch.as_tensor(np.asarray(audio,dtype='float32'))
    z=torch.stft(x,n_fft=n,hop_length=240,window=torch.hann_window(n),
                 center=True,pad_mode='constant',return_complex=True).numpy()
    return dict(z=z,frequency=np.fft.rfftfreq(n,1/SR),
                times=np.arange(z.shape[1])*240/SR,n_fft=n)


def published_representation(audio,n=4096):
    # Same settings as MSST bleed_full (explicitly 48 kHz), including its
    # separate 80 dB clipping range for each signal and conditional mean.
    z=torch.stft(torch.as_tensor(np.asarray(audio,dtype='float32')),n_fft=n,
                 hop_length=n//4,window=torch.hann_window(n),center=True,
                 pad_mode='constant',return_complex=True).abs()
    magnitude=mel_bank(n)@z
    db=20*torch.log10(magnitude.clamp_min(1e-10))
    return db.clamp_min(db.max()-80)


def published_split(reference,estimate):
    delta=estimate-reference
    positive=delta[delta>0];negative=delta[delta<0]
    p=float(positive.mean()) if positive.numel() else 0.
    m=-float(negative.mean()) if negative.numel() else 0.
    return dict(bleedless=100/(1+p),fullness=100/(1+m),
                positive_bin_fraction=float((delta>0).float().mean()),
                positive_conditional_db=p,missing_conditional_db=m,
                positive_all_bin_db=float(delta.relu().mean()),
                missing_all_bin_db=float((-delta).relu().mean()))


def published_region(reference,estimate,n,region):
    centers=librosa.mel_frequencies(n_mels=n//8+2,fmin=0,fmax=SR/2)[1:-1]
    frequency=(centers>=region['low'])&(centers<=region['high'])
    times=np.arange(reference.shape[1])*(n//4)/SR
    frames=(times>=region['start'])&(times<region['end'])
    if not frequency.any() or not frames.any():return None
    return published_split(reference[frequency][:,frames],estimate[frequency][:,frames])


def strong_gain(estimate,target):
    n=min(len(estimate),len(target));size=960
    stop=n-n%size
    t=np.asarray(target[:stop]).reshape(-1,size)
    y=np.asarray(estimate[:stop]).reshape(-1,size)
    power=np.mean(t.astype('float64')**2,axis=1)
    selected=power>max(float(power.max())*.01,1e-16)
    denominator=float(np.sum(y[selected].astype('float64')**2))
    numerator=float(np.sum(t[selected].astype('float64')**2))
    return float(np.sqrt(numerator/denominator)) if denominator>1e-20 else None


def template_fit(estimate,target,wet):
    """Fit real y=a*s+b*(wet-s), report b/a and out-of-template error.

    Invariant to a global output gain for the ideal oracle ladder. This only
    detects a component coherent with the known reverb template. A phase change
    or nonlinear distortion can defeat the interpretation; low direct gain or
    near-collinear templates makes the ratio invalid, never 'perfectly dry'.
    """
    y,s,x=[np.asarray(v).ravel() for v in (estimate,target,wet)]
    r=x-s
    # Complex STFTs become stacked real observations; time-domain inputs also work.
    if np.iscomplexobj(s):
        y=np.concatenate([y.real,y.imag]);s=np.concatenate([s.real,s.imag]);r=np.concatenate([r.real,r.imag])
    y,s,r=[v.astype('float64') for v in (y,s,r)]
    design=np.column_stack([s,r]);scale=np.linalg.norm(design,axis=0)
    if min(scale)<1e-12:return dict(valid=False,reason='No clean or reflected-template energy')
    normalized=design/scale
    condition=float(np.linalg.cond(normalized))
    weights=np.linalg.lstsq(normalized,y,rcond=1e-8)[0]/scale
    a,b=map(float,weights)
    fit=design@weights
    unexplained=float(np.sum((y-fit)**2)/max(np.sum(y*y),1e-20))
    valid=bool(condition<100 and abs(a)>=.05 and np.sum(y*y)>1e-16)
    return dict(valid=valid,direct_coefficient=a,reverb_coefficient=b,
                reverb_to_direct=b/a if valid else None,
                template_condition=condition,unexplained_output_power_fraction=unexplained)


def spectral_diagnostics(estimate,target,wet,n=4096,region=None):
    t=analysis(target,n);y=analysis(estimate,n);x=analysis(wet,n)
    band=(t['frequency']>=60)&(t['frequency']<=4000)
    frame_power=np.sum(abs(t['z'])**2,axis=0)
    active=frame_power>max(float(frame_power.max())*1e-3,1e-20)
    if region:
        band=(t['frequency']>=region['low'])&(t['frequency']<=region['high'])
        frames=(t['times']>=region['start'])&(t['times']<region['end'])
    else:frames=active
    actual=y['z'][band][:,frames];reference=t['z'][band][:,frames];original=x['z'][band][:,frames]
    if not actual.size:raise ValueError('Empty analysis region')
    # One floor derived from the complete target, reused for all methods.
    floor=max(float(abs(t['z']).max())*1e-4,1e-7)
    delta=20*np.log10(abs(actual)+floor)-20*np.log10(abs(reference)+floor)
    target_power=float(np.sum(abs(reference).astype('float64')**2))
    energy=float(np.sum(abs(actual).astype('float64')**2))
    return dict(positive_excess_db=float(np.maximum(delta,0).mean()),
                missing_db=float(np.maximum(-delta,0).mean()),
                band_level_relative_to_target_db=float(10*np.log10(max(energy,1e-20)/max(target_power,1e-20))),
                target_band_power=target_power,frames=int(frames.sum()),bins=int(band.sum()),
                analysis_window_ms=n/SR*1000,window_halfwidth_ms=n/SR*500,
                template=template_fit(actual,reference,original))


def band_envelope(audio,low,high,n=4096):
    representation=analysis(audio,n)
    mask=(representation['frequency']>=low)&(representation['frequency']<=high)
    power=np.sum(abs(representation['z'][mask]).astype('float64')**2,axis=0)
    # Analysis-only centered smoothing. No lookahead/latency is added to DSP.
    smoothed=np.convolve(power,np.ones(5)/5,mode='same')
    return representation['times'],smoothed
