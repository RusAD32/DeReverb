"""Single-channel iterative, whole-clip weighted prediction error (WPE).

Delayed linear prediction with inverse target-power weighting. Correlations and
inverse filters are estimated over the complete clip, including future frames;
this is an OFFLINE reference, not an online/causal plugin implementation.
Numerically verified by the experiment against NARA-WPE wpe_v6 (MIT).
"""
import numpy as np
from scipy import signal


def stft(audio, fft=2048, hop=512, sr=48000):
    window = signal.windows.hann(fft, sym=False)
    return signal.stft(audio, sr, window=window, nperseg=fft,
                       noverlap=fft-hop, boundary='zeros', padded=True)[2].T.copy()


def istft(spectrum, samples, fft=2048, hop=512, sr=48000):
    window = signal.windows.hann(fft, sym=False)
    return signal.istft(spectrum.T, sr, window=window, nperseg=fft,
                        noverlap=fft-hop, boundary=True)[1][:samples].astype(np.float32)


def wpe(spectrum, taps=16, delay=3, iterations=3, loading=1e-6):
    """Input/output (frames, bins), with zero-padded full statistics.

    Model x[t] = sum_k conj(g[k])*x[t-delay-k] + desired[t].
    The PSD is re-estimated from the enhanced signal after each iteration.
    Loading is relative to the mean covariance diagonal for each frequency.
    """
    if taps < 1 or delay < 1 or iterations < 1 or loading < 0:
        raise ValueError('Invalid WPE configuration')
    if spectrum.ndim != 2 or not np.isfinite(spectrum).all():
        raise ValueError('Expected finite (frames, bins) complex spectrum')
    x = np.asarray(spectrum.T, dtype=np.complex128)
    bins, frames = x.shape
    if not np.any(x):
        return spectrum.copy()
    past = np.zeros((bins,taps,frames), dtype=np.complex128)
    for k in range(taps):
        lag = delay+k
        if lag < frames:
            past[:,k,lag:] = x[:,:frames-lag]
    enhanced = x.copy()
    conjugate_past = past.conj().swapaxes(-1,-2)
    diagonal = np.arange(taps)
    for _ in range(iterations):
        power = np.abs(enhanced)**2
        floor = max(1e-30, 1e-10*float(power.max()))
        inverse = 1/np.maximum(power,floor)
        weighted = past*inverse[:,None,:]
        covariance = weighted @ conjugate_past
        cross = (weighted @ x.conj()[...,None])
        if loading:
            scale = np.trace(covariance,axis1=-2,axis2=-1).real/taps
            covariance[:,diagonal,diagonal] += loading*np.maximum(scale,1e-12)[:,None]
        try:
            filters = np.linalg.solve(covariance,cross)[...,0]
        except np.linalg.LinAlgError:
            filters = np.stack([np.linalg.lstsq(a,b,rcond=None)[0][:,0]
                                for a,b in zip(covariance,cross)])
        enhanced = x-np.einsum('fk,fkt->ft',filters.conj(),past,optimize=True)
        if not np.isfinite(enhanced).all():
            raise FloatingPointError('Nonfinite WPE result')
    return enhanced.T


def process(audio, fft=2048, hop=512, taps=16, delay=3,
            iterations=3, loading=1e-6, amount=1.):
    if not 0 <= amount <= 1:
        raise ValueError('WPE amount must be between zero and one')
    if amount == 0:
        return audio.copy()
    x = stft(audio,fft,hop)
    y = wpe(x,taps,delay,iterations,loading)
    return istft(x+amount*(y-x),len(audio),fft,hop)
