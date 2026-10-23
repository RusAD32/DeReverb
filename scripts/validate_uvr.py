#!/usr/bin/env python3
"""Independent FFT/polyphase reference for the UVR audition graph and native scheduler."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from scipy import signal
from scipy.io import wavfile
import torch
import onnxruntime as ort
import export_uvr_model as e


def reference_specs(wave):
    high = wave.astype(np.float64)
    mid = signal.resample_poly(high, 1, 3)
    low = signal.resample_poly(mid, 1, 2)
    result = []
    for fft, hop, ratio, *_ in e.BANDS:
        raw = low if ratio == 6 else mid if ratio == 3 else high
        starts = e.MARGIN // ratio - fft // 2 + np.arange(e.FRAMES) * hop
        frames = np.stack([raw[i:i+fft] for i in starts], axis=1)
        result.append(np.fft.rfft(frames * signal.windows.hann(fft, sym=False)[:, None], axis=0))
    return result


def reference_audio(specs, mask, crop):
    # Use the author's filter-mask functions verbatim, rather than the graph's
    # reimplementation. FFT/IFFT and resample_poly are independent of ONNX DSP.
    tree = ast.parse((e.WORK / 'spec_utils.py').read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('get_lp_filter_mask', 'get_hp_filter_mask')]
    scope = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<upstream filters>', 'exec'), scope)
    selected = np.arange(e.SYNTH_FRAMES) + crop - e.SYNTH_PAST
    total = np.zeros(e.SYNTH_FRAMES * e.HOP + 2 * e.MARGIN)
    offset = 0
    for b, (fft, hop, ratio, lo, hi, lp0, lp1, hp0, hp1) in enumerate(e.BANDS):
        values = np.zeros((fft//2+1, e.SYNTH_FRAMES), complex)
        values[lo:hi] = specs[b][lo:hi][:, selected]
        values[lo:hi] *= mask[offset:offset+hi-lo][:, selected]
        offset += hi-lo
        if lp0: values *= scope['get_lp_filter_mask'](len(values), lp0, lp1)
        if hp0: values *= scope['get_hp_filter_mask'](len(values), hp0, hp1-1)
        window = signal.windows.hann(fft, sym=False)
        frames = np.fft.irfft(values, n=fft, axis=0) * window[:, None]
        wave = np.zeros((e.SYNTH_FRAMES-1)*hop+fft)
        norm = np.zeros_like(wave)
        for i in range(e.SYNTH_FRAMES):
            wave[i*hop:i*hop+fft] += frames[:, i]
            norm[i*hop:i*hop+fft] += window**2
        wave /= np.maximum(norm, 1e-12)
        if ratio == 6: wave = signal.resample_poly(wave, 2, 1)
        if ratio >= 3: wave = signal.resample_poly(wave, 3, 1)
        origin = e.MARGIN-fft//2*ratio
        total[origin:origin+len(wave)] += wave
    start = e.MARGIN + e.SYNTH_PAST*e.HOP
    return total[start:start+e.OUTPUT_SIZE]


def prediction(network, wave, crop):
    specs = reference_specs(wave)
    mag = np.concatenate([
        np.abs(s[band[3]:band[4]]) for s, band in zip(specs, e.BANDS)])
    mag = np.pad(mag, ((0,1),(0,0)))
    features = np.stack([mag / max(mag.max(),1e-12), np.zeros_like(mag)])[None].astype('f')
    with torch.inference_mode(): mask = network(torch.from_numpy(features)).numpy()[0,0]
    return reference_audio(specs, mask, crop)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--render', default='build/macos-release-arm64/DeReverbRender')
    args=parser.parse_args();torch.set_num_threads(4);ort.disable_telemetry_events()
    network=e.load_network();model=e.WaveModel(network).eval()
    rng=np.random.default_rng(41);wave=rng.normal(0,.03,e.INPUT_SIZE).astype('f')
    with torch.inference_mode(): actual_specs=model.spectra(torch.from_numpy(wave[None]))
    specs=reference_specs(wave)
    spec_errors=[]
    for actual, expected in zip(actual_specs, specs):
        a=actual.numpy()[0];n=len(expected);z=a[:n]+1j*a[n:]
        error=float(np.max(np.abs(z-expected)));spec_errors.append(error)
        np.testing.assert_allclose(z,expected,atol=2e-5,rtol=2e-4)
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    session=ort.InferenceSession(str(e.ROOT/'Models/uvr_dereverb_44100_wave.onnx'),opts)
    result={'spectra_peak_errors':spec_errors,'modes':{}}
    out=e.ROOT/'validation-output/uvr';out.mkdir(parents=True,exist_ok=True)
    rate=44100;count=rate*3;t=np.arange(count)/rate
    source=(.08*np.sin(2*np.pi*(143*t+17*t*t))+.025*np.sin(2*np.pi*1733*t)+rng.normal(0,.005,count)).astype('f')
    source[:1200]=0
    wavfile.write(out/'input.wav',rate,source)
    for crop in (112,64):
        expected=prediction(network,wave,crop)
        got=session.run(None,{'wave':wave[None],'crop':np.array([crop],np.int64)})[0][0]
        np.testing.assert_allclose(got,expected,atol=3e-5,rtol=3e-4)
        row={'graph_peak_error':float(np.max(np.abs(got-expected)))}
        expected=[];previous=None
        for target in range(0,count,e.BLOCK):
            start=target-crop*e.HOP-e.MARGIN
            indices=np.arange(e.INPUT_SIZE)+start
            raw=np.zeros(e.INPUT_SIZE,'f');valid=(indices>=0)&(indices<count);raw[valid]=source[indices[valid]]
            pred=prediction(network,raw,crop)
            block=pred[:e.BLOCK].copy()
            if previous is not None:
                alpha=(np.arange(e.HOP)+1)/e.HOP
                block[:e.HOP]=previous*(1-alpha)+block[:e.HOP]*alpha
            previous=pred[e.BLOCK:];expected.extend(block)
        expected=np.array(expected[:count])
        outputs=[]
        for size in (257,4097):
            filename=out/f'mode{crop}-block{size}.wav'
            run=subprocess.run([str(e.ROOT/args.render),str(out/'input.wav'),str(filename),str(size),'0','1',str(crop)],check=True,capture_output=True,text=True)
            row[f'render_{size}']=json.loads(run.stdout)
            _,got=wavfile.read(filename);got=got.astype(np.float64)/2**31
            np.testing.assert_allclose(got,expected,atol=3e-5,rtol=3e-4)
            outputs.append(got);row[f'native_peak_error_{size}']=float(np.max(np.abs(got-expected)))
        np.testing.assert_allclose(*outputs,atol=2e-7,rtol=0)
        row['partition_peak_error']=float(np.max(np.abs(outputs[0]-outputs[1])))
        result['modes'][str(crop)]=row
    # Exercise the actual r8brain boundary at the user's 48 kHz host rate.
    host_source=signal.resample_poly(source,160,147).astype('f')
    wavfile.write(out/'input48000.wav',48000,host_source)
    result['host48000']={}
    for crop in (112,64):
        rendered=[];row={}
        for label,size,realtime,reverb in [('offline',257,0,0),('large-block',4097,0,0),
                                           ('realtime',257,1,0),('stems-sum',257,0,1)]:
            filename=out/f'host48000-{crop}-{label}.wav'
            run=subprocess.run([str(e.ROOT/args.render),str(out/'input48000.wav'),str(filename),
                str(size),str(realtime),'1',str(crop),'1',str(reverb)],check=True,capture_output=True,text=True)
            info=json.loads(run.stdout);row[label]=info
            assert info['missed_hops']==0 and info['dropped_hops']==0, info
            _,got=wavfile.read(filename);got=got.astype(np.float64)/2**31
            if label=='stems-sum':np.testing.assert_allclose(got,host_source,atol=2e-7,rtol=0)
            else:rendered.append(got)
        for got in rendered[1:]:np.testing.assert_allclose(got,rendered[0],atol=2e-7,rtol=0)
        result['host48000'][str(crop)]=row
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
