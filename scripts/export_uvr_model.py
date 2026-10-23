#!/usr/bin/env python3
"""Export the UVR mono/dual-mono audition path, including its multiband DSP.

No training. The original VR weights are unchanged. Internal integer-ratio
polyphase resampling matches scipy/librosa's polyphase option. The model runs
160 frames; crop=[112] or [64] selects 32 frames plus one blend frame of audio.
Host-rate conversion remains native r8brain. Development dependencies:
torch, onnx, numpy, scipy, onnxruntime. This exporter requires no librosa.
"""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types
import urllib.request

import numpy as np
import scipy.signal as signal
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'Dependencies/uvr-export'
REV = 'a5f88453bfb2b38b05a965bcf67727243e0cbf19'
WEIGHT_REV = '929e057b81aa49bc2e6490bef8671f47b2c120f6'
PARAM_REV = '465b60f0271e880a7289a2c9aaeb13817c3b2bed'
WEIGHT_SHA = 'fff726b0adf09f2eadc2151645557db81e1a01fe15d91f9bbbfa9b50a007f1fd'
HOP, FRAMES, BLOCK, MARGIN = 576, 160, 32 * 576, 5 * 576
INPUT_SIZE = (FRAMES - 1) * HOP + 2 * MARGIN
OUTPUT_SIZE = BLOCK + HOP
SYNTH_FRAMES, SYNTH_PAST = 48, 7
BANDS = [(768,96,6,0,102,30,62,0,0),
         (384,96,6,5,104,37,73,30,14),
         (640,192,3,20,259,191,262,58,29),
         (1152,576,1,119,575,0,0,157,110)]


def fetch(url, path, digest=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as response:
            temporary = path.with_suffix(path.suffix + '.part')
            temporary.write_bytes(response.read())
            temporary.replace(path)
    if digest:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


def load_network():
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / 'vr').mkdir(exist_ok=True)
    (WORK / 'vr/__init__.py').touch()
    base = f'https://raw.githubusercontent.com/Anjok07/ultimatevocalremovergui/{REV}/'
    for name in ['nets_new.py', 'layers_new.py']:
        fetch(base + 'lib_v5/vr_network/' + name, WORK / 'vr' / name)
    fetch(base + 'lib_v5/spec_utils.py', WORK / 'spec_utils.py')
    fetch(base + 'README.md', WORK / 'UPSTREAM_README.md')
    fetch(f'https://huggingface.co/Politrees/UVR_resources/resolve/{WEIGHT_REV}/models/VR_Arch/UVR-De-Reverb-aufr33-jarredou.pth',
          WORK / 'model.pth', WEIGHT_SHA)
    params_base = f'https://raw.githubusercontent.com/nomadkaraoke/python-audio-separator/{PARAM_REV}/audio_separator/'
    fetch(params_base + 'model-data.json', WORK / 'audio-separator-model-data.json')
    fetch(params_base + 'separator/uvr_lib_v5/vr_network/modelparams/4band_v4_ms_fullband.json', WORK / 'modelparams.json')
    metadata = json.loads((WORK / 'audio-separator-model-data.json').read_text())
    entry = metadata['vr_model_data']['97dc361a7a88b2c4542f68364b32c7f6']
    assert entry['vr_model_param'] == '4band_v4_ms_fullband' and entry['primary_stem'] == 'Dry'
    params = json.loads((WORK / 'modelparams.json').read_text())
    assert params['sr'] == 44100 and params['n_bins'] == 896 and params['pre_filter_start'] == -1
    for i, expected in enumerate(BANDS, 1):
        b = params['band'][str(i)]
        actual = (b['n_fft'], b['hl'], 44100 // b['sr'], b['crop_start'], b['crop_stop'],
                  b.get('lpf_start',0), b.get('lpf_stop',0), b.get('hpf_start',0), b.get('hpf_stop',0))
        assert actual == expected and b['convert_channels'] == 'mid_side'
    # Load only this pure tensor-shape utility, avoiding optional GUI/audio deps.
    tree = ast.parse((WORK / 'spec_utils.py').read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'crop_center')
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), '<upstream crop_center>', 'exec'), scope)
    package = types.ModuleType('lib_v5')
    package.spec_utils = types.SimpleNamespace(crop_center=scope['crop_center'])
    sys.modules['lib_v5'] = package
    sys.path.insert(0, str(WORK))
    from vr.nets_new import CascadedNet
    model = CascadedNet(1792, nout=32, nout_lstm=128).eval()
    model.load_state_dict(torch.load(WORK / 'model.pth', weights_only=True, map_location='cpu'), strict=True)
    return model


class WaveModel(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network
        for ratio in [2,3]:
            # scipy.signal.resample_poly's default zero-phase Kaiser FIR.
            taps = signal.firwin(20 * ratio + 1, 1 / ratio, window=('kaiser',5.0)).astype(np.float32)
            self.register_buffer(f'fir{ratio}', torch.from_numpy(taps)[None,None])
        for b, (fft,hop,ratio,lo,hi,lp0,lp1,hp0,hp1) in enumerate(BANDS):
            window = signal.windows.hann(fft, sym=False)
            angle = 2*np.pi*np.arange(fft//2+1)[:,None]*np.arange(fft)[None,:]/fft
            kernels = np.concatenate([np.cos(angle), -np.sin(angle)], axis=0) * window
            self.register_buffer(f'fourier{b}', torch.from_numpy(kernels.astype(np.float32))[:,None])
            gains = np.full(fft//2+1,2/fft);gains[[0,-1]]=1/fft
            mask = np.zeros(fft//2+1); mask[lo:hi] = 1
            if lp0:
                mask *= np.concatenate([np.ones(lp0-1),np.linspace(1,0,lp1-lp0+1),np.zeros(len(mask)-lp1)])
            if hp0:
                stop = hp1-1
                mask *= np.concatenate([np.zeros(stop+1),np.linspace(0,1,1+hp0-stop),np.ones(len(mask)-hp0-2)])
            self.register_buffer(f'gains{b}', torch.from_numpy(np.tile(gains*mask,2).astype(np.float32))[None,:,None])
            length = (SYNTH_FRAMES-1)*hop + fft
            norm = np.array([sum(window[k]**2 for k in range(i%hop,fft,hop)) for i in range(length)],np.float32)
            self.register_buffer(f'norm{b}',torch.from_numpy(norm)[None,None])
        self.register_buffer('indices',torch.arange(OUTPUT_SIZE,dtype=torch.int64))
        self.register_buffer('synth_indices',torch.arange(SYNTH_FRAMES,dtype=torch.int64))

    def spectra(self, wave):
        high = wave[:,None]
        mid = F.conv1d(high,self.fir3,stride=3,padding=30)
        low = F.conv1d(mid,self.fir2,stride=2,padding=20)
        specs = []
        for b,(fft,hop,ratio,*_) in enumerate(BANDS):
            raw = low if ratio==6 else mid if ratio==3 else high
            start = MARGIN//ratio-fft//2
            length = (FRAMES-1)*hop+fft
            specs.append(F.conv1d(raw[:,:,start:start+length],getattr(self,f'fourier{b}'),stride=hop))
        return specs

    def synthesize(self, specs, mask):
        total = None
        offset = 0
        full_length = SYNTH_FRAMES*HOP+2*MARGIN
        for b,(fft,hop,ratio,lo,hi,*_) in enumerate(BANDS):
            bins = fft//2+1
            gain = F.pad(mask[:,offset:offset+hi-lo],(0,0,lo,bins-hi))
            offset += hi-lo
            features = specs[b] * torch.cat([gain,gain],dim=1) * getattr(self,f'gains{b}')
            wave = F.conv_transpose1d(features,getattr(self,f'fourier{b}'),stride=hop) / getattr(self,f'norm{b}')
            origin = -fft//2
            if ratio==6:
                wave = F.conv_transpose1d(wave,self.fir2*2,stride=2)
                origin = origin*2-20
            if ratio>=3:
                wave = F.conv_transpose1d(wave,self.fir3*3,stride=3)
                origin = origin*3-30
            left = MARGIN+origin
            wave = F.pad(wave,(left,full_length-left-wave.shape[-1]))
            total = wave if total is None else total+wave
        return total[:,0]

    def forward(self, wave, crop):
        specs = self.spectra(wave)
        magnitudes = []
        for b,(fft,hop,ratio,lo,hi,*_) in enumerate(BANDS):
            bins=fft//2+1
            re,im=specs[b][:,:bins],specs[b][:,bins:]
            magnitudes.append(torch.sqrt(re[:,lo:hi]**2+im[:,lo:hi]**2))
        mag = F.pad(torch.cat(magnitudes,dim=1),(0,0,0,1))
        normalized = mag / mag.amax().clamp_min(1e-12)
        features = torch.stack([normalized,torch.zeros_like(normalized)],dim=1).reshape(1,2,897,FRAMES)
        mask = self.network(features)[:,0]
        frames = self.synth_indices + crop[0] - SYNTH_PAST
        selected_specs = [torch.index_select(spec,2,frames) for spec in specs]
        selected_mask = torch.index_select(mask,2,frames)
        audio = self.synthesize(selected_specs,selected_mask)
        return torch.index_select(audio,1,self.indices+SYNTH_PAST*HOP+MARGIN)


def main():
    torch.set_num_threads(1)
    network=load_network()
    model=WaveModel(network).eval()
    output=ROOT/'Models/uvr_dereverb_44100_wave.onnx'
    output.parent.mkdir(exist_ok=True)
    torch.manual_seed(0)
    wave=torch.randn(1,INPUT_SIZE)*0.05
    crop=torch.tensor([112],dtype=torch.int64)
    with torch.inference_mode():
        torch.onnx.export(model,(wave,crop),str(output),input_names=['wave','crop'],output_names=['clean'],
                          opset_version=17,dynamo=False)
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(output),opts,providers=['CPUExecutionProvider'])
    errors={}
    with torch.inference_mode():
        for start in [112,64]:
            c=torch.tensor([start],dtype=torch.int64)
            expected=model(wave,c).numpy()
            actual=session.run(None,{'wave':wave.numpy(),'crop':c.numpy()})[0]
            error=float(np.max(np.abs(expected-actual)));errors[str(start)]=error
            np.testing.assert_allclose(actual,expected,atol=3e-5,rtol=3e-4)
    manifest={'source_revision':REV,'checkpoint_revision':WEIGHT_REV,'checkpoint_sha256':WEIGHT_SHA,
              'parameter_source_revision':PARAM_REV,'parameter_config':'4band_v4_ms_fullband','primary_stem':'Dry',
              'model_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'input_samples':INPUT_SIZE,
              'output_samples':OUTPUT_SIZE,'sample_rate':44100,'hop':HOP,'frames':FRAMES,
              'window_normalization':'per-window peak of combined magnitudes','internal_resampling':'polyphase Kaiser beta 5',
              'reference_errors':errors,'note':'Mono/independent dual-mono path. Unchanged model weights. Host conversion uses native r8brain.'}
    (ROOT/'Models/uvr_dereverb_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':main()
