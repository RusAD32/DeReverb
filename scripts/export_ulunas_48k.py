#!/usr/bin/env python3
"""Engineering-only 48k UL-UNAS adaptation, preserving 32ms/16ms STFT timing.

Keep 65 low linear bins + 64 ERB bands and all learned layers unchanged.
Rebuild fixed filterbanks for 2--24kHz and expand FFT from 512 to 1536.
Transferred 16k weights are for performance/parity checks, not quality acceptance.
"""
from pathlib import Path
import importlib.util,json,sys,hashlib
import numpy as np
import torch,onnx,onnxruntime as ort,soundfile as sf
ROOT=Path(__file__).resolve().parents[1]

def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ort.disable_telemetry_events()
 dep=ROOT/'Dependencies/ulunas-evaluation';revision=(dep/'revision.txt').read_text().strip();source=dep/('ul-unas-'+revision)
 out=ROOT/'validation-output/s3g-ulunas/48k';out.mkdir(exist_ok=True)
 mod=module(source/'ulunas.py','ulunas');sys.modules['ulunas']=mod
 streammod=module(source/'ulunas_onnx/stream/ulunas_stream.py','ulunas_stream_eval')
 model=mod.ULUNAS(n_fft=1536,hop_len=768,win_len=1536).eval()
 model.erb=mod.ERB(65,64,nfft=1536,high_lim=24000,fs=48000)
 state=torch.load(source/'checkpoints/model_trained_on_dns3.tar',map_location='cpu',weights_only=True)['model']
 transferred={k:v for k,v in state.items() if not k.startswith('erb.')}
 missing,unexpected=model.load_state_dict(transferred,strict=False)
 assert set(missing)=={'erb.erb_fc.weight','erb.ierb_fc.weight'} and not unexpected
 stream=streammod.StreamULUNAS().eval();stream.erb=model.erb;stream.load_state_dict(model.state_dict(),strict=True)
 caches=stream.init_caches();path=out/'ulunas_stream_48k.onnx'
 with torch.inference_mode():
  torch.onnx.export(stream,(torch.ones(1,769,1,2)*.01,*caches),str(path),input_names=['mix','conv_cache','tfa_cache','inter_cache'],output_names=['enh','conv_cache_out','tfa_cache_out','inter_cache_out'],opset_version=17,dynamo=False)
 onnx.checker.check_model(onnx.load(path))
 options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
 options.add_session_config_entry('session.intra_op.allow_spinning','0');options.add_session_config_entry('session.inter_op.allow_spinning','0')
 session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
 # Real full-band 48k recording; verify online export against adapted offline model.
 audio,sr=sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav',dtype='float32');assert sr==48000
 audio=audio[:round(4*sr/768)*768];window=torch.hann_window(1536)
 spectrum=torch.view_as_real(torch.stft(torch.from_numpy(audio)[None],1536,hop_length=768,window=window,return_complex=True)).numpy()
 state=[v.numpy() for v in caches];ys=[]
 for i in range(spectrum.shape[2]):
  values=session.run(None,dict(zip(['mix','conv_cache','tfa_cache','inter_cache'],[np.ascontiguousarray(spectrum[:,:,i:i+1,:]),*state])))
  ys.append(values[0]);state=values[1:]
 spec=np.concatenate(ys,axis=2)
 rendered=torch.istft(torch.view_as_complex(torch.from_numpy(spec).contiguous()),1536,hop_length=768,window=window,length=len(audio)).numpy()[0]
 with torch.inference_mode():reference=model(torch.from_numpy(audio)[None]).numpy()[0]
 error=rendered-reference;peak=float(np.max(np.abs(error)));snr=float(10*np.log10(np.sum(reference.astype('d')**2)/max(np.sum(error.astype('d')**2),1e-30)))
 assert peak<1e-4 and snr>65,(peak,snr)
 report=dict(source_revision=revision,sample_rate=48000,fft_size=1536,hop=768,window_ms=32,hop_ms=16,frequency_bins=769,compressed_bands=129,low_linear_bins=65,erb_bands=64,erb_upper_hz=24000,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),state_floats=sum(v.numel() for v in caches),onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parity=dict(peak_error=peak,snr_db=snr),quality_status='Untrained 48k frequency mapping. All learned parameters transferred from DNS3 16k checkpoint. No 48k quality claim.')
 (out/'adaptation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
