#!/usr/bin/env python3
"""48k UL-UNAS with exactly 3x internal bands (129->387).

Preserve 32ms/16ms STFT timing and channel widths; expand frequency geometry.
Resize frequency-indexed affine/normalization parameters for cost/parity probes.
This is not a trained full-band checkpoint and is not a quality evaluation.
"""
from pathlib import Path
import importlib.util,json,sys,hashlib
import numpy as np
import torch,torch.nn.functional as F,onnx,onnxruntime as ort,soundfile as sf
ROOT=Path(__file__).resolve().parents[1]
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(73);ort.disable_telemetry_events()
 dep=ROOT/'Dependencies/ulunas-evaluation';revision=(dep/'revision.txt').read_text().strip();source=dep/('ul-unas-'+revision)
 out=ROOT/'validation-output/s3g-ulunas/48k-wide';out.mkdir(exist_ok=True)
 mod=module(source/'ulunas.py','ulunas');sys.modules['ulunas']=mod
 streammod=module(source/'ulunas_onnx/stream/ulunas_stream.py','ulunas_stream_eval')
 model=mod.ULUNAS(n_fft=1536,hop_len=768,win_len=1536,erb_low=195,erb_high=192,widths=[194,97,97,97,97]).eval()
 model.erb=mod.ERB(195,192,nfft=1536,high_lim=24000,fs=48000)
 # The 387->194->97 geometry contains an even intermediate frequency width.
 # Generalize the author's odd-width-only assumptions at those two transitions.
 model.encoder.en_convs[1].pconv1[2]=mod.AffinePReLU(24,194)
 model.decoder.de_convs[3].pconv1[2]=mod.AffinePReLU(12,97)
 model.decoder.de_convs[3].dconv[1].output_padding=(0,1)
 state=torch.load(source/'checkpoints/model_trained_on_dns3.tar',map_location='cpu',weights_only=True)['model']
 transferred={};resized=[]
 for name,target in model.state_dict().items():
  if name.startswith('erb.'):transferred[name]=target;continue
  value=state[name]
  if value.shape!=target.shape:
   assert value.ndim==target.ndim==2,(name,value.shape,target.shape)
   assert 'affine_' in name or '_ln.' in name,(name,value.shape,target.shape)
   resized.append({'name':name,'from':list(value.shape),'to':list(target.shape)})
   value=F.interpolate(value[None,None],size=target.shape,mode='bilinear',align_corners=False)[0,0]
  transferred[name]=value
 model.load_state_dict(transferred,strict=True);model.eval()
 class StreamWide(streammod.StreamULUNAS):
  CONV_CACHE_SHAPES=[(1,2,387),(24,1,194),(24,1,97),(24,1,97),(12,1,97),(12,2,194)]
  INTER_CACHE_SHAPES=[(97,16),(97,16)]
 stream=StreamWide().eval()
 stream.erb=model.erb;stream.encoder=model.encoder;stream.dpgrnn=model.dpgrnn;stream.decoder=model.decoder
 stream.eval();caches=stream.init_caches();path=out/'ulunas_stream_48k_387bands.onnx'
 with torch.inference_mode():
  torch.onnx.export(stream,(torch.ones(1,769,1,2)*.01,*caches),str(path),input_names=['mix','conv_cache','tfa_cache','inter_cache'],output_names=['enh','conv_cache_out','tfa_cache_out','inter_cache_out'],opset_version=17,dynamo=False)
 onnx.checker.check_model(onnx.load(path))
 options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
 options.add_session_config_entry('session.intra_op.allow_spinning','0');options.add_session_config_entry('session.inter_op.allow_spinning','0')
 session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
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
 report=dict(source_revision=revision,sample_rate=48000,fft_size=1536,hop=768,window_ms=32,hop_ms=16,frequency_bins=769,compressed_bands=387,previous_compressed_bands=129,encoder_widths=[194,97,97,97,97],low_linear_bins=195,erb_bands=192,erb_upper_hz=24000,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),state_floats=sum(v.numel() for v in caches),resized_frequency_parameters=resized,onnx_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),parity=dict(peak_error=peak,snr_db=snr),quality_status='Timing and numerical parity only. Frequency-indexed parameters interpolated from 16k checkpoint; needs full-band training/refinement before quality judgment.')
 (out/'adaptation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
