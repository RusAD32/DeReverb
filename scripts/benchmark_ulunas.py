#!/usr/bin/env python3
"""Compare pinned UL-UNAS streaming export with deployed TCN, single-thread CPU.

Evaluation only: no plugin or model weights are modified. Run from repo root.
Run export_ulunas_48k.py first to include the full-band architecture variant.
"""
from pathlib import Path
import argparse, hashlib, importlib.util, json, platform, sys, time
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def opts():
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 o.add_session_config_entry('session.intra_op.allow_spinning','0');o.add_session_config_entry('session.inter_op.allow_spinning','0')
 return o

def load_module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class OrtRunner:
 def __init__(self,path):
  self.s=ort.InferenceSession(str(path),opts(),providers=['CPUExecutionProvider'])
  ins=self.s.get_inputs();outs=self.s.get_outputs()
  self.x=np.zeros(ins[0].shape,dtype='f');self.y=np.zeros(outs[0].shape,dtype='f')
  self.banks=[[np.zeros(i.shape,dtype='f') for i in ins[1:]] for _ in range(2)]
  self.bindings=[]
  for bank in range(2):
   io=self.s.io_binding();io.bind_cpu_input(ins[0].name,self.x)
   for info,v in zip(ins[1:],self.banks[bank]):io.bind_cpu_input(info.name,v)
   for info,v in zip(outs,[self.y,*self.banks[1-bank]]):io.bind_output(info.name,'cpu',0,np.float32,v.shape,v.ctypes.data)
   self.bindings.append(io)
  self.bank=0
 def reset(self):
  for values in self.banks:
   for v in values:v.fill(0)
  self.bank=0
 def run(self,x):
  np.copyto(self.x,x);self.s.run_with_iobinding(self.bindings[self.bank]);self.bank^=1;return self.y

class OvRunner:
 def __init__(self,path):
  import openvino as ov
  self.ov=ov;core=ov.Core();model=core.read_model(str(path))
  self.compiled=core.compile_model(model,'CPU',{'INFERENCE_NUM_THREADS':1,'NUM_STREAMS':1,'PERFORMANCE_HINT':'LATENCY','INFERENCE_PRECISION_HINT':ov.Type.f32,'ENABLE_CPU_PINNING':False})
  ins=self.compiled.inputs;outs=self.compiled.outputs
  self.x=np.zeros(ins[0].shape,dtype='f');self.y=np.zeros(outs[0].shape,dtype='f')
  self.banks=[[np.zeros(i.shape,dtype='f') for i in ins[1:]] for _ in range(2)]
  self.requests=[]
  for bank in range(2):
   r=self.compiled.create_infer_request()
   for info,v in zip(ins,[self.x,*self.banks[bank]]):r.set_tensor(info,ov.Tensor(v,shared_memory=True))
   for info,v in zip(outs,[self.y,*self.banks[1-bank]]):r.set_tensor(info,ov.Tensor(v,shared_memory=True))
   self.requests.append(r)
  self.bank=0
 def reset(self):
  for values in self.banks:
   for v in values:v.fill(0)
  self.bank=0
 def run(self,x):
  np.copyto(self.x,x);self.requests[self.bank].infer(share_outputs=True);self.bank^=1;return self.y

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=20);ap.add_argument('--repeats',type=int,default=3);args=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ort.disable_telemetry_events()
 dep=ROOT/'Dependencies/ulunas-evaluation';revision=(dep/'revision.txt').read_text().strip();source=dep/('ul-unas-'+revision)
 out=ROOT/'validation-output/s3g-ulunas';out.mkdir(exist_ok=True)
 ulpath=source/'ulunas_onnx/onnx_models/ulunas_stream_simple.onnx'
 mod=load_module(source/'ulunas.py','ulunas_eval');model=mod.ULUNAS().eval()
 checkpoint=torch.load(source/'checkpoints/model_trained_on_dns3.tar',map_location='cpu',weights_only=True)
 model.load_state_dict(checkpoint['model'],strict=True)
 x,sr=sf.read(source/'audio/noisy/0174.wav',dtype='float32');assert sr==16000
 window=torch.hann_window(512)
 spec=torch.view_as_real(torch.stft(torch.from_numpy(x)[None],512,hop_length=256,window=window,return_complex=True)).numpy()
 runner=OrtRunner(ulpath);ys=[]
 for i in range(spec.shape[2]):ys.append(runner.run(np.ascontiguousarray(spec[:,:,i:i+1,:])).copy())
 combined=np.concatenate(ys,axis=2)
 streamed=torch.istft(torch.view_as_complex(torch.from_numpy(combined).contiguous()),512,hop_length=256,window=window,length=len(x)).numpy()[0]
 with torch.inference_mode():reference=model(torch.from_numpy(x)[None]).numpy()[0]
 err=streamed-reference
 check={'peak_error':float(np.max(np.abs(err))),'snr_db':float(10*np.log10(np.sum(reference.astype('d')**2)/max(np.sum(err.astype('d')**2),1e-30)))}
 print('streaming parity',check,flush=True)
 if check['peak_error']>1e-4 or check['snr_db']<65:raise RuntimeError('Streaming export differs from original checkpoint')
 report={'benchmark_input':'48k p002_emo_adoration_sentences-room/input.wav, downsampled only for 16k UL-UNAS','platform':platform.platform(),'machine':platform.machine(),'threads':1,'torch':torch.__version__,'onnxruntime':ort.__version__,'ulunas_revision':revision,'ulunas_onnx_sha256':sha(ulpath),'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),'streaming_export_parity':check,'scope':'FP32 neural inference + Python dispatch and cache binding, mono. Excludes FFT/resampling/audio callback. Native sample rates differ; percentages normalize by represented audio duration. No S3G implementation available.','benchmarks':[]}
 base_wave,base_rate=sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav',dtype='float32')
 models=[('UL-UNAS 16k',ulpath,16000,256,257),('Current TCN 48k',ROOT/'Models/tcn_final_96000.onnx',48000,512,513)]
 adapted=out/'48k/ulunas_stream_48k.onnx'
 if adapted.exists():models.insert(1,('UL-UNAS 48k',adapted,48000,768,769))
 for name,path,rate,hop,bins in models:
  frames=round(args.seconds*rate/hop)
  # Precompute real audio spectra; each network sees the same recording at its native rate.
  from scipy.signal import resample_poly
  wave=resample_poly(base_wave,rate,base_rate).astype('f') if rate!=base_rate else base_wave
  win=torch.hann_window(2*hop)
  spectra=torch.view_as_real(torch.stft(torch.from_numpy(wave)[None],2*hop,hop_length=hop,window=win,return_complex=True)).numpy()
  inputs=[np.ascontiguousarray(spectra[:,:,i:i+1,:]) for i in range(spectra.shape[2])]
  outputs_by_backend={}
  for backend,cls in [('ORT',OrtRunner),('OpenVINO',OvRunner)]:
   try:
    runner=cls(path)
    runner.reset();preview=[runner.run(inputs[i]).copy() for i in range(min(64,len(inputs)))];outputs_by_backend[backend]=np.concatenate(preview,axis=2)
    warm=256
    for i in range(warm):runner.run(inputs[i%len(inputs)])
    trials=[]
    for repeat in range(args.repeats):
     ticks=[];cpu=time.process_time();wall=time.perf_counter()
     for i in range(frames):
      start=time.perf_counter();runner.run(inputs[i%len(inputs)]);ticks.append(time.perf_counter()-start)
     elapsed=time.perf_counter()-wall;used=time.process_time()-cpu;duration=frames*hop/rate
     trials.append(dict(cpu_seconds=used,wall_seconds=elapsed,one_core_percent=used/duration*100,wall_rtf=elapsed/duration,mean_ms=np.mean(ticks)*1000,p95_ms=np.percentile(ticks,95)*1000,p99_ms=np.percentile(ticks,99)*1000))
    row=dict(model=name,backend=backend,native_rate=rate,hop=hop,hop_ms=hop/rate*1000,state_floats=sum(v.size for v in runner.banks[0]),trials=trials,median_one_core_percent=float(np.median([t['one_core_percent'] for t in trials])),median_mean_ms=float(np.median([t['mean_ms'] for t in trials])))
    report['benchmarks'].append(row);print(name,backend,row['median_one_core_percent'],row['median_mean_ms'],flush=True)
   except Exception as e:
    report['benchmarks'].append(dict(model=name,backend=backend,error=str(e)));print(name,backend,'ERROR',e,flush=True)
   (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
  if len(outputs_by_backend)==2:
   a,b=outputs_by_backend.values();report.setdefault('backend_agreement',{})[name]={'peak_spectrum_error':float(np.max(np.abs(a-b))),'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))}
 (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
