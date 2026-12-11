#!/usr/bin/env python3
"""Same-machine 48k CPU comparison with fixed vs proportional frequency widths.
Run export_ulunas_48k.py, export_ulunas_48k_wide.py and benchmark_conv_lisennet.py first.
"""
from pathlib import Path
import argparse,hashlib,json,platform,time
import numpy as np,torch,soundfile as sf,onnxruntime as ort
from benchmark_ulunas import OrtRunner,OvRunner
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=20);ap.add_argument('--repeats',type=int,default=3);a=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ort.disable_telemetry_events()
 out=ROOT/'validation-output/fullband-frequency-scaling';out.mkdir(exist_ok=True)
 wave,rate=sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav',dtype='float32');assert rate==48000
 prepared={}
 for hop in [512,768]:
  spec=torch.stft(torch.from_numpy(wave)[None],2*hop,hop_length=hop,window=torch.hann_window(2*hop),return_complex=True)
  raw=torch.view_as_real(spec).numpy();prepared['complex',hop]=[np.ascontiguousarray(raw[:,:,i:i+1,:]) for i in range(raw.shape[2])]
  if hop==768:
   phase=spec.angle().transpose(1,2);mag=spec.abs().transpose(1,2).pow(.3)
   gd=torch.diff(phase,dim=2,prepend=torch.zeros(1,phase.shape[1],1));gd=torch.atan2(gd.sin(),gd.cos())
   ifd=torch.diff(phase,dim=1,prepend=torch.zeros(1,1,phase.shape[2]))-torch.pi*torch.arange(phase.shape[2])[None,None,:]
   ifd=torch.atan2(ifd.sin(),ifd.cos());feat=torch.stack([mag,gd/torch.pi,ifd/torch.pi],dim=1).numpy()
   prepared['lisennet',hop]=[np.ascontiguousarray(feat[:,:,i:i+1,:]) for i in range(feat.shape[2])]
 jobs=[
 ('UL-UNAS 129 bands','validation-output/s3g-ulunas/48k/ulunas_stream_48k.onnx','complex',768),
 ('UL-UNAS 387 bands','validation-output/s3g-ulunas/48k-wide/ulunas_stream_48k_387bands.onnx','complex',768),
 ('LiSenNet 36k proportional','validation-output/conv-lisennet/conv-hardened-48000-stream.onnx','lisennet',768),
 ('LiSenNet 46k proportional','validation-output/conv-lisennet/conv-hardened-deep-48000-stream.onnx','lisennet',768),
 ('Current TCN','Models/tcn_final_96000.onnx','complex',512)]
 report={'date':'2026-10-30','platform':platform.platform(),'machine':'Apple M3 Pro (session hardware context)','threads':1,'sample_rate':48000,'ort':ort.__version__,'torch':torch.__version__,'seconds_per_trial':a.seconds,'trials':a.repeats,'warmup_frames':256,'scope':'FP32 neural inference, Python dispatch and pre-bound state IO. No STFT, magnitude/phase feature extraction, iSTFT, UI or DAW callback costs. Same full-band 48k input recording, with each model native hop.','models':[]}
 for name,p,kind,hop in jobs:
  path=ROOT/p;inputs=prepared[kind,hop];row={'model':name,'onnx':p,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'hop_ms':hop/rate*1000,'benchmarks':[]};checks={}
  for backend,cls in [('ORT',OrtRunner),('OpenVINO',OvRunner)]:
   try:
    runner=cls(path);check=np.concatenate([runner.run(inputs[i]).copy().reshape(-1) for i in range(64)])
    assert np.isfinite(check).all();checks[backend]=check;row['state_floats']=sum(v.size for v in runner.banks[0])
    for i in range(256):runner.run(inputs[i%len(inputs)])
    frames=round(a.seconds*rate/hop);seconds=frames*hop/rate;trials=[]
    for repeat in range(a.repeats):
     ticks=[];cpu=time.process_time();wall=time.perf_counter()
     for i in range(frames):
      start=time.perf_counter();runner.run(inputs[i%len(inputs)]);ticks.append(time.perf_counter()-start)
     wall=time.perf_counter()-wall;cpu=time.process_time()-cpu
     trials.append({'cpu_seconds':cpu,'wall_seconds':wall,'one_core_percent':cpu/seconds*100,'mean_ms':float(np.mean(ticks)*1000),'p95_ms':float(np.percentile(ticks,95)*1000),'p99_ms':float(np.percentile(ticks,99)*1000)})
    result={'backend':backend,'median_one_core_percent':float(np.median([t['one_core_percent'] for t in trials])),'median_mean_ms':float(np.median([t['mean_ms'] for t in trials])),'trials':trials};row['benchmarks'].append(result)
    print(name,backend,result['median_one_core_percent'],result['median_mean_ms'],flush=True)
   except Exception as e:row['benchmarks'].append({'backend':backend,'error':str(e)});print('ERROR',name,backend,e,flush=True)
  if len(checks)==2:
   x,y=checks.values();err=x-y;rel=float(np.linalg.norm(err)/max(np.linalg.norm(x),1e-30));assert rel<1e-3,(name,rel)
   row['backend_agreement']={'peak_error':float(np.max(np.abs(err))),'relative_l2':rel}
  report['models'].append(row);(out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 print('DONE',out/'benchmark.json',flush=True)
if __name__=='__main__':main()
