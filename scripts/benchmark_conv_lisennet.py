#!/usr/bin/env python3
"""Export and time convolutional LiSenNet at 16/48k, one CPU thread.
48k is an engineering adaptation with transferred 16k weights, not quality-validated.
"""
import argparse,hashlib,importlib,json,platform,sys,time
from pathlib import Path
import numpy as np,onnx,onnxruntime as ort,soundfile as sf,torch
from scipy.signal import resample_poly
from benchmark_ulunas import OrtRunner,OvRunner
ROOT=Path(__file__).resolve().parents[1]

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=20);ap.add_argument('--repeats',type=int,default=3);args=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ort.disable_telemetry_events()
 dep=ROOT/'Dependencies/lisennet-evaluation';rev=(dep/'revision.txt').read_text().strip();source=dep/rev;sys.path.insert(0,str(source))
 from lisennet.model import build_lisennet
 from lisennet.streaming import LiSenNetStreamingONNX,disable_streaming
 out=ROOT/'validation-output/conv-lisennet';out.mkdir(exist_ok=True)
 audio,base_rate=sf.read(ROOT/'validation-output/fastenhancer-comparison/p002_emo_adoration_sentences-room/input.wav',dtype='float32');assert base_rate==48000
 report={'platform':platform.platform(),'source_revision':rev,'weights_revision':(dep/'hf-revision.txt').read_text().strip(),'threads':1,'ort':ort.__version__,'torch':torch.__version__,'scope':'FP32 neural mask inference + Python dispatch and explicit cache IO. Excludes STFT, phase/magnitude features, waveform reconstruction, GUI and DAW costs. Three 20s trials by default after 256 warmup frames.','variants':[]}
 for variant in ['conv-hardened','conv-hardened-deep']:
  folder=dep/'models'/variant;cfg=json.loads((folder/'config.json').read_text());weights=torch.load(folder/'g_best',map_location='cpu',weights_only=True)['generator']
  for rate in [16000,48000]:
   conf={**cfg,'n_fft':rate*32//1000,'hop_length':rate*16//1000};model=build_lisennet(conf).eval();model.load_state_dict(weights,strict=True)
   if rate==48000:
    # Expand subband geometry 257->769, preserving 32ms windows and bin spacing.
    # The BN/ReLU6 convolutional model has no frequency-shaped learned parameters.
    for ds,nfreq in zip([model.encoder.conv_2,model.encoder.conv_3,model.encoder.conv_4],[769,384,192]):ds.low_freqs=nfreq//4
    for us,nfreq in zip([model.decoder.up1,model.decoder.up2,model.decoder.up3],[96,192,384]):us.low_freqs=nfreq//2
   wave=resample_poly(audio,rate,base_rate).astype('f') if rate!=base_rate else audio
   wave=wave[:4*rate]
   with torch.inference_mode():
    spec=model.power_compress(model.apply_stft(torch.from_numpy(wave)[None]));features=model.build_features(spec.abs(),spec.angle())
    reference=model.apply_mask(model.predict_mask(features),features[:,0]).numpy()
   wrapper=LiSenNetStreamingONNX(model).eval();states=wrapper.init_states(1);dummy=features[:,:,:1,:].contiguous()
   path=out/f'{variant}-{rate}-stream.onnx'
   with torch.inference_mode():
    torch.onnx.export(wrapper,(dummy,*states),str(path),input_names=['feat',*wrapper.state_input_names],output_names=['est_mag',*wrapper.state_output_names],opset_version=17,dynamo=False)
   graph=onnx.load(path)
   for node in graph.graph.node:
    if node.op_type=='Pad' and len(node.input)==3 and node.input[2]=='':del node.input[2]
   onnx.checker.check_model(graph);onnx.save(graph,path)
   feature_np=features.numpy();inputs=[np.ascontiguousarray(feature_np[:,:,i:i+1,:]) for i in range(feature_np.shape[2])]
   runner=OrtRunner(path);est=np.concatenate([runner.run(x).copy() for x in inputs],axis=1);error=est-reference
   check={'peak_error':float(np.max(np.abs(error))),'relative_l2':float(np.linalg.norm(error)/max(np.linalg.norm(reference),1e-30))}
   assert check['peak_error']<1e-4 and check['relative_l2']<1e-4,check
   row={'variant':variant,'rate':rate,'fft':conf['n_fft'],'hop':conf['hop_length'],'parameters':sum(p.numel() for p in model.parameters()),'state_floats':sum(v.numel() for v in states),'state_tensors':len(states),'parity':check,'onnx_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'benchmarks':[]}
   print('export',variant,rate,'params',row['parameters'],'state',row['state_floats'],'parity',check,flush=True)
   output_checks={}
   for backend,cls in [('ORT',OrtRunner),('OpenVINO',OvRunner)]:
    try:
     runner=cls(path);check_output=[runner.run(inputs[i]).copy() for i in range(64)];output_checks[backend]=np.concatenate(check_output,axis=1)
     for i in range(256):runner.run(inputs[i%len(inputs)])
     frames=round(args.seconds*rate/conf['hop_length']);duration=frames*conf['hop_length']/rate;trials=[]
     for repeat in range(args.repeats):
      ticks=[];cpu=time.process_time();wall=time.perf_counter()
      for i in range(frames):
       start=time.perf_counter();runner.run(inputs[i%len(inputs)]);ticks.append(time.perf_counter()-start)
      wall=time.perf_counter()-wall;cpu=time.process_time()-cpu
      trials.append(dict(cpu_seconds=cpu,wall_seconds=wall,one_core_percent=100*cpu/duration,mean_ms=float(np.mean(ticks)*1000),p95_ms=float(np.percentile(ticks,95)*1000),p99_ms=float(np.percentile(ticks,99)*1000)))
     b=dict(backend=backend,trials=trials,median_one_core_percent=float(np.median([t['one_core_percent'] for t in trials])),median_mean_ms=float(np.median([t['mean_ms'] for t in trials])));row['benchmarks'].append(b)
     print(variant,rate,backend,b['median_one_core_percent'],b['median_mean_ms'],flush=True)
    except Exception as e:row['benchmarks'].append(dict(backend=backend,error=str(e)));print('ERROR',variant,rate,backend,e,flush=True)
   if len(output_checks)==2:
    a,b=output_checks.values();row['backend_agreement']={'peak_error':float(np.max(np.abs(a-b))),'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))}
   report['variants'].append(row);(out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
 (out/'benchmark.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
