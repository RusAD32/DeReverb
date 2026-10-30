#!/usr/bin/env python3
"""Create separate dynamic-INT8 exports with one-step GRU matrix lowering.

Run with .venv-export/bin/python. Keeps every FP32 model unchanged. External
spectra, hidden states, convolutions and nonlinearities remain FP32.
"""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
import onnx,onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic,QuantType
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'FastEnhancerTraining/scripts'))
from benchmark_fastenhancer_gru_int8 import lower
REPORT=ROOT.parent/'FastEnhancerTraining/reports/fastenhancer-int8-pffft-build-20261030'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def session(p):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(str(p),o,providers=['CPUExecutionProvider'])
def main():
 REPORT.mkdir(exist_ok=True,parents=True);models=[]
 manifest=json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())
 for row in manifest['models']:
  source=ROOT/'Models'/row['file'];assert digest(source)==row['onnx_sha256']
  stem=source.stem;rewritten=REPORT/(stem+'-gru-fp32.onnx');dest=ROOT/'Models'/(stem+'_int8_dynamic.onnx')
  lower(source,rewritten)
  quantize_dynamic(rewritten,dest,weight_type=QuantType.QInt8,per_channel=True,
    op_types_to_quantize=['MatMul'],extra_options={'MatMulConstBOnly':True})
  sessions=[session(p) for p in [source,rewritten,dest]]
  inputs=sessions[0].get_inputs();states=[{n.name:np.zeros(n.shape,dtype='float32') for n in inputs[1:]} for _ in sessions]
  frames=np.fromfile(ROOT.parent/'FastEnhancerTraining/reports/fastenhancer-inference-only-20261030'/(row['size']+'-spectra.f32'),dtype='float32').reshape(-1,1,513,1,2)[:256]
  delta=[0.,0.];refpower=0.;errpower=0.
  for frame in frames:
   outputs=[]
   for s,state in zip(sessions,states):
    result=s.run(None,dict(spec_in=frame,**state));outputs.append(result[0])
    for n,v in zip(inputs[1:],result[1:]):state[n.name]=v
    assert all(np.isfinite(v).all() for v in result)
   delta[0]=max(delta[0],float(np.max(abs(outputs[1]-outputs[0]))))
   delta[1]=max(delta[1],float(np.max(abs(outputs[2]-outputs[0]))))
   refpower+=float(np.sum(outputs[0].astype('float64')**2));errpower+=float(np.sum((outputs[2].astype('float64')-outputs[0])**2))
  assert delta[0]<3e-4,delta
  ops=dict(Counter(n.op_type for n in onnx.load(dest).graph.node));assert ops.get('MatMulInteger',0)>0 and ops.get('GRU',0)==0
  entry=dict(source=row['file'],source_sha256=digest(source),file=dest.name,sha256=digest(dest),step=row['step'],size=row['size'],
    bytes=dest.stat().st_size,operators=ops,verification=dict(frames=len(frames),fp32_lowering_max_spectral_error=delta[0],int8_max_spectral_error=delta[1],int8_spectral_difference_snr_db=10*np.log10(refpower/errpower)))
  models.append(entry);print(json.dumps(entry),flush=True)
 (ROOT/'Models/fastenhancer_int8_manifest.json').write_text(json.dumps(dict(format='ORT dynamic INT8 constant-weight MatMul, including lowered GRUs',hidden_state_dtype='float32',models=models),indent=2)+'\n')
if __name__=='__main__':main()
