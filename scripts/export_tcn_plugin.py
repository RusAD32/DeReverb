"""Export final unrefined TCN96000 to the cached per-frame plugin interface."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,torch,onnx,onnxruntime as ort
ROOT=Path(__file__).resolve().parents[1];TRAIN=ROOT.parent/'FastEnhancerTraining';sys.path.insert(0,str(TRAIN/'scripts'))
from tcn_model import SpectralTCN,TCNConfig

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 torch.set_num_threads(1)
 campaign=TRAIN/'runs/tcn-real-gains-3m-20261030';c=json.loads((campaign/'experiment.json').read_text());source=campaign/'refinement/latest.pt';state=torch.load(source,map_location='cpu',weights_only=False)
 assert state['step']==96000 and (campaign/'refinement/COMPLETE.json').exists()
 spec=dict(c['tcn']);spec['dilations']=tuple(spec['dilations']);model=SpectralTCN(TCNConfig(**spec)).eval();model.load_state_dict(state['model'],strict=True)
 class Stream(torch.nn.Module):
  def __init__(self,m):super().__init__();self.model=m
  def forward(self,spec,*states):
   y,next_states=self.model.spectrum(spec,states);return (y,*next_states)
 states=model.initial_state(1);path=ROOT/'Models/tcn_final_96000.onnx'
 with torch.inference_mode():
  torch.onnx.export(Stream(model),(torch.ones(1,513,1,2)*.01,*states),str(path),input_names=['spec_in']+[f'cache_in_{i}' for i in range(24)],output_names=['spec_out']+[f'cache_out_{i}' for i in range(24)],opset_version=17,dynamo=False)
 onnx.checker.check_model(onnx.load(path));options=ort.SessionOptions();options.intra_op_num_threads=1;session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
 generator=torch.Generator().manual_seed(96000);maximum=0.;num=den=0.;native_states=model.initial_state(1);export_states=[v.numpy().copy() for v in native_states]
 with torch.inference_mode():
  for i in range(96):
   x=torch.randn(1,513,1,2,generator=generator)*(.01 if i<16 else 1.)
   y,native_states=model.spectrum(x,native_states)
   out=session.run(None,dict(zip(['spec_in']+[f'cache_in_{j}' for j in range(24)],[x.numpy(),*export_states])))
   error=out[0]-y.numpy();maximum=max(maximum,float(abs(error).max()));num+=float((error.astype('float64')**2).sum());den+=float((y.numpy().astype('float64')**2).sum());export_states=out[1:]
 relative=(num/den)**.5;assert relative<1e-5,(relative,maximum)
 manifest=dict(model='Unrefined final TCN',step=96000,checkpoint=str(source),checkpoint_sha256=digest(source),onnx_file=path.name,onnx_sha256=digest(path),model_contract=model.contract(),export=dict(opset=17,spectrum_shape=[1,513,1,2],cache_shapes=[list(v.shape) for v in states]),verification=dict(frames=96,relative_l2=relative,max_absolute_spectral_difference=maximum))
 (ROOT/'Models/tcn_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps(manifest['verification']),flush=True)
if __name__=='__main__':main()
