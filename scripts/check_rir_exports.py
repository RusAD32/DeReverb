"""Verify streamed plug-in processor audio against the paired, offline FP32 renders."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import numpy as np
import soundfile as sf

plugin = Path(__file__).resolve().parents[1]
reports = plugin.parent / 'FastEnhancerTraining/reports'
reference = reports / 'mcrnet-commercial-20261231'
output = plugin / 'build/rir-20261231/processor-check'
processor = plugin / 'build/linux-release-x64/DeReverbProcessorTests'
models = [('fast', 2, 4096), ('quality-a', 0, 8192), ('quality-b', 1, 8192), ('large', 3, 51200)]
output.mkdir(exist_ok=True, parents=True)

def error(actual, expected):
    return round(float(20*np.log10(max(1.e-12, np.linalg.norm(actual-expected) / np.linalg.norm(expected)))), 2)

def render(job):
    (name, slot, latency), index, runtime, mode = job
    wav = output/f'{index}.wav'
    dest = output/f'{name}-{index}-{runtime}-{mode}.wav'
    quality = 0 if mode=='off' else 2 if name=='fast' else 3
    block = 257 if runtime=='onnx' else 512
    cmd = [processor,'--render-input',wav,dest,str(slot),str(block),'0','0','0','0','0',str(quality),'0',runtime]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode:
        raise RuntimeError((job,r.stdout,r.stderr))
    result = json.loads(r.stdout)
    assert result['latency_samples']==latency and not result['overload_lamp'], result
    assert runtime in result['status'].lower(), result
    y,sr = sf.read(dest)
    with np.load(reference/'device'/name/f'{index}.npz') as raw:
        expected = raw[mode].astype('d')
        assert sr==48000 and y.shape==expected.shape==(576000,)
        delta = error(y[256000:480000],raw['off'][256000:480000]) if mode=='on' else None
    rec = dict(model=name,source=index,runtime=runtime,filter=mode,block=block,latency=latency,
               start_db=error(y[:48000],expected[:48000]),error_db=error(y[:480000],expected[:480000]),
               adapted_db=error(y[256000:480000],expected[256000:480000]),versus_unfiltered_db=delta,
               status=result['status'])
    print(name,index,runtime,mode,*[rec[k] for k in ('start_db','error_db','adapted_db','versus_unfiltered_db')], flush=True)
    return rec

if __name__=='__main__':
    cases = (5,1027)
    jobs = []
    for i in cases:
        with np.load(reports/'mcrnet-raif-external-20261218/rendered'/f'{i}.npz') as f:
            sf.write(output/f'{i}.wav',f['wet'],48000,subtype='FLOAT')
        for runtime in ['onnx','openvino']:
            for mode in ['off','on']:
                jobs.extend((m,i,runtime,mode) for m in models)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(render,jobs))
    (output/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert all(max(v['error_db'],v['start_db'],v['adapted_db']) < -55 for v in rows)
