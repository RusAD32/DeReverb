"""Frozen ringing assessment, reference controls and native processor ladders.

CPU inference/evaluation only. No training, retuning, plugin installation or
edits to previous experiments. Requires the retained four-path comparison.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
# Reuse the already installed CPU ONNX runtime without changing training deps.
sys.path.append(str(ROOT/'Dependencies/uvr-python/.venv/lib/python3.13/site-packages'))
import numpy as np
import scipy
from scipy import signal
import soundfile as sf
import torch
import onnxruntime as ort
ort.disable_telemetry_events()

import ringing_metrics as metrics
import experiment_residual_harmonic_order as residual
import experiment_room_postfilters as core

SOURCE=ROOT/'validation-output/standard-model-comparison-20261027'
OUT=ROOT/'validation-output/ringing-assessment-20261027'
SIGMOS=WORKSPACE/'research/SIG-Challenge/ICASSP2024/sigmos'
METHODS=('input','ours','ours-residual','acon-neural','acon-temporal')
RENDER=ROOT/'build/linux-release-x64/DeReverbRender'
ACON=SOURCE/'acon-temporal-ablation'
PROFILE=['0=0','1=0.5','4=0','14=0','27=0','10=1','11=0.8','12=0','28=0']


def save(path,value):
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(pending,path)


def load(path):
    audio,rate=sf.read(path,dtype='float32')
    assert rate==48000 and audio.ndim==1 and np.isfinite(audio).all()
    return audio


class Quality:
    def __init__(self):
        spec=importlib.util.spec_from_file_location('official_sigmos',SIGMOS/'sigmos.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.model=module.SigMOS(str(SIGMOS));self.model.session.set_providers(['CPUExecutionProvider'])
        self.cache=json.loads((OUT/'sigmos-cache.json').read_text()) if (OUT/'sigmos-cache.json').exists() else {}

    def score(self,audio):
        audio=np.ascontiguousarray(audio,dtype='float32')
        key=hashlib.sha256(audio.tobytes()).hexdigest()
        if key not in self.cache:
            result=self.model.run(audio,sr=48000)
            assert all(np.isfinite(v) for v in result.values())
            self.cache[key]=result
        return self.cache[key]

    def flush(self):save(OUT/'sigmos-cache.json',self.cache)


def evaluate(outputs,target,wet,quality=None,regions=(),complete=True):
    results={}
    resolutions=metrics.RESOLUTIONS if complete else (4096,)
    reference={n:metrics.published_representation(target,n) for n in resolutions}
    for method,audio in outputs.items():
        assert len(audio)==len(target)
        gain=metrics.strong_gain(audio,target)
        result=dict(strong_frame_match_gain_db=20*np.log10(gain) if gain is not None else None,
                    published={},level_matched_published={},published_regions={},level_matched_published_regions={})
        for n in resolutions:
            representation=metrics.published_representation(audio,n)
            result['published'][str(n)]=metrics.published_split(reference[n],representation)
            for region in regions:
                result['published_regions'].setdefault(region['name'],{})[str(n)]=metrics.published_region(reference[n],representation,n,region)
            if gain is not None:
                matched=metrics.published_representation(audio*gain,n)
                result['level_matched_published'][str(n)]=metrics.published_split(reference[n],matched)
                for region in regions:
                    result['level_matched_published_regions'].setdefault(region['name'],{})[str(n)]=metrics.published_region(reference[n],matched,n,region)
        result['speech_active']=metrics.spectral_diagnostics(audio,target,wet,4096)
        result['template_whole']=metrics.template_fit(audio,target,wet)
        result['regions']={}
        for region in regions:
            result['regions'][region['name']]={str(n):metrics.spectral_diagnostics(audio,target,wet,n,region) for n in (4096,8192)}
        if quality is not None:
            result['sigmos']=quality.score(audio)
            if gain is not None:result['level_matched_sigmos']=quality.score(audio*gain)
        results[method]=result
    return results


def oracle_controls(records,quality):
    path=OUT/'oracle-controls.json'
    if path.exists():return json.loads(path.read_text())
    rows=[]
    selected=[r for r in records if r['group'] in ('close-v4','lowmid-v5')]
    for index,row in enumerate(selected):
        ident=row['id'];t=load(SOURCE/'audio'/f'{ident}-target.wav');x=load(SOURCE/'audio'/f'{ident}-input.wav')
        ladder={f'alpha-{a:g}':(t.copy() if a==0 else x.copy() if a==1 else (t.astype('float64')+a*(x.astype('float64')-t)).astype('float32')) for a in (0,.25,.5,.75,1)}
        values=evaluate(ladder,t,x,quality,metrics.REGIONS.get(ident,()),False)
        falsification={}
        if ident in metrics.REGIONS or index<2:
            controls={f'wet-gain-{gain:g}':x*gain for gain in (.25,.5,1.,2.)}
            controls.update(silence=np.zeros_like(t),lowpass_wet=signal.sosfiltfilt(signal.butter(4,3000,fs=48000,output='sos'),x).astype('float32'))
            falsification=evaluate(controls,t,x,quality,(),False)
        rows.append(dict(id=ident,group=row['group'],ladder=values,controls=falsification))
        quality.flush();print(json.dumps(dict(phase='oracle-controls',done=index+1,total=len(selected),id=ident)),flush=True)
    save(path,rows);return rows


def render_native(ident,wet,params):
    folder=OUT/'processor-audio';folder.mkdir(exist_ok=True)
    scratch=OUT/'scratch';scratch.mkdir(exist_ok=True)
    if all((folder/f'{ident}-{m}.wav').exists() for m in METHODS if m!='input'):
        return {m:load(folder/f'{ident}-{m}.wav') for m in METHODS if m!='input'}
    extended=np.pad(wet,(0,8192));input_path=scratch/'ours-input.wav';output_path=scratch/'ours-output.wav'
    sf.write(input_path,extended,48000,subtype='FLOAT')
    rendered=subprocess.run([str(RENDER),str(input_path),str(output_path),'257','0','1','13000','1','0','0','1','-1','1'],capture_output=True,text=True,check=True,timeout=90)
    stats=json.loads(rendered.stdout.strip().splitlines()[-1]);assert stats['latency_samples']==3584
    assert stats['missed_hops']==stats['dropped_hops']==0
    ours=load(output_path)
    result={'ours':ours[:len(wet)],'ours-residual':residual.apply_residual(extended,ours,params)[:len(wet)]}
    padded=np.pad(extended,(0,6144)).astype('<f4')
    acon_input=scratch/'acon-input.f32';np.column_stack([padded,padded]).tofile(acon_input)
    logs={'ours':stats}
    for method,bypass in [('acon-neural',True),('acon-temporal',False)]:
        output_path=scratch/(method+'.f32')
        run=subprocess.run([str(ACON),str(acon_input),str(output_path),'48000','256',str(int(bypass)),*PROFILE],capture_output=True,text=True,check=True,timeout=90)
        stats=json.loads(run.stdout);assert stats['latency']==6144
        samples=np.fromfile(output_path,dtype='<f4').reshape(-1,2)
        assert len(samples)==len(padded) and np.array_equal(samples[:,0],samples[:,1]) and np.isfinite(samples).all()
        result[method]=samples[6144:6144+len(wet),0].copy();logs[method]=stats
    for method,audio in result.items():sf.write(folder/f'{ident}-{method}.wav',audio,48000,subtype='FLOAT')
    save(folder/f'{ident}-render.json',logs)
    return result


def choose_ladder_sources(records):
    source_rows={r['id']:r['source'] for r in json.loads((ROOT/'validation-output/room-postfilter-20261028/cases.json').read_text())}
    selected=[r for ident in metrics.REGIONS for r in records if r['id']==ident]
    rooms={source_rows[r['id']]['physical_room_id'] for r in selected}
    speakers={source_rows[r['id']]['speaker_id'] for r in selected}
    for row in records:
        if len(selected)>=6:break
        if row['group'] not in ('close-v4','lowmid-v5'):continue
        source=source_rows[row['id']]
        if source['physical_room_id'] in rooms or source['speaker_id'] in speakers:continue
        selected.append(row);rooms.add(source['physical_room_id']);speakers.add(source['speaker_id'])
    # Fall back only if the reused panel contains too few distinct physical rooms.
    for row in records:
        if len(selected)>=6:break
        if row['group'] in ('close-v4','lowmid-v5') and row not in selected:selected.append(row)
    assert len(selected)==6
    save(OUT/'processor-source-selection.json',[dict(id=r['id'],physical_room=source_rows[r['id']]['physical_room_id'],speaker=source_rows[r['id']]['speaker_id']) for r in selected])
    return selected


def processor_ladders(records,quality,params):
    path=OUT/'processor-ladders.json'
    completed=json.loads(path.read_text()) if path.exists() else []
    selected=choose_ladder_sources(records)
    for row in selected:
        original=row['id'];target=load(SOURCE/'audio'/f'{original}-target.wav');wet=load(SOURCE/'audio'/f'{original}-input.wav')
        for alpha in (0,.25,.5,.75,1):
            ident=f'{original}-alpha-{alpha:g}'
            if any(r['id']==ident for r in completed):continue
            source=target.copy() if alpha==0 else wet.copy() if alpha==1 else (target.astype('float64')+alpha*(wet.astype('float64')-target)).astype('float32')
            outputs=render_native(ident,source,params)
            outputs['input']=source
            values=evaluate(outputs,target,source,quality,metrics.REGIONS.get(original,()),False)
            # Template coordinates also measured against the unscaled room basis.
            for method,audio in outputs.items():values[method]['fixed_room_basis']=metrics.template_fit(audio,target,wet)
            matches={}
            if alpha==1:
                for method in METHODS[1:]:
                    cached=load(SOURCE/'audio'/f'{original}-{method}.wav')
                    error=float(np.max(abs(outputs[method]-cached)))
                    assert error<2e-6,(original,method,error)
                    matches[method]=error
            for suffix,audio in [('input',source),('target',target)]:sf.write(OUT/'processor-audio'/f'{ident}-{suffix}.wav',audio,48000,subtype='FLOAT')
            completed.append(dict(id=ident,source_id=original,alpha=alpha,methods=values,cache_reproduction_max_error=matches))
            save(path,completed);quality.flush()
            print(json.dumps(dict(phase='native-processor-ladder',done=len(completed),total=30,id=ident)),flush=True)
    return completed


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    previous=json.loads((SOURCE/'contract.json').read_text())
    assert core.digest(RENDER)==previous['renderer_sha256']
    assert core.digest(ACON)==previous['acon_renderer_sha256']
    assert core.digest(ROOT/'Models/fastenhancer_best_13000.onnx')==previous['model_sha256']
    assert core.digest(residual.residual.__file__)==previous['source_hashes'][Path(residual.residual.__file__).name]
    assert core.digest(residual.__file__)==previous['source_hashes'][Path(residual.__file__).name]
    assert core.digest(core.__file__)==previous['source_hashes'][Path(core.__file__).name]
    model=SIGMOS/'model-sigmos_1697718653_41d092e8-epo-200.onnx'
    assert core.digest(model)=='f939dcc1945055a435565b4369e27dafd0f87df3cea4e2ff6eb81225e52cc53b'
    contract=dict(script_sha256=core.digest(__file__),metrics_sha256=core.digest(metrics.__file__),
        source_contract_sha256=core.digest(SOURCE/'contract.json'),model_sha256=previous['model_sha256'],
        source_audio_sha256={path.name:core.digest(path) for path in sorted((SOURCE/'audio').glob('*.wav'))},
        renderer_sha256=previous['renderer_sha256'],acon_renderer_sha256=previous['acon_renderer_sha256'],
        acon_model_sha256=previous['acon_model_sha256'],acon_parameters=PROFILE,residual_params=previous['residual_params'],
        sigmos_model_sha256=core.digest(model),sigmos_source_sha256=core.digest(SIGMOS/'sigmos.py'),
        sigmos_source_commit='bf4525153b6ed998f19d9e79ff1fd00f55dec42b',
        onnxruntime=ort.__version__,scipy=scipy.__version__,torch=str(torch.__version__),
        authoritative_regions=metrics.REGIONS,sample_rate=48000,
        neural_training=False,plugin_changes=False,retuning=False,
        annotations_used_only_for_scoring=True,
        sigmos_scope='Ordinary speech only; full clip at native 48 kHz, raw and diagnostic strong-frame level matched; official alpha estimator, not ground truth',
        alignment='Existing fixed processor delays only; no fitted waveform shift',
        note='Reused exploratory examples, not an independent subjective test. Room-strength scales reflections while retaining the same direct speech; not a new physical mic position.')
    path=OUT/'contract.json'
    if path.exists():assert json.loads(path.read_text())==contract,'Changed benchmark: use a new output directory'
    else:save(path,contract)
    shutil.copyfile(__file__,OUT/'benchmark-script.py');shutil.copyfile(metrics.__file__,OUT/'metrics-script.py')
    records=json.loads((SOURCE/'examples.json').read_text())
    quality=Quality();path=OUT/'metrics-existing.json'
    scored=json.loads(path.read_text()) if path.exists() else []
    start=time.monotonic()
    for index,row in enumerate(records):
        ident=row['id']
        if any(r['id']==ident for r in scored):continue
        target=load(SOURCE/'audio'/f'{ident}-target.wav')
        outputs={method:load(SOURCE/'audio'/f'{ident}-{method}.wav') for method in METHODS}
        for method in METHODS[1:]:assert core.digest(SOURCE/'audio'/f'{ident}-{method}.wav')==row[method]['audio_sha256']
        regions=metrics.REGIONS.get(ident,())
        values=evaluate(outputs,target,outputs['input'],quality if row['speech_metrics'] else None,regions)
        if row['speech_metrics']:values['target_sigmos']=quality.score(target)
        scored.append(dict(id=ident,group=row['group'],dry=row['dry'],speech=row['speech_metrics'],methods=values))
        save(path,scored);quality.flush()
        print(json.dumps(dict(phase='existing-cases',done=index+1,total=len(records),id=ident,seconds=round(time.monotonic()-start,1))),flush=True)
    oracle_controls(records,quality)
    processor_ladders(records,quality,previous['residual_params'])
    assert core.digest(RENDER)==previous['renderer_sha256'] and core.digest(ACON)==previous['acon_renderer_sha256']
    save(OUT/'COMPLETE.json',dict(cases=len(scored),processor_cases=30,oracle_ladders=16,
        neural_training=False,seconds=time.monotonic()-start))
    print('[complete] '+str(OUT),flush=True)


if __name__=='__main__':main()
