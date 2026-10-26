#!/usr/bin/env python3
"""Diagnose weak removal: raw input, residual extrapolation, cascade, level sweep."""
import hashlib
import io
import zipfile
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import benchmark_fastenhancer_checkpoints as bench
from benchmark_public_dereverb import score, moss_loader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'validation-output/removal-strength-2026-10-26'
REPORT = ROOT/'validation/removal-strength-2026-10-26.json'


def levels(y, x, sr):
    def db(a,b): return float(10*np.log10(max(np.sum(a.astype('d')**2),1e-25)/max(np.sum(b.astype('d')**2),1e-25)))
    r = {'output_input_rms_db': db(y,x), 'removed_stem_input_rms_db': db(x-y,x)}
    r['interval_gain_db'] = {}
    for a,b in [(.36,.4),(3.6,3.7),(5.72,5.8),(5.76,5.8)]:
        sl=slice(round(a*sr),round(b*sr));r['interval_gain_db'][f'{a:.2f}-{b:.2f}']=db(y[sl],x[sl])
    return r


def finalize_report(report):
    report['models'] = json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())
    fixture_report = ROOT/'validation/public-model-comparison-2026-10-26.json'
    report['fixture_comparison_sha256'] = hashlib.sha256(fixture_report.read_bytes()).hexdigest()
    report['by_case'] = {}
    for case in sorted({r['case'] for r in report['paired']}):
        group = {}
        for strategy in sorted({r['strategy'] for r in report['paired']}):
            rows = [r for r in report['paired'] if r['case'] == case and r['strategy'] == strategy]
            group[strategy] = {key: float(np.mean([r[key] for r in rows])) for key in ['stoi', 'si_sdr_db']}
        report['by_case'][case] = group
    report['conclusions'] = {
        'current_clip': 'Near-pass-through is reproducible on exact plugin input. This is independent of host silence fixes and user confirms Strength 100%, Clean 0dB, Reverb muted.',
        'shortcuts': 'A second pass barely improves retained known-clean room cases while doubling inference work. Linear residual extrapolation degrades wet-reference intelligibility and can reintroduce phase-inverted tails. Neither is deployed.',
        'gain': 'Gain-and-undo sweeps are not a validated remedy: Small at 30x input attenuates the annotated aspiration by 12-20dB; Medium quiet-interval attenuation remains below 0.2dB. Large changes in the difference signal alone are not quality gains.',
        'public': 'DPDFNet-2 is the most practical tested audition candidate: substantially more attenuation in the measured quiet interval, modest annotated aspiration attenuation, archived controlled CPU cost below Medium. It intentionally preserves early reflections and is not an established final-quality fix.',
        'limits': ['User clip has no anechoic ground truth; quiet-window energy alone cannot identify removed reverb.', 'Acon renders include downstream FX and cannot be numerically ranked against these pre-FX outputs.', 'Known-clean set is small and training overlap unverified.', 'No subjective listening by the agent. No plugin default, model, or controls changed.']}


def package_user():
    archive = ROOT/'build/package/DeReverb-exact-input-removal-comparison-2026-10-26.zip'
    archive.parent.mkdir(exist_ok=True, parents=True)
    files = {'00-input.wav': OUT/'input.wav'}
    for number, model in enumerate(['Small-best-3000','Small-latest-7750','Medium-best-36000','Medium-latest-46750'],1):
        files[f'{number:02}-{model}.wav'] = OUT/f'{model}-user-one-pass.wav'
    for number, model in enumerate(['DPDFNet-2','DPDFNet-8','UVR-112','MossFormer2'],5):
        files[f'{number:02}-{model}.wav'] = OUT/f'{model}-user.wav'
    note = ('Private exact-input comparison. All outputs mono 48 kHz, full strength, aligned to original input.\n'
            'No downstream EQ/compression/de-essing and no loudness normalization.\n'
            '00-input is plugin input, NOT an anechoic clean target.\n'
            '01-04 are unchanged deployed model weights. 05-08 are public references.\n'
            'Start by comparing 00, 01, 03, 05. DPDFNet-2 is a listening candidate, not a proven winner.\n'
            'aspiration: 5.72-5.80s (most affected part 5.76-5.80s). Quiet measurement: 3.60-3.70s.\n'
            'Crops include context; delta stems are input minus output and may contain speech.\n'
            'Acon is excluded here because its available render includes downstream effects.\n'
            'Listen for both room removal and preservation of the performance.\n'
            'User audio stays local. Do not commit or redistribute this archive.\n')
    x,sr = sf.read(OUT/'input.wav')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',note)
        z.write(REPORT,'measurements.json')
        for name,path in files.items():
            z.write(path,name)
            y,rate=sf.read(path);assert rate==sr and y.shape==x.shape
            for label,a,b in [('aspiration',5.40,6.10),('quiet-segment',3.35,3.90)]:
                buf=io.BytesIO();sf.write(buf,y[round(a*sr):round(b*sr)],sr,format='WAV',subtype='PCM_24')
                z.writestr(f'{label}/{name}',buf.getvalue())
            if not name.startswith('00'):
                buf=io.BytesIO();sf.write(buf,x-y,sr,format='WAV',subtype='PCM_24');z.writestr(f'delta/{name}',buf.getvalue())
        assert z.testzip() is None
    print('LISTENING',archive)


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);ort.disable_telemetry_events()
    OUT.mkdir(exist_ok=True)
    source=Path.home()/'Downloads/snippet_clean.flac'; user,sr=sf.read(source,dtype='float32');assert sr==48000
    sf.write(OUT/'input.wav',user,sr,subtype='FLOAT')
    report={'note':'Diagnostic only: no plugin controls or weights changed. Exact user input has no clean reference; difference-stem energy is NOT a reverb-removal score. Known-clean metrics on six retained synthetic cases qualify residual extrapolation/cascade. Training overlap unverified.',
            'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'user':[],'paired':[],'public_user':[]}
    fixtures=ROOT/'validation-output/public-comparison-2026-10-26/extended'
    cases=['p012_rainbow_05_whisper-dry','p016_rainbow_03_regular-dry','p014_rainbow_04_loud-dry_loud',
           'p020_freeform_speech_01-early','p014_rainbow_04_loud-short_room','p017_rainbow_08_fast-long_room']
    def save():REPORT.write_text(json.dumps(report,indent=2)+'\n')
    for selection,m in enumerate(json.loads((ROOT/'Models/fastenhancer_manifest.json').read_text())['models']):
        modelpath=ROOT/'Models'/m['file'];assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==m['onnx_sha256']
        session=ort.InferenceSession(str(modelpath),bench.options(1),providers=['CPUExecutionProvider'])
        initial=[np.zeros(i.shape,dtype='f') for i in session.get_inputs()[1:]]
        frontend=SimpleNamespace(stft=SimpleNamespace(window=torch.hann_window(1024),n_fft=1024,hop_size=m['native_hop']))
        run=lambda x:bench.waveform(session,frontend,x,initial)
        name=f'{m["size"].capitalize()}-{m["label"]}-{m["step"]}'
        for case in ['user']+cases:
            if case=='user':x=user;target=None;y,_=sf.read(ROOT/f'validation-output/exact-input-2026-10-26/{m["size"].capitalize()}-{m["label"]}-fixed-257.wav',dtype='float32')
            else:
                folder=fixtures/case;x,_=sf.read(folder/'input.wav',dtype='float32');target,_=sf.read(folder/'reference.wav',dtype='float32');y,_=sf.read(folder/f'{name}.wav',dtype='float32')
            variants={'one-pass':y,'residual-1.5x':x+1.5*(y-x),'residual-2x':x+2*(y-x),'residual-4x':x+4*(y-x),'two-pass':run(y)}
            if case=='user':
                for gain in [.1,3,10,30]:variants[f'input-gain-{gain:g}x']=run(x*gain)/gain
            for strategy,result in variants.items():
                assert len(result)==len(x) and np.isfinite(result).all()
                row={'model':name,'case':case,'strategy':strategy}
                if target is not None:row.update(score(result,target,x,sr));report['paired'].append(row)
                else:
                    row.update(levels(result,x,sr));report['user'].append(row)
                sf.write(OUT/f'{name}-{case}-{strategy}.wav',result,sr,subtype='FLOAT')
            print(name,case,flush=True);save()
    # Public references now get the EXACT pre-slot input, not the post-FX bypass.
    for name,variant,renderer in [('DPDFNet-2',2,'macos-release-arm64'),('DPDFNet-8',8,'macos-release-arm64'),('UVR-112',112,'onnx-fallback')]:
        dest=OUT/f'{name}-user.wav'
        run=subprocess.run([str(ROOT/f'build/{renderer}/DeReverbRender'),str(OUT/'input.wav'),str(dest),'257','0','1',str(variant),'1','0','0','1'],capture_output=True,text=True,check=True)
        stats=json.loads(run.stdout);assert stats['missed_hops']==stats['dropped_hops']==0
        y,rate=sf.read(dest);assert rate==sr and len(y)==len(user) and np.isfinite(y).all()
        report['public_user'].append({'model':name,**levels(y,user,sr),'renderer':stats});save();print(name,'user',flush=True)
    y=moss_loader()(user);sf.write(OUT/'MossFormer2-user.wav',y,sr,subtype='FLOAT')
    report['public_user'].append({'model':'MossFormer2-48K-stock-dither',**levels(y,user,sr)})
    report['summary']={}
    for strategy in sorted({r['strategy'] for r in report['paired']}):
        rows=[r for r in report['paired'] if r['strategy']==strategy]
        report['summary'][strategy]={key:float(np.mean([r[key] for r in rows])) for key in ['stoi','si_sdr_db','projection_gain_db','active_frames_attenuated_over_12db']}
        tails=[r['gain_compensated_tail_attenuation_db'] for r in rows if 'gain_compensated_tail_attenuation_db' in r]
        if tails:report['summary'][strategy]['mean_gain_compensated_tail_attenuation_db']=float(np.mean(tails))
    finalize_report(report)
    save();package_user();print('PASS',REPORT)


if __name__=='__main__':main()
