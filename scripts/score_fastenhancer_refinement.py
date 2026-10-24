#!/usr/bin/env python3
"""Add intelligibility/spectral diagnostics and paired validation-report analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from pystoi import stoi
from scipy import signal
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]


def measures(y,target,sr):
    assert y.shape == target.shape and y.ndim == 1
    assert np.isfinite(y).all() and np.isfinite(target).all()
    _,_,a=signal.stft(y,fs=sr,nperseg=1024,noverlap=512)
    _,_,b=signal.stft(target,fs=sr,nperseg=1024,noverlap=512)
    a=np.abs(a);b=np.abs(b)
    select=b>max(b.max()*1e-3,1e-10)
    log_error=20*np.log10(np.maximum(a,1e-10))-20*np.log10(np.maximum(b,1e-10))
    return {'stoi':float(stoi(target,y,sr,extended=False)),
        'spectral_convergence':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-20)),
        'active_log_spectral_distance_db':float(np.sqrt(np.mean(log_error[select]**2)))}


def summarize_validation(a,b):
    assert len(a['examples'])==len(b['examples'])
    keys=['index','speaker_id','room_id','condition','identity','sampling_branch','crop_start','direct_index','alignment_samples','target_polarity','shared_gain']
    assert all(all(x.get(k)==y.get(k) for k in keys) for x,y in zip(a['examples'],b['examples']))
    assert all(x['input_si_sdr_db']==y['input_si_sdr_db'] for x,y in zip(a['examples'],b['examples']))
    groups={}
    for key in ['identity','condition','sampling_branch']:
        groups[key]={}
        for group in sorted({str(x.get(key)) for x in a['examples']}):
            pairs=[(x,y) for x,y in zip(a['examples'],b['examples']) if str(x.get(key))==group]
            delta=[y['output_si_sdr_db']-x['output_si_sdr_db'] for x,y in pairs]
            groups[key][group]={'count':len(pairs),'initial_si_sdr_db':float(np.mean([x['output_si_sdr_db'] for x,y in pairs])),
                'best_si_sdr_db':float(np.mean([y['output_si_sdr_db'] for x,y in pairs])),
                'mean_improvement_db':float(np.mean(delta)),'improved_examples':sum(x>0 for x in delta),'worst_change_db':min(delta)}
            if all(not x['identity'] for x,y in pairs):
                input_delta=[y['output_si_sdr_db']-y['input_si_sdr_db'] for x,y in pairs]
                groups[key][group].update(best_vs_input_mean_improvement_db=float(np.mean(input_delta)),
                    best_vs_input_improved_examples=sum(x>0 for x in input_delta))
    return {'paired_examples_verified':True,'examples':len(a['examples']),
        'initial_loss':a['mean_loss'],'best_loss':b['mean_loss'],
        'initial_by_group':a['by_group'],'best_by_group':b['by_group'],'groups':groups,
        'note':'Reports are user-supplied and do not identify their checkpoint SHA or step. Their losses use the refinement objective and are not comparable to the old run loss.'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'validation-output/fastenhancer-refinement-2026-10-24')
    p.add_argument('--baseline',type=Path,default=ROOT/'validation-output/fastenhancer-comparison')
    p.add_argument('--initial-validation',type=Path)
    p.add_argument('--best-validation',type=Path)
    args=p.parse_args();file=args.output/'quality-comparison.json';report=json.loads(file.read_text())
    for section in ['core','extended']:
        for case in report[section]:
            folder=args.output/section/(case['source'][:-4]+'-'+case['condition'])
            target,sr=sf.read(folder/'reference.wav');wet,wet_sr=sf.read(folder/'input.wav')
            assert wet_sr == sr
            case['input'].update(measures(wet,target,sr))
            for model,values in case['outputs'].items():
                source=folder/(model+'.wav')
                if not source.exists():source=args.baseline/folder.name/(model+'.wav')
                y,output_sr=sf.read(source);assert output_sr == sr
                values.update(measures(y,target,sr))
        summary=report[section+'_summary']
        for condition,models in summary.items():
            rows=[c for c in report[section] if c['condition']==condition]
            for model,stats in models.items():
                for key in ['stoi','spectral_convergence','active_log_spectral_distance_db']:
                    stats['mean_'+key]=float(np.mean([c['outputs'][model][key] for c in rows]))
                stats['mean_stoi_improvement']=float(np.mean([c['outputs'][model]['stoi']-c['input']['stoi'] for c in rows]))
        print(section,'scored',len(report[section]),flush=True)
    if args.initial_validation and args.best_validation:
        a=json.loads(args.initial_validation.read_text());b=json.loads(args.best_validation.read_text())
        report['supplied_validation']=summarize_validation(a,b)
        report['supplied_validation']['files']=[{'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in [args.initial_validation,args.best_validation]]
    report['metric_notes']='Main SI-SDR/SNR/STOI are not lag-corrected. Log-spectral distance excludes target bins below -60 dB relative to the peak. STOI is an intelligibility proxy, not a subjective quality score. Training-specific preprocessing is not supplied.'
    file.write_text(json.dumps(report,indent=2)+'\n')
    for section in ['core_summary','extended_summary']:
        for condition,models in report[section].items():
            print(section,condition,{m:round(v['mean_stoi'],3) for m,v in models.items()},flush=True)


if __name__=='__main__':main()
