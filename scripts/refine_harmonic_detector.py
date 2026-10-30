#!/usr/bin/env python3
"""Detector localization on two user-labelled development regions.

Timestamps/frequencies are labels for parameter selection and plots only, never
DSP inputs. Clean calibration clips penalize false activation; remaining test
clips are evaluated only after locking parameters. No neural training/VST edits.
"""
import base64,itertools,json,shutil,struct,time,zlib
from pathlib import Path
import numpy as np
import soundfile as sf

import experiment_room_postfilters as core
import harmonic_decay as pitch_features
import harmonic_trails as trails
import wpe_streaming as framing

REGIONS={
    'test-close-v4-063':dict(start=2.49,end=2.58,low=80.,high=125.,zoom=[1.80,2.80]),
    'test-close-v4-067':dict(start=1.27,end=1.38,low=700.,high=1000.,zoom=[.52,1.65]),
}


def grid():
    return [dict(fft=3072,common_fall_db=c,margin_db=m,min_age_frames=2,memory_ms=age,min_support=s,
                 coherence_min=0.,prominence=1.,salience_exponent=e,decay_r2_min=.3)
            for c,m,age,s,e in itertools.product((3.,6.,9.),(0.,3.,6.),(200.,350.),(4,6,8),(0.,.25))]


def masks(f,region):
    t=(np.arange(len(f['f0']))*512-1024)/48000
    hz=np.arange(f['spectra'].shape[1])*48000/3072
    return (t>=region['start'])&(t<region['end']),(hz>=region['low'])&(hz<=region['high'])


def stats(f,scores,threshold):
    power=abs(f['spectra'])**2
    mask=scores>=threshold
    active=power.sum(1)>max(power.sum(1).max()*1e-6,1e-16)
    return dict(flagged_energy_fraction=float(power[mask].sum()/max(power.sum(),1e-20)),
                flagged_active_frame_fraction=float(np.mean(mask[active].any(1))) if active.any() else 0.,
                flagged_frames=int(mask.any(1).sum()),frames=len(mask))


def png_bytes(rgb):
    rgb=np.asarray(rgb,np.uint8);height,width=rgb.shape[:2]
    def chunk(kind,data):return struct.pack('!I',len(data))+kind+data+struct.pack('!I',zlib.crc32(kind+data)&0xffffffff)
    raw=b''.join(b'\x00'+row.tobytes() for row in rgb)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,6))+chunk(b'IEND',b'')


def plot(path,ident,spectra_by_name,scores_by_name,threshold,region):
    fft=3072;hop=512
    first=next(iter(spectra_by_name.values()));times=(np.arange(len(first))*hop+hop-fft/2)/48000
    freq=np.arange(first.shape[1])*48000/fft
    left_time,right_time=region['zoom'];wanted=np.where((times>=left_time)&(times<=right_time))[0]
    display_freq=np.geomspace(4000,60,260)
    peak=max(float((abs(z)**2).max()) for z in spectra_by_name.values())
    width=1200;left=70;pw=1090;ph=260;gap=60;top0=65
    height=top0+len(spectra_by_name)*(ph+gap)+25
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<rect width="100%" height="100%" fill="#101820"/>',
         f'<text x="20" y="25" fill="white" font-size="18">{ident}: user selection and unrestricted detector</text>',
         '<text x="20" y="46" fill="#b7c8d4" font-size="13">Magenta: user-labelled region. Green: detector. Shared spectral colour scale. Audio time includes the existing 250 ms prefix.</text>']
    for panel,(name,z) in enumerate(spectra_by_name.items()):
        top=top0+panel*(ph+gap)
        p=abs(z[wanted])**2
        display=np.array([np.interp(display_freq,freq,row) for row in p]).T
        level=np.clip((10*np.log10(np.maximum(display,1e-20)/max(peak,1e-20))+70)/70,0,1)
        stops=np.array([0.,.25,.5,.75,1.]);colors=np.array([[3,8,18],[15,32,65],[100,51,27],[235,132,32],[255,245,165]])
        rgb=np.stack([np.interp(level,stops,colors[:,channel]) for channel in range(3)],axis=-1)
        if name in scores_by_name:
            score=scores_by_name[name][wanted]
            ds=np.array([np.interp(display_freq,freq,row) for row in score]).T
            selected=ds>=threshold
            rgb[selected]=.3*rgb[selected]+.7*np.array([60,255,130])
        image=base64.b64encode(png_bytes(rgb)).decode()
        actual_left=float(times[wanted[0]]);actual_right=float(times[wanted[-1]])
        svg.append(f'<text x="{left}" y="{top-8}" fill="white" font-size="15">{name}</text>')
        svg.append(f'<image x="{left}" y="{top}" width="{pw}" height="{ph}" preserveAspectRatio="none" xlink:href="data:image/png;base64,{image}"/>')
        for hz in [100,200,400,800,1000,2000,4000]:
            y=top+ph*np.log(4000/hz)/np.log(4000/60)
            svg.append(f'<text x="8" y="{y+4:.2f}" fill="#bccbd6" font-size="12">{hz}</text>')
        for tick in np.arange(np.ceil(actual_left*10)/10,actual_right+.001,.1):
            x=left+pw*(tick-actual_left)/(actual_right-actual_left)
            svg.append(f'<text x="{x-12:.2f}" y="{top+ph+18}" fill="#bccbd6" font-size="12">{tick:.1f}</text>')
        x=left+pw*(region['start']-actual_left)/(actual_right-actual_left)
        x2=left+pw*(region['end']-actual_left)/(actual_right-actual_left)
        y=top+ph*np.log(4000/region['high'])/np.log(4000/60)
        y2=top+ph*np.log(4000/region['low'])/np.log(4000/60)
        svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{x2-x:.2f}" height="{y2-y:.2f}" fill="none" stroke="#ff72dd" stroke-width="2.5"/>')
    svg.append('</svg>');path.write_text('\n'.join(svg))


def main():
    root=Path(__file__).resolve().parents[2]
    source=root/'DeReverb/validation-output/room-postfilter-20261028'
    prior=root/'DeReverb/validation-output/harmonic-decay-20261027'
    out=root/'DeReverb/validation-output/harmonic-detector-refinement-20261027'
    out.mkdir(parents=True,exist_ok=True)
    for d in ('cache','plots','audio'):(out/d).mkdir(exist_ok=True)
    metadata=json.loads((source/'cases.json').read_text());rows={r['id']:r for r in metadata}
    calibration=[]
    # Twelve unique clean-source calibration clips, all from validation only.
    for corpus,count in [('vctk',3),('hifi',3),('jvnv',4),('jnv',2)]:
        candidates=[r for r in metadata if r['source']['split']=='valid' and r['source'].get('identity') and r['source']['corpus']==corpus]
        calibration += sorted(candidates,key=lambda r:r['id'])[:count]
    assert len(calibration)==12
    contract=dict(script_sha256=core.digest(__file__),detector_sha256=core.digest(trails.__file__),
                  features_sha256=core.digest(pitch_features.__file__),framing_sha256=core.digest(framing.__file__),
                  authoritative_regions=REGIONS,regions_source='user exact timestamps; approximate frequency bands supplied by user',
                  development_ids=list(REGIONS),clean_calibration_ids=[r['id'] for r in calibration],
                  grid=grid(),thresholds=[1.5,3.],neural_training=False,whole_clip_fitting=False,
                  selection='prefer >=60% time coverage in BOTH development boxes; then minimize clean flagged energy + 0.02 clean frame rate + 0.005 development outside-box frame rate',
                  waveform_alignment_estimates='rejected; not used')
    if (out/'contract.json').exists():assert json.loads((out/'contract.json').read_text())==contract,'Use fresh output directory'
    core.save(out/'contract.json',contract);core.save(out/'regions.json',REGIONS)
    for file,name in ((__file__,'experiment-script.py'),(trails.__file__,'detector-implementation.py'),(pitch_features.__file__,'pitch-implementation.py')):shutil.copyfile(file,out/name)
    def load(ident,kind='baseline'):
        if kind=='baseline':
            with np.load(prior/'cache'/f'{ident}-f3072.npz') as z:return {k:z[k] for k in z.files}
        path=out/'cache'/f'{ident}-{kind}.npz'
        if path.exists():
            with np.load(path) as z:return {k:z[k] for k in z.files}
        row=rows[ident];wet,target,nv,_=core.prepare(row['source'],4.)
        f=pitch_features.features(target if kind=='target' else wet,3072);np.savez(path,**f);return f
    dev={i:load(i) for i in REGIONS}
    clean_calibration={r['id']:load(r['id'],'target') for r in calibration}
    # Warm compilation and prove persistent-state frame processing equivalence.
    example=dev['test-close-v4-067'];params=grid()[0]
    all_scores,_=trails.detect(example['spectra'],example['f0'],example['confidence'],**params)
    state=trails.Detector(**params);parts=[]
    for at in range(0,len(all_scores),7):parts.append(state.process_frames(example['spectra'][at:at+7],example['f0'][at:at+7],example['confidence'][at:at+7])[0])
    assert np.array_equal(all_scores,np.concatenate(parts))
    changed=example['spectra'].copy();changed[100:]*=.2
    altered,_=trails.detect(changed,example['f0'],example['confidence'],**params)
    assert np.array_equal(all_scores[:100],altered[:100])
    trials=[];started=time.monotonic()
    with (out/'search.jsonl').open('w') as stream:
        for pi,params in enumerate(grid()):
            ds={i:trails.detect(f['spectra'],f['f0'],f['confidence'],**params)[0] for i,f in dev.items()}
            cs={i:trails.detect(f['spectra'],f['f0'],f['confidence'],**params)[0] for i,f in clean_calibration.items()}
            for threshold in (1.5,3.):
                hits={};outside=[]
                for ident,f in dev.items():
                    tm,fm=masks(f,REGIONS[ident]);hits[ident]=float(np.mean(ds[ident][tm][:,fm].max(1)>=threshold))
                    outside.append(float(np.mean(ds[ident][~tm].max(1)>=threshold)))
                controls=[stats(clean_calibration[i],cs[i],threshold) for i in cs]
                energy=float(np.mean([v['flagged_energy_fraction'] for v in controls]));rate=float(np.mean([v['flagged_active_frame_fraction'] for v in controls]))
                cost=energy+.02*rate+.005*float(np.mean(outside))
                record=dict(params=params,threshold=threshold,development_coverage=hits,
                            meets_coverage=min(hits.values())>=.6,clean_energy_fraction=energy,clean_frame_fraction=rate,
                            development_outside_frame_fraction=float(np.mean(outside)),cost=cost)
                trials.append(record);stream.write(json.dumps(record)+'\n');stream.flush()
            if pi%12==0:print(json.dumps(dict(event='search',candidate=pi+1,total=len(grid()),seconds=time.monotonic()-started)),flush=True)
    eligible=[r for r in trials if r['meets_coverage']]
    selected=min(eligible,key=lambda r:r['cost']) if eligible else max(trials,key=lambda r:(min(r['development_coverage'].values()),-r['cost']))
    core.save(out/'selection-development-only.json',dict(selected=selected,coverage_eligible=len(eligible),operating_points=len(trials)))
    params=selected['params'];threshold=selected['threshold']
    # Locked before examining the remaining test examples.
    holdout=[r for r in metadata if r['source']['split']=='test' and r['id'] not in REGIONS]
    holdout_results=[]
    for at,row in enumerate(holdout):
        i=row['id'];fb=load(i);fc=load(i,'target')
        bs,_=trails.detect(fb['spectra'],fb['f0'],fb['confidence'],**params)
        clean,_=trails.detect(fc['spectra'],fc['f0'],fc['confidence'],**params)
        holdout_results.append(dict(id=i,group=row['source']['experiment_group'],baseline=stats(fb,bs,threshold),clean=stats(fc,clean,threshold)))
        if at%24==0:print(json.dumps(dict(event='separate-clips',done=at+1,total=len(holdout))),flush=True)
    core.save(out/'separate-clips.json',holdout_results)
    result=dict(selected=selected,remaining_test_clips=len(holdout),development={},checks={})
    # Actual sample-input streaming implementation, with detector state retained.
    for ident,region in REGIONS.items():
        audio,rate=sf.read(prior/'audio'/f'{ident}-baseline.wav',dtype='float64');assert rate==48000
        fb=dev[ident];stream_state=trails.Stream(**params);records=[]
        feed=np.pad(audio,(0,3072))
        for at in range(0,len(feed),257):records.extend(stream_state.process_block(feed[at:at+257]))
        scores=np.array([r['score'] for r in records])[:len(fb['f0'])]
        reference,diag=trails.detect(fb['spectra'],fb['f0'],fb['confidence'],**params)
        np.testing.assert_allclose(scores,reference,rtol=0,atol=2e-5)
        # Second host block size must not change any completed-hop decision.
        state2=trails.Stream(**params);other=[]
        for at in range(0,len(feed),4097):other.extend(state2.process_block(feed[at:at+4097]))
        assert np.array_equal(scores,np.array([r['score'] for r in other])[:len(scores)])
        # Real future-sample mutation, not just a changed spectrum.
        cut=int(1.0*48000);altered_audio=audio.copy();altered_audio[cut:]*=.15
        future=pitch_features.features(altered_audio,3072)
        fs,_=trails.detect(future['spectra'],future['f0'],future['confidence'],**params)
        available=(np.arange(len(scores))+1)*512<=cut
        assert np.array_equal(scores[available],fs[available])
        input_feature=load(ident,'input');clean_feature=load(ident,'target')
        input_scores,_=trails.detect(input_feature['spectra'],input_feature['f0'],input_feature['confidence'],**params)
        clean_scores,_=trails.detect(clean_feature['spectra'],clean_feature['f0'],clean_feature['confidence'],**params)
        tm,fm=masks(fb,region);times=(np.arange(len(scores))*512-1024)/48000;freq=np.arange(scores.shape[1])*48000/3072
        detected=scores[tm][:,fm].max(1)>=threshold
        marked_times=times[np.where(tm)[0][detected]]
        table=[]
        for frame in np.where(tm)[0]:
            k=np.where(fm)[0][np.argmax(scores[frame,fm])]
            table.append(dict(center_seconds=float(times[frame]),frequency_hz=float(freq[k]),score=float(scores[frame,k]),detected=bool(scores[frame,k]>=threshold)))
        preview_cut=np.minimum(1.5,.25*np.maximum(scores-threshold,0.))
        gain=10**(-preview_cut/20)
        processed=framing.synthesise(fb['spectra']*gain,len(audio),3072)
        removed=framing.synthesise(fb['spectra']*(1-gain),len(audio),3072)
        assert np.max(abs(processed+removed-audio))<1e-6
        sf.write(out/'audio'/f'{ident}-trail-preview.wav',processed,48000,subtype='FLOAT')
        sf.write(out/'audio'/f'{ident}-trail-removed.wav',removed,48000,subtype='FLOAT')
        for suffix in ('baseline','input','target'):shutil.copyfile(prior/'audio'/f'{ident}-{suffix}.wav',out/'audio'/f'{ident}-{suffix}.wav')
        np.savez(out/'cache'/f'{ident}-selected.npz',score=scores,clean_score=clean_scores,input_score=input_scores,diagnostic=diag,
                 baseline_spectrum=fb['spectra'],clean_spectrum=clean_feature['spectra'],times=times,frequencies=freq)
        plot(out/'plots'/f'{ident}-localization.svg',ident,
             {'Original reverberant input':input_feature['spectra'],'Clean source control':clean_feature['spectra'],'Model output + refined detector':fb['spectra']},
             {'Original reverberant input':input_scores,'Clean source control':clean_scores,'Model output + refined detector':scores},threshold,region)
        clean_hit=float(np.mean(clean_scores[tm][:,fm].max(1)>=threshold))
        profile=np.array([r['seconds'] for r in records])*1000
        result['development'][ident]=dict(coverage=float(np.mean(detected)),clean_region_coverage=clean_hit,
            detected_centers_seconds=marked_times.tolist(),region_frames=table,
            baseline_stats=stats(fb,scores,threshold),clean_stats=stats(clean_feature,clean_scores,threshold),
            hop_mean_ms=float(profile.mean()),hop_p99_ms=float(np.percentile(profile,99)),hop_max_ms=float(profile.max()))
        result['checks'][ident]=dict(sample_stream_replay_max_error=float(np.max(abs(scores-reference))),host_block_partition_exact=True,
                                    future_input_prefix_exact=True,detector_state_bytes=stream_state.detector.state_bytes)
    result['separate_clean_mean_energy_fraction']=float(np.mean([r['clean']['flagged_energy_fraction'] for r in holdout_results]))
    result['separate_clean_mean_frame_fraction']=float(np.mean([r['clean']['flagged_active_frame_fraction'] for r in holdout_results]))
    result['seconds']=time.monotonic()-started
    core.save(out/'summary.json',result)
    lines=['# Refined harmonic-trail detector','','This is a localization experiment, not an approved dereverberation preset. The detector retains recently excited harmonic frequencies, compares their decline against upper-harmonic activity at the earlier voiced instant, protects the current full harmonic pattern, and requires a roughly decaying trajectory over seven past observations. The runtime algorithm never receives clip IDs, labelled timestamps, frequency boxes or clean references.','',
           '## Authoritative development regions','','The user supplied 063: 2.49–2.58 s, around 100 Hz; 067: 1.27–1.38 s, around 700–1000 Hz. For numerical scoring, around 100 Hz is represented by 80–125 Hz. Previous screenshot waveform-match estimates were WRONG and are not used.','',
           'These two clips are now development examples, not held-out tests. Parameter selection also uses twelve unique clean validation clips. The other 94 benchmark test clips are evaluated only after selection. Some share speakers/rooms with the development examples; this is not an unseen-room/speaker study.','',
           '## Localization','','| Clip | Selected time | Baseline region coverage | Same region in clean source |','|---|---|---:|---:|']
    for i,r in result['development'].items():lines.append(f"| {i} | {REGIONS[i]['start']}–{REGIONS[i]['end']} s | {r['coverage']:.0%} | {r['clean_region_coverage']:.0%} |")
    lines+=['','Coverage is the fraction of analysis-frame centres inside the user time range with at least one detection inside the indicated frequency band. It is not pixel-level precision or proof that every flagged component is room reverb.','',
            '## Inspect','','- [063: input, clean source, model, and unrestricted detector overlay](plots/test-close-v4-063-localization.svg)','- [067: input, clean source, model, and unrestricted detector overlay](plots/test-close-v4-067-localization.svg)','','Magenta boxes show the manual labels; green shows runtime detector decisions everywhere, including outside the boxes. All three panels use a shared display colour scale. Display scaling can use the complete plotted data; detector calculations cannot and do not.','',
            '## Parameters and independent clip checks','','Selected settings: `'+json.dumps(selected)+'`','',
            f"On the 94 other clips, mean clean-source flagged energy was {result['separate_clean_mean_energy_fraction']:.3%}; mean fraction of active clean frames with any flag was {result['separate_clean_mean_frame_fraction']:.1%}. These are false-activation proxies, not validated perceptual error rates. A region can contain source harmonics as well as added room sound.",'',
            'Retaining old frequencies directly addresses the pitch glide in 067. Relative-to-body harmonic support avoids treating the last strong fundamental plus faint remnants as a complete new voiced pattern in 063. The slow-decay fit and energy salience options reduce, but do not eliminate, spurious detections.','',
            '## Audio previews','','The preview applies only a fixed, capped 1.5 dB diagnostic attenuation from the detector score. This gain was not optimized for sound quality and was not included in detector selection. The removed stem is unboosted. No output is independently normalized. A useful detector is not sufficient evidence that automatic suppression is safe.','']
    for i in REGIONS:
        lines+=['### '+i,'']
        for suffix in ('input','target','baseline','trail-preview','trail-removed'):lines.append(f'- [{suffix}](audio/{i}-{suffix}.wav)')
    lines+=['','## Streaming','','Detector state is bounded; completed score/spectrum records are output diagnostics. Actual sample-input processing with 257-sample blocks matched frame replay, 4097-sample blocks and future-input prefix checks. No whole-clip fitting, future pitch smoothing, neural training or VST changes occurred.','',
            'This uses the previous 3072-point trailing window. A standalone sample-scheduled synthesis wrapper has 64 ms nominal delay, as previously measured. Historical excitation memory does not wait for future samples. A final VST topology and possible FFT sharing still need separate latency measurement.','',
            'Artifacts: summary.json, contract.json, regions.json, search.jsonl, selection-development-only.json, separate-clips.json, plots/, audio/, and exact executed source snapshots.','']
    (out/'README.md').write_text('\n'.join(lines))
    print(json.dumps(dict(event='complete',seconds=result['seconds'],coverage={i:r['coverage'] for i,r in result['development'].items()},report=str(out/'README.md'))),flush=True)


if __name__=='__main__':main()
