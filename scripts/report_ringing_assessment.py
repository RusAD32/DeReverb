"""Summarize the frozen ringing assessment and export plots/blind previews."""
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/'Dependencies/ringing-metrics'))
import numpy as np
from scipy import stats
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import ringing_metrics as metrics

OUT=ROOT/'validation-output/ringing-assessment-20261027'
SOURCE=ROOT/'validation-output/standard-model-comparison-20261027'
METHODS=('input','ours','ours-residual','acon-neural','acon-temporal')
NAMES={'input':'Reverberant input','target':'Dry reference','ours':'Our model',
       'ours-residual':'Our model + residual','acon-neural':'Acon neural',
       'acon-temporal':'Acon neural + temporal'}
COLORS={'input':'#a7afb8','target':'#111111','ours':'#238bc2','ours-residual':'#20a879',
        'acon-neural':'#e28b26','acon-temporal':'#9856b8'}


def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def load(path):return sf.read(path,dtype='float32')[0]
def mean(values):return float(np.mean(values))


def summarize(rows):
    result={}
    predicates={'wet-speech':lambda r:r['speech'] and not r['dry'],
                'dry-speech':lambda r:r['speech'] and r['dry'],
                'synthetic-speech':lambda r:r['group'] in ('close-v4','lowmid-v5'),
                'wet-vocalizations':lambda r:not r['speech'] and not r['dry'],
                'dry-vocalizations':lambda r:not r['speech'] and r['dry']}
    predicates.update({g:lambda r,g=g:r['group']==g for g in sorted({r['group'] for r in rows})})
    for suite,predicate in predicates.items():
        selected=[r for r in rows if predicate(r)]
        if not selected:continue
        result[suite]={}
        for method in METHODS:
            values=[r['methods'][method] for r in selected]
            entry=dict(examples=len(selected),published={},level_matched_published={})
            for kind in ('published','level_matched_published'):
                for n in ('1024','4096','8192'):
                    available=[v[kind][n] for v in values if n in v[kind]]
                    entry[kind][n]={key:mean([v[key] for v in available]) for key in available[0]}
            for kind in ('sigmos','level_matched_sigmos'):
                if all(kind in v for v in values):entry[kind]={key:mean([v[kind][key] for v in values]) for key in values[0][kind]}
            entry['speech_active']={key:mean([v['speech_active'][key] for v in values]) for key in ('positive_excess_db','missing_db')}
            result[suite][method]=entry
    return result


def calibration(oracles):
    definitions={
        'bleedless':(lambda r:r['published']['4096']['bleedless'],-1),
        'fullness':(lambda r:r['published']['4096']['fullness'],None),
        'coverage_aware_excess':(lambda r:r['published']['4096']['positive_all_bin_db'],1),
        'speech_active_excess':(lambda r:r['speech_active']['positive_excess_db'],1),
        'template_ratio':(lambda r:r['template_whole'].get('reverb_to_direct'),1),
        'sigmos_reverb':(lambda r:r['sigmos']['MOS_REVERB'],-1),
        'sigmos_coloration':(lambda r:r['sigmos']['MOS_COL'],-1)}
    per_clip=[]
    for row in oracles:
        result=dict(id=row['id'],metrics={})
        for name,(function,direction) in definitions.items():
            values=[function(row['ladder'][f'alpha-{a:g}']) for a in (0,.25,.5,.75,1)]
            if any(v is None for v in values):continue
            rho=float(stats.spearmanr([0,.25,.5,.75,1],values).statistic) if np.ptp(values)>1e-12 else None
            entry=dict(values=values,spearman_vs_reflection_strength=rho)
            if direction is not None:entry['monotonic_expected_direction']=bool(np.all(direction*np.diff(values)>=-1e-5))
            controls=row['controls']
            if controls:
                gain_values=[function(controls[f'wet-gain-{g:g}']) for g in (.25,.5,1,2)]
                entry['flat_gain_values']=gain_values
                if all(v is not None for v in gain_values):
                    entry['flat_gain_range']=float(np.ptp(gain_values))
                    entry['below_unity_gain_range']=float(np.ptp(gain_values[:3]))
                entry['silence']=function(controls['silence'])
            result['metrics'][name]=entry
        per_clip.append(result)
    summary={}
    for name in definitions:
        selected=[r['metrics'][name] for r in per_clip if name in r['metrics']]
        finite_rho=[r['spearman_vs_reflection_strength'] for r in selected if r['spearman_vs_reflection_strength'] is not None]
        gain=[r['below_unity_gain_range'] for r in selected if 'below_unity_gain_range' in r]
        summary[name]=dict(cases=len(selected),mean_spearman=mean(finite_rho) if finite_rho else None,
                           monotonic_cases=sum(r.get('monotonic_expected_direction',False) for r in selected),
                           mean_flat_gain_range=mean(gain) if gain else None,
                           primary_gain_control_range=[.25,.5,1.])
    return dict(summary=summary,cases=per_clip)


def plots(rows):
    folder=OUT/'plots';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'figure.dpi':130,'savefig.dpi':160})
    for ident,regions in metrics.REGIONS.items():
        waveforms={m:load(SOURCE/'audio'/f'{ident}-{m}.wav') for m in (*METHODS,'target')}
        for region in regions:
            start=max(0,region['start']-.5);end=region['end']+.35
            fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,constrained_layout=True)
            for ax,n in zip(axes,(4096,8192)):
                _,ref=metrics.band_envelope(waveforms['target'],region['low'],region['high'],n)
                normalization=max(float(ref.max()),1e-20)
                for method in ('input','target','ours','ours-residual','acon-neural','acon-temporal'):
                    times,power=metrics.band_envelope(waveforms[method],region['low'],region['high'],n)
                    selected=(times>=start)&(times<=end)
                    ax.plot(times[selected],10*np.log10(np.maximum(power[selected],1e-20)/normalization),
                            label=NAMES[method],color=COLORS[method],linewidth=1.6,
                            linestyle='--' if method=='target' else '-')
                ax.axvspan(region['start'],region['end'],color='#dc65a4',alpha=.15,label='User region')
                ax.set_ylim(-65,15);ax.set_ylabel('Band power, dB\nrelative to dry peak');ax.grid(alpha=.2)
                ax.set_title(f'{region["low"]:g}–{region["high"]:g} Hz · {n/48:.1f} ms window (extends ±{n/96:.1f} ms around time)')
            axes[-1].set_xlabel('Seconds in original benchmark audio, including 250 ms prefix')
            axes[0].legend(ncol=3,fontsize=8)
            fig.suptitle(f'{ident}: {region["name"]} ringing region — shared level scale')
            for extension in ('png','svg'):fig.savefig(folder/f'{ident}-{region["name"]}-envelope.{extension}')
            plt.close(fig)
        # One shared spectral colour scale; no per-method peak normalization.
        n=8192;representations={m:metrics.analysis(a,n) for m,a in waveforms.items()}
        reference_peak=max(float(abs(representations['input']['z']).max()),1e-10)
        region=regions[0];start=max(0,region['start']-.5);end=region['end']+.35
        fig,axes=plt.subplots(6,1,figsize=(11,12),sharex=True,sharey=True,constrained_layout=True)
        for ax,method in zip(axes,('target','input','ours','ours-residual','acon-neural','acon-temporal')):
            r=representations[method];fm=(r['frequency']>=60)&(r['frequency']<=2000);tm=(r['times']>=start)&(r['times']<=end)
            level=20*np.log10(np.maximum(abs(r['z'][fm][:,tm]),1e-12)/reference_peak)
            image=ax.pcolormesh(r['times'][tm],r['frequency'][fm],level,vmin=-65,vmax=0,cmap='magma',shading='auto',rasterized=True)
            ax.set_yscale('log');ax.set_yticks([100,250,500,750,1000,2000],labels=['100','250','500','750','1000','2000'])
            ax.set_ylabel('Hz');ax.set_title(NAMES[method],loc='left',fontsize=10)
            for box in regions:
                ax.add_patch(plt.Rectangle((box['start'],box['low']),box['end']-box['start'],box['high']-box['low'],fill=False,color='#63e5d2',linewidth=1.2))
        axes[-1].set_xlabel('Seconds, original audio time')
        fig.colorbar(image,ax=axes,label='Magnitude dB, shared input-peak reference',fraction=.02,pad=.015)
        fig.suptitle(f'{ident}: 8192-sample analysis, ±85.3 ms temporal support; boxes are user annotations')
        for extension in ('png','svg'):fig.savefig(folder/f'{ident}-spectrogram.{extension}')
        plt.close(fig)


def listening(rows):
    # Focus cases plus speech/voice preservation controls, chosen by identity/group.
    selected=[]
    for ident in metrics.REGIONS:selected.append(next(r for r in rows if r['id']==ident))
    for group,count in [('close-v4',2),('lowmid-v5',3),('dry-vctk',2),('dry-hifi',2),
                        ('wet-jvnv-v4',2),('wet-jnv-v4',1),('dry-jvnv',1),('dry-jnv',1),
                        ('edinburgh',1),('measured',1)]:
        candidates=[r for r in rows if r['group']==group and r not in selected]
        selected+=candidates[:count]
    registry=[]
    for row in selected:
        ident=row['id'];target=load(SOURCE/'audio'/f'{ident}-target.wav')
        signals={m:load(SOURCE/'audio'/f'{ident}-{m}.wav') for m in METHODS}
        signals['target']=target
        permutation=sorted(METHODS[1:],key=lambda m:hashlib.sha256((ident+'blind-v1'+m).encode()).hexdigest())
        mapping=dict(zip('ABCD',permutation))
        regions=metrics.REGIONS.get(ident,[])
        if regions:zoom=[max(0,min(r['start'] for r in regions)-.35),min(len(target)/48000,max(r['end'] for r in regions)+.35)]
        else:zoom=None
        file_map={}
        for mode in ('raw','matched'):
            audios={}
            for method,audio in signals.items():
                gain=metrics.strong_gain(audio,target) if mode=='matched' else 1.
                audios[method]=audio*(gain if gain is not None else 1.)
            shared_gain=min(1.,.95/max(max(float(abs(v).max()) for v in audios.values()),1e-10))
            file_map[mode]={}
            for extent in ('full','zoom') if zoom else ('full',):
                directory=OUT/'listening-audio'/ident/mode/extent;directory.mkdir(parents=True,exist_ok=True)
                files={}
                for label,method in [('input','input'),('target','target'),*mapping.items()]:
                    audio=audios[method]*shared_gain
                    if extent=='zoom':
                        audio=audio[round(zoom[0]*48000):round(zoom[1]*48000)].copy()
                        ramp=np.linspace(0,1,min(240,len(audio)//2),dtype='float32')
                        audio[:len(ramp)]*=ramp;audio[-len(ramp):]*=ramp[::-1]
                    path=directory/(label+'.wav');sf.write(path,audio,48000,subtype='FLOAT');files[label]=str(path.relative_to(OUT))
                file_map[mode][extent]=dict(files=files,shared_headroom_gain=shared_gain)
        registry.append(dict(id=ident,group=row['group'],dry=row['dry'],mapping=mapping,files=file_map,zoom=zoom,
                             regions=regions,source_duration_seconds=len(target)/48000))
    save(OUT/'listening-manifest.json',registry)
    template=Path(__file__).with_name('ringing_listening.html').read_text()
    payload=json.dumps(dict(cases=registry,names=NAMES,contract_sha256=hashlib.sha256((OUT/'contract.json').read_bytes()).hexdigest())).replace('<','\\u003c')
    (OUT/'listening.html').write_text(template.replace('__DATA__',payload,1))


def markdown_table(summary,suite,kind='published'):
    lines=['| Path | Bleedless ↑ | Fullness ↑ | Excess, all-bin dB ↓ |',
           '|---|---:|---:|---:|']
    for method in METHODS:
        r=summary[suite][method][kind]['4096']
        lines.append(f'| {NAMES[method]} | {r["bleedless"]:.3f} | {r["fullness"]:.3f} | {r["positive_all_bin_db"]:.3f} |')
    return lines


def results_page(summary):
    payload=json.dumps(dict(summary=summary,names=NAMES)).replace('<','\\u003c')
    template='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ringing benchmark results</title>
<style>:root{color-scheme:dark;font:15px system-ui;background:#0c1320;color:#e5edf7}body{max-width:1250px;margin:auto;padding:28px}p{line-height:1.6;color:#afc1d7}a{color:#8fd1ff}select{padding:8px;font:inherit;background:#1b2c44;color:inherit;border:1px solid #506580;margin:8px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:12px;border-bottom:1px solid #34445a;text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}.panel{background:#142237;padding:18px;border-radius:12px;margin:20px 0}.plots img{width:100%;background:white;margin-top:15px}</style>
<h1>Ringing assessment · results</h1><p><a href="listening.html">Open listening comparison</a> · <a href="README.md">Full report</a> · <a href="metric-calibration.json">Calibration controls</a></p>
<p>Frozen Small Best step 13000, frozen residual filter and Acon paths. 96 reused examples, 16 oracle reflection-strength ladders and 30 fresh native processor cases. No training or parameter search.</p>
<div class="panel"><label>Panel <select id="suite"></select></label><label>Level <select id="kind"><option value="published">Original relative levels</option><option value="level_matched_published">Strong-frame RMS matched (diagnostic)</option></select></label><label>FFT <select id="fft"><option>1024</option><option selected>4096</option><option>8192</option></select></label><div class="scroll"><table><thead><tr><th>Path</th><th>N</th><th>Bleedless ↑</th><th>Fullness ↑</th><th>Positive bins</th><th>All-bin excess ↓</th><th>SigMOS reverb ↑</th></tr></thead><tbody id="rows"></tbody></table></div></div>
<p>Bleedless/fullness are conditional spectral scores, not percentages of remaining reverb or preserved speech. Gain alone can change them. The measured-room group dominates some grand means; inspect close/low-mid rooms separately. SigMOS is a global predictor and can miss brief narrow-band ringing.</p>
<h2>Marked region: 067 at 750 Hz</h2><p>The residual stage barely changes this region. Acon follows the dry-reference decline more closely here. The analysis windows extend beyond the shaded region.</p><div class="plots"><img src="plots/test-close-v4-067-750Hz-envelope.png" alt="750 Hz band envelopes on a shared scale"><img src="plots/test-close-v4-067-1000Hz-envelope.png" alt="1000 Hz band envelopes on a shared scale"></div>
<h2>Marked region: 063 at 100 Hz</h2><p>Our residual stage suppresses more low-frequency energy here; additional spectral deficit must be assessed alongside ringing reduction.</p><div class="plots"><img src="plots/test-close-v4-063-100Hz-envelope.png" alt="100 Hz band envelopes on a shared scale"></div>
<script id="data" type="application/json">__RESULT_DATA__</script><script>
'use strict';const DATA=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);for(const key of Object.keys(DATA.summary)){const option=document.createElement('option');option.value=key;option.textContent=key;$('suite').append(option)}const fmt=v=>Number.isFinite(v)?v.toFixed(3):'—';function render(){const panel=DATA.summary[$('suite').value];$('rows').replaceChildren();for(const [method,value]of Object.entries(panel)){const r=value[$('kind').value][$('fft').value],quality=$('kind').value==='published'?value.sigmos:value.level_matched_sigmos;const tr=document.createElement('tr');for(const item of [DATA.names[method],value.examples,fmt(r.bleedless),fmt(r.fullness),(r.positive_bin_fraction*100).toFixed(1)+'%',fmt(r.positive_all_bin_db),fmt(quality?.MOS_REVERB)]){const td=document.createElement('td');td.textContent=item;tr.append(td)}$('rows').append(tr)}}for(const id of ['suite','kind','fft'])$(id).addEventListener('change',render);render();
</script></html>'''
    (OUT/'results.html').write_text(template.replace('__RESULT_DATA__',payload,1))
    (OUT/'index.html').write_text('<!doctype html><meta http-equiv="refresh" content="0; url=listening.html"><a href="listening.html">Open listening comparison</a>')


def main():
    if not (OUT/'COMPLETE.json').exists():raise ValueError('Benchmark has not completed')
    rows=json.loads((OUT/'metrics-existing.json').read_text());oracles=json.loads((OUT/'oracle-controls.json').read_text())
    summary=summarize(rows);cal=calibration(oracles)
    save(OUT/'summary.json',summary);save(OUT/'metric-calibration.json',cal)
    plots(rows);listening(rows);results_page(summary)
    lines=['# Ringing assessment: frozen Small 13000, residual and Acon',
           '', 'CPU evaluation only. No training, plugin changes or parameter search.', '',
           '**Scope:** 96 reused examples; 16 oracle room-strength ladders; 30 fresh native-processor cases (six sources × five reflection strengths). Two user-selected development clips provide three marked frequency/time regions. These are diagnostic examples, not an independent subjective validation set.', '',
           'The four processed paths are Small Best step 13000, that model followed by the frozen selective-adaptive residual filter, Acon with its final temporal mask stage bypassed, and Acon with that stage enabled. Early reflections are off; the recovered flat emphasis/smoothing/sensitivity settings are retained. D12-W2 is excluded.', '',
           '## Published bleedless/fullness at 48 kHz', '',
           'Original conditional-bin reduction and independent per-signal 80 dB floors; FFT4096/hop1024/512 mel bands. Values are not percentages of remaining reverb or retained voice.', '',
           '32 ordinary reverberant speech examples:', '',*markdown_table(summary,'wet-speech'),'',
           '16 close/low-mid synthetic-room examples only:', '',*markdown_table(summary,'synthetic-speech'),'',
           '16 dry ordinary speech examples:', '',*markdown_table(summary,'dry-speech'),'',
           'Diagnostic strong-reference-frame RMS matching, 32 reverberant examples:', '',
           *markdown_table(summary,'wet-speech','level_matched_published'),'',
           'Level matching is a diagnostic scalar adjustment, not a true estimate of direct-speech gain. Reverberation contributes during strong frames. Main processing outputs and primary metrics retain their original gain.', '',
           '## SigMOS: independent subjective-quality predictor', '',
           'Official Microsoft alpha model, native 48 kHz, CPU provider, 26,264,942 bytes; publisher LFS SHA-256 verified. Higher predicted REVERB/COL scores mean better ratings. It is not ground truth and can saturate on these short subtle-room clips. It is not applied to the nonverbal/mixed-vocalization groups.', '',
           '| Group | Path | Reverb ↑ | Coloration ↑ | Overall ↑ |', '|---|---|---:|---:|---:|']
    for suite in ('wet-speech','close-v4','lowmid-v5','measured','edinburgh'):
        for method in METHODS[1:]:
            v=summary[suite][method]['sigmos'];lines.append(f'| {suite} | {NAMES[method]} | {v["MOS_REVERB"]:.3f} | {v["MOS_COL"]:.3f} | {v["MOS_OVRL"]:.3f} |')
    lines+=['','## Marked ringing regions','',
            'Coordinates include the original 250 ms prefix. Spectral analysis uses original surrounding context; the 85/171 ms Hann windows extend ±43/85 ms around each plotted time. Thus a 90 ms selection is not temporally isolated at these frequency resolutions. All methods use the same coordinates, floor and scale.', '',
            '| Clip / band / time | Path | Local excess ↓ | Local deficit ↓ | Band level vs dry, dB |',
            '|---|---|---:|---:|---:|']
    for ident,regions in metrics.REGIONS.items():
        row=next(r for r in rows if r['id']==ident)
        for region in regions:
            label=f'{ident[-3:]} / {region["name"]} / {region["start"]:.2f}–{region["end"]:.2f}s'
            for method in METHODS[1:]:
                v=row['methods'][method]['regions'][region['name']]['4096']
                lines.append(f'| {label} | {NAMES[method]} | {v["positive_excess_db"]:.3f} | {v["missing_db"]:.3f} | {v["band_level_relative_to_target_db"]:+.3f} |')
    lines+=['','## Falsification and calibration controls','',
            'Oracle y = s + α(x−s) holds the clean source fixed and scales the known reflection contribution. α is 0, .25, .5, .75 or 1. A global-gain control scales the complete wet signal without changing its room-to-speech balance. No model or metric parameters were selected to make Acon win.', '',
            '| Metric | Oracle cases | Mean Spearman vs α | Monotonic expected direction | Mean range under gain 0.25–1 |',
            '|---|---:|---:|---:|---:|']
    for name,v in cal['summary'].items():
        rho='—' if v['mean_spearman'] is None else f'{v["mean_spearman"]:.3f}'
        gain='—' if v['mean_flat_gain_range'] is None else f'{v["mean_flat_gain_range"]:.3f}'
        monotonic='not prescribed' if name=='fullness' else str(v['monotonic_cases'])
        lines.append(f'| {name} | {v["cases"]} | {rho} | {monotonic} | {gain} |')
    lines+=['',
            'Template ratio fits y = a·s + b·(x−s) and reports b/a, with conditioning and direct-gain validity checks. It exactly tracks the ideal oracle ladder and cancels a uniform output gain. It is sensitive to phase changes and nonlinear distortion; it only measures energy coherent with this known template and is not a universal physical reverb estimate. Out-of-template error and invalid fits are retained in JSON. Do not substitute its result for listening.', '',
            'Silence obtains perfect bleedless while losing speech. Fullness/deficit is also not a clean speech-damage detector: adding an intact reflected component can cancel magnitude in some bins even though the original direct speech has not been removed. Both sides of the split need contextual interpretation.', '',
            '## Interpretation and methodology limits','',
            '- Published whole-clip bleedless/fullness does not reliably express the specific within-word ringing complaint. Conditional means can change when the number of positive/negative bins changes.',
            '- Inspect room/corpus groups separately. The measured-RIR subset has large reference discrepancies and dominates some grand-average spectral errors; its eight ordinary-speech cases reuse one room response and five source cuts. A grand average is not evidence of better subtle-room cleanup.',
            '- Global SigMOS can show a broad preference for Acon while giving nearly ceiling ratings to 067 despite audible/visible local ringing. Report local regions independently.',
            '- On 067, residual filtering barely changes the marked bands; Acon has lower localized spectral excess. On 063, our residual stage reduces the selected low-frequency excess, with additional spectral deficit. The ordering is frequency/region dependent.',
            '- The six-source processor ladder checks actual fixed-delay native execution. α=1 must reproduce the retained render within 2e-6; model/renderer/resources and source files are hash-pinned. No waveform-dependent lag search or automatic gain correction enters processing.',
            '- On both focus clips the current native renderer with the plugin postfilter wrapper off reproduces the cached model output exactly (max absolute difference 0), after its reported 6656-sample latency compensation. Both report zero missed/dropped hops. This checks those two 48 kHz / 257-sample-block renders, not all DAW lifecycle cases.',
            '- Source/crop and room reuse mean these data are exploratory. We have no per-clip subjective dryness scores, so no numerical human-perception correlation coefficient is claimed. Oracle-strength correlation is a different, limited test.', '',
            '## Files and listening','',
            '- [Blind listening page](listening.html): raw and diagnostic level-matched previews; A–D labels shuffled per clip; separate dryness and voice-preservation votes. Answers remain in browser local storage until exported.',
            '- [Summary JSON](summary.json), [calibration JSON](metric-calibration.json), [full case metrics](metrics-existing.json), [native processor ladders](processor-ladders.json), [contract](contract.json).',
            '- PNG/SVG envelope and spectrogram figures in `plots/`. Shared scales; turquoise boxes show the user annotations. No per-method spectral color normalization.',
            '- `listening-manifest.json` records the listening mapping and any common headroom gain. Zoom previews have common 5 ms boundary fades; scored waveforms are unchanged.',
            '- The source WAVs retain their existing alignment/level; the listening copies alone receive common headroom scaling if necessary. Matched listening copies use the explicitly described diagnostic gain.', '',
            'Primary evaluator sources: [Microsoft SigMOS](https://github.com/microsoft/SIG-Challenge/tree/bf4525153b6ed998f19d9e79ff1fd00f55dec42b/ICASSP2024/sigmos), [MSST bleed/fullness](https://github.com/ZFTurbo/Music-Source-Separation-Training/blob/6fdad13686bb7e84d029ec66f9dbe76e65c93ebf/utils/metrics.py). The SigMOS model/license/transparency files are retained in the local `research/SIG-Challenge` checkout.']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    shutil.copyfile(__file__,OUT/'report-script.py')
    shutil.copyfile(Path(__file__).with_name('ringing_listening.html'),OUT/'listening-template.html')
    save(OUT/'report-provenance.json',dict(report_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         matplotlib=matplotlib.__version__,numpy=np.__version__,training_performed=False,
         native_wrapper_check='native-wrapper-preflight.json'))
    print(json.dumps(dict(report=str(OUT/'README.md'),listening=str(OUT/'listening.html'),calibration=cal['summary']),indent=2))


if __name__=='__main__':main()
