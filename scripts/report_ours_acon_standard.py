#!/usr/bin/env python3
"""Report standard metrics and source-clustered paired effects; no tuning."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'validation-output/standard-model-comparison-20261027'
NAMES={'ours':'Our Small step-13000','ours-residual':'Our model + selective-adaptive residual',
       'acon-neural':'Acon Voice, temporal stage bypassed','acon-temporal':'Acon Voice + original temporal stage','input':'Unprocessed input'}


def paired(rows,a,b,key,seed=20261027):
    clusters=[(r['clean_source'],r['crop']['crop_start'],r['crop']['crop_samples']) for r in rows]
    unique=sorted(set(clusters)); index={c:i for i,c in enumerate(unique)}
    ids=np.array([index[c] for c in clusters]);groups=sorted({r['group'] for r in rows})
    difference=np.array([r[b][key]-r[a][key] for r in rows])
    mean=float(np.mean([difference[[r['group']==g for r in rows]].mean() for g in groups]))
    rng=np.random.default_rng(seed); samples=[]
    for _ in range(3000):
        weights=rng.poisson(1.,len(unique))[ids]
        means=[]
        for group in groups:
            mask=np.array([r['group']==group for r in rows]);total=weights[mask].sum()
            if total==0: break
            means.append(float(np.sum(difference[mask]*weights[mask])/total))
        if len(means)==len(groups):samples.append(float(np.mean(means)))
    return dict(delta=mean,ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                clusters=len(unique),examples=len(rows),bootstrap_samples=len(samples))


def main():
    summary=json.loads((OUT/'summary.json').read_text())
    rows=json.loads((OUT/'examples.json').read_text())
    assert summary['completed']==summary['total']==len(rows)==96
    sets=summary['sets']
    effects={}
    suites={'wet-speech':[r for r in rows if not r['dry'] and r['speech_metrics']],
            'dry-speech':[r for r in rows if r['dry'] and r['speech_metrics']],
            'wet-expressive':[r for r in rows if not r['dry'] and not r['speech_metrics']],
            'dry-expressive':[r for r in rows if r['dry'] and not r['speech_metrics']]}
    for suite,selected in suites.items():
        effects[suite]={}
        for a,b in [('ours','ours-residual'),('acon-neural','acon-temporal'),('ours','acon-neural'),('ours-residual','acon-temporal')]:
            keys=['si_sdr_db','snr_db','active_lsd_db']
            if selected[0]['speech_metrics']: keys+=['stoi','estoi','pesq_wb']
            effects[suite][b+' minus '+a]={k:paired(selected,a,b,k) for k in keys}
    (OUT/'paired-effects.json').write_text(json.dumps(effects,indent=2)+'\n')
    columns=['id','group','dry','method','si_sdr_db','snr_db','stoi','estoi','pesq_wb','lsd_db','active_lsd_db','spectral_convergence','projection_gain_db']
    with (OUT/'metrics.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            for method in NAMES:
                writer.writerow({**{k:row[k] for k in ('id','group','dry')},'method':method,
                                 **{k:row[method].get(k,'') for k in columns[4:]}})
    lines=['# Our model versus Acon: standard metrics and temporal-stage ablation','',
           'Fixed Small step-13000 model, fixed selective-adaptive residual, and the retained original Acon DeVerberate 3.0.4 Voice engine. No tuning, neural training, installed-plugin changes, or gain matching. D12-W2 is excluded from all four paths.', '',
           '96 reused benchmark clips: 32 wet ordinary-speech clips (8 each close-v4, lowmid-v5, measured RIR and Edinburgh), 16 dry ordinary-speech clips (VCTK/Hi-Fi TTS), 32 wet expressive/vocalization clips and 16 dry expressive/vocalization clips (JVNV/JNV). These are the previously inspected paired benchmark, not a new blind corpus.','',
           '## Reverberant ordinary speech: 32 matched clips','',
           'Higher SI-SDR, SNR, STOI, ESTOI and PESQ is better; lower LSD is better. SI-SDR improvement is paired against the unchanged input on each clip.','',
           '| Path | SI-SDR dB ↑ | SI-SDR improvement dB ↑ | SNR dB ↑ | STOI ↑ | ESTOI ↑ | PESQ-WB ↑ | Active LSD dB ↓ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method in ('input','ours','ours-residual','acon-neural','acon-temporal'):
        r=sets['wet-speech'][method]
        lines.append(f"| {NAMES[method]} | {r['si_sdr_db']:.3f} | {r['si_sdr_improvement_db']:+.3f} | {r['snr_db']:.3f} | {r['stoi']:.4f} | {r['estoi']:.4f} | {r['pesq_wb']:.3f} | {r['active_lsd_db']:.3f} |")
    lines+=['','## Dry ordinary speech: 16 matched clips','',
            'Dry SNR measures preservation error against the original recording, not volume loss. SI-SDR alone can hide a simple level change; gain and SNR are also reported.','',
            '| Path | SI-SDR dB ↑ | Preservation SNR dB ↑ | STOI ↑ | ESTOI ↑ | PESQ-WB ↑ | Gain dB | Active LSD dB ↓ |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method in ('ours','ours-residual','acon-neural','acon-temporal'):
        r=sets['dry-speech'][method]
        lines.append(f"| {NAMES[method]} | {r['si_sdr_db']:.3f} | {r['snr_db']:.3f} | {r['stoi']:.4f} | {r['estoi']:.4f} | {r['pesq_wb']:.3f} | {r['projection_gain_db']:+.3f} | {r['active_lsd_db']:.3f} |")
    lines+=['','## Expressive speech and vocalizations','',
            'Speech-intelligibility and PESQ scores are deliberately omitted for these mixed/nonverbal groups. SI-SDR, SNR, spectral distance and gain are reference-fidelity measures, not validated laughter/breathing quality ratings.','',
            '| Suite | Path | SI-SDR dB ↑ | SNR dB ↑ | Active LSD dB ↓ | Gain dB |','|---|---|---:|---:|---:|---:|']
    for suite in ('wet-expressive','dry-expressive'):
        for method in ('ours','ours-residual','acon-neural','acon-temporal'):
            r=sets[suite][method]
            lines.append(f"| {suite} | {NAMES[method]} | {r['si_sdr_db']:.3f} | {r['snr_db']:.3f} | {r['active_lsd_db']:.3f} | {r['projection_gain_db']:+.3f} |")
    lines+=['','## What the extra stage changes','',
            'Paired deltas below are added-stage minus model-only, with exploratory 95% intervals. A source-cluster Poisson bootstrap shares weights for the same clean source/crop across different rooms, then gives each room/corpus group equal weight. This addresses repeated sources within this benchmark; it does not establish generalization to unseen corpora. Negative SI-SDR/SNR/PESQ/STOI deltas are regressions.','',
            '| Suite | Added stage | Metric | Mean delta | 95% interval |','|---|---|---|---:|---|']
    for suite in suites:
        for a,b,label in [('ours','ours-residual','Our residual'),('acon-neural','acon-temporal','Acon temporal')]:
            effect=effects[suite][b+' minus '+a]
            keys=['si_sdr_db','snr_db']+(['stoi','pesq_wb'] if suite.endswith('speech') else [])
            for key in keys:
                e=effect[key];lo,hi=e['ci95']
                lines.append(f"| {suite} | {label} | {key} | {e['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines+=['','## Per-condition standard scores','',
            '| Condition | Path | N | SI-SDR dB | SNR dB | STOI | PESQ-WB | Active LSD dB |','|---|---|---:|---:|---:|---:|---:|---:|']
    for group in sorted({r['group'] for r in rows}):
        for method in ('ours','ours-residual','acon-neural','acon-temporal'):
            r=sets[group][method]; st=f"{r['stoi']:.4f}" if 'stoi' in r else '—';pq=f"{r['pesq_wb']:.3f}" if 'pesq_wb' in r else '—'
            lines.append(f"| {group} | {NAMES[method]} | {r['examples']} | {r['si_sdr_db']:.3f} | {r['snr_db']:.3f} | {st} | {pq} | {r['active_lsd_db']:.3f} |")
    lines+=['','## Interpretation on this benchmark','',
            '- Acon’s ordinary-wet-speech STOI/ESTOI/PESQ advantage is already present with temporal shaping bypassed. It cannot be attributed solely to that extra stage.',
            '- Our residual gives a small waveform improvement, while ordinary-speech PESQ is essentially unchanged and STOI slightly falls. This is not a clear across-metric improvement.',
            '- Acon’s temporal stage improves ordinary-wet-speech SNR and spectral distance but reduces SI-SDR, STOI/ESTOI and PESQ, and degrades dry preservation. It is a tradeoff rather than a uniform improvement.',
            '- The close-room subset favors our model on SI-SDR, STOI and PESQ. In the low-mid subset Acon improves PESQ despite lower SI-SDR. Aggregate ordering should not be read as the same ranking in every room.',
            '- The measured-RIR subset is especially difficult and uses ONE RIR across eight cases/five distinct clean sources; both systems have strongly negative SI-SDR there. Thus the overall absolute waveform averages are heavily influenced by one measured room. Per-condition results are retained above; no cases were removed to improve rankings.',
            '- The confidence intervals cluster repeated clean crops, not independent unseen rooms. The benchmark is too small and previously inspected to establish universal perceptual superiority.','']
    lines+=['','## Acon ablation validation','',
            '- Uses the retained original Intel DSP/model, statically relinked for native Linux; it is not a newly approximated Acon network.',
            '- The unchanged-control hook reproduces all 17 retained Windows-original fixtures bit for bit, including startup and latency. Three benchmark clips additionally reproduce the unchanged native renderer bit for bit.',
            '- The bypass replaces only the final temporal-mask expression with the raw queued removal mask, before the existing gain bounds. Frame analysis, neural inference, queue matching, input phase, synthesis and final bounds remain present. Thus “Acon neural” means the original neural signal path with temporal shaping ablated, not a tensor detached from its necessary analysis/synthesis.',
            '- Every one of the 96 comparisons checks the complete queued mask dumps for byte equality between temporal-on and temporal-bypassed modes. Their SHA-256 values and original-hook counters are recorded per case. This verifies unchanged queued neural removal predictions.',
            '- Voice mode is numeric 0; the original generic formatter reverses Voice/Other names. ER correction, emphasis and Spectral Smoothing are disabled; Voice Sensitivity is physically zero. The original temporal stage still operates in the full path at these settings.',
            '- This is a separate benchmark executable patched at one audited DSP callsite. Original artifacts, authorization behavior and installed plugins were not modified. See ablation-build.json and original-fixture-controls.json.','',
            '## Metric and timing details','',
            'The same 48 kHz mono signal is duplicated into Acon’s two channels; both output channels must agree exactly. Fixed reported latency is compensated: 3584 samples for our bare inference renderer and 6144 samples for Acon Voice. A dry+reverb unity probe validates the Acon alignment on three benchmark clips. There is no correlation search, per-file gain correction, per-output normalization or discarded onset. All original crop frames are scored.', '',
            '8192 input zeros are appended equally to all paths before rendering, retaining the real neural tail when applying postfilters. Extra context is not included in the scored crop. This avoids forcing neural output to zero at EOF before filter overlap-add.', '',
            'STOI/ESTOI use pystoi 0.4.1 and PESQ-WB uses pesq 0.0.4, both on identical metric-only scipy polyphase resampling to 16 kHz. No dataset audio was changed. Speech metrics are restricted to ordinary English speech groups; vocalizations remain separate. Package/model/renderer hashes and exact metric definitions are in contract.json. The LSD floor is 80 dB below the reference spectral peak, and the active variant uses target frames above -40 dB peak frame power; all-frame LSD is also saved.', '',
            'These metrics do not directly measure whether an individual harmonic is room ringing or wanted voice. SI-SDR particularly depends on waveform phase and reference alignment; Acon retains input phase while our neural model predicts complex spectra. PESQ/STOI do not replace listening or establish a universal winner.','',
            '## Listen','']
    for ident in ('test-close-v4-063','test-close-v4-067','test-measured-076','test-dry-vctk-094','test-wet-jvnv-v4-130'):
        lines += [f'### {ident}','',f'[Input](audio/{ident}-input.wav) · [Clean target](audio/{ident}-target.wav)','']
        for method in ('ours','ours-residual','acon-neural','acon-temporal'):
            lines.append(f'- [{NAMES[method]}](audio/{ident}-{method}.wav)')
        lines.append('')
    lines+=['[Per-clip CSV](metrics.csv) · [Absolute summaries](summary.json) · [Paired effects](paired-effects.json) · [Complete examples and mask checks](examples.json)','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(str(OUT/'README.md'))


if __name__=='__main__': main()
