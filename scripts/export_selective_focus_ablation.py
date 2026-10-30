#!/usr/bin/env python3
"""Export the best preservation-eligible frequency-focused validation trial.

An exploratory ablation of experiment_selective_residual, with no new tuning:
restrict the existing validation grid to focus > 0 and preservation-eligible
trials, select by the unchanged validation objective, then evaluate that locked
choice on the reused test clips. No test score participates in selection.
"""
import argparse
import json
from pathlib import Path
import shutil

import soundfile as sf

import experiment_room_postfilters as core
import experiment_selective_residual as selective


def main():
    root = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=root/'DeReverb/validation-output/room-selective-residual-20261027')
    p.add_argument('--source',type=Path,default=root/'DeReverb/validation-output/room-postfilter-20261028')
    args = p.parse_args()
    out,source = args.experiment.resolve(),args.source.resolve()
    contract = json.loads((out/'contract.json').read_text())
    assert core.digest(selective.__file__)==contract['script_sha256']
    assert core.digest(core.__file__)==contract['helper_sha256']
    assert core.digest(source/'contract.json')==contract['original_contract_sha256']
    trials = [json.loads(x) for x in (out/'search.jsonl').read_text().splitlines()]
    eligible = [r for r in trials if r['params']['focus']>0 and r['eligible']]
    assert eligible, 'No preservation-eligible focused candidates'
    chosen = min(eligible,key=lambda r:r['score'])
    locked = dict(rule='best original validation wet score among focus > 0 trials passing original preservation guards',
                  trial=chosen,eligible_candidates=len(eligible),
                  search_sha256=core.digest(out/'search.jsonl'),script_sha256=core.digest(__file__))
    core.save(out/'focus-selection-validation-only.json',locked)
    shutil.copyfile(__file__,out/'focused-ablation-script.py')
    cases,base,values = [],[],[]
    rows = json.loads((source/'cases.json').read_text())
    seconds = json.loads((source/'contract.json').read_text())['seconds']
    for row in rows:
        if row['source']['split']!='test':
            continue
        ident=row['id']
        wet,target,nv,_=core.prepare(row['source'],seconds)
        baseline,sr=sf.read(source/'audio'/f'{ident}-baseline.wav',dtype='float32')
        assert sr==core.SR
        case=dict(id=ident,group=row['source']['experiment_group'],dry=bool(row['source'].get('identity')),
                  target=target,baseline=baseline,wet=wet,nv=nv,X=core.stft(wet),Y=core.stft(baseline))
        core.features(case)
        evidence,decays,adaptive,fixed=selective.estimates(case['X'],case['Y'],selective.BAND)
        case.update(evidence=evidence,adaptive_memory=adaptive,fixed_memory=fixed)
        output=selective.apply(case,chosen['params'])
        sf.write(out/'audio'/f'{ident}-selective-focused.wav',output,core.SR,subtype='FLOAT')
        cases.append(case);base.append(core.metrics(case,baseline));values.append(core.metrics(case,output))
    assessment=core.assess(cases,values,base)
    summary=dict(params=chosen['params'],assessment=assessment,absolute=core.summarize(cases,values))
    core.save(out/'selective-focused-summary.json',summary)
    core.save(out/'selective-focused-examples.json',[dict(id=c['id'],group=c['group'],baseline=b,metrics=v) for c,b,v in zip(cases,base,values)])
    main_report=(out/'README.md').read_text().split('\n## Focused ablation\n')[0]
    extra=['','## Focused ablation','',
           'Because the main search selected focus=0, this additional listening variant exposes the best frequency-focused setting passing the original validation preservation guards. Selection uses only the already computed validation scores, with focus > 0; it is exploratory, not a fresh blind evaluation. No parameters were changed or newly searched.', '',
           f"Suffix: `selective-focused`. Parameters: `{json.dumps(chosen['params'])}`. Test wet score: {assessment['score']:+.4f} dB. Test preservation guards: {assessment['eligible']}.",'',
           'Test guard failures: '+('; '.join(assessment['failures']) or 'none'),'',
           '| Group | Speech error Δ dB | 200–400 Hz speech error Δ dB | SI-SDR Δ dB | NV error Δ dB |',
           '|---|---:|---:|---:|---:|']
    for name,g in assessment['group_deltas'].items():
        nv='—' if g['nv_error_db'] is None else f"{g['nv_error_db']:+.3f}"
        extra.append(f"| {name} | {g['speech_error_db']:+.3f} | {g['lowmid_speech_error_db']:+.3f} | {g['si_sdr_db']:+.3f} | {nv} |")
    (out/'README.md').write_text(main_report+'\n'.join(extra)+'\n')
    guide=(out/'LISTENING.md').read_text().split('\n## Focused variant links\n')[0]
    links=['','## Focused variant links','','`selective-focused` uses the best validation preservation-eligible frequency-focused setting, while the main selected variants use flat frequency weighting.','']
    for ident in ['test-close-v4-060','test-lowmid-v5-068','test-dry-vctk-092','test-dry-jvnv-108']:
        links.append(f'- [{ident}: selective-focused](audio/{ident}-selective-focused.wav)')
    (out/'LISTENING.md').write_text(guide+'\n'.join(links)+'\n')
    print(json.dumps(dict(method='selective-focused',params=chosen['params'],**assessment)))


if __name__=='__main__':
    main()
