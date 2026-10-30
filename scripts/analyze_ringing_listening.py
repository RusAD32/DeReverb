"""Audit exported full-clip listening choices against frozen metrics.

Top-choice agreement only: these choices are not complete four-way rankings.
No regional annotations enter the agreement calculation. No training/retuning.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
BENCH=ROOT/'validation-output/ringing-assessment-20261027'
METHODS=('ours','ours-residual','acon-neural','acon-temporal')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def family(method):return 'Acon' if method.startswith('acon') else 'Ours'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export',type=Path)
    args=parser.parse_args()
    feedback=json.loads(args.export.read_text())
    if feedback['contract_sha256']!=sha(BENCH/'contract.json'):raise ValueError('Listening export belongs to another benchmark')
    manifest={r['id']:r for r in json.loads((BENCH/'listening-manifest.json').read_text())}
    cases={r['id']:r for r in json.loads((BENCH/'metrics-existing.json').read_text())}
    observations=[]
    for raw in feedback['observations']:
        if raw['extent']!='full' or raw['level']!='raw':continue
        ident=raw['case_id']
        if feedback['mapping'][ident]!=manifest[ident]['mapping']:raise ValueError('Shuffled path mapping differs')
        row=cases[ident]
        result=dict(raw,group=row['group'],dry=row['dry'])
        for field in ('dryness','preservation'):
            result[field+'_path']=feedback['mapping'][ident].get(raw[field],raw[field])
        observations.append(result)
    definitions={
        'Published bleedless':(lambda r:r['published']['4096']['bleedless'],True),
        'Published fullness':(lambda r:r['published']['4096']['fullness'],True),
        'Level-matched bleedless':(lambda r:r['level_matched_published']['4096']['bleedless'],True),
        'All-bin positive spectral excess':(lambda r:r['published']['4096']['positive_all_bin_db'],False),
        'Level-matched all-bin excess':(lambda r:r['level_matched_published']['4096']['positive_all_bin_db'],False),
        'Speech-active spectral excess':(lambda r:r['speech_active']['positive_excess_db'],False),
        'SigMOS reverb':(lambda r:r['sigmos']['MOS_REVERB'],True),
        'SigMOS coloration':(lambda r:r['sigmos']['MOS_COL'],True),
    }
    panels={
        'primary-wet':lambda o:not o['dry'] and o['group'] not in ('edinburgh','measured'),
        'all-wet':lambda o:not o['dry'],
        'dry':lambda o:o['dry'],
        'stress':lambda o:o['group'] in ('edinburgh','measured'),
    }
    report=dict(source_export_sha256=sha(args.export),benchmark_contract_sha256=feedback['contract_sha256'],
                annotations_used=False,whole_clip_choices=True,neural_training=False,
                user_qualitative_feedback='Preservation has reached the desired level on ordinary examples; room coloration has not. Last two stress examples have meaningful preservation differences. Dry differences generally not meaningful.',
                caveat='One listener, few reused examples, several metrics examined post hoc. Agreement is exploratory, not held-out validation or a correlation coefficient.',
                observations=observations,panels={},agreement={})
    for name,predicate in panels.items():
        selected=[o for o in observations if predicate(o)]
        report['panels'][name]=dict(observations=len(selected),
            dryness=dict(Counter(o['dryness_path'] for o in selected)),
            preservation=dict(Counter(o['preservation_path'] for o in selected)))
        if name not in ('primary-wet','all-wet'):continue
        agreement={}
        decisive=[o for o in selected if o['dryness_path'] in METHODS]
        for metric,(function,higher) in definitions.items():
            records=[]
            for o in decisive:
                try:values={m:function(cases[o['case_id']]['methods'][m]) for m in METHODS}
                except KeyError:continue
                order=sorted(METHODS,key=lambda m:values[m],reverse=higher)
                picked=o['dryness_path'];winner=order[0]
                records.append(dict(id=o['case_id'],picked=picked,predicted=winner,
                    picked_rank=order.index(picked)+1,exact_agreement=winner==picked,
                    family_agreement=family(winner)==family(picked),values=values,
                    strong_frame_match_gain_db={m:cases[o['case_id']]['methods'][m]['strong_frame_match_gain_db'] for m in METHODS}))
            agreement[metric]=dict(cases=len(records),exact=sum(r['exact_agreement'] for r in records),
                family=sum(r['family_agreement'] for r in records),
                mean_picked_rank=sum(r['picked_rank'] for r in records)/len(records) if records else None,
                records=records)
        report['agreement'][name]=agreement
    out=BENCH/'listening-feedback';out.mkdir(exist_ok=True)
    shutil.copyfile(args.export,out/'source-export.json')
    (out/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# Whole-phrase listening feedback', '',
           'The exported choices match the frozen benchmark contract and shuffled mappings. All 16 entries use raw relative levels and full clips. The export records labels_seen=false for every entry. This does not establish a formal independent blinded study.', '',
           '**Scope correction:** assess perceived room coloration throughout ordinary phrases. The marked 100/750/1000 Hz regions remain diagnostics, not the main goal or a target to optimize in isolation.', '',
           '## Observations','',
           '- Nine ordinary/expressive wet examples excluding the final two stress cases: five Acon choices, one Our-model choice, three ties. There was no residual-filter winner.',
           '- Including the two stress examples: seven Acon choices, one Our-model choice, three ties.',
           '- Five rated dry examples: four dryness ties and one Acon temporal choice. These do not support chasing tiny numerical dry improvements.',
           '- Preservation: ten explicit ties, four blank/unrated entries, and two preferences on the final stress examples. Blank entries remain unrated, not inferred ties. The user additionally states that preservation is at the desired level on ordinary examples.',
           '- Stress cases: Edinburgh 084 preferred Acon temporal for dryness and preservation; measured-room 076 preferred Acon temporal for dryness and Acon neural for preservation. Selecting a best path alone does not identify which other paths caused audible damage.', '',
           '## Whole-clip metric association','',
           'Primary panel excludes dry files and the two stress examples. Only six wet examples have a decisive choice. Exact means the chosen one of four paths ranked first. Family means the metric-winning path came from the same Our/Acon family; it does not establish the correct postfilter choice. Ties do not supply a four-way ranking.', '',
           '| Metric | Available decisive cases | Exact path agreement | Family agreement | Mean selected-path rank |',
           '|---|---:|---:|---:|---:|']
    for metric,value in report['agreement']['primary-wet'].items():
        n=value['cases'];lines.append(f'| {metric} | {n} | {value["exact"]}/{n} | {value["family"]}/{n} | {value["mean_picked_rank"]:.2f} |')
    lines+=['',
            'All-bin/speech-active excess agrees with the selected family in all six decisive primary cases, but picks the exact path in only two. That is a useful lead, not validation: the panel is tiny, familiar and examined after multiple metrics. Level-matched bleedless picks the exact path in four of six; its family agreement is four of six.', '',
            'Gain remains a confound: on 063 Acon needs about -3.7 to -3.9 dB diagnostic RMS adjustment versus about 0.1 to 0.3 dB for ours. The other five decisive primary examples have at most about 0.8 dB spread across paths, so a large global level difference does not explain every preference. Strong-frame matching is itself approximate and can include room energy.', '',
            'SigMOS coloration puts the selected driest ordinary-speech path last in all five primary cases where it is defined. The user did not report ordinary-case preservation differences. Therefore that predictor should not be treated as a validated preservation veto or room-coloration objective here.', '',
            '## Consequence for future training','',
            '- Refinement: begin with the current preservation-adequate checkpoint; optimize whole-phrase room removal while retaining a reconstruction/identity loss and preservation constraints. Stop rewarding additional inaudible preservation improvements in checkpoint selection. Do not force reverberant outputs to reproduce the parent, which would also anchor its residual room coloration.',
            '- From scratch: learn reconstruction/preservation and dereverberation jointly; dry identity, expressive vocals and level constraints remain necessary.',
            '- In both cases, reject silence/global attenuation as a solution. Keep a reconstruction/parent-preservation anchor and gain checks, and report the last two stress cases separately.',
            '- Do not select a loss/weight solely because it matches six choices. Retain separate unseen examples for testing the next objective; existing results remain unchanged.', '',
            'No new training, metric retuning or processing changes were performed. The source export in Downloads is unchanged.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(panels=report['panels'],primary_agreement={k:{x:v[x] for x in ['cases','exact','family']} for k,v in report['agreement']['primary-wet'].items()}),indent=2))


if __name__=='__main__':main()
