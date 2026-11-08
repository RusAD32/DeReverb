#!/usr/bin/env python3
"""Summarize opt-in DeReverb JSONL diagnostics; standard library only."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('log',type=Path);a=p.parse_args()
rows=[];invalid=0
for line in a.log.read_text(encoding='utf-8').splitlines():
    try:r=json.loads(line)
    except ValueError:invalid+=1;continue
    if r.get('event')=='callback':rows.append(r)
late=dropped=0;changes=[];previous=None
for r in rows:
    if previous:
        late+=max(0,r['late_hops']-previous['late_hops']);dropped+=max(0,r['dropped_inputs']-previous['dropped_inputs'])
        if r['reverb_enabled']!=previous['reverb_enabled']:
            nearby=[v for v in rows if r['steady_ms']-100<=v['steady_ms']<=r['steady_ms']+500]
            changes.append(dict(steady_ms=r['steady_ms'],reverb_enabled=r['reverb_enabled'],late_hops_at_change=r['late_hops'],maximum_late_counter_near_change=max((v['late_hops']for v in nearby),default=r['late_hops'])))
    previous=r
report=dict(log=str(a.log),callback_records=len(rows),invalid_lines=invalid,observed_late_hop_increments=late,observed_dropped_input_increments=dropped,observed_slow_callbacks=sum(bool(r['flags']&8)for r in rows),max_observed_callback_ms=max((r['callback_ms']for r in rows),default=0),max_observed_output_peak=max((r['output_peak']for r in rows),default=0),rates=sorted({r['sample_rate']for r in rows}),blocks=sorted({r['block']for r in rows}),requested_scheduling_ms=sorted({r.get('requested_scheduling_ms',0)for r in rows}),reverb_switches=changes,note='Timing covers this plugin callback only, not the entire FX chain or ASIO driver. Events are sampled at callback boundaries; initial counter values may precede logging.')
print(json.dumps(report,indent=2))
