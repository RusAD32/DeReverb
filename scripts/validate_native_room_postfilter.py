#!/usr/bin/env python3
"""Compare the production C++ postfilter wrapper with the frozen Python oracle."""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

import experiment_room_postfilters as core
import experiment_harmonic_placement as harmonic
import experiment_residual_harmonic_order as order

ROOT = Path(__file__).resolve().parents[2]
V = ROOT / 'DeReverb/validation-output'
SOURCE = V / 'room-postfilter-20261028'
ORACLE = V / 'residual-harmonic-order-20261027'
OUT = V / 'native-room-postfilter-20261027'
RENDER = ROOT / 'DeReverb/build/linux-release-x64/DeReverbRender'


def render(ident, mode=1, block=257, independent=0, source_path=None):
    dest = OUT / 'audio' / f'{ident}-mode{mode}-block{block}-ind{independent}.wav'
    proc = subprocess.run([str(RENDER), str(source_path or SOURCE / 'audio' / f'{ident}-input.wav'), str(dest),
                           str(block), '0', '1', '13000', '1', '0', str(independent), '1', str(mode), '1'],
                          capture_output=True, text=True, check=True)
    stats = json.loads(proc.stdout.strip().splitlines()[-1])
    assert stats['missed_hops'] == stats['dropped_hops'] == 0
    actual, sr = sf.read(dest, dtype='float64')
    assert sr == 48000 and np.isfinite(actual).all()
    return actual, stats


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / 'audio').mkdir(exist_ok=True)
    rows = [r for r in json.loads((SOURCE / 'cases.json').read_text()) if r['source']['split'] == 'test']
    contract = dict(renderer_sha256=core.digest(RENDER), script_sha256=core.digest(__file__),
                    oracle_contract_sha256=core.digest(ORACLE / 'contract.json'),
                    peak_tolerance=2e-5, rms_tolerance=1e-6,
                    standalone_peak_tolerance=1e-4,standalone_rms_tolerance=1e-6,cases=len(rows),
                    standalone_precision_note='Finite quantized float32 reference spectra can change adaptive-decay decisions near numerical thresholds. The actual unquantized native pipeline is separately checked with stricter limits.',
                    timing='Fixed known delays only; no estimated alignment, normalization, or discarded test samples',
                    eof_context='Append 4096 zero input samples for the model-only oracle, then filter its continuing tail before returning the original requested frame count',
                    standalone_oracle='Also compare the C++ filter on the identical finite model waveform, including every EOF sample')
    core.save(OUT / 'contract.json', contract)
    results = []
    hc=json.loads((harmonic.OUT/'contract.json').read_text())
    rp=json.loads((order.RESIDUAL/'selection-validation-only.json').read_text())['selective-adaptive']['params']
    for i, row in enumerate(rows):
        ident = row['id']
        actual, stats = render(ident)
        expected, sr = sf.read(ORACLE / 'audio' / f'{ident}-d12-w2-then-residual.wav', dtype='float64')
        assert sr == 48000 and actual.shape == expected.shape
        # Separate filter-port equivalence from the native model's real EOF tail.
        raw=OUT/'audio'/f'{ident}-standalone.f32'
        raw_h=OUT/'audio'/f'{ident}-standalone-harmonic.f32'
        subprocess.run([str(RENDER.parent/'DeReverbPostFilterRender'),str(SOURCE/'audio'/f'{ident}-input.wav'),
                        str(SOURCE/'audio'/f'{ident}-baseline.wav'),str(raw),str(raw_h)],check=True)
        standalone=np.fromfile(raw,dtype='float32')
        standalone_error=standalone-expected
        standalone_peak=float(np.max(abs(standalone_error)))
        standalone_rms=float(np.sqrt(np.mean(standalone_error**2)))
        standalone_pass=standalone_peak<contract['standalone_peak_tolerance'] and standalone_rms<contract['standalone_rms_tolerance']
        wet,_=sf.read(SOURCE/'audio'/f'{ident}-input.wav',dtype='float32')
        extended=np.pad(wet,(0,4096))
        extended_path=OUT/'audio'/f'{ident}-extended-input.wav'
        sf.write(extended_path,extended,48000,subtype='FLOAT')
        model_tail,_=render(ident,-1,source_path=extended_path)
        model_tail=model_tail.astype('float32')
        full_oracle=order.apply_residual(extended,harmonic.apply_filter(model_tail,hc['detector_base'],hc['detector']),rp)
        full_oracle=full_oracle[:len(wet)]
        error = actual-full_oracle
        peak, rms = float(np.max(abs(error))), float(np.sqrt(np.mean(error**2)))
        pipeline_pass=peak < contract['peak_tolerance'] and rms < contract['rms_tolerance']
        result = dict(id=ident, peak_error=peak, rms_error=rms, stats=stats,
                      finite_preview_difference_peak=float(np.max(abs(actual-expected))),
                      standalone_peak=standalone_peak, standalone_rms=standalone_rms,
                      standalone_pass=standalone_pass,pipeline_pass=pipeline_pass)
        if ident in ('test-close-v4-063', 'test-close-v4-067', 'test-dry-vctk-094'):
            off, off_stats = render(ident, 0)
            base=model_tail[:len(wet)]
            off_error = float(np.max(abs(off-base)))
            assert off_error < 2e-7
            partition, partition_stats = render(ident, 1, 4097)
            partition_error = float(np.max(abs(partition-actual)))
            assert partition_error < 2e-7
            assert stats['latency_samples'] == off_stats['latency_samples'] == 6656
            result.update(off_error=off_error, partition_error=partition_error,
                          partition_latency=partition_stats['latency_samples'])
        results.append(result)
        print(json.dumps(dict(done=i+1, total=len(rows), id=ident, peak_error=peak)), flush=True)
    summary = dict(cases=len(results), peak_error=max(r['peak_error'] for r in results),
                   max_rms_error=max(r['rms_error'] for r in results),
                   max_hop_ms=max(r['stats']['max_hop_ms'] for r in results),
                   mean_cpu_load=float(np.mean([r['stats']['cpu_load'] for r in results])),
                   standalone_peak_error=max(r['standalone_peak'] for r in results),
                   standalone_max_rms_error=max(r['standalone_rms'] for r in results),
                   latency_samples=6656, added_latency_samples=3072, zero_missed_or_dropped_hops=True,
                   numerical_failures=[r['id'] for r in results if not (r['pipeline_pass'] and r['standalone_pass'])],
                   per_clip=results)
    core.save(OUT / 'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k != 'per_clip'}), flush=True)
    assert not summary['numerical_failures'], summary['numerical_failures']


if __name__ == '__main__':
    main()
