#!/usr/bin/env python3
"""Stage the exact locally benchmarked full-cycle ONNX models for embedding."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ('best', 64000, '512d31232912658ebe4e95b80aaf3d74a8855e8f9537860f6ab6c82d1ac7f74f',
     '9f5279108a30dda3171c0abedeb328c7ab31fa05f028f5dd054d297deede3260'),
    ('latest', 7750, 'ea8aa0d5844a3ec8e96dea7f458ca2cb48c67598b564d13665729a5e6650f9fc',
     'ec4e8d9f0e6f015afc16ce2f832c051bd70a9970f4b4f5c4a4acec6d9ac3e20d'),
]
MEDIUM_MODELS = [
    ('best', 36000, '4abe188f51cac627ebc51959ac8f12b5431ccaa6ed61b9697008bbdbfe4af740',
     '2d318b9e4574432a8c9bca60c4919840b8ce9621733661dffc38bd79005f2e9c'),
    ('latest', 46750, '006f9e514bb98fe765510c5c248db27d1df1eb6f1399f49b803df4d7af84ec49',
     '96f90d51ce6fccc74d2fe2e060f107aaf5be47e51960ad50391b7a433138d2a7'),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exports', type=Path, default=ROOT/'validation-output/expressive-plugin-20261025/exports')
    p.add_argument('--best-exports', type=Path, default=ROOT/'validation-output/fresh-small-64000-int8-20261030/exports')
    p.add_argument('--medium-exports', type=Path, default=ROOT/'validation-output/medium-plugin-20261026/exports')
    args = p.parse_args()
    report = json.loads((args.exports/'benchmark.json').read_text())
    rows = []
    for label, step, checkpoint_sha, onnx_sha in MODELS:
        selected_report = json.loads((args.best_exports/'benchmark.json').read_text()) if label == 'best' else report
        model = next(m for m in selected_report['models'] if m['step'] == step)
        assert model['checkpoint_sha256'] == checkpoint_sha
        source = (args.best_exports if label == 'best' else args.exports)/(Path(model['checkpoint']).stem+'.onnx')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == onnx_sha
        filename = f'fastenhancer_{label}_{step}.onnx'
        shutil.copyfile(source, ROOT/'Models'/filename)
        rows.append({'label': label, 'step': step, 'file': filename,
                     'checkpoint_sha256': checkpoint_sha, 'onnx_sha256': onnx_sha,
                     'size': 'small', 'native_hop': 512, 'reference_label': 'Fresh-Small-step-64000' if label == 'best' else 'New-'+label})
    report = json.loads((args.medium_exports/'benchmark.json').read_text())
    for label, step, checkpoint_sha, onnx_sha in MEDIUM_MODELS:
        model = next(m for m in report['models'] if m['step'] == step)
        assert model['checkpoint_sha256'] == checkpoint_sha and model['hop_size'] == 320
        source = args.medium_exports/(Path(model['checkpoint']).stem+'.onnx')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == onnx_sha
        filename = f'fastenhancer_medium_{label}_{step}.onnx'
        shutil.copyfile(source, ROOT/'Models'/filename)
        rows.append(dict(label=label, step=step, file=filename, checkpoint_sha256=checkpoint_sha,
                         onnx_sha256=onnx_sha, size='medium', native_hop=320, reference_label='Medium-'+label))
    manifest = {'source_commit': '85d98a689a85b956dec384f258b075859ca50263',
                'sample_rate': 48000, 'fft': 1024, 'hop': 512,
                'common_intrinsic_latency': 1536, 'medium_native_hop': 320,
                'training_stage': 'fresh-small-fp32-step-64000-and-previous-comparison-models',
                'models': rows, 'note': 'Small Best is Fresh Small candidate-best step 64000. Small Latest and both Medium models retain their previous weights. Frozen local snapshot; not strict quality acceptance.'}
    (ROOT/'Models/fastenhancer_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
