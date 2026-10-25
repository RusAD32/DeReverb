#!/usr/bin/env python3
"""Stage the exact locally benchmarked full-cycle ONNX models for embedding."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ('best', 103000, '2d8a4e5a95477c68db361d09de3f6623e0e3cfe2395f99425a57e9f07758612f',
     'ff7df05537b3e517c5bf7f0c09621bd17d3290aaac79d8e226b3a72e7d8d82ca'),
    ('latest', 128000, 'c90bc39f9e82c2948485c6e50061432e5d4ba10695dffbc06fe66e7cdb4323b3',
     '0a160bc97ff6c0a6ccbd94e439776c796f0b59bd1b42b08b3cc1ed4f97dd000b'),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--exports', type=Path, default=ROOT/'validation-output/fastenhancer-full-2026-10-25/exports')
    args = p.parse_args()
    report = json.loads((args.exports/'benchmark.json').read_text())
    rows = []
    for label, step, checkpoint_sha, onnx_sha in MODELS:
        model = next(m for m in report['models'] if m['step'] == step)
        assert model['checkpoint_sha256'] == checkpoint_sha
        source = args.exports/(Path(model['checkpoint']).stem+'.onnx')
        assert hashlib.sha256(source.read_bytes()).hexdigest() == onnx_sha
        filename = f'fastenhancer_{label}_{step}.onnx'
        shutil.copyfile(source, ROOT/'Models'/filename)
        rows.append({'label': label, 'step': step, 'file': filename,
                     'checkpoint_sha256': checkpoint_sha, 'onnx_sha256': onnx_sha})
    manifest = {'source_commit': '85d98a689a85b956dec384f258b075859ca50263',
                'sample_rate': 48000, 'fft': 1024, 'hop': 512,
                'models': rows, 'note': 'User-trained full-cycle refinement checkpoints. Local comparison build; no training audio included.'}
    (ROOT/'Models/fastenhancer_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
