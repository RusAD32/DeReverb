#!/usr/bin/env python3
"""Fetch pinned Windows x64 SDKs without changing the native Linux SDK paths."""
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile
import fetch_dependencies as ort
import fetch_openvino as ov

root = Path(__file__).resolve().parents[1]
deps = root / 'Dependencies'
asset, extension, digest = ort.ASSETS[('Windows', 'AMD64')]
name = f'onnxruntime-{asset}-{ort.ORT_VERSION}'
archive = deps / f'{name}.{extension}'
ort.download(f'https://github.com/microsoft/onnxruntime/releases/download/v{ort.ORT_VERSION}/{archive.name}', archive, digest)

def extract(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for name in package.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise RuntimeError('Unsafe archive path')
        package.extractall(destination)

extract(archive, deps)
tag, digest = ov.ASSETS[('Windows', 'AMD64')]
metadata = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/openvino/{ov.VERSION}/json', timeout=30))
wheel = next(x for x in metadata['urls'] if f'-cp311-cp311-{tag}.whl' in x['filename'])
if wheel['digests']['sha256'] != digest:
    raise RuntimeError('Pinned OpenVINO wheel checksum differs from PyPI metadata')
archive = deps / wheel['filename']
ort.download(wheel['url'], archive, digest)
sdk = deps / f'openvino-{ov.VERSION}-windows'
extract(archive, sdk)
print(json.dumps({'onnxruntime': str(deps / name), 'openvino': str(sdk / 'openvino')}, indent=2))
