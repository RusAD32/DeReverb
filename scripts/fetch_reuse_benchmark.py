#!/usr/bin/env python3
"""Fetch pinned evaluation sources/weights and build the CPU scan library.

Internal evaluation only: Real-time_RE-USE is noncommercial. Preserve author
licences. Nothing fetched by this script is embedded in the plugin.
"""
import hashlib
import json
import platform
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'Dependencies/reuse-benchmark'
REVISIONS = {
    'NVIDIA-NemotronLabs-RE-USE': '31f82f2efad1095034492f236e8dac9239ba713b',
    'NVIDIA-NemotronLabs-RE-USE-laughter': '1b1521dd659608e1e063ada83e0acfe1da473a8b',
    'Real-time_RE-USE': '4c0c186272ca853cd18d832fc5c28777b62f32d1',
}
MAMBA_REVISION = 'e9594ce1c732d97440f0332fdc43170a2294dbfa'
MAMBA_HASHES = {
    'mamba_simple.py': 'a17e4c51b582dc0d4d690a649eba521cd0c1ee3dc8f0473a0967cdc9ec0874e3',
    'selective_scan_interface.py': 'a570f4f15a2eebabf62024a9ffb0d1dde04280300405e1632f43809f448bfb1a',
    'MAMBA_LICENSE': '760939b000194d04548ede6a857bbe735d1695d8422ec85955c8e2bd7f4b95c5',
}


def download(url, path, expected_hash=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.partial')
        with urllib.request.urlopen(url, timeout=180) as r, temporary.open('wb') as out:
            while data := r.read(1024 * 1024):
                out.write(data)
        temporary.replace(path)
    if expected_hash:
        with path.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == expected_hash, path


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, revision in REVISIONS.items():
        folder = DATA / name
        with urllib.request.urlopen(f'https://huggingface.co/api/models/nvidia/{name}/revision/{revision}?blobs=true', timeout=30) as r:
            meta = json.load(r)
        assert meta['sha'] == revision
        folder.mkdir(exist_ok=True)
        (folder / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
        for item in meta['siblings']:
            filename = item['rfilename']
            if filename.endswith(('.py', '.json', '.safetensors')) or filename in ['LICENSE', 'README.md']:
                download(f'https://huggingface.co/nvidia/{name}/resolve/{revision}/{filename}',
                         folder / filename, item.get('lfs', {}).get('sha256'))
        (folder / 'models/__init__.py').touch()
        print('Ready:', name, revision, flush=True)
    hashes = {}
    for filename in ['mamba_ssm/modules/mamba_simple.py', 'mamba_ssm/ops/selective_scan_interface.py', 'LICENSE']:
        path = DATA / ('MAMBA_LICENSE' if filename == 'LICENSE' else Path(filename).name)
        download(f'https://raw.githubusercontent.com/state-spaces/mamba/{MAMBA_REVISION}/{filename}',
                 path, MAMBA_HASHES[path.name])
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (DATA / 'source-manifest.json').write_text(json.dumps(
        {'mamba_commit': MAMBA_REVISION, 'sha256': hashes}, indent=2) + '\n')
    source, output = ROOT / 'scripts/reuse_scan_cpu.cpp', DATA / 'reuse_scan_cpu.dylib'
    if platform.system() == 'Darwin':
        cmd = ['clang++', '-O3', '-ffast-math', '-fveclib=Accelerate', '-std=c++17',
               '-dynamiclib', str(source), '-o', str(output), '-framework', 'Accelerate']
    else:
        cmd = ['c++', '-O3', '-ffast-math', '-std=c++17', '-shared', '-fPIC', '-pthread',
               str(source), '-o', str(output)]
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
