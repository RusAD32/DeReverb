"""Pinned MIT backbone, imported privately without replacing a trainer's models package."""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import sys
import types
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REVISION = '6fdad13686bb7e84d029ec66f9dbe76e65c93ebf'
PACKAGE = '_dereverb_pinned_bs_roformer'
EXPECTED = {
    'attend.py': 'c7abbc40a3fd20ff7f6001fa9f8ee9ad5df6452272712a5e719b8f8468bf2223',
    'bs_roformer.py': 'a6f670325cdb8a7a212914f62602119b23eb888df9bcfe4a85f9be74728b3ef4',
}


def load_backbone(source_dir: Path | None = None):
    name = PACKAGE + '.bs_roformer'
    if name in sys.modules:
        return sys.modules[name]
    directory = source_dir or ROOT / 'Dependencies/roformer-sizing'
    directory.mkdir(parents=True, exist_ok=True)
    sys.modules.setdefault(PACKAGE, types.ModuleType(PACKAGE)).__path__ = []
    for filename, expected in EXPECTED.items():
        path = directory / ('zfturbo-' + filename)
        if not path.exists():
            url = f'https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/{REVISION}/models/bs_roformer/{filename}'
            data = urllib.request.urlopen(url, timeout=60).read()
            if hashlib.sha256(data).hexdigest() != expected:
                raise RuntimeError(f'Unexpected backbone source hash: {filename}')
            path.write_bytes(data)
        text = path.read_bytes()
        if hashlib.sha256(text).hexdigest() != expected:
            raise RuntimeError(f'Backbone source hash mismatch: {path}')
        # Exactly one namespace-only rewrite; the source on disk stays pinned.
        text = text.replace(b'from models.bs_roformer.attend import Attend',
                            f'from {PACKAGE}.attend import Attend'.encode())
        module_name = PACKAGE + '.' + path.stem.removeprefix('zfturbo-')
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            exec(compile(text, str(path), 'exec'), module.__dict__)
        except BaseException:
            del sys.modules[module_name]
            raise
    license_path = directory / 'zfturbo-LICENSE'
    if not license_path.exists():
        license_path.write_bytes(urllib.request.urlopen(
            f'https://raw.githubusercontent.com/ZFTurbo/Music-Source-Separation-Training/{REVISION}/LICENSE', timeout=60).read())
    return sys.modules[name]
