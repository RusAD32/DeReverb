#!/usr/bin/env python3
"""Fetch the pinned native OpenVINO SDK. Python is used only during the build."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = '2026.4.1'
ASSETS = {
    ('Darwin','arm64'): ('macosx_11_0_arm64','d3740853691ae4a9003bc3417a4625d848e2cc3251af4b815c59199b38be252a'),
    ('Linux','x86_64'): ('manylinux_2_28_x86_64','2d22b1da03f7caf74df30e9f6417d0ab2f637e4a38e08e1dcd294d2c37407aaf'),
    ('Windows','AMD64'): ('win_amd64','bfddae6d6d3ad240157b946f180c33d0ddfaaae7487995d929a4e6b4bc12b283'),
}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--installed',action='store_true',help="Use this Python environment's pinned wheel as the SDK")
    args=parser.parse_args()
    tag, sha = ASSETS[(platform.system(),platform.machine())]
    folder = ROOT/'Dependencies'/f'openvino-{VERSION}'
    sdk = folder/'openvino'
    if args.installed:
        import importlib.metadata
        package=importlib.metadata.distribution('openvino')
        if package.version != VERSION: raise RuntimeError('Installed OpenVINO version does not match the pin')
        for name in ['include','libs','cmake']:
            shutil.copytree(package.locate_file('openvino')/name,sdk/name,dirs_exist_ok=True)
        shutil.copytree(package.locate_file(f'openvino-{VERSION}.dist-info/licenses'),
                        folder/f'openvino-{VERSION}.dist-info/licenses',dirs_exist_ok=True)
    if not (sdk/'include/openvino/openvino.hpp').is_file():
        metadata = json.load(urllib.request.urlopen(f'https://pypi.org/pypi/openvino/{VERSION}/json',timeout=30))
        asset = next(x for x in metadata['urls'] if f'-cp311-cp311-{tag}.whl' in x['filename'])
        assert asset['digests']['sha256'] == sha
        archive = ROOT/'Dependencies'/asset['filename']
        if not archive.exists() or hashlib.sha256(archive.read_bytes()).hexdigest() != sha:
            print(f"Downloading {archive.name}",flush=True)
            with urllib.request.urlopen(asset['url'],timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != sha: raise RuntimeError('OpenVINO SHA256 mismatch')
            archive.write_bytes(data)
        folder.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(archive) as package:
            for name in package.namelist():
                if not (folder/name).resolve().is_relative_to(folder.resolve()): raise RuntimeError('Unsafe archive path')
            package.extractall(folder)
    license_dir = folder/f'openvino-{VERSION}.dist-info/licenses'
    shutil.copyfile(license_dir/'LICENSE',ROOT/'Licenses/OpenVINO-APACHE-2.0.txt')
    shutil.copytree(license_dir/'licensing',ROOT/'Licenses/OpenVINO-third-party',dirs_exist_ok=True)
    (ROOT/'Dependencies/openvino-path.txt').write_text(str(sdk.resolve())+'\n')
    print(json.dumps({'version':VERSION,'sdk':str(sdk),'archive_sha256':sha},indent=2))


if __name__ == '__main__': main()
