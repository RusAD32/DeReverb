#!/usr/bin/env python3
"""Fetch the pinned CPU runtime, model and FFT sources. No runtime downloads."""
import argparse
import hashlib
import json
import platform
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORT_VERSION = "1.31.0"
MODEL_REVISION = "dd6818d00f50c836fed43a6243ebe49116de5964"
MODEL_SHAS = {
    2: "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b",
    8: "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631",
}
KISS_REVISION = "8f47a67f595a6641c566087bf5277034be64f24d"
R8B_REVISION = "26f847bf05853fa9e69a90c088c51a2ee46f3c97"
R8B_SHA = "aa75d71a02e330dadcd73a5e6233f3f08828634a1faf5283a3de36f0d77dbad1"
ASSETS = {
    ("Darwin", "arm64"): ("osx-arm64", "tgz", "1031b36dd3bdaa8d976a6130d9cf2a05e9be320b93ae804f8427b91dc3432afc"),
    ("Windows", "AMD64"): ("win-x64", "zip", "3958d8a44984160692c1b4ffd0de3cb48f8c39f9d34bb31e433db06e30b82195"),
    ("Linux", "x86_64"): ("linux-x64", "tgz", "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57"),
}


def download(url, target, sha=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and (sha is None or hashlib.sha256(target.read_bytes()).hexdigest() == sha):
        return
    print(f"Downloading {target.name}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"SHA256 mismatch: {target.name}")
    temporary = target.with_suffix(target.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-legacy-models", action="store_true",
                        help="Use the tracked MCRNet exports without downloading old DPDFNet models")
    args = parser.parse_args()
    asset, extension, sha = ASSETS[(platform.system(), platform.machine())]
    name = f"onnxruntime-{asset}-{ORT_VERSION}"
    dependencies = ROOT / "Dependencies"
    archive = dependencies / f"{name}.{extension}"
    download(f"https://github.com/microsoft/onnxruntime/releases/download/v{ORT_VERSION}/{archive.name}", archive, sha)
    runtime = dependencies / name
    if not (runtime / "include/onnxruntime_cxx_api.h").exists():
        if extension == "zip":
            with zipfile.ZipFile(archive) as package:
                for member in package.namelist():
                    if not (dependencies / member).resolve().is_relative_to(dependencies.resolve()):
                        raise RuntimeError("Unsafe archive path")
                package.extractall(dependencies)
        else:
            with tarfile.open(archive) as package:
                package.extractall(dependencies, filter="data")
    (dependencies / "runtime-path.txt").write_text(str(runtime.resolve()) + "\n")
    if not args.skip_legacy_models:
        for variant, digest in MODEL_SHAS.items():
            model = ROOT / f"Models/dpdfnet{variant}_48khz_hr.onnx"
            download(f"https://huggingface.co/Ceva-IP/DPDFNet/resolve/{MODEL_REVISION}/onnx/{model.name}", model, digest)
        download("https://raw.githubusercontent.com/ceva-ip/DPDFNet/9bd9844a227bb6aa57e55588d8d0e961fcff1c46/LICENSE", ROOT / "Licenses/DPDFNet-APACHE-2.0.txt")
    for filename in ["kiss_fft.c", "kiss_fft.h", "kiss_fftr.c", "kiss_fftr.h", "_kiss_fft_guts.h", "kiss_fft_log.h", "COPYING"]:
        download(f"https://raw.githubusercontent.com/mborgerding/kissfft/{KISS_REVISION}/{filename}", dependencies / "kissfft" / filename)
    download(f"https://raw.githubusercontent.com/mborgerding/kissfft/{KISS_REVISION}/LICENSES/BSD-3-Clause", ROOT / "Licenses/KissFFT-BSD-3-Clause.txt")
    r8b_archive = dependencies / "r8brain-7.4.tar.gz"
    download(f"https://codeload.github.com/avaneev/r8brain-free-src/tar.gz/{R8B_REVISION}", r8b_archive, R8B_SHA)
    r8b = dependencies / f"r8brain-free-src-{R8B_REVISION}"
    if not (r8b / "CDSPResampler.h").is_file():
        with tarfile.open(r8b_archive) as package:
            package.extractall(dependencies, filter="data")
    shutil.copyfile(r8b / "LICENSE", ROOT / "Licenses/r8brain-MIT.txt")
    pffft_notice = (r8b / "fft/pffft_double.c").read_text().split("*/", 1)[0] + "*/\n"
    (ROOT / "Licenses/r8brain-PFFFT-FFTPACK.txt").write_text(pffft_notice)
    print(json.dumps({"runtime": str(runtime), "models_sha256": {} if args.skip_legacy_models else MODEL_SHAS}, indent=2))


if __name__ == "__main__":
    main()
