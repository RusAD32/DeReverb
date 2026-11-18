#!/usr/bin/env python3
"""Fetch a SHA-pinned CUDA ORT SDK alongside (without replacing) CPU dependencies."""
import argparse
import hashlib
import platform
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "1.31.0"
# Digests published with the official Microsoft ONNX Runtime release assets.
SHAS = {
    ("linux", "12"): "62d3af5269af2143b5d37494337573f1ffb8885f3ad7477ae0cb1cc79c8dedfd",
    ("linux", "13"): "2867dec99c6a4926e8142361b9d4d1518c16c85b854b4d41d28d65d3b2c81135",
    ("windows", "12"): "fa79097fa478961cbd31c297671ac169eb0d3f1dfdc9e8481e091850f8c4810b",
    ("windows", "13"): "d332ccf84acb769a11364cddd4e8d2992a168d16be472d5ba70b279b644552f5",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("linux", "windows"),
                        default="windows" if platform.system() == "Windows" else "linux")
    parser.add_argument("--cuda", choices=("12", "13"), default="12")
    args = parser.parse_args()
    system = "win" if args.platform == "windows" else "linux"
    name = f"onnxruntime-{system}-x64-gpu_cuda{args.cuda}-{VERSION}"
    extension = "zip" if system == "win" else "tgz"
    dependencies = Path(__file__).resolve().parents[1] / "Dependencies"
    dependencies.mkdir(parents=True, exist_ok=True)
    archive = dependencies / f"{name}.{extension}"
    expected = SHAS[args.platform, args.cuda]
    if not archive.exists() or digest(archive) != expected:
        url = f"https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}/{archive.name}"
        temporary = archive.with_suffix(archive.suffix + ".part")
        print(f"Downloading {archive.name}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if digest(temporary) != expected:
                raise RuntimeError("CUDA SDK SHA256 mismatch")
            temporary.replace(archive)
        finally:
            temporary.unlink(missing_ok=True)
    runtime = dependencies / name
    if not (runtime / "include/onnxruntime_cxx_api.h").exists():
        if extension == "zip":
            with zipfile.ZipFile(archive) as package:
                for member in package.namelist():
                    if not (dependencies / member).resolve().is_relative_to(dependencies.resolve()):
                        raise RuntimeError("Unsafe archive member")
                package.extractall(dependencies)
        else:
            with tarfile.open(archive) as package:
                package.extractall(dependencies, filter="data")
    if not (runtime / "include/onnxruntime_cxx_api.h").is_file():
        raise RuntimeError("SDK archive did not contain the expected headers")
    print(f"Verified CUDA {args.cuda} SDK: {runtime}")
    print(f"CMake: -DONNXRUNTIME_ROOT={runtime}")
    print("Install matching CUDA/cuDNN runtime dependencies separately; CPU runtime selection was not changed.")


if __name__ == "__main__":
    main()
