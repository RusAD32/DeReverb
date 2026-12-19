"""Archive one complete, tested release bundle with its notices and models."""
import argparse
import subprocess
import tarfile
import zipfile
from pathlib import Path

from release_notices import MODEL_TERMS, verify_notices


def package(build: Path, platform: str, output: Path) -> Path:
    bundle = build / "DeReverb_artefacts/Release/VST3/DeReverb.vst3"
    contents = bundle / "Contents"
    resources = contents / ("x86_64-win" if platform == "Windows-x64" else "Resources")
    verify_notices(resources)
    required = {
        "Linux-x64": ["x86_64-linux/DeReverb.so", "x86_64-linux/libonnxruntime.so.1",
                      "x86_64-linux/libopenvino_intel_cpu_plugin.so"],
        "Windows-x64": ["x86_64-win/DeReverb.vst3", "x86_64-win/onnxruntime.dll",
                        "x86_64-win/openvino_intel_cpu_plugin.dll"],
        "macOS-arm64": ["MacOS/DeReverb", "Frameworks/libonnxruntime*.dylib"],
    }
    for pattern in ["Resources/moduleinfo.json", *required[platform]]:
        if not any(path.is_file() and path.stat().st_size for path in contents.glob(pattern)):
            raise FileNotFoundError(f"Incomplete bundle, missing {pattern}")

    output.mkdir(parents=True, exist_ok=True)
    name = f"DeReverb-{platform}"
    terms = build / "MODEL-TERMS.txt"
    terms.write_text(MODEL_TERMS, encoding="utf-8")
    if platform == "Linux-x64":
        archive = output / f"{name}.tar.gz"
        with tarfile.open(archive, "w:gz", compresslevel=6) as tar:
            tar.add(bundle, arcname=bundle.name)
            tar.add(terms, arcname=terms.name)
    elif platform == "Windows-x64":
        archive = output / f"{name}.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(bundle.rglob("*")):
                if path.is_file() and path.suffix.lower() not in {".pdb", ".lib", ".exp"}:
                    z.write(path, path.relative_to(bundle.parent))
            z.write(terms, terms.name)
    else:
        archive = output / f"{name}.zip"
        subprocess.run(["codesign", "--verify", "--deep", "--strict", bundle], check=True)
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", bundle, archive], check=True)
        with zipfile.ZipFile(archive, "a") as z:
            z.write(terms, terms.name)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("platform", choices=["Linux-x64", "Windows-x64", "macOS-arm64"])
    parser.add_argument("--output", type=Path, default=Path("dist"))
    args = parser.parse_args()
    print(package(args.build, args.platform, args.output))
