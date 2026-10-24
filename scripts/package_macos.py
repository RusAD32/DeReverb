#!/usr/bin/env python3
"""Stage and zip the already-built arm64 VST3; does not install it."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/macos-release-arm64"
NAME = "DeReverb-0.7.0-macos-arm64-optimized-cpu"


def main():
    source = BUILD / "DeReverb_artefacts/Release/VST3/DeReverb.vst3"
    package_root = ROOT / "build/package"
    stage = package_root / NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    plugin = stage / "DeReverb.vst3"
    shutil.copytree(source, plugin, symlinks=True)
    for filename in ["README.md", "THIRD_PARTY_NOTICES.md", "validation.md", "model-evaluation.md", "performance.md"]:
        shutil.copyfile(ROOT / filename, stage / filename)
    shutil.copytree(ROOT / "Licenses", stage / "Licenses")
    shutil.copyfile(ROOT / "validation/uvr-0.7-macos-arm64.json", stage / "uvr-validation.json")
    shutil.copyfile(ROOT / "Models/uvr_dereverb_manifest.json", stage / "uvr_dereverb_manifest.json")
    shutil.copyfile(ROOT / "Models/uvr_pipeline_manifest.json", stage / "uvr_pipeline_manifest.json")
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(plugin)], check=True)
    # Loading the relocated bundle catches missing runtime libraries and rpaths.
    subprocess.run([str(BUILD / "DeReverbVST3FactoryTests"), str(plugin / "Contents/MacOS/DeReverb")], check=True)
    archive = package_root / f"{NAME}.zip"
    subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(stage), str(archive)], check=True)
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{sha}  {archive.name}\n")
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size, "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
