#!/usr/bin/env python3
"""Stage and zip the already-built arm64 VST3; does not install it."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/macos-release-arm64"
NAME = "DeReverb-0.8.2-macos-arm64-host-silence-fix"


def main():
    assert "DEREVERB_FASTENHANCER_PROTOTYPE:BOOL=ON" in (BUILD / "CMakeCache.txt").read_text(), "Package requires the FastEnhancer comparison build"
    source = BUILD / "DeReverb_artefacts/Release/VST3/DeReverb.vst3"
    package_root = ROOT / "build/package"
    stage = package_root / NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    plugin = stage / "DeReverb.vst3"
    shutil.copytree(source, plugin, symlinks=True)
    for filename in ["README.md", "THIRD_PARTY_NOTICES.md", "performance.md"]:
        shutil.copyfile(ROOT / filename, stage / filename)
    shutil.copytree(ROOT / "Licenses", stage / "Licenses")
    for report in ["exact-input-silence-fix-2026-10-26.json", "silence-policy-0.8.1-macos-arm64.json", "silence-strategy-quality-2026-10-26.json", "host-silence-0.8.2-macos-arm64.json", "reset-warmup-2026-10-26.json"]:
        shutil.copyfile(ROOT / "validation" / report, stage / report)
    # Include the exact four assets named by the current manifest.
    (stage / "Models").mkdir()
    manifest = json.loads((ROOT / "Models/fastenhancer_manifest.json").read_text())
    for model in manifest["models"]:
        assert hashlib.sha256((ROOT / "Models" / model["file"]).read_bytes()).hexdigest() == model["onnx_sha256"]
    for name in [m["file"] for m in manifest["models"]] + ["fastenhancer_manifest.json"]:
        shutil.copyfile(ROOT / "Models" / name, stage / "Models" / name)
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
