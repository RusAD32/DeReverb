#!/usr/bin/env python3
"""Stage and zip the already-built arm64 VST3; does not install it."""
import hashlib
import json
import plistlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from release_notices import MODEL_TERMS, verify_notices

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/macos-release-arm64"


def stage_bundle(source: Path, stage: Path) -> Path:
    resources = source / "Contents/Resources"
    verify_notices(resources)
    stage.mkdir()
    plugin = stage / "DeReverb.vst3"
    shutil.copytree(source, plugin, symlinks=True)
    for filename in ["README.md", "THIRD_PARTY_NOTICES.md", "performance.md", "gpu-acceleration.md"]:
        shutil.copyfile(ROOT / filename, stage / filename)
    shutil.copytree(resources / "Licenses", stage / "Licenses")
    (stage / "MODEL-TERMS.txt").write_text(MODEL_TERMS, encoding="utf-8")
    # CMake verifies and embeds Models A/B/C. Never ship unrelated historical weights.
    (stage / "Models").mkdir()
    for name in ("selected_models.json", "plugin_models.json"):
        shutil.copyfile(ROOT / "Models" / name, stage / "Models" / name)
    return plugin


def main():
    if "DEREVERB_FASTENHANCER_PROTOTYPE:BOOL=ON" not in (BUILD / "CMakeCache.txt").read_text():
        raise ValueError("Package requires the three embedded local models")
    source = BUILD / "DeReverb_artefacts/Release/VST3/DeReverb.vst3"
    version = plistlib.loads((source / "Contents/Info.plist").read_bytes())["CFBundleShortVersionString"]
    name = f"DeReverb-{version}-macos-arm64"
    package_root = ROOT / "build/package"
    package_root.mkdir(parents=True, exist_ok=True)
    archive = package_root / f"{name}.zip"
    with tempfile.TemporaryDirectory(dir=package_root) as work:
        stage = Path(work) / name
        plugin = stage_bundle(source, stage)
        subprocess.run(["codesign", "--verify", "--deep", "--strict", str(plugin)], check=True)
        # Loading the relocated bundle catches missing runtime libraries and rpaths.
        subprocess.run([str(BUILD / "DeReverbVST3FactoryTests"), str(plugin / "Contents/MacOS/DeReverb")], check=True)
        subprocess.run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", str(stage), str(archive)], check=True)
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{sha}  {archive.name}\n")
    print(json.dumps({"archive": str(archive), "bytes": archive.stat().st_size, "sha256": sha}, indent=2))


if __name__ == "__main__":
    main()
