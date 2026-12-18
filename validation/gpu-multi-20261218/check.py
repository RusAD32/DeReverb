"""Check CUDA renders, project state and an in-flight room reset on unrelated tracks."""
import argparse
import filecmp
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path, help="directory with 0.f32 to 3.f32, 12 s each")
    parser.add_argument("--model", default="D", choices=list("ABCD"))
    args = parser.parse_args()
    model = args.model
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root / "home").mkdir()
        (root / "input").symlink_to(args.inputs.resolve(), target_is_directory=True)
        for i in range(4):
            path = root / "input" / f"{i}.f32"
            if path.stat().st_size != 12 * 48000 * 4:
                raise ValueError(f"Expected 12 s at 48 kHz in {path}")
        env = dict(os.environ, HOME=str(root / "home"), XDG_CONFIG_HOME=str(root / "home"))
        env.pop("DEREVERB_GPU_GRAPHS", None)
        env.pop("DEREVERB_CUDA_BLOCKING_WAIT", None)

        def run(prefix, tracks, first=0, mode="parallel", layout="stereo"):
            output = subprocess.check_output(
                [str(args.binary.resolve()), model, "gpu", mode, str(tracks), layout,
                 "4096", str(first), prefix], cwd=root, env=env, text=True)
            print(output.rstrip())
            if "CUDA graph" not in output:
                raise RuntimeError("Graph replay unavailable")

        def compare(a, b, same=True):
            if filecmp.cmp(root / a, root / b, shallow=False) != same:
                raise RuntimeError(f"Unexpected comparison result for {a} and {b}")

        run("multi", 2)
        for i in (0, 2):
            run("solo", 1, i)
            for ext in ("state", "0.f32", "1.f32"):
                compare(f"solo{i}.{ext}", f"multi{i}.{ext}")
        run("mono", 4, layout="mono")
        for i in range(4):
            compare(f"mono{i}.0.f32", f"multi{i // 2 * 2}.{i % 2}.f32")
        if model != "A":
            compare("multi0.state", "multi2.state", same=False)
            run("reset", 2, mode="isolate")
            compare("multi0.0.f32", "reset0.0.f32", same=False)
            for ext in ("state", "0.f32", "1.f32"):
                compare(f"multi2.{ext}", f"reset2.{ext}")
        print(f"PASS {model}")


if __name__ == "__main__":
    main()
