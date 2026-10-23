#!/usr/bin/env python3
"""Actual DPDFNet + r8brain integration checks at non-native session rates.

Requires the development validation dependencies. Uses a synthetic fixture;
this checks streaming behavior and timing, not perceptual speech quality.
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", type=Path, default=ROOT / "build/macos-release-arm64/DeReverbRender")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--model", type=int, choices=[2, 8], default=2)
    args = parser.parse_args()
    folder = ROOT / f"validation-output/model{args.model}/resampling"
    folder.mkdir(parents=True, exist_ok=True)
    base, sr = sf.read(ROOT / f"validation-output/model{args.model}/fixture.wav", dtype="float32", always_2d=True)
    assert sr == 48000
    reports = []
    for rate in [44100, 96000, 192000]:
        divisor = math.gcd(rate, 48000)
        audio = resample_poly(base, rate // divisor, 48000 // divisor, axis=0).astype(np.float32)
        # Check that the dry path retains native content above model Nyquist.
        if rate >= 96000:
            audio[:, 1] += (0.01 * np.sin(2 * np.pi * 36000 * np.arange(len(audio)) / rate)).astype(np.float32)
        input_path = folder / f"input-{rate}.wav"
        sf.write(input_path, audio, rate, subtype="FLOAT")

        def render(block=257, realtime=False, strength=1.0):
            output = folder / f"output-{rate}-{block}-{int(realtime)}-{strength}.wav"
            run = subprocess.run([str(args.render), str(input_path), str(output), str(block), str(int(realtime)), str(strength), str(args.model)], capture_output=True, text=True, check=True)
            result, result_sr = sf.read(output, dtype="float32", always_2d=True)
            metadata = json.loads(run.stdout)
            assert result_sr == rate and result.shape == audio.shape
            assert np.isfinite(result).all()
            assert metadata["missed_hops"] == metadata["dropped_hops"] == 0
            return result, metadata

        wet, metadata = render()
        alternate, _ = render(block=4097)
        assert np.array_equal(wet, alternate), f"Block-dependent output at {rate} Hz"
        assert np.sqrt(np.mean(wet**2)) > 1e-7, f"Silent model output at {rate} Hz"
        dry, _ = render(strength=0.0)
        dry_error = float(np.max(np.abs(dry - audio)))
        assert dry_error < 2e-7, f"Dry audio changed at {rate} Hz: {dry_error}"
        mixed, _ = render(strength=0.5)
        mix_error = float(np.max(np.abs(mixed - (wet + dry) * 0.5)))
        assert mix_error < 3e-7, f"Dry/wet blend is not aligned at {rate} Hz: {mix_error}"
        record = {"sample_rate": rate, "block_partition_peak_error": float(np.max(np.abs(wet - alternate))), "dry_peak_error": dry_error, "mix_peak_error": mix_error, "offline": metadata}
        if args.realtime and rate in [44100, 96000]:
            paced, paced_metadata = render(realtime=True)
            assert np.array_equal(paced, wet), f"Realtime/offline mismatch at {rate} Hz"
            record["realtime"] = paced_metadata
        reports.append(record)
        print(json.dumps(record), flush=True)
    (folder / "report.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
