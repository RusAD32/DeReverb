#!/usr/bin/env python3
"""Independent NumPy/ORT reference: FFT scaling, model state, delay and blocks.

Requires numpy, scipy, soundfile and onnxruntime in a development venv only.
The fixture is synthetic; this verifies implementation, not perceptual quality.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import fftconvolve

ROOT = Path(__file__).resolve().parents[1]
HOP, FFT, MODEL_DELAY = 480, 960, 4
ort.disable_telemetry_events()


def reference(audio, variant=2):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / f"Models/dpdfnet{variant}_48khz_hr.onnx"), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    initial = np.zeros(int(meta["state_size"]), np.float32)
    erb = np.fromstring(meta["erb_norm_init"], sep=",", dtype=np.float32)
    spec = np.fromstring(meta["spec_norm_init"], sep=",", dtype=np.float32)
    initial[:len(erb)] = erb
    initial[len(erb):len(erb) + len(spec)] = spec
    n = np.arange(FFT)
    window = np.sin(0.5 * np.pi * np.sin(np.pi * (n + 0.5) / FFT) ** 2).astype(np.float32)
    result = np.zeros_like(audio)
    for channel in range(audio.shape[1]):
        state = initial.copy()
        padded = np.pad(audio[:, channel], (HOP, (MODEL_DELAY + 3) * HOP))
        ola = np.zeros(FFT, np.float32)
        frames = []
        for start in range(0, len(padded) - FFT + 1, HOP):
            spectrum = np.fft.rfft(padded[start:start + FFT] * window)
            ri = np.stack([spectrum.real, spectrum.imag], axis=-1).astype(np.float32)[None, None]
            enhanced, state = session.run(None, {"spec": ri, "state_in": state})
            z = enhanced[0, 0]
            ola += (np.fft.irfft(z[:, 0] + 1j * z[:, 1], n=FFT) * window).astype(np.float32)
            frames.append(ola[:HOP].copy())
            ola[:HOP], ola[HOP:] = ola[HOP:].copy(), 0
        y = np.concatenate(frames)
        delay = (MODEL_DELAY + 1) * HOP
        result[:, channel] = y[delay:delay + len(audio)]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", type=Path, default=ROOT / "build/macos-release-arm64/DeReverbRender")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--model", type=int, choices=[2, 8], default=2)
    args = parser.parse_args()
    folder = ROOT / f"validation-output/model{args.model}"
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261023)
    t = np.arange(48000 * 5) / 48000
    clean = sum(np.sin(2 * np.pi * (130 * k * t + 0.15 * np.sin(2 * np.pi * 2 * t))) / k for k in range(1, 24))
    envelope = np.maximum(0, np.sin(2 * np.pi * 1.4 * t)) ** 2
    clean = (clean * envelope * 0.12).astype(np.float32)
    rir = rng.standard_normal(24000) * np.exp(-np.arange(24000) / 4800) * 0.007
    rir[0] = 1.0
    wet = fftconvolve(clean, rir)[:len(clean)] + rng.standard_normal(len(clean)) * 0.007
    audio = np.stack([wet, np.roll(wet, 137) * 0.75 + rng.standard_normal(len(clean)) * 0.002], axis=1).astype(np.float32)
    sf.write(folder / "fixture.wav", audio, 48000, subtype="FLOAT")
    expected = reference(audio, args.model)
    sf.write(folder / "reference.wav", expected, 48000, subtype="FLOAT")
    records = []
    for block in [1, 257, 1024]:
        output = folder / f"native-{block}.wav"
        run = subprocess.run([str(args.render), str(folder / "fixture.wav"), str(output), str(block), "0", "1", str(args.model)], capture_output=True, text=True, check=True)
        actual, sr = sf.read(output, dtype="float32", always_2d=True)
        error = actual - expected
        record = {"block_size": block, "peak_error": float(np.max(np.abs(error))), "rms_error": float(np.sqrt(np.mean(error ** 2))), "engine": json.loads(run.stdout)}
        records.append(record)
        if sr != 48000 or actual.shape != expected.shape or record["peak_error"] > 5e-5:
            raise AssertionError(record)
    # A 0% strength setting must be latency-compensated dry, not filtered audio.
    dry_path = folder / "dry.wav"
    run = subprocess.run([str(args.render), str(folder / "fixture.wav"), str(dry_path), "257", "0", "0", str(args.model)], capture_output=True, text=True, check=True)
    dry, _ = sf.read(dry_path, dtype="float32", always_2d=True)
    # Initial strength smoothing settles before the first nonzero delayed dry.
    assert np.max(np.abs(dry - audio)) < 2e-7
    if args.realtime:
        output = folder / "realtime.wav"
        run = subprocess.run([str(args.render), str(folder / "fixture.wav"), str(output), "257", "1", "1", str(args.model)], capture_output=True, text=True, check=True)
        actual, _ = sf.read(output, dtype="float32", always_2d=True)
        assert np.max(np.abs(actual - expected)) < 5e-5
        records.append({"realtime": json.loads(run.stdout)})
    report = {"fixture": "synthetic stereo, 5 seconds at 48 kHz; not a speech-quality assessment", "records": records}
    (folder / "reference-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
