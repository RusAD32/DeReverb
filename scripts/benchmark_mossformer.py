#!/usr/bin/env python3
"""Network-only CPU feasibility probe; no audio frontend or quality evaluation.

Download the fixed export documented in model-evaluation.md separately. This
script does not change the graph or add it to the plugin. Requires numpy and
onnxruntime, as do the other development validation scripts.
"""
import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SHA256 = "aae40fc53171d0f35f3b433283a58c1ee03d8a51ba330490d8961b8c7143e7c1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, default=Path("validation-output/mossformer-benchmark.json"))
    args = parser.parse_args()
    if hashlib.file_digest(args.model.open("rb"), "sha256").hexdigest() != SHA256:
        raise ValueError("Expected the pinned MossFormer2 ONNX export")
    ort.disable_telemetry_events()
    records = []
    for threads in [1, 4]:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        start = time.perf_counter()
        session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
        load = time.perf_counter() - start
        features = np.random.default_rng(123).standard_normal((1, 1871, 180)).astype(np.float32)
        times, cpu_times = [], []
        for _ in range(3):
            cpu_start = time.process_time()
            start = time.perf_counter()
            mask = session.run(None, {"features": features})[0]
            times.append(time.perf_counter() - start)
            cpu_times.append(time.process_time() - cpu_start)
        assert mask.shape == (1, 1871, 961) and np.isfinite(mask).all()
        # macOS reports bytes; Linux reports KiB. This is the process high-water
        # mark, not model-only RAM; the second run includes the first run's peak.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record = {"threads": threads, "load_s": load, "inference_s": times,
                  "process_cpu_s": cpu_times,
                  "median_cpu_seconds_per_audio_second": float(np.median(cpu_times[1:]) / 15),
                  "median_rtf": float(np.median(times[1:]) / 15),
                  "output_shape": list(mask.shape),
                  "process_peak_rss_mib": rss / (1024**2 if platform.system() == "Darwin" else 1024)}
        records.append(record)
        print(json.dumps(record), flush=True)
        del session
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
