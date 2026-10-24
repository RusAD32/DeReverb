# CPU performance — optimized FP32 prototype 0.7

Version 0.7 keeps the same weights and context windows, partitions the ONNX
waveform graph, and runs only the neural mask network on OpenVINO CPU FP32.
ONNX Runtime retains analysis and synthesis on one thread; these transforms
were cheap there and very slow/incorrect through the full OpenVINO graph on
this ARM machine. Both crops of the split pipeline match the original graph
within 8e-8 peak amplitude in the runtime probe. No quantized model is shipped.

On the M3 Pro, a three-second 48 kHz mono fixture, including the same PDC flush,
produced the following renderer measurements. Model load, compilation and
warmup occur before these processing timers:

| Version | Neural threads | Processing wall s | Process CPU s |
|---|---:|---:|---:|
| 0.6 ONNX Runtime | 4 | 2.235 | 8.589 |
| 0.7 OpenVINO + ORT DSP | 2 | 2.386 | 4.617 |

This is **46.25% less CPU / 1.86x lower CPU cost**, while wall time is slightly
longer. Both finish each isolated call within the realtime budget. The 24-bit
rendered outputs differ by at most one LSB (1.1921e-7). This is not a measured
fourfold gain and is not an Intel/REAPER benchmark. See
`validation/uvr-comparison-0.7-macos-arm64.json`.

The raw waveform microbenchmark measured approximately:

| Runtime | Threads | Wall s/call | CPU s/call |
|---|---:|---:|---:|
| ONNX Runtime full graph | 4 | 0.251 | 0.964 |
| Split FP32 pipeline | 1 | 0.493 | 0.497 |
| Split FP32 pipeline | 2 | 0.262 | 0.507 |
| Split FP32 pipeline | 4 | 0.149 | 0.550 |

Each call produces 417.96 ms of audio. One thread does not sustain realtime on
this Mac. Two threads minimize CPU among the tested realtime configurations;
four give additional scheduling margin, useful for independent true stereo.
CPU pinning is disabled to let the OS schedule separate instances. OpenVINO
primitive caches are warmed before the first audio deadline. Its compilation
and warmup increase preparation cost. Dataset generation and Python are absent
from runtime; no GPU, NPU or AUTO plugin is bundled.

Concurrent **offline** two-thread render jobs on the same fixture:

| Instances | Per-instance processing wall s | Maximum worker packet ms |
|---:|---:|---:|
| 1 | 2.382 | 268 |
| 5 | 3.693–3.798 | 447 |
| 8 | 5.394–5.567 | 646 |

Outputs match exactly across these jobs, but the loaded packet times exceed
the roughly 366 ms scheduling margin. These runs do not certify five/eight
live instances on this Mac. Intel i7-13700KF/CachyOS capacity still requires
measurements; these costs must not be translated directly to REAPER's CPU %.
The report includes model startup separately in batch wall time.

Reproduce the runtime probe with `scripts/benchmark_uvr_runtime.py` and the
native concurrent probe with `scripts/benchmark_inference_threads.py --model
112 --threads 2 --instances 1 5 8 speech.wav`. Full results are preserved in
`validation/uvr-runtime-0.7-macos-arm64.json` and
`validation/uvr-concurrency-0.7-macos-arm64.json`. The prior implementation can
be built using `DEREVERB_UVR_OPENVINO=OFF` and `DEREVERB_UVR_THREADS=4`.

The earlier 0.6 and DPDF measurements below are historical.

---

# CPU performance — UVR comparison 0.6

The current plugin uses UVR-De-Reverb-aufr33-jarredou at 44.1 kHz. Both modes
run the same 160-frame graph once per 32 frames / 417.96 ms of output.
The complete float32 ONNX waveform graph on this M3 Pro measured about
881 ms with one inference thread and 247 ms with four threads (one warmup,
four timed calls). These include spectral analysis, the network and waveform
reconstruction. Four threads are the UVR default; `DEREVERB_UVR_THREADS` changes
that independently of the retained DPDF setting.

This is an audio audition prototype, substantially heavier than the former
DPDF modes. A 247 ms four-thread wall time is not 247 ms of total CPU time:
it can occupy several cores. Sustaining five/eight instances, true stereo and
Linux/13700KF performance are not established by this single-instance test.
Threads stop spinning between calls. Mono and exact dual-mono use one call;
independent stereo channels run sequentially and may exceed realtime capacity.

The native scheduler uses 4-frame / 52.24 ms packets while the backend caches
each 32-frame prediction. A complete standard-mode window is available at
57,600 input samples. Its first output is due at 73,728 samples, leaving about
366 ms of wall time for inference without increasing the shared PDC. Further
packets read the cached output; they do not rerun the model. Mode switching and
the residual output also add no network calls. ONNX scratch work is worker-side.

For target measurements, use the renderer's `threads` argument (1/2/4), its
paced realtime flag, and check late/dropped counters and output parity. The
JSON distinguishes wall time, process CPU time and reported PDC. At 48 kHz the
host boundary adds r8brain buffering. Numerical validation results live in
`validation-output/uvr/validation.json` after running `scripts/validate_uvr.py`.

The earlier DPDF measurements below are retained as historical context.

---

# CPU performance — prototype 0.5

The user tests recorded dialogue on CachyOS, Intel i7-13700KF, with REAPER
converting mono sources to dual-mono stereo tracks; typically five instances,
occasionally eight. The corrected Economy model is subjectively usable. Exact
digital-zero gaps are common between edited phrases. These facts change the
priority from finding a bigger model to reducing redundant and idle processing.

## Exact dual-mono optimization

The old stereo path ran two independent networks even on identical channels.
The new path runs one while both input histories are bit-identical. On the first
different hop, it copies the neural, analysis and synthesis histories **before**
processing that hop and continues independently thereafter. It does not relink
merely because current inputs become equal: their recurrent histories can still
differ. Stream resets can link them again. Mode transitions are copied too.

Five-second stereo renders, one inference thread, local arm64 Mac Release build:

| Model/rate | Independent L/R | Optimized dual-mono | Speedup |
|---|---:|---:|---:|
| Economy, 48 kHz | 1.118 s | 0.591 s | 1.89× |
| Economy, 44.1 kHz | 1.167 s | 0.573 s | 2.04× |
| CPU, 48 kHz | 3.260 s | 1.584 s | 2.06× |
| CPU, 44.1 kHz | 3.201 s | 1.624 s | 1.97× |

All outputs were identical to the independent baseline in these 24-bit WAV
comparisons. Split/rejoin cases also matched exactly; unrelated stereo retained
roughly the old processing cost. Separate actual-model tests require exact float
output equality when copying during Economy, CPU and a mode crossfade. Scheduler
tests verify the expected reduction in backend calls and no relinking after
histories diverge. These measurements isolate DSP; they exclude processor-level
silence suspension. They do not predict exact REAPER CPU percentages on Intel.

Reproduce after generating the reference fixture:

```sh
.venv/bin/python scripts/validate_reference.py --model 2
.venv/bin/python scripts/validate_dual_mono.py
```

## Digital-zero suspension and tails

Only an exact zero on every input channel counts as silence. The processor waits
for the reported tail to drain and output to become zero, then skips inference.
It checks each sample to wake at the first nonzero input; no amplitude threshold
is used. A fresh recurrent stream starts there, with the existing PDC latency.
This intentionally clears context across long edited gaps. It is not equivalent
to continuously evolving the network through every silent frame; the next clip's
subjective startup should still be checked in REAPER. The Reverb/delta path does
not run an additional network.

Latency previously doubled as the reported tail. That omitted deep-filter
support beyond the nominal delay. Native 48 kHz now reports a conservative
160 ms tail while retaining 120 ms PDC. Other rates include model support and a
conservative bound on the linear-phase resamplers' FIR support. The tail tests
render a non-hop-aligned end followed by zeros, in both models:

| Rate | Latency | Reported tail | Longest measured tail, 24-bit output |
|---|---:|---:|---:|
| 44.1 kHz | 160 ms | 255.44 ms | 198.37 ms |
| 48 kHz | 120 ms | 160 ms | 158.40 ms |
| 96 kHz | 150 ms | 222.81 ms | 187.61 ms |

The bounds include availability buffering and are deliberately conservative.
Host suspension behavior still depends on REAPER's settings. Internal skipping
does not depend on the host detecting silence. The realtime worker still has a
light polling wakeup; sleeping means no neural work, not zero process overhead.
Regression tests cover sleeping, waking on 1e-12 input, dry reconstruction at
sample-exact PDC, and equivalent sleep/wake output with 257/4097-sample blocks at
44.1/48 kHz.

A loaded-VST3 five-second digital-zero comparison gave prefetch total process
CPU of **1.226 CPU-seconds in 0.4 versus 0.0493 in 0.5**. Paced realtime totals
were **2.255 versus 0.188 CPU-seconds**. Measurements include initial tail drain,
worker polling and the test host; they are not steady-state neural work or
predictions of host-meter percentages. Both versions produced the same zeros.
Reproduce with the factory test executable's `--profile-zero` argument.

## More inference threads

`DEREVERB_INFERENCE_THREADS=1|2|4` selects the compiled session thread count.
The graph is sequential, with parallelism inside supported operators. Threads
briefly spin between small operators, with a 200 µs cap, and stop spinning when
Run completes. Inactive sessions do not keep cores busy. Separate instances can
already execute on separate host cores.

A local five-second dual-mono Economy render gave:

| Threads/session | Processing wall time | Total process CPU |
|---|---:|---:|
| 1 | 0.564 s | 0.564 CPU-seconds |
| 2 | 0.482 s | 0.948 CPU-seconds |
| 4 | 0.446 s | 1.728 CPU-seconds |

Two threads reduced processing time by about 15%, four by about 21%, with higher
total CPU cost. With five/eight concurrent renderer processes, this local Mac
became slower with extra per-session threads. This is a hardware/scheduling
measurement, not a reason to rule out a benefit on the user's 13700KF. The
single-thread default is retained while making the alternatives testable.
Threaded outputs differed from the one-thread baseline by at most 1.20e-7 in the
fixture. Runs are short and order/frequency effects can affect the timing.

Use `scripts/benchmark_inference_threads.py speech.wav --instances 1 5 8` with
the Linux renderer path. It reports individual processing wall times and summed
CPU-seconds; batch wall time also includes startup. Separate processes are an
approximation to host-parallel instances, not a DAW benchmark. Linux has not been
built or profiled on this development Mac.

## Remaining model cost

The ONNX graph is already optimized by ONNX Runtime. A diagnostic ORT profile
shows substantial GRU, dense matrix and convolution cost alongside many small
reshape/transpose/dispatch operations. Increasing thread counts does not remove
that work. A fused native implementation or quantized model could reduce it, but
quantization needs speech-quality validation and actual Intel measurements;
there is no assumed tenfold gain. No weight precision or model was changed here.
