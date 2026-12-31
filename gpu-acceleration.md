# Opt-in GPU inference

All four [current models](docs/developer-guide.md#model-versions-and-compatibility)
support optional GPU inference. The room estimator runs on the CPU.
The [December 17 playback measurements](validation/gpu-history-20261217/README.md)
use the previous checkpoints. In particular, Maximum now has a shorter preview.
Use the latency shown in the plug-in for the current model.

CPU is the factory default. The GPU button applies to one instance.
[Save settings](docs/user-guide.md#cpu-runtime-and-saved-defaults) can also make it
the local default on this computer. This preference applies when creating
instances, including during project load. Projects and automation cannot
enable GPU processing on a different machine. The CPU runtime selector sets
the implementation used during warm-up and fallback, independently of the GPU provider.

At plugin construction, DeReverb enumerates runtime providers and hardware. CUDA
checks driver device enumeration without creating a CUDA context or allocating
model memory. DirectML probes hardware DXGI adapters for Direct3D 12 support. OpenVINO enumerates GPU
devices. On macOS, CoreML provider availability is checked. Discovery submits no
inference work. The plug-in validates graph and driver support when GPU
processing is requested by the button or a saved local preference. No runtime downloads occur.

The GPU control appears under **Settings** in either view when discovery finds a
candidate. **Loading** means CPU processing continues while a background thread
compiles and warms the selected model and constructs independent channel states.
Hover over the control for status/errors. Click again to return to CPU. On an
initialization or inference exception, CPU processing continues and the control
shows **GPU retry**. Unrecoverable driver/device loss may require reloading the
plugin; a driver call that hangs cannot be recovered by C++ exception handling.

## Providers and builds

| Platform / hardware | Provider | Build/runtime requirements |
| --- | --- | --- |
| Windows / NVIDIA | ONNX Runtime CUDA | Matching CUDA-enabled ORT SDK, NVIDIA driver, CUDA and cuDNN runtime dependencies required by that SDK |
| Linux / NVIDIA | ONNX Runtime CUDA | Matching CUDA-enabled ORT SDK, NVIDIA driver, CUDA and cuDNN runtime dependencies required by that SDK |
| Windows / AMD, Intel, NVIDIA | ONNX Runtime DirectML | DirectML-enabled ORT SDK exporting `OrtSessionOptionsAppendExecutionProvider_DML`, DirectML.dll, compatible D3D12 hardware/driver |
| Linux / AMD | ONNX Runtime MIGraphX | MIGraphX-enabled ORT SDK, supported ROCm/HIP GPU and runtime |
| Windows or Linux / Intel | Native OpenVINO GPU | OpenVINO GPU plugin and Intel GPU driver (OpenCL/Level Zero as required by the SDK) |
| macOS / Apple-supported GPUs | ONNX Runtime CoreML | CoreML-enabled ORT and OS support for MLProgram; CoreML is configured for CPUAndGPU and controls actual hardware scheduling |

Discovery prefers CUDA, then DirectML on Windows, MIGraphX on Linux, and native
OpenVINO GPU if present. Under Wine, DeReverb skips the OpenVINO GPU provider
because Wine can enumerate a device and then abort the host in an unimplemented
OpenCL call. OpenVINO CPU remains available. Native Windows and Linux retain
OpenVINO GPU detection. macOS uses CoreML. CUDA and MIGraphX use
device 0. DirectML selects the first hardware adapter that passes the
[Direct3D 12 device probe](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-d3d12createdevice)
and passes its [DXGI index](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
to ONNX Runtime. OpenVINO uses its default GPU. The four MCRNet checkpoints use
native execution providers. The older TensorRT and prepared CoreML files
belong to earlier checkpoints and are incompatible with this model set.

On Linux, CUDA tries graph replay first, then regular CUDA if graph setup
fails. On Windows, the [NVIDIA build](windows-build.md) uses regular CUDA
by default. Set `DEREVERB_GPU_GRAPHS=0` or `1` before launching a test host
to explicitly select regular CUDA or graph replay. Forcing a mode disables
the automatic retry with regular CUDA. Provider failure falls back to CPU.

The existing dependency download scripts install CPU ORT on Windows/Linux.
**Those builds cannot expose CUDA/DirectML/MIGraphX just by installing a driver.**
Supply a GPU-enabled native SDK of the matching ORT API version through
`ONNXRUNTIME_ROOT`; do not mix its headers, import library, and runtime binaries
with a different distribution. The pinned development API is 1.31.0. DirectML
and CUDA distributions normally differ, so select the intended distribution at
build time. Existing CPU OpenVINO dependencies remain necessary on Windows/Linux.
macOS's current native ORT distribution already includes CoreML.

The standard Linux build also detected an RTX 3060 through OpenVINO 2026.4.1.
This exercised the OpenVINO GPU path independently of CUDA. On this path the
two Wide models select the oldest cached frame with an equivalent Gather
operation to avoid a GPU compiler error when adjacent slices are merged.
Run `DeReverbGpuTests --correctness` to check the selected device against CPU
output on both concurrent streams, including state transfer and reset.
Check the detected route in the log before interpreting the result. Provider
discovery alone does not establish that a model can compile or run correctly.

For NVIDIA, fetch the pinned SDK without replacing CPU dependencies. The
`--platform windows` option can also be used from a Linux cross-build machine;
CUDA 12 and CUDA 13 SDKs are available (`--cuda 12` is the default):

```sh
python3 scripts/fetch_cuda_runtime.py --platform linux --cuda 12
```

Then use the printed SDK path together with the existing project dependencies:

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/absolute/path/to/gpu-enabled-onnxruntime
cmake --build build-gpu --config Release --target DeReverb_VST3 DeReverbGpuTests
ctest --test-dir build-gpu -C Release --output-on-failure
```

Packaging copies ORT provider `.so` libraries alongside the Linux plugin and all
ORT SDK DLLs alongside the Windows plugin. It also includes an available native
OpenVINO GPU plugin. CUDA/cuDNN, ROCm and GPU drivers are system prerequisites.
The default packaging omits those vendor dependencies. Check
vendor redistribution licenses before shipping additional DLLs/libraries.

## Switching, state, and multiple instances

GPU session/compiled-model initialization and warmup run on a loader thread.
The loader thread itself is not started until GPU is explicitly requested.
Neither the host audio callback nor inference worker compiles a model. The
processing thread takes ownership of fully initialized channel state via atomic
publication and transfers the CPU stream state. A midstream switch crossfades
for 100 ms. When the device is ready on the first hop after startup or reset
and that entire transition would be silent, inference starts directly on the
GPU. Timing, reported latency, resampling grid and model selection stay the same.
FFT, overlap-add, resampling and host buffering continue on CPU.

The CPU must be able to retry the same audio if GPU execution fails.

- A, B and C keep the active input state readable on the host. A device
  exception or nonfinite estimate is detected before committing the new
  frame. In steady operation the CPU imports that state only for a handoff
  or a retry. During a crossfade both engines process the signal.
- D keeps a rolling CPU backup. When both histories share the same prefix,
  only the latest row of each delay line and the current recurrent state
  need copying. An unrelated history still receives a full snapshot.
- On the default Linux CUDA graph path, B and C transfer only new rows of
  the preview queues back to the host. Switching streams reconstructs
  chronological queue order. D reads and writes its delay lines directly
  through the pinned transfer buffers. The buffers are protected by the
  shared session lock and each stream owns its own history.

Recovery preserves the delay and recurrent history. A late device call may
still miss an audio deadline. The overload indicator and Safe mode still apply.

### Sync playback at small block sizes

The host already supplies a full 512-sample hop before it needs the first
sample of that hop's output. When the hop ends on the last sample of a
realtime block, the plug-in can give the copied input to the idle device
loader. The next callback waits for completion before using the result.
Teardown waits too. This uses the existing thread, retains no host pointers
and adds no buffering or fallback to dry audio.

If the device is unavailable or still loading, or if the same callback needs
the result, the plug-in processes the hop inline. Offline renders stay
inline. Async mode retains its own worker, extra buffer and deadline policy.
The host's callback meter can include GPU waits. It can also exclude CPU
work performed on another thread. Check both wall time and process CPU time
when comparing devices.

Graph replay uses fixed input and output addresses and a dedicated
submission thread. Each plug-in instance owns its graph sessions. By
default on Linux, Maximum shares one session between its sequential
left and right channels. Each channel retains its own recurrent state,
delay lines and room profile. Identical channels can run just one inference.
Fast and the two Quality models keep separate sessions per channel.
See the [multi-instance checks](validation/gpu-multi-20261218/README.md)
for memory, playback timing and isolation tests.

A process-local weak cache shares the compiled model for regular CUDA,
DirectML, MIGraphX and OpenVINO GPU. CoreML normally uses private prediction
sessions. Regular CUDA calls use independent execution contexts on each
worker thread. `DEREVERB_CUDA_CONCURRENT_RUNS=OFF` restores the conservative
serialized path for troubleshooting. DirectML and the other ORT GPU providers
retain serialization, except CoreML, whose native prediction calls are already
protected inside ORT. Channel caches, FFT/OLA buffers and transport state
remain independent. Each track submits its own audio. Separate DAW plug-in
sandbox processes cannot share this cache.

Disabling GPU retains the initialized device state for quick subsequent toggles.
Destroying the last owning instance releases the cached session/device memory.
Each shared resource owns its ORT environment so sessions and their runtime are
released together before process-exit NVIDIA driver cleanup. This also fixes a
Linux heap error found by the hardware test during process teardown.
Plugin destruction waits for any in-flight initialization to finish. Model
addresses/bytes must stay immutable; future dynamically loaded models need a
stable model-identity key before using this embedded-model cache.

CUDA uses a configurable allocation-arena budget of 256 MiB per shared model
(`DEREVERB_CUDA_MEMORY_MB`, allowed range 64–65536). cuDNN uses heuristic algorithm
selection with its large-workspace option disabled, and CUDA EP TF32 is disabled. TensorRT uses its default FP32/TF32 policy, with
FP16 and INT8 engine modes disabled. The
arena limit does not include all driver/library/context allocations and is not a
hard cap on process VRAM. If it is insufficient for a future model, raise it at
build time; initialization failure retains CPU processing.

For ORT providers, a session-specific setup logger confirms that graph nodes are
assigned to the requested provider, then a short warmup exercises device
execution. All-CPU partitioning is rejected. Runtime calls use warning-level
logging. No GPU profiler/CUPTI collection or temporary profile files are needed.
Mixed CPU/GPU partitions are allowed outside the manual TensorRT graph path,
which requires all compute nodes to be fused into TensorRT. CoreML may schedule parts of its own
partitions on CPU. OpenVINO compiles for the explicit `GPU` target, never `AUTO`
or `HETERO:CPU`.

## Validation and practical limits

`DeReverbGpuTests` runs without GPU hardware by default. It checks no loading
before opt-in, independent streams, state-preserving fades, device failure at
steady state and during fades, CPU recovery, retry, reset, and reuse on toggles.
The editor test verifies discovery-driven button visibility and default-off
behavior. Existing engine, processor, editor and VST3 lifecycle tests cover CPU
regressions.

To exercise real hardware, run the executable with `--device` (on Windows under
`build-gpu/Release/` for a multi-config generator):

```sh
./build-gpu/DeReverbGpuTests --device
# Shorter check with timing results suppressed, e.g. while training shares GPU:
./build-gpu/DeReverbGpuTests --correctness
```

It loads the embedded models, confirms graph placement and successful execution, transfers CPU state,
checks finite output and relative RMS error below 5% on a synthetic sine input,
and reports full frontend/FFT/OLA mono processing time. This is a smoke test,
not listening validation or a representative speech quality/performance study.
Use real audio and multiple paced realtime instances before release.

On the development Apple M3 Pro, both CoreML model tests passed. The current
quantized graphs split into 100 CoreML partitions, with 423 of 1027 graph nodes
supported. A 1.067-second synthetic mono render measured:

| Model | CPU seconds | CoreML seconds | Relative RMS difference |
| --- | ---: | ---: | ---: |
| B (Quality) | 0.131 | 0.461 | 0.0237 |
| A (Fast) | 0.059 | 0.226 | 0.00457 |

CoreML is about 3.5–3.8 times slower here; CPU is recommended for these models on
this Mac. Output is not bit-identical. Larger GPU-friendly FP32 graphs may be
better candidates, but are not substituted for the selected weights by this
change. GPU presence, parameter count, and low average wall time do not establish
realtime safety or improved audio quality.

Linux CUDA correctness was checked on an RTX 3060 with driver 615.78.08, the
SHA-verified ORT 1.31.0 CUDA 12 SDK, CUDA 12.8 and cuDNN 9.7.1, using a 128 MiB
arena budget. Both models passed provider assignment, finite output,
CPU-to-GPU state transfer, two concurrent independent stream clients using a
shared model, and clean process exit. The 64-hop synthetic test had relative RMS errors of 0.0152783 (B) and
0.0000885112 (A) against ORT CPU. Training shared the GPU, so no NVIDIA performance
claim is made by that November 8 correctness run. The November 9 measurements
below were collected separately under low load. The isolated validation directory is
`/home/rusad/vst/DeReverb-gpu-validation-20261108`; canonical source and training
settings were not changed.

Windows is cross-built and its switching/lifecycle checks run under Wine. Native
Windows CUDA/DirectML and AMD/Intel GPU execution still require device validation.
A Windows VM without GPU passthrough cannot validate the native NVIDIA path;
Wine is useful for build and lifecycle checks but does not replace that test.

The checked source hashes, provider versions and correctness results are recorded
in [gpu-correctness-20261108.json](validation/gpu-correctness-20261108.json).

## Original CUDA performance and bottleneck profile — 2026-11-09

These baseline measurements precede the TensorRT/state-transfer optimizations
described below. OpenVINO CPU was substantially more efficient than this CUDA path. Enabling concurrent CUDA execution fixes the
multi-instance queue bottleneck, but does not make these small models cheaper
than CPU inference.

The host was the i7-13700KF / RTX 3060, driver 615.78.08, ORT 1.31.0 CUDA 12,
with the same model assets as the correctness check. Tests use 48 kHz, 512-sample
external hops, 256-sample host callbacks, the normal 5632-sample latency, and no
Safe mode. Model A internally executes a 1024-sample frame every second external
hop. Input is continuous synthetic multitone plus noise, so silence pausing never
reduces the measured workload. These are DSP/scheduler tests, not a REAPER audio
device or speech-quality test. Desktop GPU activity remained: baseline telemetry
showed 4–8% utilization before the test submitted work. No training settings,
GPU clocks, CPU affinity, or system services were changed.

Single-stream backend timing, including CPU FFT/overlap-add, median of three
unpaced renders of approximately six audio seconds (model loading excluded):

| Model | OpenVINO CPU ms / external hop | ORT CPU ms / hop | CUDA ms / hop | CUDA / OpenVINO time |
| --- | ---: | ---: | ---: | ---: |
| A | 0.237 | 0.761 | 1.543 | 6.5x |
| B | 0.564 | 1.835 | 3.216 | 5.7x |

The main paced comparison used independent inference workers and actual GPU
switching/checkpoint wrappers, two seconds of warm-up and six measured seconds,
repeated twice with reversed provider/workload order. Every tested OpenVINO CPU
case had zero measured misses/drops, including eight independent stereo
instances. Serialized CUDA met deadlines at one instance and at five A instances,
but failed at eight A instances and five/eight B instances. CPU utilization in an
overloaded/drop-producing case is not a throughput-equivalent saving.

Concurrent CUDA was tested separately, then enabled by default. Repeated 5- and
8-instance dual-mono cases had zero measured misses and drops. Eight independent
GPU streams also matched separately computed serial GPU references exactly
(maximum relative RMS difference zero for both models). In the final release
build, each model ran eight dual-mono instances for 30 measured seconds with zero
misses/drops. There was one A warm-up miss before that measurement window; B had
none. This is observed test behavior, not a guarantee under arbitrary desktop,
driver or audio-device load.

| Eight dual-mono instances | CPU process use, OpenVINO baseline | CPU process use, concurrent CUDA 30 s | Measured misses/drops, concurrent CUDA |
| --- | ---: | ---: | --- |
| A | 57.0% of one core | 202.3% of one core | 0 / 0 |
| B | 118.5% of one core | 383.3% of one core | 0 / 0 |

CPU percentages are aggregate process CPU time divided by wall time:
100% means one logical CPU core, not the whole machine. All channels/instances
and driver CPU work are included. The baseline values are medians of the two
six-second runs; the CUDA values are from the longer confirmation runs.

### Where CUDA time goes

Optional source timers measured Model B's complete steady-state GPU wrapper:

| Component | Wall ms per 512-sample hop | Share of wrapper wall time |
| --- | ---: | ---: |
| `Ort::Run` | 3.431 | 98.05% |
| CPU recovery checkpoint | 0.0453 | 1.30% |
| Forward and inverse FFT combined | 0.0103 | 0.29% |
| Everything else | 0.0127 | 0.36% |

A CUPTI activity trace of 562 Model B frames had zero dropped records. Per frame:

- **849 GPU kernel launches**, including **428 quantize/dequantize kernels**.
- **273 memory copies:** 78 host-to-device, 26 device-to-host and 169 device-to-device.
- Approximately **0.93 MB copied** in total, including about 0.70 MB crossing PCIe.
- GPU kernel duration summed to **1.943 ms**, including **0.614 ms (31.6%)**
  for quantize/dequantize kernels; GPU copy duration summed to **0.257 ms**.
- Host `cudaLaunchKernel` API calls accumulated **1.299 ms** and
  `cudaMemcpyAsync` calls **1.209 ms**. Explicit `cudaStreamSynchronize`
  accumulated only **0.0159 ms**. Copy API time includes staging and possible
  implicit waiting; it is not a pure PCIe bandwidth measurement.

Host API and device times overlap and must not be added as independent portions
of a frame. CUPTI increased wall time relative to the source-timer-only run;
use the unprofiled benchmark for performance comparisons. The trace establishes
that many small kernels/copies and Q/DQ execution are major costs. Optimizing the
FFT or removing the CPU checkpoint cannot recover most of this time.

The profile motivated GPU graph/operator fusion (potentially
TensorRT or CUDA Graphs), folding constant weight dequantization (96 constant DQ
nodes exist in the source graph), and device-resident recurrent state with
packed/pinned checkpoint transfers. A dedicated floating-point GPU export may
remove much of the Q/DQ overhead, but must be checked for audio/numerical quality;
these tests do not establish that a different export will beat CPU. No model
weights, quantization behavior or audio latency were changed by the concurrent
execution fix.

### Reproducing the measurement

`DeReverbGpuBenchmark` is a Linux-only development target under
`DEREVERB_BUILD_TESTS`. The default release build contains no stage timers.

```sh
cmake --build build-linux --target DeReverbGpuBenchmark
python3 scripts/run_gpu_benchmark.py \
  --binary build-linux/DeReverbGpuBenchmark \
  --output-prefix validation/my-gpu-performance
# Add --cuda-library-root /path/to/site-packages/nvidia if using pip CUDA libraries.
```

For source timers, configure a separate build with
`-DDEREVERB_GPU_PROFILING=ON`, build the benchmark, then run:

```sh
DEREVERB_PROFILE=1 ./build-profile/DeReverbGpuBenchmark micro B cuda_wrapper 0
```

For the optional CUPTI collector, also configure `DEREVERB_CUPTI_ROOT`,
`DEREVERB_CUDA_INCLUDE_DIR` and, if needed, `DEREVERB_CUDA_CRT_INCLUDE_DIR`.
Build `DeReverbCudaTrace`; preload its `libdereverb_cuda_trace.so` only into the
benchmark process:

```sh
DEREVERB_PROFILE=1 DEREVERB_CUPTI_OUTPUT=trace.json \
  LD_PRELOAD=/absolute/path/libdereverb_cuda_trace.so \
  ./build-profile/DeReverbGpuBenchmark micro B cuda 0
./build-linux/DeReverbGpuTests --stress
```

`DEREVERB_CUDA_CONCURRENT_RUNS=OFF` reproduces the serialized comparison. The
benchmark runner tests the selected build configuration; its JSONL alone does
not identify that flag, so retain the CMake cache/configuration with each run.

Raw baseline measurements, telemetry and metadata are in
`validation/gpu-performance-20261109.*`; the consolidated machine-readable report
is [gpu-performance-summary-20261109.json](validation/gpu-performance-summary-20261109.json).
`profile-B-cuda-cupti.json` contains the kernel and CUDA API aggregates. The
`cuda-concurrent-*.jsonl` files retain the optimized paced comparisons.

## Optimized NVIDIA inference — 2026-11-09

The CUDA path now binds spectrum and all 25 recurrent tensors to two packed,
256-byte-aligned device banks. State stays on the GPU between frames. Normal
execution uploads only the spectrum and downloads one pinned packet containing
output spectrum and recovery state. Both CPU checkpoint banks are kept current;
reset, CPU return and dual-mono forks import/export the same complete stream
state. This replaces per-tensor transfers without changing the CPU model assets.
The ordinary CUDA path continues to use concurrent per-thread ORT execution.

The optional TensorRT path fuses the graph and uses a shared explicitly owned
CUDA stream. Pinned transfers complete through a blocking CUDA event, reducing
host spin. A graph captured separately for each channel's input/output bank
replays inference without repeated ORT enqueue overhead. TensorRT execution is
serialized per shared session because its execution context and workspace are
shared; CUDA-only sessions retain concurrency. Graphs belong to their stream
buffers and are destroyed before those buffers. Graph replay requires ORT's
placement logger to confirm that all compute nodes fused into TensorRT.

ORT 1.31's built-in TensorRT graph mode ignores graph IDs and reuses graph 0's
buffer addresses. It failed independent-stream output checks and remains
explicitly disabled. The manual per-bank replay passed the eight-stream serial
versus concurrent comparison with zero output difference for both models.
Native CUDA EP graph mode could not capture these partitioned graphs and is
not used by the plugin.

### Optional TensorRT build

Ordinary CUDA needs no additional model export, Python or TensorRT installation.
TensorRT is opt-in at build time; it requires the matching NVIDIA ORT CUDA SDK
with TensorRT provider and the TensorRT **10** runtime, including its plugins and
builder resources. The tested Linux combination was ORT 1.31.0 CUDA 12 and
`tensorrt-cu12-libs==10.16.1.11`. Runtime libraries must be visible to the native
loader (`LD_LIBRARY_PATH` on Linux, DLL search path on Windows). They are not
bundled or downloaded by the plugin. Windows requires native Windows libraries;
Wine validation below does not exercise NVIDIA inference.

Prepare the derived assets with a development Python containing numpy and onnx:

```sh
/path/to/python scripts/prepare_gpu_models.py
cmake -S . -B build-trt -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT=/absolute/path/to/onnxruntime-cuda \
  -DDEREVERB_GPU_MODEL_FOLDING=ON -DDEREVERB_TENSORRT=ON
cmake --build build-trt --target DeReverb_VST3 DeReverbGpuTests
```

When assets are absent, CMake can run preparation automatically using
`DEREVERB_GPU_MODEL_PYTHON`, project `.venv/bin/python`, or Python3. Generated
assets in `Models/gpu/` are ignored by git. CMake checks the format, generator,
original-model and derived-asset hashes; after changes, rerun preparation.
The TensorRT build adds approximately 48 MiB of derived ONNX assets to embedded
model data, plus its external runtime dependencies. Ordinary builds embed none
of these extra assets. No new dependencies run during CPU playback.

The preparation script folds 96 constant dequantization nodes in each model.
TensorRT rejects the models' asymmetric activation zero points. Its compatible
graph therefore preserves quantization as FP32 divide, round-to-even, zero-point
shift, clip, unshift and scale operations, allowing TensorRT fusion. This is not
an uncalibrated symmetric INT8 conversion. FP16 and native INT8 engine modes are
disabled. Unit tests compare the rewrite against original ORT CPU behavior for
both integer types, clipping and all ties/adjacent floats in the tested range:

```sh
/path/to/python Tests/test_gpu_model_preparation.py  # numpy, onnx, onnxruntime
```

Constant folding alone regressed Model B CUDA time in the exploratory comparison
(~3.34 ms versus ~3.04 ms/hop). It remains experimental and is never selected by
the plugin. `DEREVERB_CUDA_FOLDED_MODELS=ON`, together with model preparation,
embeds these extra CUDA comparison assets for developer benchmarks only.

Clicking GPU first tries TensorRT with graph replay, then plain TensorRT, then
CUDA. Any complete initialization failure retains CPU; execution failure uses
the normal CPU checkpoint recovery. The status tooltip reports the initialized
backend. All compilation, warmup and graph setup starts only after explicit
activation. First activation may take several minutes while engines are built.
CPU playback continues; destroying the instance waits for the loader to finish.

Compiled TensorRT engines/timing data persist under the user's application-data
`DeReverb/GpuCache` directory. Cache scope includes ORT version, TensorRT version,
GPU name, CUDA driver API version, TF32 override policy, and the derived graph's
SHA256 prefix. Shared in-memory resources are released with the last instance;
disk caches remain reusable on the next load. Deleting the cache forces a rebuild.
`DEREVERB_TRT_CACHE` overrides the directory for development tools; the plugin
uses its application-data directory. Set `DEREVERB_GPU_GRAPHS=1` when explicitly
requesting replay in the test/render tools (the plugin requests it automatically
for TensorRT). These environment controls are development overrides.

### Repeated performance comparison

Same i7-13700KF / RTX 3060, 48 kHz and 5632-sample latency as the baseline above;
Release, profiling off, 128 MiB CUDA arena, TensorRT FP32/default TF32 policy.
Two unpaced runs per provider, six seconds of mono audio each, after warmup:

| Model | Original CUDA ms/hop | Resident CUDA ms/hop | TensorRT ms/hop | TensorRT graph ms/hop | OpenVINO CPU ms/hop |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 1.58–1.59 | 1.41–1.44 | 0.407–0.416 | 0.277–0.284 | 0.234–0.251 |
| B | 3.15–3.27 | 2.94–3.02 | 0.845–0.850 | 0.571–0.596 | 0.525–0.612 |

Model B graph inference is about **5.5x faster** than original CUDA, with similar
single-stream wall time to OpenVINO but substantially less host CPU. In two
8-second paced runs of eight dual-mono instances, including the real switching
and checkpoint wrapper:

| Model | OpenVINO CPU process use | Resident CUDA process use | TensorRT graph process use | Measured misses/drops (all cases) |
| --- | ---: | ---: | ---: | --- |
| A | 57.7–58.1% | 260.8–266.0% | 9.9–13.6% | 0 / 0 |
| B | 117.2–117.6% | 491.7–502.5% | 12.2–14.0% | 0 / 0 |

100% means one logical CPU core. These aggregate process figures include all
instances, audio workers and driver work. The graph path saves about 89% of host
CPU versus OpenVINO in this Model B workload. This is a low-load synthetic
scheduler test; it is not a guarantee for every host, GPU load or audio driver.
Model A's internal 1024-sample cadence means its average per external hop is
about half its active inference-frame time.

Final 30-second eight-instance dual-mono runs used 10.7% of one core for A and
15.3% for B, with zero measured or warmup misses/drops. Additional eight-second
runs of eight independent stereo instances used 15.3% (A) and 25.4% (B), also
with zero measured or warmup misses/drops.

The full numerical/audio results, final 30-second confirmation runs and profile
are recorded in [gpu-optimization-summary-20261109.json](validation/gpu-optimization-summary-20261109.json).
Raw repeated comparisons are `validation/optimized-{micro,paced}-comparison.jsonl`.
The recorded-audio fixture is 20 seconds stereo at 48 kHz. CUDA resident output
was bit-identical to legacy CUDA for both models. TensorRT output has small
floating-point differences from CPU; no listening/quality improvement is
claimed. Native Windows NVIDIA and AMD/Intel hardware remain unvalidated.

To reproduce individual measurements, the benchmark's stereo selector is an
integer (`0` dual-mono, `1` independent stereo):

```sh
DEREVERB_TRT_CACHE=/path/to/cache ./build-trt/DeReverbGpuBenchmark micro B tensorrt_graph 0
DEREVERB_TRT_CACHE=/path/to/cache ./build-trt/DeReverbGpuBenchmark paced B tensorrt_graph 8 0 0 30
DEREVERB_GPU_GRAPHS=1 ./build-trt/DeReverbGpuTests --stress
./build-trt/DeReverbGpuTests --stress --cuda
```

The optimized Model B CUPTI trace covered 562 frames with zero dropped records:
276 kernels/frame (down from 849), two memory copies/frame (down from 273),
and 0.321 MB/frame copied (down from about 0.93 MB). The host submits one
`cuGraphLaunch` per frame. Summed GPU kernel duration was 0.533 ms/frame and
copy duration 0.0141 ms/frame. The source timer's `inference_pipeline` includes
uploads, graph replay, packed checkpoint download and blocking completion;
its profiled wall time was 0.793 ms/frame. CUPTI adds overhead, so the unprofiled
comparison above is the performance result. Host API durations include GPU
waiting and overlap with device execution.

Validation also passed the real plugin factory's opt-in initialization, both
model switches and return to CPU; CPU/GPU state imports, exact GPU forks and
reset; macOS CoreML correctness and five CPU/plugin suites; Linux VST3 lifecycle;
and Windows cross-build plus Wine switching and VST3 load/unload. Numerical
recorded-audio relative RMS differences from OpenVINO were 0.000266 (A) and
0.0000633 (B); graph replay itself introduced zero difference versus plain
TensorRT using the same cached engines. Peak absolute differences were 0.000653
and 0.0000716 respectively. This confirms numerical closeness on this fixture,
not perceptual equivalence for every input.

## Windows NVIDIA deployment and Mac partition reduction — 2026-11-09

### Windows NVIDIA

The resident buffers, packed pinned transfers, blocking events, TensorRT fusion
and per-bank graph replay use the same implementation on Windows and Linux.
Windows loads the CUDA driver through `nvcuda.dll` and TensorRT 10 through
`nvinfer_10.dll`. TensorRT loading now explicitly resolves the library beside
the plugin module, even when the DAW executable is in a different directory.
Transitive vendor DLLs may be adjacent or installed through the normal vendor
PATH. This does not change the DAW's process-wide DLL search configuration.
All optional GPU loading still starts after explicit activation.

The new NVIDIA preset selects the CUDA ORT SDK and prepared TensorRT assets:

```powershell
python scripts/fetch_cuda_runtime.py --platform windows --cuda 12
# Use a development Python containing numpy and onnx for model preparation.
python scripts/prepare_gpu_models.py
cmake --preset windows-nvidia-release-x64
cmake --build --preset windows-nvidia-release-x64 --target DeReverb_VST3 DeReverbGpuTests DeReverbGpuBenchmark
```

Supply CUDA 12, matching cuDNN and TensorRT 10 runtime DLLs separately. To copy
explicit runtime directories beside the VST and standalone executable, configure
with `-DDEREVERB_NVIDIA_RUNTIME_DIRS="C:/CUDA/bin;C:/cuDNN/bin;C:/TensorRT/lib"`.
Use the actual installed directories. CMake copies DLLs from those directories;
it does not fetch them or change system installations. With no directories
specified, vendor installations must expose their runtime dependencies normally.
The GPU ORT provider DLLs are copied from the selected SDK automatically.

The Linux-to-Windows helper also supports an isolated NVIDIA build:

```sh
python3 scripts/fetch_cuda_runtime.py --platform windows --cuda 12
DEREVERB_WINDOWS_GPU=1 ./scripts/build_windows_cross.sh
```

`DeReverbGpuBenchmark` now builds on Windows, Linux and macOS. Windows process
CPU accounting uses `GetProcessTimes` (Windows `std::clock` measures elapsed
rather than process CPU time). Its native CLI accepts the same micro/paced
workloads; the optional CUPTI collector remains Linux-only. The Python benchmark
runner's Linux telemetry integration remains Linux-specific.

The TensorRT-enabled Windows VST, GPU tests and benchmark were cross-built with
the SHA-verified ORT 1.31 CUDA 12 SDK. Wine passed switching, VST3 lifecycle and
CPU benchmark smoke tests. A fixture with the test executable, plugin module,
private GPU DLL and vendor PATH dependency in different directories checks the
DLL loading behavior. Its native Windows VM result is recorded alongside the
Wine result. These tests do not establish native Windows GPU correctness or
performance.

The running `Windows-VST3` VM has no GPU passthrough. The Linux host exposes an
ACPI DMAR table, but has no active IOMMU groups or loaded vfio-pci module. Its
RTX 3060 is the active primary display GPU. Passthrough requires enabling IOMMU,
rebooting and verifying isolation groups, then stopping use of the GPU on Linux
before assigning its graphics/audio PCI functions to Windows. This would
interrupt the Linux desktop. No boot settings, drivers or VM GPU assignments
were changed; the user requested that the host remain on Linux for now.

### macOS prepared CoreML graphs

`DEREVERB_COREML_MODELS=ON` embeds a separate CoreML-compatible export of the
selected weights. CPU continues using the original assets. The export preserves
activation rounding, clipping and asymmetric zero points as FP32 arithmetic,
folds constant dequantization, and adapts two layout restrictions:

- `[N,C,T]` PReLU with `[C,1]` slopes becomes an equivalent `[N,C,T,1]` PReLU
  with `[C,1,1]` slopes, followed by restoration of the original rank. CoreML's
  PReLU channel dimension is the third-last dimension.
- Scalar Gather becomes an equivalent Slice and Squeeze.

Both transformations preserve the values and external state/tensor shapes.
Unit tests compare them exactly against original ORT CPU execution, including
negative slopes, several Gather axes and negative indices. The existing
quantization edge tests also continue to pass.

On the M3 Pro, the original graph split into **100 CoreML partitions**, with
423 of 1027 optimized ONNX nodes supported. Preparing Q/DQ alone left 52
partitions. With the layout adaptations, CoreML supports **1221 of 1223 nodes
in just 2 partitions**; only two logarithms remain in ORT CPU. They are near the
input, so they no longer interrupt every neural-network block.

Build with the prepared Mac GPU preset, or enable the flag in an existing build:

```sh
/path/to/python scripts/prepare_coreml_models.py
cmake --preset macos-gpu-release-arm64
cmake --build --preset macos-gpu-release-arm64 --target DeReverb_VST3 DeReverbGpuTests DeReverbGpuBenchmark
# Existing build:
cmake -S . -B build-gpu -DDEREVERB_COREML_MODELS=ON
```

CMake can generate missing assets with `DEREVERB_GPU_MODEL_PYTHON` or project
`.venv/bin/python`/Python3. It checks both generator hashes, source hashes and
prepared asset hashes. The generated `Models/gpu/coreml-manifest.json` is
separate from the NVIDIA manifest. The extra CoreML assets add about 48 MiB to
embedded model data and need no Python during playback. Builds without this
flag retain the original CoreML path. A prepared-model initialization failure
retries the original graph before returning to CPU.

Prepared CoreML conversion caches persist under the same application-data
`DeReverb/GpuCache` root, scoped by ORT version, macOS kernel version,
architecture, compute policy and prepared graph SHA256. Each prepared model
also contains a content-derived `COREML_CACHE_KEY`; the default I/O-name key
would alias these models. Disk model conversions are reused. CoreML gets private prediction sessions
for the plugin's streams: ORT serializes each native CoreML model internally,
so sharing one session caused a throughput bottleneck. This uses more memory
than a shared session; no shared weight-memory saving is claimed. Recurrent
state and FFT/OLA buffers remain private. The redundant whole-Run mutex was
also removed for CoreML; ORT still guards each native Predict/output-copy call.
Developer tools can set `DEREVERB_GPU_CACHE` to redirect their cache.

On the 20-second stereo fixture, measured unpaced full-wrapper renders were:

| Model | ORT CPU wall seconds | Original CoreML wall seconds | Prepared CoreML wall seconds |
| --- | ---: | ---: | ---: |
| A | 1.67 | 8.27 | 1.80 |
| B | 5.22 | 45.14 | 6.27 |

Prepared output relative RMS difference from CPU was 0.000416 for A and
0.0000947 for B; peak absolute differences were 0.00131 and 0.000109. These
checks establish numerical closeness on this fixture, not perceptual equivalence
for every input. Eight concurrent streams matched serial prepared-CoreML
references exactly for both models; state import/export, reset, real plugin
factory/model switching and CPU return passed.

This fixes the major partitioning regression but does **not** establish a Mac
GPU advantage over CPU. CPU was faster and used less process CPU in these
recorded-audio renders. Unpaced synthetic runs also showed substantial timing
variation and long desktop scheduling stalls. CPU remains the default.
The paced comparisons and all numeric details are retained in
`validation/platform-gpu-summary-20261109.json`. No system clocks, CPU affinity,
other applications or OS services were changed for these measurements.

The first prepared-graph paced run still shared one CoreML session: Model B
missed deadlines at four instances and missed/dropped work at eight. Enabling
concurrent ORT calls alone did not fix this because ORT locks each native model.
Private prediction sessions fixed the measured bottleneck: initial six-second
runs of eight dual-mono instances passed for both models with no misses/drops.
The final implementation uses private CoreML sessions across factory clients by
default, while keeping the converted-model disk cache. For comparison tools,
`coreml_shared` requests the shared-session control and `coreml` uses the default
private sessions. A factory itself retains its initialized resources; the
plugin creates an independent GPU factory for each stream. NVIDIA session
sharing and manual graph serialization are unchanged.

Final 30-second tests of eight dual-mono instances used the default private
CoreML sessions and passed for both models, with zero measured or warmup
misses/drops. Process CPU use was 169.7% of one core for A and 257.6% for B;
CPU-only controls were more efficient. A separate empty-cache activation test
with eight B instances also passed (3.34 seconds setup, six measured seconds,
zero misses/drops). Initialization is serialized within the process so concurrent
activations do not read a partially written converted package. Prediction runs
remain independent. Five final regression suites and VST3 signature verification
passed after this guard was added.
