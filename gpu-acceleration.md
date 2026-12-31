# Opt-in GPU inference

All four [current models](docs/developer-guide.md#model-versions-and-compatibility)
support optional GPU inference. The room estimator runs on the CPU.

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
plug-in. A hung driver call can still block the host.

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
to ONNX Runtime. OpenVINO uses its default GPU.

On Linux, CUDA tries graph replay first, then regular CUDA if graph setup
fails. On Windows, the [NVIDIA build](windows-build.md) uses regular CUDA
by default. Set `DEREVERB_GPU_GRAPHS=0` or `1` before launching a test host
to explicitly select regular CUDA or graph replay. Forcing a mode disables
the automatic retry with regular CUDA. Provider failure falls back to CPU.

### Building for NVIDIA

The standard Linux and Windows builds use CPU ONNX Runtime. CUDA, DirectML
and MIGraphX require an ONNX Runtime distribution with that provider.
Keep headers, import libraries and runtime binaries from the same SDK.
OpenVINO is still required on both platforms.

After fetching the [standard dependencies](docs/developer-guide.md#build),
use a separate Linux build directory for CUDA.

```sh
python3 scripts/fetch_cuda_runtime.py --platform linux --cuda 12
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$PWD/Dependencies/onnxruntime-linux-x64-gpu_cuda12-1.31.0"
cmake --build build/cuda --target DeReverb_VST3 DeReverbGpuTests DeReverbGpuBenchmark
```

The [Windows guide](windows-build.md) covers the NVIDIA preset and cross-build.
Supply the driver and matching CUDA and cuDNN runtimes on the target machine.
For a local Linux development build, `DEREVERB_LINUX_CUDA_ROOT` can point at
the `nvidia` directory of a Python environment containing those libraries.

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

## Testing

The default `DeReverb.GpuSwitching` CTest uses simulated devices to exercise
loading, handoffs, retry and recovery. Hardware tests require a compatible
provider. Check the detected provider in the output.

```sh
build/cuda/DeReverbGpuTests --correctness --cuda
build/cuda/DeReverbGpuTests --device
build/cuda/DeReverbGpuTests --stress
```

The correctness check compares independent streams against CPU output for
all four models and exercises CPU recovery, state transfer and reset.
The device test adds timings. Stress mode runs concurrent clients.
Use `--blocking-parity` to compare CUDA wait strategies.

For repeatable Linux benchmarks, select a [model ID](docs/developer-guide.md#model-versions-and-compatibility)
and use the same audio layout and instance count for every provider.

```sh
build/cuda/DeReverbGpuBenchmark micro B openvino 0
build/cuda/DeReverbGpuBenchmark micro B cuda 0
build/cuda/DeReverbGpuBenchmark paced B cuda 2 1 0 6
```

The paced example uses two stereo instances for six seconds. The arguments
after the provider are instance count, stereo flag (0 for dual mono),
repeat index and duration. `scripts/run_gpu_benchmark.py --help` describes
the automated CUDA comparison and telemetry collection.
