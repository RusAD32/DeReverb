# DeReverb 0.9.0

CPU dereverberation VST3 with two embedded 48 kHz TCN models. New instances
select **Model A (Fast)**. Existing projects retain their saved model selection.

| Model | Inference hop | Hidden channels | CPU runtime |
| --- | ---: | ---: | --- |
| Model A (Fast) | 1024 samples | 288 | OpenVINO on Linux/Windows; ONNX Runtime on macOS |
| Model B (Quality) | 512 samples | 384 | OpenVINO on Linux/Windows; ONNX Runtime on macOS |

Both model files are included and hash-checked against
[Models/selected_models.json](Models/selected_models.json) during configuration.
[Models/plugin_models.json](Models/plugin_models.json) records the current model
mapping and latency settings. Older exports and research scripts are retained
for historical experiments; they are not the active model set.

No Python, model downloads or GPU are required during playback. PFFFT performs
4096-point model transforms; r8brain handles other supported host sample rates.
The weights retain the project's noncommercial training-data scope, including EARS.

## Controls

The 640 × 380 editor has Clean/Reverb level dials, independent Enable buttons,
a Model selector, Safe mode and optional diagnostic logging. Stem levels range
from exact mute to +6 dB; double-click restores unity. Clean starts enabled and
Reverb starts disabled. Both stems at unity reconstruct the aligned input.
Input and pre-fader stem peak meters remain available while the editor is open.

**Safe mode** keeps at least 256 ms of scheduling reserve for temporary inference
stalls. It is opt-in and saved per instance with the project. At 48 kHz and
normal maximum host blocks:

| Mode | Scheduling reserve | Reported total latency |
| --- | ---: | ---: |
| Normal | 42.67 ms | 5632 samples / 117.33 ms |
| Safe | 256 ms | 15872 samples / 330.67 ms |

Change Safe mode with playback stopped: the plugin briefly suspends processing
while rebuilding its buffers and notifying the host of the new latency. The
control is deliberately non-automatable. Larger host blocks or an explicit
`DEREVERB_SCHEDULING_MS` minimum can increase these values. Other sample rates
include conversion buffering. Safe mode cannot prevent whole-device underruns
or compensate indefinitely for sustained CPU overload.

Realtime inference uses a worker. Missing results fall back to aligned dry with
2 ms underrun/recovery transitions; the clean and removed stems remain
complementary. Offline and VST3 prefetch rendering process synchronously, waiting
for inference instead of relying on realtime worker deadlines.

After a missed update or dropped input, a **red indicator** appears for 2 seconds.
The message **Plugin cannot keep up / Possibly high CPU load** remains for
30 seconds after the latest failure, including after playback stops. It reports
this plugin's processing failures, not every possible host/device underrun.

**Debug log** writes JSONL timing, control, level and failure-counter events to
`Documents/DeReverbLogs`; **Show log** reveals the file. No audio samples are
recorded. Logging is off by default, with formatting and file writes on a separate
thread. `DEREVERB_DEBUG_LOG=1` enables it at startup. To summarize a tester's log:

```sh
python3 scripts/summarize_debug_log.py /path/to/log.jsonl
```

Exact dual-mono input shares one inference; divergent stereo forks the cached
state before independent processing. Digital-silence pausing is managed by the
backend. Quiet nonzero input remains processed. Host Strength, Output and Silence
parameters remain available, although they are not shown in the compact editor.

## Build

Use CMake 3.22+, Ninja and a C++20 compiler. Linux also needs the usual JUCE
system dependencies (ALSA, X11 extensions, fontconfig). From this repository:

```sh
python3 scripts/fetch_dependencies.py
python3 scripts/fetch_openvino.py  # Linux/Windows; not needed on macOS
cmake --preset linux-release-x64 -DDEREVERB_INFERENCE_THREADS=1
cmake --build --preset linux-release-x64 -j 4
ctest --preset linux-release-x64
```

The VST3 is under
`build/linux-release-x64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`.
Install the complete bundle, retaining runtime libraries and license files.
Reload the plugin or restart the host after replacing a build.

Presets also exist for Windows x64 and macOS arm64. See
[windows-build.md](windows-build.md) for the Linux-to-Windows toolchain and bundle
packaging. Current changes were checked on Linux and in Windows binaries under
Wine; that does not establish native Windows ASIO or current macOS validation.

Relevant checks include engine starvation/overflow handling, Safe mode buffering,
latency-aligned dry output, state migration, editor controls and VST3 lifecycle.
The focused Safe mode processor check is:

```sh
build/linux-release-x64/DeReverbProcessorTests --safe-mode-only
```

The checked-in CMake version remains 0.9.0. Training data, checkpoints, local
listening renders and binary build archives are not required to build the plugin.
See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [Licenses](Licenses).

## Optional GPU inference

GPU inference is available as a per-instance manual opt-in when a compatible
runtime and device are present. See [GPU acceleration](gpu-acceleration.md) for
build requirements, switching behavior, provider coverage and measured limits.
CPU remains the default. The optional NVIDIA TensorRT build uses fused inference
and per-stream CUDA graph replay: on the RTX 3060, eight Model B dual-mono
instances used about 12–14% of one CPU core versus 117–118% with OpenVINO CPU.
Ordinary CUDA and CoreML remain slower than CPU for these models. See the guide
for reproducible measurements, optional runtime dependencies and platform limits.


The `windows-nvidia-release-x64` preset enables the TensorRT/CUDA path; optional
vendor DLL directories can be bundled with `DEREVERB_NVIDIA_RUNTIME_DIRS`.
The `macos-gpu-release-arm64` preset enables CoreML-compatible model exports,
reducing partitioning from 100 to 2, persistent conversion caching and private
prediction sessions for concurrent streams. CPU remains faster for these small
models on the tested Mac. See the GPU guide for setup and measured limits.
