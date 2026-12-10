# DeReverb 0.9.0

CPU dereverberation VST3 with three embedded 48 kHz models. New instances
select **Model B - Quality**. Existing projects retain their saved model selection.

| Slot | Checkpoint | Added neural lookahead |
| --- | --- | ---: |
| Model A - Fast | Compact MCRSN 110k | 0 samples |
| Model B - Quality | Wide MCRSN 120k | 4096 samples |
| Model C - Quality (alt) | Paired-room TCN, local-loss arm at 5000 updates | 0 samples |

All three models use 512-sample hops. Models A and B use FP32. Model C uses
INT8 in the residual blocks' output projections and FP32 elsewhere.
Linux and Windows use OpenVINO on the CPU. macOS uses ONNX Runtime on the CPU.
The model files are hash-checked against
[Models/selected_models.json](Models/selected_models.json) during configuration.
[Models/plugin_models.json](Models/plugin_models.json) records the current model
mapping and latency settings. Older exports and research scripts are retained
for historical experiments; they are not the active model set.

No Python, model downloads or GPU are required during playback. PFFFT performs
3072-point MCRSN and 4096-point TCN transforms. r8brain handles other supported host sample rates.
The weights retain the project's noncommercial training-data scope, including EARS.

## Controls

The 640 × 380 editor has Clean/Reverb level dials, independent Enable buttons,
a Model selector and Advanced settings. Stem levels range
from exact mute to +6 dB; double-click restores unity. Clean starts enabled and
Reverb starts disabled. Both stems at unity reconstruct the aligned input.
Input and pre-fader stem peak meters remain available while the editor is open.

**Advanced settings** opens the processing controls, including **GPU acceleration**
when supported. Inference runs on the audio thread by default. Enable **Async mode**
to use a worker. **Safe mode** adds a reserve for temporary inference stalls
in worker mode. Sync and Safe mode are saved per instance.

| Mode at 48 kHz | Model A or C | Model B |
| --- | ---: | ---: |
| Sync | 4096 samples | 8192 samples |
| Async | 5632 samples | 9728 samples |
| Async with Safe mode | 15872 samples | 19968 samples |

Select models and change these settings with playback stopped. Model selection
rebuilds the processing engine and updates host delay compensation. The model
selector is a per-instance setting.
Larger host blocks or a `DEREVERB_SCHEDULING_MS` override can increase the Async
figures. Other sample rates include conversion buffering. In Async mode, late
results fall back to aligned dry with a short crossfade. Offline and VST3
prefetch rendering wait for inference in either mode.

After a missed update or dropped input, a **red indicator** appears for 2 seconds.
The message **Plugin cannot keep up / Possibly high CPU load** remains for
30 seconds after the latest failure, including after playback stops. It reports
this plugin's processing failures, not every possible host/device underrun.

In **Advanced settings**, **Debug log** writes JSONL timing, control, level and failure-counter events to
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
CPU is the default. On Linux, Models A and B use ONNX Runtime CUDA graph
replay with blocking waits and independent playback sessions. Model C uses
ordinary CUDA. On an RTX 3060 with training active, one async dual-mono
instance at 48 kHz and 256-sample callbacks used about 2.7% of one CPU core
for A and 6.0% for B, compared with 5.6% and 11.5% using OpenVINO.
Model C used less CPU with OpenVINO. On the tested Apple Silicon Mac, CPU
inference used less CPU time than Core ML for all three models.

Use the native model graphs for this model set. Configure with
`DEREVERB_GPU_MODEL_FOLDING=OFF` and `DEREVERB_COREML_MODELS=OFF`.
Set `DEREVERB_GPU_GRAPHS=0` before starting the host to compare eager CUDA.
