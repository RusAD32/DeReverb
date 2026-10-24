# DeReverb 0.7 — optimized CPU prototype

CPU-only VST3 and standalone prototype using unchanged
**UVR-De-Reverb-aufr33-jarredou** weights (14.64M parameters), native **44.1 kHz**.
The model and waveform transforms are embedded as ONNX; the plugin needs no
Python, downloads, or GPU. r8brain converts other host rates, including 48 kHz.

Version 0.7 runs the neural network on **OpenVINO CPU in FP32**, with the
analysis/filterbank graphs on ONNX Runtime. Model weights, both context modes,
strength/stem controls and PDC are unchanged. No quantization or retraining is
used. Primitive caches are warmed during preparation, before audio deadlines.
This reduces measured playback CPU on the development Mac by roughly half;
it does not yet establish a fourfold reduction or an Intel/REAPER measurement.

## Audio comparison

The two modes use one 160-frame network window and emit 32 frames per call:

| Mode | Past | Output | Future |
|---|---:|---:|---:|
| 112+32+16 | 1,463 ms | 418 ms | 209 ms |
| 64+32+64 | 836 ms | 418 ms | 836 ms |

One frame advances 576 samples at 44.1 kHz (13.061 ms). Analysis windows and
filter support overlap these frame positions. The first mode deliberately uses
predictions near the model's right edge, beyond the author's usual central
crop; its quality is experimental. Neither mode is retrained.

**Both modes share PDC:** 73,728 samples / **1,671.84 ms at 44.1 kHz**, with
**82,560 samples / 1,720 ms at 48 kHz**, including r8brain buffering. This build compares sound with
aligned timing; it does not yet demonstrate the lower possible latency of the
16-future-frame mode. Mode changes select a different crop of the same network
and blend the waveform boundary over one frame. There is no second network pass
for switching or for the reverb output.

- **Strength:** delayed original to cleaned audio, 0–100%.
- **Clean level:** cleaned signal after Strength; default 0 dB.
- **Reverb level:** aligned original minus cleaned signal; default mute. Set
  Clean to mute and Reverb to 0 dB to hear what is removed. Both at 0 dB
  reconstruct the original. The −60 dB endpoint is exact mute.
- **Output:** smoothed overall gain; no limiter.
- Mono and exact dual-mono use one inference. True stereo runs independent L/R
  inference, rather than the model's joint stereo path, and costs roughly twice
  as much. Independent stereo may need a four-thread build or offline processing
  on this Mac; the default targets mono/dual-mono dialogue. Digital-zero gaps sleep after the reported tail drains; quiet audio
  is never gated.
- Transport changes reset histories. Realtime inference runs on a worker;
  offline and VST3 prefetch processing drain synchronously. A missed inference
  deadline falls back to aligned original audio and increments the editor's
  Late hops counter. Check it when comparing sound.

**Use fresh instances for comparison.** This prototype retains the previous
plugin ID but replaces the Economy/CPU mode meanings. Existing DPDF sessions
will therefore change sound if loaded with this build. Keep the 0.5 binary for
old projects; the build does not install or overwrite plugins automatically.

## Build and try

Locally verified platform: macOS 14+, Apple Silicon. The VST3 is at
`build/macos-release-arm64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`.
The matching standalone is in `Standalone/DeReverb.app`. The macOS package is
ad-hoc signed for local testing, and is not notarized.

Requires CMake 3.22+, Ninja, C++20 and Python for build preparation. JUCE 8.0.12
is fetched if no local checkout is available. On a fresh clone:

```sh
python3 scripts/fetch_dependencies.py
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements-uvr-export.txt
.venv/bin/python scripts/export_uvr_model.py
.venv/bin/python scripts/split_uvr_model.py
.venv/bin/python scripts/fetch_openvino.py --installed
cmake --preset linux-release-x64 -DDEREVERB_UVR_THREADS=2
cmake --build --preset linux-release-x64 -j 6
ctest --preset linux-release-x64
```

Use `macos-release-arm64` on this Mac. Linux and Windows presets exist, but
this version has not been built or tested on those platforms here. Linux also
needs the usual JUCE development libraries (ALSA, X11 extensions, fontconfig).
Model and runtime downloads are pinned; the exporter verifies the checkpoint
SHA256 and checks both crops against PyTorch. No training takes place.

UVR uses **two OpenVINO inference threads per channel session by default**,
with one thread for each inexpensive ONNX Runtime DSP session. Set
`-DDEREVERB_UVR_THREADS=1`, `2`, or `4` when configuring to compare your CPU.
ONNX Runtime spinning is disabled. OpenVINO uses one stream and CPU pinning
is disabled, so separate instances can share cores. More threads can reduce
wall time while increasing total CPU work; five to eight concurrent instances
still need target-machine scheduling tests. The editor's inference
budget measures hop wall time, rather than total system CPU use.

On the M3 Pro, the previous four-thread ONNX graph used about 0.96 CPU seconds
per inference call. The new two-thread split pipeline uses about 0.51 CPU
seconds, with approximately 0.26 seconds of wall time per 0.418 seconds of
output. A one-thread OpenVINO call takes about 0.49 seconds on this Mac and
cannot sustain realtime. This remains substantially heavier than DPDFNet. See
[performance.md](performance.md) and [validation.md](validation.md).

```sh
# Model selector is the past-frame count, 112 or 64.
build/macos-release-arm64/DeReverbRender input.wav clean112.wav 257 0 1 112
build/macos-release-arm64/DeReverbRender input.wav clean64.wav 257 0 1 64
.venv/bin/python scripts/validate_uvr.py
```

Renderer arguments: input, output, block size, realtime (0/1), strength,
model (112/64; legacy 2/8 also available), clean gain, reverb gain,
force independent stereo (0/1), inference threads (0 = configured default).
Output is trimmed for PDC and retains the input sample rate.

To compare the original FP32 ONNX implementation with the same source, configure
with `-DDEREVERB_UVR_OPENVINO=OFF -DDEREVERB_UVR_THREADS=4`. That build needs
only the original waveform graph and does not link or package OpenVINO.

For a target-machine runtime/thread probe:

```sh
.venv/bin/python scripts/benchmark_uvr_runtime.py
.venv/bin/python scripts/benchmark_inference_threads.py speech.wav --model 112 --threads 2 4 --instances 1 5 8
```

The first compares the original graph with the split FP32 pipeline numerically
and measures both wall and total process CPU time. The second runs concurrent
offline renderers, including initialization separately; it is not a REAPER
realtime-capacity guarantee.

The old DPDFNet plugin can still be built with `-DDEREVERB_UVR_PROTOTYPE=OFF`.
Its thread setting remains `DEREVERB_INFERENCE_THREADS` (default 1).

## Implementation and licensing

The exported waveform graph includes the original four-band spectral frontend, fixed
Kaiser polyphase internal conversion, unchanged UVR network and inverse
filterbank. It normalizes each 160-frame window independently. The native
backend retains raw audio context, crops the requested output and joins adjacent
waveforms with a 576-sample overlap. These are streaming adaptations, rather
than exact replicas of UVR's whole-file normalization and spectrogram stitching.
Do not infer speech quality from numerical implementation tests.

`EnhancementBackend` retains model rate, hop and latency contracts. The existing
worker boundary and host resampler remain suitable for a future Quality/GPU
backend; this build enables only ONNX Runtime CPU execution. Model provenance
and graph hashes are in `Models/uvr_dereverb_manifest.json` and
`Models/uvr_pipeline_manifest.json`. `split_uvr_model.py` partitions the original
ONNX graph; it does not change neural weights. OpenVINO's FFT-convolution
execution was inefficient on this ARM machine, which is why DSP stays on ORT.

Credit to **UVR and its developers, aufr33 and jarredou** for the model, and
**tsurumeso** for the original VR Architecture. The upstream README declares
MIT code and MIT third-party model use with credit; the declaration is preserved
in `Licenses/UVR-upstream-README.md`. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for UVR, OpenVINO/oneTBB, ONNX Runtime, r8brain, KissFFT, retained DPDF assets, and JUCE's separate
AGPLv3/commercial terms.
