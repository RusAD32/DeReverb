# DeReverb — CPU prototype

Speech dereverberation and denoising using **DPDFNet-2 and DPDFNet-8 48 kHz HR**. Builds a VST3
and standalone application. Both models are embedded; opening the plugin does not
download models or require Python. Only ONNX Runtime's CPU provider is enabled,
with one inference thread per session by default (experimental 2/4-thread
builds are supported). Runtime telemetry is disabled.

## Try the prototype

The verified build is **macOS 14+, Apple Silicon (arm64)**:

`build/macos-release-arm64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`

Use a mono or stereo speech track at your DAW's sample rate. Scan that bundle
with your host, or copy it to your user VST3 directory. The build does not install
or overwrite plugins automatically. The standalone application is alongside it
in `Standalone/DeReverb.app`.

- **Mode:** **Economy** uses DPDFNet-2 (the original prototype); **CPU** uses
  DPDFNet-8, about 2.8× the inference work here. Economy remains the default for
  existing sessions. Both are CPU-only and use the same latency. This is an
  A/B prototype; higher dereverb quality is not established by model size.
- **Strength:** 0% = delayed original, 100% = model output, with a smoothed mix.
- **Clean level:** level of the cleaned signal after Strength, −∞ to +12 dB;
  default **0 dB**.
- **Reverb level:** level of `aligned original − clean`, −∞ to +12 dB;
  default **−∞ (mute)**. This residual includes everything removed: reverb,
  noise, any suppressed voice, and conversion bandwidth differences above the
  model's Nyquist limit. It is not a separately estimated reverb stem.
- **Output:** smoothed gain, −24 to +12 dB. There is no limiter; leave headroom.
- **Sample rates:** standard rates from **8 to 384 kHz**, including 44.1, 48,
  88.2, 96, 176.4 and 192 kHz. The model always runs at its native 48 kHz;
  persistent r8brain streams convert into and out of that rate.
- **Latency:** **5,760 samples / 120 ms at 48 kHz**. Other rates add resampler
  buffering, reported exactly in host samples. Host bypass retains alignment.
  Offline rendering uses the same model and timing. Host tail reporting also
  includes deep-filter and resampler support; it is longer than latency (160 ms
  tail at 48 kHz, with the same 120 ms latency).
- **Stereo:** genuine stereo retains independent channel states. Exact
  dual-mono input uses one network while the channels share identical history,
  nearly halving inference work. On the first difference, model/transform state
  is forked before processing that hop; channels then remain independent until
  a reset. No downmixing is applied.
- **Digital silence:** after both inputs stay exactly zero for the full tail
  and output is zero, inference sleeps. It resumes at the first nonzero sample
  with a fresh model state. Quiet nonzero audio is never gated. The editor shows
  “Sleeping on digital silence.”
- **Original audio:** with Clean at 0 dB, 0% Strength preserves native-rate dry
  audio. Host bypass also preserves it, with delay compensation. A 48 kHz session bypasses r8brain entirely.
- Unsupported rates pass through unchanged at zero plugin latency and show a
  clear message. Accepted rates are integer Hz, multiples of 25, in the range
  above; this covers standard audio rates. The 16 kHz checkpoint is never used.

To listen to what is being removed, set **Clean level to −∞** and **Reverb level
to 0 dB**. Strength still determines how much is removed; at 0% it leaves no
delta. Both levels at 0 dB reconstruct the latency-aligned original (with Output
at 0 dB). Both at −∞ mute the output. The leftmost −60 dB control position is an
exact mute displayed as −∞; other positions are ordinary dB gains. All level
changes are smoothed. Existing presets retain their sound with Clean at 0 dB
and Reverb muted, and explicit host bypass ignores the stem levels.

Measured host latency: **160 ms at 44.1 kHz**, **120 ms at 48 kHz**, and
**150 ms at 88.2/96/192 kHz**. Lower rates can need more buffering (200 ms at
22.05 kHz, 320 ms at 11.025 kHz).

The **Inference budget** percentage is the measured inference time for all active channels,
divided by the 10 ms hop budget; it is not total system CPU use. Late or dropped
hops are shown in the editor. These counters accumulate over the prepared
instance, including earlier playback passes. REAPER's plugin callback CPU reading
may omit the background inference worker; use this budget measurement as well. If a deadline is missed, that hop uses the aligned
original at the model rate. Late results are discarded instead of being played
out of time. At non-native host rates, this fallback still passes through the
conversion path; 0% Strength and explicit bypass use the native original.

This is a joint denoiser/dereverberator. Strength controls the whole enhancement;
it cannot independently adjust noise reduction and dereverberation. Subjective
quality on your actual recordings remains to be evaluated.

## Build

Requires CMake 3.22+, Ninja, a C++20 compiler, Python 3.11+ for dependency fetching,
and JUCE 8.0.12. This workspace already provides JUCE at `../../JUCE-8.0.12`.
On a fresh clone, CMake downloads JUCE 8.0.12 automatically when a local source
tree has not been provided.

```sh
python3 scripts/fetch_dependencies.py
cmake --preset macos-release-arm64
cmake --build --preset macos-release-arm64 -j 6
ctest --preset macos-release-arm64
```

Override JUCE with `-DJUCE_PATH=/path/to/JUCE-8.0.12`, or the runtime with
`-DONNXRUNTIME_ROOT=/path/to/native/onnxruntime`. The fetch script supports macOS
arm64, Windows x64, and Linux x64; CMake presets for Windows/Linux are provided
but have **not been built or validated here**. There is no Intel/universal Mac
build in this prototype.

Pinned dependencies:

| Dependency | Version / revision |
|---|---|
| ONNX Runtime CPU | 1.31.0; platform archive SHA256 verified |
| DPDFNet model hub | `dd6818d00f50c836fed43a6243ebe49116de5964` |
| Economy model file | `onnx/dpdfnet2_48khz_hr.onnx` (10,493,337 bytes) |
| Economy model SHA256 | `7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b` |
| CPU model file | `onnx/dpdfnet8_48khz_hr.onnx` (14,857,107 bytes) |
| CPU model SHA256 | `7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631` |
| Upstream inference reference | `ceva-ip/DPDFNet@9bd9844a227bb6aa57e55588d8d0e961fcff1c46` |
| KissFFT | 131.1.0 / `8f47a67f595a6641c566087bf5277034be64f24d` |
| r8brain-free-src | 7.4 / `26f847bf05853fa9e69a90c088c51a2ee46f3c97`, matching PeakGuard |

macOS bundles include the runtime dylib and third-party license texts, use a
bundle-relative runtime path, and receive an ad-hoc signature for local testing.
This is not a notarized public release.

## CPU performance and threading

Version 0.5 avoids duplicate inference on REAPER's dual-mono speech tracks and
sleeps during drained digital-zero gaps. Clean/Reverb mixing uses one clean
signal and subtraction; it never adds a network pass. Active dual-mono renders
measured approximately 2× faster than independent L/R, with identical output.
See [performance.md](performance.md) for measurements and tradeoffs.

By default, each instance has one inference worker and each ONNX session uses
one thread; true stereo channels are processed sequentially. During VST3
prefetch/offline processing, the calling host thread drains inference instead.
Separate instances can run on different host cores. Experimental intra-operator
parallelism can use two or four threads per session. This can reduce per-instance
wall time while increasing CPU-seconds; with many instances, contention can
reverse the benefit. Thread pools stop spinning immediately when inference ends.

For a Linux build with two inference threads:

```sh
cmake --preset linux-release-x64 -DDEREVERB_INFERENCE_THREADS=2
cmake --build --preset linux-release-x64 -j 6
```

Use `1` to restore the default or `4` to test four threads. This is a build-time
setting; no models are reloaded from the realtime callback. Benchmark directly
on the target CPU, including five/eight concurrent instances:

```sh
.venv/bin/python scripts/benchmark_inference_threads.py speech.wav \
  --render build/linux-release-x64/DeReverbRender --instances 1 5 8
```

The benchmark overrides the thread count explicitly for each renderer run,
compares output, and records both wall time and total process CPU. It launches
separate processes; it does not reproduce REAPER scheduling or plugin memory.
The current development measurements are arm64 macOS, not CachyOS/13700KF.

## Validation and rendering

The CTest suite covers exact scheduler delay, mono/stereo, varying and empty
blocks, transport reset epochs, starvation/overflow and inference failure,
actual model selection, mode warmup/crossfade, silence, parameter persistence,
stop/start repeatability, unpaced VST3 prefetch/offline parity, unsupported rates, editor
rendering, and loading the built VST3 factory/controller/buses. Resampler tests
also verify exact impulse/PDC alignment, block partition invariance, channel
isolation, reset behavior, passband phase/gain, and rejection of frequencies
above the model's Nyquist limit.

For independent numerical comparison and a paced realtime smoke test:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements-validation.txt
.venv/bin/python scripts/validate_reference.py --model 2 --realtime
.venv/bin/python scripts/validate_reference.py --model 8 --realtime
.venv/bin/python scripts/validate_sample_rates.py --model 8 --realtime
```

This synthesizes a five-second stereo fixture, compares native output with a
separate NumPy/ONNX Runtime reference at block sizes 1, 257, and 1024, checks dry
alignment, and measures a worker-thread realtime render. Results and WAVs are
written to `validation-output/`. It verifies the implementation, **not speech
perceptual quality**. See [validation.md](validation.md) for the measured result.
The second script runs the actual model at 44.1/96/192 kHz, verifies native-rate
dry and half-strength mixes, compares different block sizes, and checks paced
44.1/96 kHz realtime rendering against offline output.

Render your own mono/stereo WAV at a supported rate (output retains the input
sample rate and is trimmed for plugin latency):

```sh
build/macos-release-arm64/DeReverbRender input.wav enhanced.wav
# Arguments: input output [block-size=257] [realtime=0] [strength=1] [model=2|8] [clean-gain=1] [reverb-gain=0] [force-independent=0] [threads=build-default]
```

## Architecture and future Quality/GPU mode

`EnhancementBackend` owns model execution, transforms and recurrent state. It
advertises its sample rate, hop size, intrinsic delay and scheduling allowance.
`StreamingEngine` owns host buffering, timeline tags, dry alignment, parameter
smoothing, clean/residual level mixing, and a bounded input/output queue. `PluginProcessor` owns host layout,
parameters, state serialization and UI.

`HostRateEngine` wraps `StreamingEngine` with two persistent linear-phase
r8brain converters per channel (3% transition band, 90 dB stopband, PFFFT double,
matching PeakGuard). Fixed internal quanta isolate converter packet sizes from
host block partitioning. Its FIFOs are preallocated and their availability
deficits are measured during preparation, not estimated from `getLatency()`
(which r8brain compensates internally). Conversion runs in bounded audio-side
chunks; neural inference remains on the existing worker.

The native-rate dry path has an equal integer delay. Rounding the combined
model/converter delay to whole conversion quanta avoids fractional host-sample
PDC. Delay includes the host-side reblocking interval. 48 kHz takes the original
direct path. Resets clear converter histories/FIFOs as well as invalidate model
state, so a seek does not replay audio from the previous position.

The CPU backend uses a 960-point Vorbis-window STFT with 480-sample hops and
metadata-initialized recurrent state. The model's four-hop spectrum delay plus
the analysis/synthesis convention gives 2,400 samples intrinsic delay. Another
3,360 samples provide worker scheduling allowance, for 5,760 samples total.
This is explicitly accounted for in the dry/wet path rather than inferred from
when the first nonzero output happens.

Realtime callbacks perform no inference, locks, model loading, or allocation.
The worker polls at 1 ms intervals. Offline and VST3 prefetch processing may wait for
inference and therefore renders correctly faster or slower than wall clock.
A generated project-local JUCE VST3 client maps both kOffline and kPrefetch to
synchronous draining: prefetch hosts can send callbacks faster than wall clock.
The supplied JUCE source tree is untouched.
Reset requests, stopped-to-running transitions and host sample-position discontinuities invalidate queued audio
using epoch tags; model reset runs on the worker.

`SelectableBackend` prepares both CPU sessions outside processing. Switching
runs the incoming model alongside the old one for a 300 ms warmup, then uses a
100 ms wet-to-wet crossfade. Rapid changes finish the current transition before
starting the next; a stream reset selects the current parameter immediately.
Both sessions stay resident even in Economy mode, and transient CPU cost during
switching is the sum of both models. No model is loaded in the audio callback.

A future Quality/GPU backend can implement the same hop contract, including its
own transform/context buffers. Backend replacement belongs in a suspended
prepare/reconfigure phase, with host latency renegotiation. The worker boundary
also allows asynchronous GPU completion without waiting in the audio callback.
There is deliberately no nonfunctional Quality/GPU selector in this prototype.
Long-context model adapters, GPU runtime distribution, and model-specific
license checks remain work for that mode. Host sample-rate conversion is already
separate from the model implementation and can wrap another backend. See
[model-evaluation.md](model-evaluation.md) for the larger CPU candidate and its
remaining context/latency work.

## Model target and next comparison

The [DPDFNet paper, §III-A](https://arxiv.org/html/2512.16420v1#S3.SS1), describes
training with early-reflection targets: preserving direct speech and early
reflections while suppressing late reverberation. The later 48 kHz HR checkpoint
cards do not separately document their exact training targets. Retained room
coloration is therefore consistent with the published objective, not proof that
all remaining reflections are an implementation defect. The next model research
should prioritize 48 kHz dry/direct-speech targets at similar or lower compute,
rather than merely increasing the number of DPDFNet blocks.

## Sources and licensing

- [DPDFNet code](https://github.com/ceva-ip/DPDFNet) and
  [official model weights](https://huggingface.co/Ceva-IP/DPDFNet): Apache-2.0.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime): MIT, with bundled
  third-party notices.
- [KissFFT](https://github.com/mborgerding/kissfft): BSD-3-Clause.
- [r8brain-free-src](https://github.com/avaneev/r8brain-free-src): MIT, with the
  PFFFT/FFTPACK notices included. Sample rate converter designed by Aleksey Vaneev
  of Voxengo.
- JUCE: AGPLv3 or a suitable commercial JUCE license, as supplied by JUCE 8.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model licensing and framework
licensing are separate; a free binary does not by itself settle JUCE obligations.
