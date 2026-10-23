# Prototype 0.2.0 validation — 2026-10-23

Verified on this macOS arm64 development machine, using the Release build,
ONNX Runtime CPU 1.31.0, DPDFNet-2 48 kHz HR and r8brain 7.4/PFFFT double.

## Automated checks

`ctest --preset macos-release-arm64`: **4/4 test suites passed**.

1. Scheduler: mono/stereo, arbitrary and empty host blocks, exact fixed-delay
   identity, reset epochs, stalled worker, queue overflow, deliberate inference
   failure and NaN input.
2. Resampling: identity-backend impulse peaks agree exactly with host PDC;
   mono/stereo isolation, output independent of block partitioning (including
   1-sample and 4,097-sample calls), resets with partial buffers, native original
   at 0% Strength, passband phase/gain and anti-aliasing. Covered 18 rates from
   8 to 384 kHz, including 44,125 Hz as a nonstandard rational-ratio case.
3. Processor: actual model load at 44.1/48/96/192 kHz; host-rate latency and tail
   reporting, silence, reset/bypass, parameter persistence, invalid-rate
   passthrough, channel layout negotiation, editor creation and rendering.
4. VST3 binary: dynamic bundle loading, factory/controller metadata, exposed
   Strength/Output controls, mono/stereo buses, rejection of mismatched buses,
   rate changes and activation at 44.1/48/96/192 kHz, with latency/tail reporting.

The editor is rendered to `build/macos-release-arm64/DeReverb-editor.png` and
was visually inspected.
Package staging verifies the ad-hoc code signature and loads a relocated copy
of the bundle to check its bundled runtime path.

## Latency and resampler checks

The resampler uses the same library revision and 3% transition band / 90 dB
stopband / linear-phase / double-precision PFFFT profile as PeakGuard.

| Host rate | Reported samples | Total latency |
|---|---:|---:|
| 11,025 Hz | 3,528 | 320 ms |
| 22,050 Hz | 4,410 | 200 ms |
| 44,100 Hz | 7,056 | 160 ms |
| 48,000 Hz | 5,760 | 120 ms; converters bypassed |
| 88,200 Hz | 13,230 | 150 ms |
| 96,000 Hz | 14,400 | 150 ms |
| 192,000 Hz | 28,800 | 150 ms |

At a 96 kHz host rate, a 1 kHz sine through the round-trip resampler and an
identity backend differed from the correctly delayed original by **7.16 × 10⁻⁸
RMS**. A 36 kHz tone (above the model's Nyquist limit) left **2.12 × 10⁻¹³ RMS**
in the wet path. These are particular test tones, not a general stopband bound.

## Actual model at non-native sample rates

`scripts/validate_sample_rates.py --realtime` processes a five-second stereo
synthetic fixture with the actual DPDFNet model. For 96/192 kHz, an additional
36 kHz component checks that the original dry path retains native high-frequency
content. 24-bit output WAV quantization is included in errors below.

| Host rate | Block-size output difference | Dry max error | 50% mix max error | Offline render |
|---|---:|---:|---:|---:|
| 44.1 kHz | exactly zero | 1.19 × 10⁻⁷ | 5.96 × 10⁻⁸ | 1.25 s |
| 96 kHz | exactly zero | 1.19 × 10⁻⁷ | 5.96 × 10⁻⁸ | 1.20 s |
| 192 kHz | exactly zero | 1.19 × 10⁻⁷ | 5.96 × 10⁻⁸ | 1.25 s |

257- and 4,097-sample host blocks produced identical output. The dry path matched
the native input after latency compensation; the half-strength output matched
the arithmetic blend of aligned wet and native dry output.

Paced stereo realtime tests:

| Host rate | Wall time including flush | Maximum inference hop | Late / dropped hops |
|---|---:|---:|---:|
| 44.1 kHz | 5.160 s | 6.33 ms | 0 / 0 |
| 96 kHz | 5.150 s | 6.73 ms | 0 / 0 |

Both paced outputs were **identical to offline output**. The model hop budget
is 10 ms. Inference load was approximately 47–49% of that budget at the end of
the paced runs, versus 23–26% in offline runs. This metric excludes the audio-side
resampler work and is not total system CPU usage. Results depend on scheduling
and hardware; these short smoke tests do not establish many-instance capacity.

Detailed results: `validation-output/resampling/report.json`.

## Independent 48 kHz reference

`scripts/validate_reference.py` compares the native C++ model path with a separate
NumPy FFT/overlap-add + ONNX Runtime implementation, including recurrent-state
initialization and signal-delay accounting. The direct 48 kHz path still agrees
within **1.28 × 10⁻⁷ peak / 6.80 × 10⁻⁸ RMS** for block sizes 1, 257 and 1,024.
Five seconds of stereo audio rendered in **1.17–1.18 s**, with zero late/dropped
hops. The 0% Strength render also matched the delayed original within 2 × 10⁻⁷.

Detailed results: `validation-output/reference-report.json`.

## Limits

- Synthetic fixtures establish implementation correctness, not subjective
  dereverberation quality on real speech. No DAW listening test was performed.
- Full pluginval/Steinberg validator sweeps have not been run.
- Windows, Linux, Intel/universal Mac and GPU builds remain untested.
- Stereo uses independent enhancement and may affect spatial consistency.
- The wet path is limited to the 48 kHz model's bandwidth; 0% Strength and host
  bypass preserve the native-rate dry audio.
- Missed model deadlines substitute aligned dry audio at the model rate, which
  still passes through the resamplers. The editor reports such events.
- Denoising and dereverberation share the Strength control.
