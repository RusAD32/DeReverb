# Optimized FP32 prototype 0.7 validation — 2026-10-24

**All four CTest suites pass** on M3 Pro / arm64 macOS: Engine, Resampling,
Processor and VST3Factory. The actual processor tests cover both context modes
at 44.1/48 kHz, equal PDC, block partitioning, reset/replay, state fork through
a mode change, digital-zero sleep/wake, stem reconstruction, parameter recall,
editor creation, other supported host rates, unsupported-rate bypass, and
packaged VST3 unpaced prefetch/offline parity. Inference tests need CPU JIT
permissions; the development execution sandbox blocks OpenVINO's code generator.

The unchanged full waveform graph is partitioned into analysis, mask and
synthesis. Every neural initializer in the mask partition was verified byte
for byte against the original ONNX graph. Only the mask graph uses OpenVINO
CPU FP32; the DSP partitions use ONNX Runtime. Both crops match the original
full graph within 8e-8 peak amplitude in a separate runtime probe.

The existing independent NumPy FFT / SciPy polyphase reconstruction passes
against the new native renderer, with peak errors below 1.9e-7 including
24-bit output quantization. 257/4097-sample host blocks, clean-plus-residual
reconstruction, and paced 48 kHz realtime vs offline checks pass for both modes.
Both paced renders have **zero late and dropped hops**. Their maximum measured
worker packet times were 336.4 ms and 325.8 ms, within the roughly 366 ms budget.
These are synthetic-fixture implementation checks, not new subjective speech
quality ratings.

PDC and tail are unchanged: 73,728 samples at 44.1 kHz; 82,560 samples / 1,720 ms
at 48 kHz, with a 191,800-sample reported tail at 48 kHz. CPU savings do not
remove the model's context/lookahead requirements. The default neural thread
count is now two. Independent true stereo costs two network calls and may
need four threads or offline processing on this development machine.

The new three-second 48 kHz render uses 4.617 process CPU seconds versus 8.589
for the saved 0.6 executable, with identical input and PDC flush. The outputs
differ by one 24-bit LSB at most. See performance.md for the concurrent-load
limits and the distinction between wall time and total CPU work.

Reports are in `validation/uvr-0.7-macos-arm64.json`,
`validation/uvr-comparison-0.7-macos-arm64.json`,
`validation/uvr-runtime-0.7-macos-arm64.json`, and
`validation/uvr-concurrency-0.7-macos-arm64.json`. Windows and Linux/13700KF
execution remain unverified here.

Earlier validation below describes historical versions.

---

# UVR comparison 0.6 validation — 2026-10-23

Platform: M3 Pro, arm64 macOS. Float32 ONNX Runtime CPU, four inference threads.
Both requested modes use unchanged UVR-De-Reverb-aufr33-jarredou weights.

**All four CTest suites pass.** Both 48 kHz paced realtime mode tests have
zero late/dropped hops and match offline audio within numerical tolerance.
Their maximum measured worker packet times were 299.4 and 298.6 ms, below the
approximately 366 ms available for a network call. Full reference results are
preserved in `validation/uvr-0.6-macos-arm64.json`.

The CTest suites cover scheduler behavior, host conversion, the actual UVR
processor and packaged VST3 loading/prefetch. UVR processor cases include
44.1/48 kHz, non-silent and distinct mode output, equal mode PDC, varying host
blocks, reset/replay, independent-channel state fork during a mode change,
clean-plus-residual reconstruction, digital-zero sleep and nonzero wake,
parameter recall and editor instantiation. VST3 tests process beyond PDC so
an all-silent result cannot pass the prefetch/offline comparison.

`scripts/validate_uvr.py` independently computes centered Hann FFT analysis
with NumPy, uses SciPy's polyphase conversion and the author's filter masks,
and reconstructs the waveform with NumPy IFFT and overlap-add. Only the neural
mask network is shared. It compares this reference with both the ONNX waveform
graph and the native renderer, including consecutive-window joins and startup.
It also compares 257/4097-sample blocks, runs paced realtime at 48 kHz, checks
zero late/dropped hops and verifies the stem sum against the native-rate input.
The fixture is synthetic; these checks establish implementation correctness,
not perceptual speech dereverberation quality.

Measured PDC is 73,728 samples at 44.1 kHz (1,671.84 ms) and 82,560 samples at
48 kHz (1,720 ms), equal for both modes. At 48 kHz the reported tail is
191,800 samples (3.996 s). It includes output delay plus context/filter drain.
A 4-frame scheduler packet makes the raw input window available early enough
for the worker while cached 32-frame predictions avoid additional inference.

The exported graph also matches its PyTorch waveform wrapper for both crops
within 2.2e-7 peak amplitude. Independent FFT-based waveform/native comparison
has measured errors below 2e-7, including 24-bit output quantization.
Detailed reproducible results are written to
`validation-output/uvr/validation.json`. Linux and Windows builds and the user's
13700KF/REAPER session remain untested here. Five/eight instances and sustained
independent true-stereo realtime capacity have not been established.

Earlier DPDF validation below is historical and does not describe 0.6 latency,
model selection or thread defaults.

---

# Prototype 0.5.0 validation — 2026-10-23

**4/4 CTest suites pass** on arm64 macOS with the default one-thread ONNX
configuration. Linux/13700KF execution remains to be measured on the user's
machine. Model weights, sample-rate support and PDC latency are unchanged.

New checks and measurements:

- Exact dual-mono skipping: a stateful scheduler fixture verifies one network
  call instead of two, correct pre-hop state copying on stereo divergence,
  no relinking when inputs rejoin, and reset behavior.
- Actual DPDFNet-2/-8 fork tests require exact float output equality to an
  independently evolving reference, including a fork during a mode crossfade.
- Both models at 44.1/48 kHz match the fully independent stereo path exactly in
  24-bit WAV comparisons for identical, different and split/rejoined channels.
  Active dual-mono measured 1.89–2.06× faster; different stereo keeps roughly
  the old cost. See `scripts/validate_dual_mono.py`.
- Digital silence: sleep/wake tests at 44.1/48 kHz reconstruct every input sample
  at the reported PDC, wake on 1e-12 input, and produce equivalent wet output at
  257/4097-sample blocks. Sleep waits for the full tail and zero output; state is
  freshly initialized when nonzero input resumes.
- Five seconds of digital zeros through the actual loaded VST3 in prefetch:
  total process CPU 1.226 CPU-seconds in 0.4 versus 0.0493 in 0.5. Paced realtime
  process CPU fell from 2.255 to 0.188 CPU-seconds. Both versions' zero outputs
  match offline output. These short local tests include host fixture generation,
  tail drain and worker overhead, and do not predict REAPER's exact percentages.
- Tail reports now include model/filter support rather than latency alone.
  Both actual models at 44.1/48/96 kHz finish their measured 24-bit output tails
  within the reported bounds. At 48 kHz the new tail is 160 ms, PDC still 120 ms.
- 1/2/4-thread renderer tests compare single and 5/8 concurrent process runs.
  Peak output difference across thread counts was <=1.20e-7. More threads helped
  a single local instance's wall time but worsened multi-instance contention;
  defaults remain unchanged. This does not establish the best setting on Intel.

Detailed results and commands: [performance.md](performance.md). Raw reports are
in `validation-output/dual-mono/`, `tail/`, `thread-benchmark/` and
`silence-cpu-comparison.json`. The editor status now identifies digital-silence
sleep. Package staging verifies the relocated VST3 and ad-hoc signature.

Silence suspension changes how the next independent clip is initialized; unlike
active dual-mono deduplication, it is not claimed to be numerically identical to
continuously evolving the model through an arbitrarily long silent gap. No DAW
listening evaluation was performed on the development machine.

---

# Previous 0.4.0 validation — 2026-10-23

Added Clean level and Reverb level controls (−∞ to +12 dB). Reverb is the
latency-aligned native original minus the cleaned signal after Strength.
Default levels preserve previous output: Clean 0 dB, Reverb muted. Both models
and all existing host latency values are unchanged.

All four CTest suites pass. New checks cover:

- Clean plus delta reconstructs the native input at 44.1/48/96 kHz, in stereo,
  at Strength 37% and 100%, within 1e-7 peak error. Tested using a known delayed
  attenuation backend; the 44.1/48 kHz processor checks also use DPDFNet.
- Both stems at unity reconstruct the original within 1e-7; both muted produce
  exact silence after level smoothing. Delta output is block-size invariant.
- Host bypass preserves the aligned native original with non-default stem
  levels. Defaults retain the previous model outputs in both model-selection
  comparison tests.
- Both level parameters persist through state recall. Presets lacking the new
  parameters restore Clean 0 dB/Reverb mute even in an instance previously set
  to delta monitoring; legacy states lacking Mode select Economy.
- The loaded VST3 controller exposes both new parameters. Existing scheduling,
  prefetch/offline parity and transport repeatability regressions pass.
- The enlarged editor was rendered and visually inspected. Package staging
  verifies the signature and loads the relocated VST3 bundle.

The residual includes all removed content, including suppressed voice/noise;
it is useful for diagnosis but is not a ground-truth reverb estimate. Stem
mixing adds no inference pass or latency.

---

# Previous 0.3.0 validation — 2026-10-23

Release build on macOS arm64, ORT CPU 1.31.0. **4/4 CTest suites passed**.
DPDFNet-2 is now selectable as Economy; DPDFNet-8 is the CPU comparison mode.
Both use the existing native 48 kHz path and r8brain at other host rates.

## Playback regressions

- A repeat-render regression failed on the old stop/start logic: peak error
  0.0028351 at 48 kHz after a stopped callback and replay at the same position.
  Resetting the engine at the stopped-to-running transition fixes the test.
  Repeat output is now identical within 1e-7 at 48 and 44.1 kHz for both models.
  Each selected processor model is also compared to an independent instance
  of that same backend to catch ignored mode selection.
- The loaded VST3 is exercised with unpaced 257-sample callbacks at 48 kHz.
  With audio buses activated, the staged 0.2 bundle diverges between kPrefetch
  and kOffline (peak error 0.397755 in the final synthetic fixture); the new
  bundle produces identical output. This establishes the prefetch defect in
  the test host, not that every REAPER playback-start counter has this cause.
  The fixture is rejected heavily by the denoiser; the test requires nonzero
  output and initial silent padding to reject empty/no-op comparisons.
- Mode switching uses a 300 ms incoming-model warmup and 100 ms crossfade.
  A delayed/gain test backend verifies no startup-silence gap, bounded
  sample-to-sample change, switches in both directions and reset selection.
- Mode parameter state round-trips. Factory/controller/bus and host latency
  checks continue to pass. The editor snapshot was visually inspected.

## Model and realtime checks

Independent NumPy FFT/overlap-add + ORT reference, synthetic five-second stereo
fixture; block sizes 1, 257 and 1,024. Errors include 24-bit WAV quantization:

| Model | Peak error | RMS error | Native offline render | Paced late/dropped |
|---|---:|---:|---:|---:|
| Economy / DPDFNet-2 | 1.28e-7 | 6.80e-8 | 1.18–1.20 s | 0 / 0 |
| CPU / DPDFNet-8 | 1.19e-7 | 6.80e-8 | 3.21–3.26 s | 0 / 0 |

The CPU model's paced stereo render took 5.121 s including latency flush;
maximum measured stereo inference hop was 8.29 ms, within the 10 ms hop budget.
Short tests do not establish long-run or many-instance capacity. Mode changes
briefly run both models, so allow additional CPU headroom during transitions.
Inference-budget readings are worker processing time divided by the hop budget,
not total system CPU or the host's audio-callback CPU reading.

DPDFNet-8 also passes actual-model 44.1/96/192 kHz tests: block sizes 257 and
4,097 give identical output, native dry max error <1.20e-7, 50% mix max error
<5.97e-8. Paced 44.1/96 kHz outputs equal their offline outputs with zero late
or dropped hops; maximum inference hops were 6.82/6.83 ms in those runs.
Latency remains 160/120/150/150 ms at 44.1/48/96/192 kHz in both modes.

Reports: `validation-output/model{2,8}/reference-report.json` and
`validation-output/model8/resampling/report.json`.

**These fixtures verify implementation and scheduling, not perceptual speech
quality.** No improvement in dereverb or consonant preservation is claimed from
these tests. No actual REAPER listening session was performed on this machine.
The much larger MossFormer2 CPU feasibility measurements and context limitations
are documented in [model-evaluation.md](model-evaluation.md). GPU, Windows and
Linux builds remain unverified.

---

# Previous 0.2.0 validation — 2026-10-23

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

## 0.2 → 0.4 CPU-meter investigation

The user reported REAPER 48 kHz usage increasing from around 0.01% in 0.2 to
1.7–2% Economy / 2.5–3% CPU in 0.4. The original REAPER measurements came from
another PC. A controlled local comparison loads each preserved packaged VST3
in a small host, defaults to Economy, activates stereo buses, and renders five
seconds at 48 kHz in 257-sample callbacks. Setup/model-loading time is excluded.
Realtime calls are wall-clock paced; prefetch/offline calls are unpaced.

| Packaged version | Paced realtime total process CPU | Unpaced prefetch callback wall time | Prefetch peak difference vs offline |
|---|---:|---:|---:|
| 0.2.0 | 2.286 CPU-seconds | 0.00140 s | 0.402281 |
| 0.3.0 | 2.274 CPU-seconds | 1.112 s | 0 |
| 0.4.0 | 2.252 CPU-seconds | 1.140 s | 0 |

All three paced realtime outputs matched their own offline outputs exactly.
Offline callback wall times were 1.181/1.100/1.145 seconds respectively.
`std::clock()` measures total process CPU across threads, including the test
host's signal generation and worker shutdown; callback wall time covers only
`IAudioProcessor::process`. These are single short local runs, not precise
microbenchmarks or direct predictions of REAPER's percentages.

The measurements show no large increase in Economy inference cost between
0.2 and 0.4 under paced realtime load. The callback accounting changes radically
for prefetch: stock JUCE in 0.2 classifies it as realtime, so the callback queues
work and can outrun the worker, returning dry fallback. Starting in 0.3, prefetch
synchronously drains inference. Its correct processing now contributes directly
to callback-based CPU meters. The 0.4 stem controls do not add model passes.
This explains the observed kind of meter jump; confirming the exact percentage
on the user's PC would require measuring the same host/runtime there.

To reproduce using any preserved package (the profiling path deliberately
accepts older versions without the newer parameters):

```sh
build/macos-release-arm64/DeReverbVST3FactoryTests \
  build/package/DeReverb-0.4.0-macos-arm64-prototype/DeReverb.vst3/Contents/MacOS/DeReverb \
  --profile
```

Profile mode prints comparisons rather than failing on an old build's
prefetch mismatch. Normal invocation still runs the full factory/parameter and
prefetch parity assertions. Raw local comparison:
`validation-output/version-cpu-comparison.json`.
