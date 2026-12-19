# DeReverb validation, 18 December 2026

Linux x86-64 Release, JUCE 8.0.12, MCRNet-Inference `24074d1`. The tests
loaded the build tree bundle. The [build instructions](../../docs/developer-guide.md#plug-in-validation)
describe how to register the external tools. A clean preferences directory and
Xvfb isolated the runs from local DAW settings.

## Host contract

The initial Steinberg run reported 536 passes and one failure. The controller
advertised a single program with an empty name. The new factory regression
test reproduced the issue on the old binary by querying `IUnitInfo`. The
program now reports `Default` at the original index. Pluginval passed on the
old build as well, so keep both validators in release checks.

| Final check | Result |
|---|---|
| Linux Release CTest, including the two external tools | 12 / 12 passed |
| Steinberg VST3 SDK validator, extensive mode | 537 passed, 0 failed |
| Tracktion pluginval 1.0.4, strictness 10, seed 1234 | Passed |
| Windows x64 cross-build | VST3 and standalone linked |
| Windows VST3 factory contract under Wine | Passed |

Steinberg ran as a separate CTest test. The optional validator inside
pluginval was skipped to avoid duplicating that check.

## Behavior checks

- Recalled projects from unversioned layouts through model set version 5,
  including missing fields, invalid chunks and legacy Auto Learn behavior.
- Checked rate changes and seeks, variable callbacks, latency compensation,
  spectral-only debug latency, silence and reset behavior.
- Exercised the four selected ONNX files in both CPU runtimes, the live
  processor's 24 model, filter and Auto Learn combinations, and editor controls
  including history pause and resume and opposite-polarity stereo spectra.
- Compared 5.12 seconds of stereo audio before and after the refactor at
  48 kHz, 1,024 samples per block and three CPU inference threads. All eight
  floating-point renders matched byte for byte. The measured delays were
  unchanged at 4,096 samples for Fast, 8,192 for each Quality model and
  84,992 for Maximum. This check covers one input and configuration.
- Ran `DeReverbGpuTests --correctness --cuda` on a CUDA device. The largest
  relative RMS error against CPU across the four models was 1.16 × 10⁻⁶.
  Independent streams, snapshot recovery, reset and CPU return passed.

## Coverage

A separate instrumented GCC build using the pinned library passed all ten
internal tests. The external validators ran on the release build and did
not contribute to these numbers.

| Compiled plug-in source | Executable lines hit | Coverage |
|---|---:|---:|
| All measured files | 3,060 / 3,356 | 91.2% |
| Processor implementation | 388 / 445 | 87.2% |
| Editor implementation | 1,330 / 1,521 | 87.4% |
| Parameter definitions | 92 / 93 | 98.9% |
| State and settings | 161 / 163 | 98.8% |
| Spectrum panel | 352 / 369 | 95.4% |
| Spectral tail processing | 130 / 130 | 100% |
| Transport clock | 37 / 37 | 100% |

These are executable line counts for the active Linux plug-in sources.
They exclude the inference library, external dependencies and test harnesses.
Branch coverage, native Windows and macOS behavior, and real-time performance
under DAW load remain outside these measurements.
