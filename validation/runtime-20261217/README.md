# CPU runtime and saved settings

17 December 2026 · [How to use the controls](../../docs/user-guide.md#cpu-runtime-and-saved-defaults) · [Model details](../mcrsn-20261217/README.md)

![Advanced settings with the CPU runtime selector, Save settings and the Licenses and credits link](room-settings.png)

**Advanced** opens the per-band display. The screenshot below shows a frozen
room with the Standard filter selected. **Freeze Room** holds the estimate
until released. Without Freeze, the last learned estimate is retained and
adaptation continues. [Room controls](../../docs/user-guide.md#learning-the-room)
and [GPU timing results](../gpu-history-20261217/README.md) cover the updated build.

![Freeze Room active in the Neural tab with the per-band display open](frozen.png)

## Linux VST3 timings

OpenVINO was faster on this i7-13700KF for all four models. The largest
relative difference was on A. The two runtimes were closest on D.
Keep GPU acceleration off when comparing the CPU paths on another machine.

| Model | OpenVINO | ONNX Runtime | Delay at 48 kHz | Peak absolute sample difference |
|---|---:|---:|---:|---:|
| A · Fast | 2.62% | 4.69% | 4,096 | 5.36 × 10⁻⁷ |
| B · Quality | 9.77% | 13.02% | 8,192 | 2.38 × 10⁻⁷ |
| C · Quality (alt) | 9.99% | 13.03% | 8,192 | 4.77 × 10⁻⁷ |
| D · Large | 63.81% | 67.14% | 84,992 | 2.76 × 10⁻⁷ |

Each entry is the median of [four runs](cpu.csv), alternating runtime order.
The host loaded the release VST3 in a fresh process for each run, pinned to
logical CPU 10. Process CPU time was divided by the duration of the audio
processed from approximately 6 to 12 seconds, excluding load and warm-up.
The same 12 seconds of 48 kHz mono speech contained four seconds each from
small, medium and large rooms. The host rendered unpaced in 257-sample
blocks with synchronous inference, Spectral bypassed and Auto Learn on Full
where available. These percentages estimate the share of one performance
core. They do not predict the worst-case callback time or stereo cost.

The sample comparison covers the entire 12 seconds, aligned by the reported
delay. Both CPU runtimes used the same FP32 model bytes. The numbers are
a check of numerical agreement on this input.

## Recall and recovery

- Both Linux and Windows processor tests round-tripped all 24 combinations
  of model, filter choice and Auto Learn. A retains the filter preference
  for switching to another model. A does not process a room filter.
- A new instance inherited the filter settings with empty room memory.
  Saving the project retained its own learned room and Freeze setting.
  Older pinned rooms loaded with adaptation enabled.
- With D, Light and Safe saved locally, the Linux VST3 loaded a B project
  from the previous four-model build with its original 8,192-sample delay
  and produced sample-identical output on the test speech.
- In an isolated copy missing the OpenVINO CPU plug-in, B switched to ONNX
  Runtime. Its output matched the explicitly selected ONNX path exactly.
- The Linux CUDA test kept GPU processing requested and loaded after the CPU
  runtime changed. The factory checks passed with local preferences present.
- The Windows x64 VST3 was exercised under Wine. Linux presets loaded on both
  CPU runtimes with the same reported latency. Native Windows audio drivers
  and macOS were outside these checks.
