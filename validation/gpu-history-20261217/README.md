# GPU inference on the four-model DeReverb VST3

17–18 December 2026 · [Controls](../../docs/user-guide.md#controls) · [Device setup and fallback](../../gpu-acceleration.md) · [Per-run CSV](timings.csv)

The largest change is in Model D. Its long history had made CPU backup copies
more expensive than the GPU inference itself. The revised path preserves CPU
recovery and the existing model, precision and latency. It also starts a
ready device at eligible playback block boundaries so the host can use the
time between callbacks.

The editor now calls D **Model D - Best (very slow)**. On manual selection
in CPU mode, a ten-second notice suggests [offline rendering](best-cpu.png)
or, when detected, [GPU acceleration](best-gpu.png). Enabling acceleration
clears the notice. The red overload indicator remains independent.
The measurements below predate this label change. Rechecking the installed
VST3 after the change produced identical audio and saved state for all four
models in mono and for D during paced playback.

## Offline rendering

Each row shows the time to process **5.973 seconds** of audio at a
4,096-sample block size after warm-up. Lower seconds are better. The speedup
compares the two CUDA builds. The last column includes the full 12 seconds
of test audio and the latency flush, starting at the first audio callback.

| Model | OpenVINO | Previous CUDA | Updated CUDA | Speedup | Full render, previous → updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| A mono | 0.155 s | 0.183 s | 0.175 s | 1.04× | 0.536 s → 0.520 s |
| B mono | 0.514 s | 0.433 s | 0.357 s | 1.21× | 0.963 s → 0.849 s |
| C mono | 0.531 s | 0.440 s | 0.355 s | 1.24× | 0.971 s → 0.835 s |
| D mono | 3.443 s | 3.261 s | 0.770 s | 4.24× | 7.119 s → 1.801 s |
| D stereo | 6.907 s | 6.811 s | 1.354 s | 5.03× | 15.091 s → 3.243 s |

For a separate [cold-start check](cold-start.csv), rendering began immediately on a new
plug-in instance. Measured from opening the module to completion, a single
12-second mono D render took 7.87 s with the previous CUDA path, 2.47 s with
the new one and 8.94 s with OpenVINO. B took 1.16 s, 1.00 s and 1.16 s,
respectively. This includes model loading and possible CPU processing while
the GPU initializes. Startup varies with driver and file caches.

## Paced playback

A 128-sample block leaves 2.67 ms at 48 kHz. **Process CPU** counts CPU
time across all threads relative to one core. **Callback time** counts the
wall time spent in the VST3 processing call, including waits. Both are divided
by six seconds of audio. The callback figure can exceed 100% if processing
falls behind. These are measurements from a separate VST3 host. REAPER's own
meter can differ with anticipative processing, track routing and project load.

| Model | OpenVINO CPU | CUDA process CPU, previous → updated | CUDA callback time, previous → updated |
| --- | ---: | ---: | ---: |
| A mono | 4.83% | 1.90% → 1.77% | 26.54% → 2.07% |
| B mono | 13.09% | 6.72% → 5.01% | 32.92% → 8.27% |
| C mono | 12.98% | 6.67% → 5.13% | 39.32% → 9.65% |
| D mono | 64.63% | 41.56% → 9.11% | 58.55% → 5.53% |
| D stereo | 125.02% | 86.70% → 18.20% | 113.59% → 17.09% |

The timing counts below include short callbacks between complete model
hops. Each run has 2,250 measured callbacks. The last column sums the updated
build's long calls across all three runs. Long calls increase the
risk of an underrun. This test cannot count actual audio-device dropouts.

| Model | p99 in ms, previous → updated | Calls over 2.67 ms per run, previous → updated | Updated total out of 6,750 |
| --- | ---: | ---: | ---: |
| A mono | 3.39 → 0.97 | 418 → 0 | 0 |
| B mono | 6.04 → 2.67 | 322 → 23 | 61 |
| C mono | 5.95 → 2.82 | 563 → 28 | 63 |
| D mono | 9.55 → 3.43 | 563 → 47 | 139 |
| D stereo | 13.21 → 2.36 | 563 → 11 | 24 |

### Extra buffer checks

These are single checks of the updated CUDA VST3 at 48 kHz. Each
[measurement](buffer-checks.csv) has the same source and warm-up. The
audio comparison uses the full render after compensation for the delay
reported to the host. Dual mono feeds exactly the same samples to both inputs.

| Model | Mode | Block | Delay | Process CPU | Callback time | p99 | Over budget | Matches Sync audio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| D mono | Async | 128 | 86528 | 9.91% | 0.20% | 0.01 ms | 0 / 2250 | yes |
| D stereo | Async | 128 | 86528 | 19.02% | 0.20% | 0.01 ms | 0 / 2250 | yes |
| B mono | Async | 128 | 9728 | 5.65% | 0.18% | 0.01 ms | 0 / 2250 | yes |
| D mono | Sync | 256 | 84992 | 9.21% | 0.13% | 0.01 ms | 0 / 1125 | yes |
| D stereo | Sync | 256 | 84992 | 17.36% | 0.24% | 0.02 ms | 0 / 1125 | yes |
| B mono | Sync | 256 | 8192 | 5.03% | 0.13% | 0.01 ms | 0 / 1125 | yes |
| D mono | Sync | 512 | 84992 | 9.06% | 0.12% | 0.02 ms | 0 / 563 | yes |
| D stereo | Sync | 512 | 84992 | 17.02% | 0.12% | 0.02 ms | 0 / 563 | yes |
| D dual mono | Sync | 128 | 84992 | 9.20% | 0.25% | 0.01 ms | 0 / 2250 | yes |

On this system, start with Sync for offline work. If 128-sample playback
produces glitches, try Async. It adds 1,536 samples (32 ms) here. Both
modes use the same trained network. The GPU clock can change between
blocks. The desktop remained active and power management was left alone.

## How the test was run

- Intel Core i7-13700KF and GeForce RTX 3060 on Linux. Each trial loaded a
  release VST3 in a new host process with a private settings directory.
  The host and its threads were allowed on logical CPUs 8, 10, 12 and 14.
  No GPU clock settings were changed.
  Different desktop loads and power states can change timings between runs.
- 48 kHz FP32 speech, four seconds each in small, medium and large rooms.
  Stereo uses a circular 211-sample offset in the right input to prevent
  dual-mono reuse. Sync, Spectral bypassed, Clean at unity and Reverb off.
  B, C and D use Auto Learn with Full. A has no room filter.
- Model loading and GPU initialization occur before timing. The measured
  export interval is input samples 286,720 through 573,439, or 70 complete
  blocks. The measured playback interval is input seconds 6–12. The test
  waits for each block's intended start time during playback. Offline
  processing runs without pacing. The CSV also records the full time through
  the flush. The test did not open an editor or audio device.
- Main table values are medians, with three trials for each CUDA build.
  The trial sequence reverses the order of the two builds in the middle pass.
  The per-run CSV includes independent hashes of latency-compensated channel
  audio and the final VST3 state. The room snapshot is part of that state.
  OpenVINO also has three trials with the same FP32 models in the updated build.
- The previous and updated CUDA builds matched sample for sample, including
  stereo, in all 30 pairs. The reported delays and serialized states matched
  as well. These comparisons check consistency on the test audio.

## Diagnostics

- A separate profiled D run measured about 3.6 ms per 512-sample hop to
  checkpoint the stream on CPU. The rolling copy takes about 0.05 ms.
  Each of the 11 delay lines usually needs one new row. Once the history
  fills up, that reduces the delay-line copy from 54.76 MiB to 0.61 MiB per hop
  and channel, before counting recurrent state. The plug-in still
  copies all valid rows when two histories lack a shared prefix.
- A, B and C retain the active input state on the host for a retry. The
  old per-hop copy into an idle CPU backend is unnecessary. Wide CUDA
  graphs also return only the new rows of their eight-frame preview queues.
- The CPU fallback, stereo fork, device switching and independent stream
  tests cover regular CUDA and graph replay. The [regular CUDA runs](cuda-no-graph.csv)
  matched graph replay for channel audio and the final VST3 state.
  Eight concurrent GPU streams
  matched serial GPU audio on all four models. The timing tests above
  measure one plug-in instance.
- In a test-only build, a forced device error and an invalid spectrum each
  triggered CPU recovery. For each model the failed hop and the subsequent
  audio matched a reference switched at exactly that point, covering
  179,200 samples per case. No fault injection is present in the release.

## Editor and Windows checks

The Linux editor showed the offline-only recommendation with CUDA hidden
and offered GPU acceleration with the RTX 3060 available. Turning it on
cleared the notice. Selecting D again with acceleration enabled left the
header unchanged. After the ten-second timeout, the CPU header matched the
project-recall screenshot pixel for pixel.

Both Windows x64 variants passed VST3 loading, audio, state, editor and
GPU switching checks under Wine. The [Wine preview](best-wine.png) shows
the CPU-only wording after excluding Wine's incompatible OpenCL path.
These runs did not measure native Windows GPU performance.
