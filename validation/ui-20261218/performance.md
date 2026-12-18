# Editor redraw and playback measurements

18 December 2026 · Linux · Core i7-13700KF · 48 kHz mono speech

## Editor thread

The figures are percentages of one logical CPU. Each pair compares the Settings
spacing build with the redraw update. The test used the release processor
and a visible editor on a virtual X display at 100%, with 256-sample blocks
on a separate audio thread. These are short, single-pass measurements of
the UI thread alone. Host load, graphics drivers and display scaling can
change the result.

| Model | Simple | Bands | History |
|---|---:|---:|---:|
| Quality A | 1.10 → 0.56 | 4.23 → 1.11 | 4.90 → 1.50 |
| Quality B | 1.12 → 0.54 | 4.26 → 1.10 | 4.78 → 1.48 |
| Maximum | 1.24 → 0.76 | 4.47 → 1.19 | 4.87 → 1.63 |

A separate idle test used two identical Quality A test hosts on separate
efficiency cores. Starting 3.55 seconds after stopping audio, the editor
thread used 1.40% before and 0.20% after over the next 2.8 seconds.

Meters keep the 30 Hz update and three-second numerical hold. They invalidate
only changing regions. Bands updates on fresh traces, decay and parameter
changes. History keeps the same 400 columns and draws at approximately
15 Hz. The editor avoids querying the GPU status string while Settings is closed.

## Closed-editor playback

An isolated VST3 host replayed the same twelve seconds with pacing, Sync,
Full room filtering and Auto Learn. The second six seconds were timed.
The comparison covers the original pre-redesign VST3 and the History build
loaded in REAPER at the time of the report. Values are total process CPU
time divided by audio duration, expressed as a percentage of one core.
GPU rows measure host CPU time. Each case used 128-sample callbacks.

| Model | Device | Before redesign | History build |
|---|---|---:|---:|
| Quality A | OpenVINO CPU | 13.80% | 13.89% |
| Quality B | OpenVINO CPU | 14.43% | 14.08% |
| Maximum | OpenVINO CPU | 66.38% | 66.03% |
| Quality A | CUDA | 5.57% | 5.52% |
| Maximum | CUDA | 9.64% | 9.65% |

There was no consistent increase in these runs. This test does not reproduce
a whole REAPER project. Small timing differences in either direction are
inconclusive. For each of these five cases, the compensated audio was
byte-identical across the two reference builds and the redraw update.

A first run of the updated Maximum build used 68.55% while a separate
editor test was running. A repeat with the other tests stopped gave
65.10% for the update and 65.16% for the History build. The respective
99th-percentile callback durations were 6.73 and 6.74 ms.

Maximum on CPU performs inference every 512 samples. At 128 samples,
563 of the 2,250 measured callbacks took longer than the 2.67 ms block
duration in all three builds. At 512 samples, zero of 563 complete callbacks
exceeded 10.67 ms in the updated build. Long callbacks indicate scheduling
risk. They do not measure device dropouts or account for host read-ahead.

## Follow-up at the live PipeWire quantum

The saved Linux audio block field was 128. During this check REAPER used
JACK through PipeWire. The running driver and REAPER both showed 1,024 at
48 kHz, and PipeWire had forced that quantum. The earlier 128-sample tests
are small-buffer stress tests. The graph quantum alone does not establish
the block size of every plug-in call.

The same standalone VST3 host replayed Maximum on OpenVINO with 1,024-sample
blocks and the editor closed. Both tests used stereo buses. The second test
shifted the right channel by 211 samples so the two channels differed.
Process CPU is relative to one logical CPU. The callback limit was 21.33 ms.

| Input | History CPU | Updated CPU | Updated p99 | Over budget in each build |
|---|---:|---:|---:|---:|
| Identical channels | 65.57% | 65.90% | 14.16 ms | 0 / 281 |
| Different channels | 128.82% | 130.53% | 28.02 ms | 281 / 281 |

Both versions switch to independent inference when the channels diverge.
This is a plausible explanation for the reported CPU difference. The
session's exact audio at the plug-in input was not captured.
