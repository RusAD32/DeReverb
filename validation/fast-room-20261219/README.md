# Fast room filters · 19 December 2026

Fast retains its compact 130k weights and two hops of neural lookahead.
With Auto Learn enabled, Fast defaults to Light. Standard and Full are also
available. Fast remembers its filter independently of the shared choice
for Quality A, Quality B and Maximum, which defaults to Full. Turning off
Auto Learn gives the Off baseline shown below. The CSV files call this mode
`raw`. Older projects saved on Fast open with Auto Learn off to preserve the
previous result. Model set version 6 keeps the existing model IDs.

## Speech results

OpenVINO CPU, mono, stable rooms, fresh reset and no saved room for each clip.
The original 60 inputs were regenerated and all 60 Off scores matched the
earlier integration CSV to eight decimals. Each stream has 12 s of audio.
The original score window covers samples 256000–447999. These are unweighted
clip means on a development subset. The full venue-balanced study was not run.

| Setting | Small | Medium | Large | Mean ↓ | SI-SDR ↑ | Wins vs Off | Paced CPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| Off | .04619 | .23485 | .33832 | .20645 | 1.728 | — | 5.39% |
| Standard | .04429 | .23145 | .33794 | .20456 | 1.800 | 47 | 6.54% |
| Light | .04142 | .22542 | .33710 | .20131 | 1.993 | 49 | 7.21% |
| Full | .04131 | .22261 | .33533 | .19975 | 2.116 | 51 | 7.67% |

Full beat Light in 47/60 cases. Versus Off, Full won 19/20 small, 18/20
medium and 14/20 large cases. Mean large-room excess rose from .06203 to
.06355. Large-room missing energy fell from .07967 to .07856 and phase
error fell from .48051 to .46758. All modes matched Off during the first
four seconds. See [per-clip metrics](speech60.csv).

## Additional checks

- 22 dry inputs averaged 40.4589 dB SI-SDR with Off and 40.4585 with Full.
- 24 singing inputs averaged .20888 with Off and .20300 with Full, 20 wins.
- 55 paired endings scored .19826 with Off and .19004 with Full, 50 wins
  on overall reconstruction. Median projection shortfall fell from 7.04 to
  6.30 dB. Mean pause residue changed from −36.93 to −36.88 dB. The paired
  analysis compares renders of the same phrase with and without its ending.
  See [safety metrics](safety.csv).
- The paced CPU figures include background estimation. Four streams of
  12 s per mode used 512-sample hops on a Core i7-13700KF, rotating the
  modes across four performance cores, one stream per core. All 16 outputs
  matched offline renders byte for byte with zero missed fits. Short CPU
  measurements depend on clock scaling and scheduling. This is a DSP
  harness, excluding host and GUI costs. [Timing data](timings.csv)

## Plug-in checks

- The integrated Linux build passed all 12 tests, including 537 Steinberg
  validator checks and pluginval at strictness 10. The installed Linux VST3
  and the Windows x64 VST3 under Wine passed the factory contract test.
- All three Fast filters passed room recall, freeze and reset checks with
  speech. At 48 kHz the synchronous neural path reports 4,096 samples of
  total latency. The filters add no further delay.
- CPU and CUDA tests with two Fast instances confirmed independent room
  profiles. Across the three filter checks, the largest relative RMS
  difference between CPU and CUDA was below 1.1e-6.
- To exercise Light with speech, point `DEREVERB_FAST_ROOM_FIXTURE` to a
  12-second mono 48 kHz raw float32 file and run
  `DeReverbProcessorTests --rooms-only 2 1`. Replace the last argument
  with 0 for Standard or 2 for Full. Use `--rooms-device` in place of
  `--rooms-only` for the CPU and GPU comparison.
