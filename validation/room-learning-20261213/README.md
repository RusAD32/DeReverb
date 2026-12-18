# Model B room learning on 13 December 2026

**Use Auto Learn on a continuous take. Mark changes in mic position or room
with Reset Memory.** On the same recording setup, the extra phase correction
reduced the median paired reconstruction error by 5.2% in the late window.
After a room change, adding a reset reduced that error by another 11.0%
relative to automatic updates alone. These are relative changes in an
objective error metric. They do not measure perceived improvement.

[Controls and automation](../../README.md#learning-the-room-with-model-b) ·
[Advanced view](advanced.png) · [Speech results](panel.csv) · [Cuts to dry speech](dry.csv)

## What the actual plug-in did

The test host loaded the previous and rebuilt Linux VST3 binaries through
their VST3 factories. It used mono 48 kHz, FP32 audio, OpenVINO on CPU,
Sync mode, 257-sample offline blocks, Model B at its default levels,
Spectral bypassed and no saved room. Both builds reported 8,192 samples of
delay. All 58 cases used the same Wide MCRSN 120k weights.

Each 20-second recording was rendered three ways. One stayed in the same
room. One changed to a second impulse response of similar severity and type.
One changed to the dry reference. The latter two used a 5 ms crossfade
starting at sample 481,792, about 10.037 seconds. The speech itself
was continuous. The comparison used the first four seconds after this
marker and the four seconds starting 5.49 seconds later.

The fixtures cover 14 speaker labels and 27 starting room IDs. They include
28 measured and 30 simulated starting responses, with 4 small, 18 medium and
36 large room cases. Several clips share a room. These are controlled
speech edits, with limited evidence for small rooms. Singing, unscripted
scene changes and arbitrary saved-room matches need separate evaluation.

## Paired results

Each change is the median of the individual differences. A win means lower
level-matched reconstruction error. The arrows show the preferred direction.
Pause peak is the highest eligible 20 ms RMS level relative to active dry
speech. It was measurable on 44 recordings, or 45 in the same-room early
window. The missing-energy term measures suppression of reference energy.

| Scene and comparison | Window | Wins | Δ error ↓ | Δ SI-SDR ↑ | Δ PESQ ↑ | Δ pause peak ↓ | Δ missing ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Same room, Auto vs previous | Early | 54/58 | −0.00823 | +0.57 dB | +0.028 | −0.18 dB | −0.00042 |
| Same room, Auto vs previous | Late | 57/58 | −0.00880 | +0.62 dB | +0.031 | −0.19 dB | −0.00063 |
| Changed room, Auto vs previous | Early | 11/58 | +0.00225 | −0.22 dB | +0.000 | −0.06 dB | +0.00042 |
| Changed room, Auto vs previous | Late | 50/58 | −0.00515 | +0.20 dB | +0.014 | −0.18 dB | −0.00035 |
| Changed room, Auto with reset vs previous | Early | 43/58 | −0.01370 | +2.06 dB | −0.038 | −0.85 dB | +0.00410 |
| Changed room, Auto with reset vs previous | Late | 57/58 | −0.02683 | +2.40 dB | +0.048 | −1.23 dB | +0.00214 |
| Changed room, reset vs Auto alone | Early | 45/58 | −0.01593 | +2.19 dB | −0.032 | −0.78 dB | +0.00412 |
| Changed room, reset vs Auto alone | Late | 55/58 | −0.02026 | +1.98 dB | +0.021 | −0.97 dB | +0.00213 |

**Listen to the first phrase after an edit.** Resetting improved SI-SDR
and reduced pause peaks, but increased missing speech energy and initially
reduced PESQ. Unmarked cuts also have a cost. In the first four seconds the
previous room can bias the correction until enough fresh audio arrives.
The plug-in reduces the correction when the estimates disagree. It never
automatically erases the neural state based on silence or a suspected edit.

On cuts to dry speech, adding a reset reduced unscaled waveform error
relative to Auto alone on 56/58 in the first window (median −7.11 dB)
and 44/58 later (−0.36 dB). The metric is 10 log10 of squared error
energy divided by dry reference energy. In the late window Auto alone
and the previous build had the same median error of −46.40 dB.

The CSV method names are `base` for the previous release, `auto` for the
new default and `manual` for the new default with an automated Room Change
step at the edit. The CSV column `selection` contains reconstruction error,
`si` is SI-SDR in dB and `nmse` is the unscaled error in dB. PESQ used
16 kHz wideband scoring after 48 kHz processing. Blank pause cells indicate
that there was no qualifying pause.

## CPU timing

The test host paced 256-sample blocks in real time on one 20-second mono
fixture at 48 kHz. A block allows 5.33 ms. The host process was pinned to
two performance cores so the fit could run concurrently. CPU percentage
counts total process CPU time across threads relative to one core, including
host overhead. This is a local timing check outside REAPER.

| Linux VST3 | CPU | 99th percentile callback | Longest callback |
|---|---:|---:|---:|
| Previous build | 10.78% | 1.50 ms | 1.84 ms |
| Installed build, Auto Learn off | 10.99% | 2.58 ms | 4.64 ms |
| Installed build, Auto Learn on | 12.02% | 1.62 ms | 2.69 ms |

A separate paced pass with the same new binary measured 10.57% off and
11.84% on, with 99th percentile callbacks of 1.48 and 1.58 ms respectively.
Callback timing varies with scheduling. Enabling Auto Learn added roughly
one percentage point of CPU in these runs. Both paced settings exceeded the
original 10% target. The corresponding unpaced offline runs used 6.50% off
and 7.36% on, expressed as CPU seconds per second of audio.

## Playback and checks

- The old and new builds produced identical samples before the first
  correction. On every changed-room and dry trial the automated edit left
  every earlier sample unchanged.
- In the 20-second timing fixture, switching learning off reproduced the
  old VST3 output bit for bit. With learning on, paced live, offline and
  dual-mono renders matched exactly after compensating delay.
- All eight Linux test suites passed. One extra run confined to efficiency
  cores under high machine load hit the 300-second timeout. The repeat
  under normal scheduling passed in 56 seconds. Separate checks covered
  Async, Spectral before Neural, 44.1 kHz conversion, silence, old sessions,
  pinning and reloading, stereo divergence, sum of stems and multiple VST3
  automation points in one block.
- On the RTX 3060, relative RMS differences from CPU were below one part
  per million on the room recall and reset fixture, both with CUDA graphs
  enabled and disabled. The Windows x64 VST3 passed factory and processor
  smoke tests under Wine. Native Windows and macOS were not tested.

The SHA-256 of the previous Linux module was
`2ae891214c0f7d8dab201f0bbd9beeff5c1856fec5aa0f42318dd727aa41ae10`.
The tested Linux module is
`7b3f323d698064893f05d804fb303c13fa0631bfb435dc376e2a3b88096f90b2`.
