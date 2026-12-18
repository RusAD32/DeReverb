# Four MCRSN models and automatic room filtering

17 December 2026 · [Current model inventory](../../Models/plugin_models.json) · [Checkpoint hashes](../../Models/selected_models.json) · [Controls](../../README.md#learning-the-room-with-b-c-and-d)

New instances start on **B with Full**. Use **A** when CPU or latency is the
priority. **C** spends more of its capacity on individual bands and less on
global context. **D with Full** had the lowest error in the
stable-room development evaluation and in the integration check below. Its
sync delay is 84,992 samples at 48 kHz. This makes D most useful for mixing
or offline rendering.

![Model D - Best (very slow) with the Full room filter selected](large.png)

## What is embedded

| Model | Checkpoint | Per-band / global units | Neural preview in samples | Sync delay at 48 kHz |
| --- | --- | ---: | ---: | ---: |
| A · Fast | Compact two-hop, 130k | 48 / 128 | 1,024 | 4,096 |
| B · Quality | Wide, 120k | 128 / 384 | 4,096 | 8,192 |
| C · Quality (alt) | Wide, 115k | 144 / 256 | 4,096 | 8,192 |
| D · Large | Large Joint, 75k | 448 / 1,024 | 81,920 | 84,992 |

A uses the direct two-hop model at 115k followed by 15,000 updates with
the longer history schedule. B retains its exact FP32 network. C uses the
best measured checkpoint of the 144/256 continuation on the balanced panel.
D uses the fixed parent of the strongest tested **network and filter pair**.
In the original 1,452-stream development study that pair reduced balanced
reconstruction error from 0.144986 to 0.120075. Its largest gains were during
active speech. This measure does not imply the same gain on tails in pauses.

Auto Learn off bypasses estimation and correction. Standard runs the
original phase-only fitter. Light adds the broad estimator at phase 2,
step 5,000. Full on B and C uses the continued delay estimator at phase 3,
step 5,000. Full on D uses the adaptive estimator at phase 4, step 4,274.
There is no standalone RE-USE mute gate.

Both Wide networks use 4,096 future samples in the response. D uses
24,576 and checks room stability with 144 hops of microphone preview.
All three fit within the neural delay. New estimates use the uncorrected
network output and the matching microphone history. The fit runs in the
background, refreshes every 1.024 seconds and can incorporate up to four
older groups of measurements. Changing model or filter restarts acquisition.
With no remembered room, the first correction appeared around 4.17 seconds on active
speech after compensation. Short clips with a reset at the start receive
little or no benefit.

## Matched speech check

The CPU replay used the release DSP library with OpenVINO, one channel,
48 kHz and separate resets. Each system received identical streams. This is
a development subset of 60 clips, the first 60 scheduled cases, with 20 of
each size. Each stream lasts 12 seconds. The score window is samples
[256000, 448000), about 5.33 to 9.33 seconds after reset. Every clip counts
equally here. The full development panel also balances by venue, source and
speaker, so the two sets of absolute scores should be kept separate.

Lower reconstruction error and higher SI-SDR are better. The
[per-clip CSV](speech60.csv) also gives level-matched missing energy, excess
and phase error. Off uses the network alone. Wins compare each filter to
Off on the same model.

| Model | Auto Learn | Small ↓ | Medium ↓ | Large ↓ | All ↓ | SI-SDR, dB ↑ | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Off | 0.04619 | 0.23485 | 0.33832 | 0.20645 | 1.728 | — |
| B | Off | 0.03142 | 0.17315 | 0.27601 | 0.16019 | 4.209 | — |
| B | Standard | 0.02935 | 0.16297 | 0.26713 | 0.15315 | 4.694 | 58 |
| B | Light | 0.02707 | 0.15170 | 0.25932 | 0.14603 | 5.100 | 58 |
| B | Full | 0.02663 | 0.14870 | 0.25412 | 0.14315 | 5.400 | 58 |
| C | Off | 0.03114 | 0.17445 | 0.27447 | 0.16002 | 4.405 | — |
| C | Standard | 0.02911 | 0.16390 | 0.26546 | 0.15282 | 4.910 | 59 |
| C | Light | 0.02692 | 0.15350 | 0.25824 | 0.14622 | 5.306 | 57 |
| C | Full | 0.02647 | 0.15003 | 0.25309 | 0.14320 | 5.613 | 58 |
| D | Off | 0.02960 | 0.16569 | 0.25415 | 0.14981 | 5.083 | — |
| D | Standard | 0.02740 | 0.15120 | 0.23633 | 0.13831 | 5.896 | 58 |
| D | Light | 0.02453 | 0.13650 | 0.22079 | 0.12727 | 6.518 | 59 |
| D | Full | 0.02361 | 0.13163 | 0.21485 | 0.12336 | 6.869 | 59 |

B and C with Full were very close. C won 34 of 60 individual comparisons.
It had slightly less missing energy and phase error, while B had less
spectral excess. D with Full beat B with Full on 58 of 60 and C with Full
on 59 of 60. Full reduced error relative to Light on 50 clips for B, 52
for C and 56 for D.
All results in this table concern speech at a stable microphone position.

## Numerical checks

The direct CPU output was compared with the checkpoint implementation
across six speech streams and five additional cases covering steady speech,
singing, a room change, a cut to dry and an identity input. The Light
and Full references used the separate research filter implementation
on the checkpoint spectra. Relative RMS is 20 log10 of the error norm
divided by the reference norm. More negative is better.

| Model | Off median, dB | Light median, dB | Full median, dB | Largest Full error, dB |
| --- | ---: | ---: | ---: | ---: |
| A | −102.8 | — | — | — |
| B | −102.5 | −102.8 | −99.0 | −55.3 |
| C | −104.0 | −101.8 | −102.7 | −59.5 |
| D | −107.2 | −106.8 | −105.4 | −64.3 |

On an additional one-clip check of the raw models, ONNX Runtime CPU and
CUDA errors were below −112 dB. The installed Linux VST3 processed a
12-second mic signal in 257-sample blocks and agreed with the native
CPU path within 3 × 10⁻⁸ peak sample error on each model. A B preset
saved by the previous VST3 reproduced the old render bit for bit in
this test. Version 4 presets select the same letters. A and C now have
different model weights, and C has an additional 4,096 samples of delay.
Legacy B profiles remain valid on Standard. A stored profile is inactive
when its channel state layout or filter differs from the current selection.

## Processor cost

| Model | Off | Standard | Light | Full |
| --- | ---: | ---: | ---: | ---: |
| A | 2.6% | — | — | — |
| B | 7.0% | 8.6% | 9.5% | 10.7% |
| C | 7.4% | 8.4% | 9.5% | 10.9% |
| D | 61.6% | 62.8% | 64.6% | 66.3% |

Light keeps both Wide models near the 10% target. Full costs about 1.2
additional percentage points for B and 1.4 for C. On D, adaptive weighting
and delay estimation together cost about 1.7 points more than Light.

These are approximate percentages of one performance core for the installed
Linux VST3 with mono audio. The OpenVINO render and profile worker shared
logical CPU 10. Process CPU time was measured over a four-second section
after acquisition on the same input. Two passes ran in opposite order.
This includes the background fit and excludes plug-in loading. A denser
project, a different core or a smaller host block can change the result.

## Playback and packaging

Paced 48 kHz mono playback used an i7-13700KF and an RTX 3060 on Linux.
Each timing covers one 512-sample hop including the neural network and
foreground room processing in a 12-second stream with Full selected.
Room estimation on the background thread met every handoff in this test.
The hop duration is 10.67 ms. The host callback can be much shorter.

| Model | CPU median / p99 / max, ms | CUDA median / p99 / max, ms |
| --- | ---: | ---: |
| B | 1.44 / 1.87 / 3.80 | 1.34 / 3.14 / 4.67 |
| C | 1.43 / 1.91 / 3.26 | 1.23 / 2.85 / 4.00 |
| D | 7.11 / 9.42 / 13.09 | 1.90 / 3.29 / 4.10 |

For D, an additional paced CPU test with 128-sample host buffers had
zero callback overruns in both Async and Async with Safe mode. After delay
compensation the 24-bit renders matched the offline reference to −107.6 dB
relative RMS. These are short single-instance tests. Independent stereo
needs two passes. Other projects and machines can have different limits.

All eight Linux CTest targets passed. Additional processor checks covered
reset at an edit, long playback, mono and stereo pin recall, channel
divergence, stem reconstruction, silence, resampling, stage order and
GPU switching. CUDA tests used driver libraries matching the loaded
kernel module for those processes only. Windows x64 was cross-compiled
and the extracted VST3 passed its factory test under Wine. In a 12-second
24-bit mono comparison, the relative RMS difference between the Windows
and Linux processor renders ranged from −112.5 to −103.2 dB across the
four models. These comparisons do not verify native Windows, ASIO or
macOS playback.

For a focused check in a release build, run the following from the build
directory. The processor test uses internal model indices B=0, C=1, A=2,
D=3 and filter indices Standard=0, Light=1, Full=2.

```sh
./DeReverbProcessorTests --models-only
./DeReverbProcessorTests --rooms-only 0 0
./DeReverbProcessorTests --rooms-only 0 2
./DeReverbProcessorTests --rooms-only 1 1
./DeReverbProcessorTests --rooms-only 1 2
./DeReverbProcessorTests --rooms-only 3 2
```

With a compatible CUDA build and working NVIDIA driver, run
`./DeReverbGpuTests --correctness --cuda` and
`./DeReverbProcessorTests --rooms-device 3 2`.
