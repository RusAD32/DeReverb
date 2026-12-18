# CPU inference threads for a single DeReverb instance

18 December 2026 · [All measured runs](timings.csv) · [Waveform checks](audio.csv)

[Thread scaling on three Linux CPUs](thread-scaling.md) · [512 vs. 1,024 samples](buffers.md)

**Initial result.** Keep one inference thread as the default. An optional
choice of 1, 2 or 4 would help users with spare cores when one Maximum track
is on the critical path. Four OpenVINO threads gave the best mono playback
timings on this system. More threads also consume CPU time that the DAW could
give to other tracks. Thread count does not change model lookahead or plug-in
delay compensation.

## Mono playback

One call processes 512 samples at 48 kHz, allowing 10.67 ms. The table shows
mean time inside processBlock, total process CPU time per second of audio
as a percentage of one core, and calls taking more than 10.67 ms. Maximum
used two runs of 512 measured blocks each, in reverse order on the second
pass. These are overruns of the test budget. REAPER can schedule ahead,
and the harness cannot measure sound-card underruns.

| Maximum | Threads | Mean call | CPU | Calls over budget |
|---|---:|---:|---:|---:|
| OpenVINO | 1 | 12.12 ms | 116.0% | 702 / 1024 |
| OpenVINO | 2 | 9.72 ms | 172.1% | 262 / 1024 |
| OpenVINO | 4 | 7.42 ms | 190.6% | 53 / 1024 |
| ONNX Runtime | 1 | 15.43 ms | 147.4% | 968 / 1024 |
| ONNX Runtime | 2 | 10.14 ms | 166.6% | 320 / 1024 |
| ONNX Runtime | 4 | 9.16 ms | 214.2% | 208 / 1024 |

Four threads on OpenVINO cut the mean call time by 39% and used 64% more
CPU per second of audio. The four-thread overrun counts varied between
3 and 50 per 512 blocks. Other applications kept many cores busy,
so the difference between adjacent settings can vary with scheduling.

The shorter OpenVINO checks on the smaller models each used one run.

| Model | Threads | Mean call | CPU | Calls over budget |
|---|---:|---:|---:|---:|
| Quality A | 1 | 2.92 ms | 27.2% | 0 / 224 |
| Quality A | 2 | 1.87 ms | 31.4% | 0 / 224 |
| Quality A | 4 | 1.63 ms | 44.8% | 0 / 224 |
| Quality B | 1 | 2.53 ms | 23.5% | 0 / 224 |
| Quality B | 2 | 1.65 ms | 28.3% | 0 / 224 |
| Quality B | 4 | 1.55 ms | 41.5% | 0 / 224 |
| Fast | 1 | 1.04 ms | 9.8% | 0 / 224 |
| Fast | 2 | 1.21 ms | 18.5% | 0 / 224 |
| Fast | 4 | 1.10 ms | 25.6% | 0 / 224 |

## Offline processing

The ratio below is elapsed render time divided by the duration of the audio
processed, excluding setup and warm-up. Lower is faster. A value of 1.00
means the processor just kept up on average.

| Maximum | 1 thread | 2 threads | 4 threads |
|---|---:|---:|---:|
| OpenVINO mono | 0.956 | 0.747 | 0.648 |
| ONNX Runtime mono | 0.989 | 0.698 | 0.547 |
| OpenVINO stereo | 1.951 | 1.587 | 1.297 |
| ONNX Runtime stereo | 2.014 | 1.585 | 1.274 |
| OpenVINO mono on efficiency cores | 2.025 | 1.143 | 0.873 |
| ONNX Runtime mono on efficiency cores | 2.088 | 1.399 | 1.397 |

With OpenVINO restricted to the four efficiency cores, throughput increased
2.32× going from one to four threads. Even then 61 of 160 calls exceeded
10.67 ms. The efficiency cores are a check on slower cores in the same PC.
They share its memory subsystem and background workload. Other CPUs may
scale differently.

Another experiment allowed ONNX Runtime workers to spin for up to 200 µs
while waiting for work, with spinning stopped at the end of inference.
For four threads, the ratio went from 0.547 to 0.527 while CPU cost grew
from 1.56 to 1.92 core-seconds per audio second. With two threads both
measures worsened. There is little reason to adopt this policy.

## Stereo

The current engine reuses one channel's inference when the stereo inputs
are identical and room state permits. Distinct channels normally run
sequentially. A test-only worker allowed one channel to run alongside
the other. With OpenVINO, using the existing single inference stream
limited throughput. Configuring two independent streams, each with
two threads, reduced the stereo render ratio to 0.873. The normal
four-thread result was 1.297. This needs a separate design and safety
review before any real-time use.

In paced stereo trials with the same four-thread budget, two streams
reduced average call time from 12.14 to 10.09 ms. Calls over budget
dropped from 608 to 315 out of 896. Process CPU per audio second fell
from 322% to 297% of one core. The first paired stereo playback outputs
matched sample for sample. The remaining deadline misses make this an
experimental option for heavy projects.

## Audio checks and room adaptation

The normal 1-, 2- and 4-thread offline renders matched sample for sample
within each runtime, including true stereo for Maximum. Parallel-channel
renders also matched their original sequential one-thread references.
Longer OpenVINO renders at one and four threads matched through room
adaptation. The same was true on a repeated pair of paced 8.53-second
runs that logged zero missed fits.

There was one exception in the initial paced mono comparisons. At four
threads on OpenVINO, Maximum differed from one thread during the last
128 ms of a 7.168 s input. In a separate diagnostic build, deliberately
skipping the second full room fit reproduced that output byte for byte.
The live learner discards a late fit. The offline learner waits for it.
This points to room refresh timing under load. It does not show that four
threads consistently cause missed fits.

The waveform CSV compares corresponding output buffers to the single-thread
reference within each runtime. Error is 20 log10 of RMS difference divided
by reference RMS. These are sample comparisons over the processed buffers,
including startup delay. They do not measure perceived quality.

## Method and CSV fields

The harness called one Linux release DeReverbProcessor directly on a Core
i7-13700KF with synchronous CPU processing and Auto Learn at Full where
supported. It used the linked processor and DSP libraries from the VST3
build. A linker override supplied 1, 2 or 4 to defaultInferenceThreads.
The harness rejected CPU runtime fallback. The installed plug-in was untouched.

The process could run on CPUs 4, 6, 10 and 14, one hardware thread per
performance core. The slower-core experiment used CPUs 16–19. The CPU
had substantial ongoing work including busy sibling threads. Load varied
during the tests. This is a stress test on one machine. It uses no DAW
or audio interface, so it cannot count actual device dropouts. The source
was a fixed speech example from the room-validation set. The stereo
test used a different voice recording and room on the second channel.
Short tests measure steady inference after warm-up and end before a
room fit is applied. The longer Maximum tests also exercise room learning.

- Each row in timings.csv is one run. Warm-up and measured counts are
  in blocks. Only measured blocks contribute to timing. The live trials
  start each call on a common 48 kHz timeline. A late start does not reset
  that timeline. Render runs feed audio as fast as possible.
- wall_ratio includes the waits between paced callbacks. callback_ratio
  counts only time inside the plug-in. cpu_cores is total process CPU
  seconds per audio second, including helpers. It can exceed one even
  with one inference thread if processing falls behind.
- over counts individual calls longer than one block. late also includes
  delayed starts and backlog, so a single long call may delay several blocks.
- split and streams test a parallel-channel worker. The streams runs use
  two OpenVINO streams. For these parallel configurations the thread column
  is the per-channel request. seriallive and streamlive compare four threads
  sequentially against two per channel concurrently. spin is the bounded
  ONNX Runtime worker-spin experiment. ecores is the slower-core check.
- fitlive and fitrender are longer diagnostic runs. profile reports whether
  a profile was available at the end. delay is in samples. voluntary and
  involuntary are process context switch counts from getrusage.
