# Maximum at 512 and 1,024 samples

18 December 2026 · [Individual runs](buffer-timings.csv) · [CPU thread scaling](thread-scaling.md)

**A larger buffer helped some cases and left others limited by CPU
throughput.** On the i7 under load, four OpenVINO threads handled mono
well with either buffer. For independent stereo channels, six threads
and 1,024 samples gave the fewest over-budget calls in the short test.
That advantage did not hold on longer speech with room learning active.

- On the i7 with six threads, short stereo runs improved from 14.3% to
  2.7% over budget. On actual speech the rates were 13.1% and 15.6%.
  The tests had different inputs, durations and background loads.
  They do not isolate the cost of room learning.
- The six-core Xeon showed little stereo benefit. The four-core Xeon
  kept up on mono with two or more threads, apart from one over-budget
  call at 512 with two threads. Every measured stereo call exceeded the
  block duration on that CPU, even with four threads.
- The plug-in reported 84,992 samples of delay in both configurations.
  A 1,024-sample device buffer adds 10.67 ms to each block period
  relative to 512 at 48 kHz. Actual device round-trip latency depends on
  the host and driver.

## Test design

Each table reads **512 → 1,024 samples**. Maximum runs at 48 kHz, so
the callback budget changes from 10.67 to 21.33 ms. The processor
continues to work in 512-sample steps. An increase to 1,024 lets a slow
step share a deadline with a faster step. It also doubles the amount of
work due in that call. Processing one second of audio still takes the
same number of model steps.

These are fresh paired runs of the single-instance Linux benchmark used in
the [thread scaling study](thread-scaling.md). Both buffer sizes process
the same number of samples, with the same model, CPU runtime, thread count
and source. Processing is synchronous. The temporary test executable
allows additional thread counts. The installed default remains one.

- All three machines used the same deterministic synthetic voiced input
  and a separate signal for the second stereo channel. Tests used one
  logical CPU per physical core, with only the eight performance cores
  eligible on the i7. All benchmark runs used reduced scheduling priority.
  Other work continued throughout the test.
- Each short trial had 40,960 warm-up and 114,688 timed samples. OpenVINO
  used two runs per setting in opposite orders. ONNX Runtime used one pair
  per setting. The short trials end before room learning completes.
- Additional i7 speech runs used real validation recordings, 81,920 warm-up
  and 491,520 measured samples per trial. They included active room learning
  and used one mono pair and two stereo pairs. No recordings were transferred off the PC.
- The reported mean call duration excludes pacing sleeps. The p99 column
  averages the per-run 99th percentiles. Total process CPU is measured in
  core-seconds per second of audio, including inference workers. A value
  of 2.0 means about two CPU cores' worth of work at real time.
- The over-budget rate is the fraction of callbacks taking longer than the
  block duration. It accounts for 1,024 having half as many calls. The
  separate late count in the CSV includes scheduling delays and backlog.
  Each result is from the processor harness. The DAW can schedule ahead,
  and these numbers do not count actual audio-device dropouts.

The per-block deadlines, input durations and ambient loads matter more
than small differences between adjacent thread counts. The tests are
short, and load varies between trials. A clean run is evidence of headroom
under those conditions, without guaranteeing uninterrupted playback.
## OpenVINO mono

| CPU | Threads | Mean call, ms | p99, ms | CPU cores | Over budget | Over budget, % |
|---|---:|---:|---:|---:|---:|---:|
| i7-13700KF | 1 | 11.56 → 23.94 | 16.11 → 31.65 | 1.06 → 1.11 | 280/448 → 193/224 | 62.5% → 86.2% |
| i7-13700KF | 2 | 7.98 → 17.10 | 12.11 → 31.39 | 1.42 → 1.51 | 18/448 → 33/224 | 4.0% → 14.7% |
| i7-13700KF | 3 | 6.40 → 12.18 | 9.87 → 16.12 | 1.60 → 1.55 | 7/448 → 0/224 | 1.6% → 0.0% |
| i7-13700KF | 4 | 5.41 → 9.69 | 9.26 → 15.26 | 1.75 → 1.62 | 0/448 → 0/224 | 0.0% → 0.0% |
| i7-13700KF | 6 | 4.39 → 9.13 | 6.66 → 13.39 | 1.96 → 2.03 | 0/448 → 0/224 | 0.0% → 0.0% |
| i7-13700KF | 8 | 4.28 → 8.52 | 6.13 → 11.92 | 2.16 → 2.14 | 0/448 → 0/224 | 0.0% → 0.0% |
| Xeon E-2236 | 1 | 9.15 → 17.90 | 14.91 → 25.03 | 0.86 → 0.84 | 12/448 → 7/224 | 2.7% → 3.1% |
| Xeon E-2236 | 2 | 6.44 → 12.41 | 18.56 → 31.60 | 1.26 → 1.19 | 16/448 → 10/224 | 3.6% → 4.5% |
| Xeon E-2236 | 3 | 5.37 → 10.65 | 15.76 → 28.34 | 1.63 → 1.55 | 14/448 → 9/224 | 3.1% → 4.0% |
| Xeon E-2236 | 4 | 5.40 → 11.84 | 10.17 → 29.39 | 2.18 → 2.29 | 23/448 → 14/224 | 5.1% → 6.2% |
| Xeon E-2236 | 5 | 5.85 → 11.73 | 11.01 → 22.56 | 2.94 → 2.84 | 9/448 → 4/224 | 2.0% → 1.8% |
| Xeon E-2236 | 6 | 5.51 → 12.16 | 10.38 → 25.74 | 3.34 → 3.50 | 7/448 → 13/224 | 1.6% → 5.8% |
| Xeon E3-1271 v3 | 1 | 12.01 → 24.23 | 12.88 → 25.45 | 1.13 → 1.14 | 448/448 → 224/224 | 100.0% → 100.0% |
| Xeon E3-1271 v3 | 2 | 7.95 → 15.63 | 8.67 → 16.88 | 1.55 → 1.49 | 1/448 → 0/224 | 0.2% → 0.0% |
| Xeon E3-1271 v3 | 3 | 7.00 → 13.81 | 8.43 → 15.46 | 2.07 → 1.99 | 0/448 → 0/224 | 0.0% → 0.0% |
| Xeon E3-1271 v3 | 4 | 6.77 → 13.17 | 8.50 → 15.39 | 2.67 → 2.54 | 0/448 → 0/224 | 0.0% → 0.0% |
| i7-13700KF (speech) | 4 | 5.46 → 10.74 | 9.60 → 17.27 | 1.78 → 1.77 | 2/960 → 0/480 | 0.2% → 0.0% |

## OpenVINO stereo

| CPU | Threads | Mean call, ms | p99, ms | CPU cores | Over budget | Over budget, % |
|---|---:|---:|---:|---:|---:|---:|
| i7-13700KF | 4 | 10.28 → 19.08 | 16.35 → 25.54 | 3.40 → 3.21 | 135/448 → 25/224 | 30.1% → 11.2% |
| i7-13700KF | 6 | 8.77 → 15.94 | 13.36 → 21.42 | 3.92 → 3.66 | 64/448 → 6/224 | 14.3% → 2.7% |
| i7-13700KF | 8 | 8.83 → 16.76 | 12.59 → 23.28 | 4.43 → 4.21 | 49/448 → 10/224 | 10.9% → 4.5% |
| Xeon E-2236 | 4 | 8.39 → 16.56 | 15.12 → 37.41 | 3.32 → 3.19 | 12/448 → 5/224 | 2.7% → 2.2% |
| Xeon E-2236 | 6 | 7.89 → 15.88 | 25.93 → 50.92 | 4.68 → 4.56 | 21/448 → 12/224 | 4.7% → 5.4% |
| Xeon E3-1271 v3 | 3 | 13.31 → 26.71 | 14.64 → 29.24 | 3.74 → 3.76 | 448/448 → 224/224 | 100.0% → 100.0% |
| Xeon E3-1271 v3 | 4 | 11.54 → 23.97 | 13.02 → 28.07 | 4.33 → 4.49 | 448/448 → 224/224 | 100.0% → 100.0% |
| i7-13700KF (speech) | 6 | 8.85 → 17.85 | 13.75 → 26.90 | 3.91 → 3.95 | 252/1920 → 150/960 | 13.1% → 15.6% |

## ONNX Runtime mono

| CPU | Threads | Mean call, ms | p99, ms | CPU cores | Over budget | Over budget, % |
|---|---:|---:|---:|---:|---:|---:|
| i7-13700KF | 4 | 6.06 → 12.48 | 8.60 → 17.21 | 1.61 → 1.67 | 0/224 → 0/112 | 0.0% → 0.0% |
| i7-13700KF | 6 | 5.44 → 11.13 | 9.45 → 16.20 | 1.87 → 1.89 | 1/224 → 0/112 | 0.4% → 0.0% |
| i7-13700KF | 8 | 6.47 → 13.32 | 12.16 → 20.64 | 2.74 → 2.84 | 8/224 → 1/112 | 3.6% → 0.9% |
| Xeon E-2236 | 2 | 7.45 → 15.27 | 12.01 → 28.91 | 1.16 → 1.19 | 5/224 → 5/112 | 2.2% → 4.5% |
| Xeon E-2236 | 4 | 6.90 → 13.61 | 18.84 → 32.54 | 1.65 → 1.64 | 9/224 → 6/112 | 4.0% → 5.4% |
| Xeon E-2236 | 6 | 7.57 → 14.44 | 25.04 → 49.67 | 2.29 → 2.20 | 19/224 → 8/112 | 8.5% → 7.1% |
| Xeon E3-1271 v3 | 2 | 9.76 → 19.21 | 10.56 → 21.02 | 1.55 → 1.52 | 2/224 → 1/112 | 0.9% → 0.9% |
| Xeon E3-1271 v3 | 3 | 8.69 → 17.20 | 9.88 → 18.62 | 1.82 → 1.80 | 1/224 → 0/112 | 0.4% → 0.0% |
| Xeon E3-1271 v3 | 4 | 8.51 → 16.39 | 18.60 → 17.90 | 2.15 → 2.11 | 4/224 → 0/112 | 1.8% → 0.0% |

## Room learning and audio

All 55 short pairs had matching output hashes across the two buffer
sizes. The longer mono speech outputs matched. The two offline stereo
renders matched byte for byte, as did both live 1,024-sample stereo
outputs against that offline reference.

Both live 512-sample stereo runs diverged from the reference late in the
left channel. In a separate diagnostic render, deliberately skipping the
sixth full room refresh on that channel reproduced the first live run
byte for byte. The second live run logged a missed fit and had the
same left-channel output, plus a difference on the right. The right-channel
difference was not isolated separately. These trials suggest that
background room-estimation timing is worth tracking separately from
block overruns. They are too few to establish a general advantage for
either buffer size.

The CSV includes both offline reference runs. The tables cover paced
playback only. The forced-miss diagnostic is excluded from all timing
comparisons.
