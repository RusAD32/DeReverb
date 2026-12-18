# Maximum CPU thread scaling across three Linux machines

18 December 2026 · [Individual runs](thread-scaling.csv) · [Earlier four-thread tests](README.md)

**Offer whole numbers from one through the available physical cores, with
one as the default.** Numbers between the usual presets matter. Three
threads worked well on both Xeons. Six offered a useful speedup over four
on the i7. The fastest mean is only one consideration. A DAW also needs
time for other tracks, and occasional slow blocks can interrupt playback.

- The E3-1271 v3 missed the 10.67 ms budget on all 448 mono calls with
  one OpenVINO thread. With two, three or four, none of the 448 calls
  at each setting exceeded it. Stereo still struggled at four.
- On the E-2236, three threads had the lowest mean for mono. Two had
  fewer over-budget calls. Going from four to six changed the mean
  from 5.87 to 5.88 ms and raised CPU cost from 2.35 to 3.51 cores.
  Stereo did benefit, averaging 8.52 ms at four and 7.41 ms at six.
- On the i7 with independent stereo inputs, six threads reduced the
  mean from 9.79 ms at four to 7.92 ms. Eight took 8.45 ms. With mono
  on the common input the change from six to eight was just 0.05 ms.
  The separate mixed-core trial used 2.13 cores at eight threads and
  4.05 at sixteen. The higher setting also took longer.
- With SMT available on both Xeons, OpenVINO capped requests above
  physical core count at four and six respectively under the tested
  latency policy. The SMT rows above those counts show the effect
  of making the request. They did not run more inference workers.

## Setup

This follow-up used a temporary benchmark build of the Maximum processor.
The thread-count guard was widened in the benchmark only. The installed
plug-in still uses one inference thread. The tests used the same Linux
x86-64 binary with the same model and CPU runtimes. The tables show requested
thread counts. The CSV also records the OpenVINO setting read back from
each compiled model. A thread count does not reserve cores.

The common mono workload uses a fixed synthetic voiced signal with changing
pitch, harmonics, noise, pauses and two decaying feedback paths. Each run
uses 80 warm-up and 224 measured blocks of 512 samples at 48 kHz. The
process runs at reduced priority and uses one logical CPU per physical
core. For the i7 that comparison uses only the eight performance cores.
For the Xeons the additional SMT test allows both hardware threads on
every physical core. The mixed i7 test allows the eight performance and
eight efficiency cores. No application's CPU allocation was changed.

Other i7 runs used the local voice-validation inputs from the earlier
study with 96 warm-up and 320 measured blocks. The stereo case uses
different inputs on each channel. These short trials test inference and
stop before room learning finishes. See the earlier report for longer
tests of room adaptation. Callback time includes JUCE processor work
and waiting for inference. The total CPU figure counts all threads in
core-seconds per second of audio. Each block has 10.67 ms available.
An over-budget call in the harness signals a risk to real-time operation.
A DAW can schedule differently.

## Interpretation

Compare thread counts within each machine and workload. The i7 was under
substantial background load, and the two Xeons were running other services.
The CPU affinity and workloads differ from the earlier 1–4 thread study.
Brief runs show scaling and outliers. They cannot establish a dropout-free
setting or make a reliable absolute ranking of processors.

## OpenVINO mono on the common input

| CPU | Threads | Mean call | Mean run p99 | CPU cores | Over budget |
|---|---:|---:|---:|---:|---:|
| Xeon E-2236 | 1 | 9.03 ms | 17.00 ms | 0.85 | 14 / 448 |
| Xeon E-2236 | 2 | 6.23 ms | 14.56 ms | 1.23 | 11 / 448 |
| Xeon E-2236 | 3 | 5.54 ms | 17.56 ms | 1.67 | 17 / 448 |
| Xeon E-2236 | 4 | 5.87 ms | 15.74 ms | 2.35 | 37 / 448 |
| Xeon E-2236 | 5 | 5.70 ms | 14.60 ms | 2.87 | 22 / 448 |
| Xeon E-2236 | 6 | 5.88 ms | 14.86 ms | 3.51 | 46 / 448 |
| Xeon E3-1271 v3 | 1 | 12.00 ms | 13.14 ms | 1.13 | 448 / 448 |
| Xeon E3-1271 v3 | 2 | 7.93 ms | 8.76 ms | 1.54 | 0 / 448 |
| Xeon E3-1271 v3 | 3 | 7.02 ms | 8.18 ms | 2.08 | 0 / 448 |
| Xeon E3-1271 v3 | 4 | 6.76 ms | 8.37 ms | 2.67 | 0 / 448 |
| i7-13700KF | 1 | 13.27 ms | 24.71 ms | 1.23 | 439 / 448 |
| i7-13700KF | 2 | 7.93 ms | 13.24 ms | 1.38 | 48 / 448 |
| i7-13700KF | 4 | 5.15 ms | 8.36 ms | 1.67 | 0 / 448 |
| i7-13700KF | 6 | 4.20 ms | 6.77 ms | 1.88 | 0 / 448 |
| i7-13700KF | 8 | 4.15 ms | 5.86 ms | 2.13 | 0 / 448 |

## OpenVINO mono with mixed cores or SMT available

| CPU | Threads | Mean call | Mean run p99 | CPU cores | Over budget |
|---|---:|---:|---:|---:|---:|
| Xeon E-2236 | 6 | 5.43 ms | 14.14 ms | 3.28 | 29 / 448 |
| Xeon E-2236 | 8 | 5.24 ms | 14.29 ms | 3.17 | 16 / 224 |
| Xeon E-2236 | 12 | 5.02 ms | 15.63 ms | 3.04 | 8 / 224 |
| Xeon E3-1271 v3 | 4 | 6.80 ms | 8.54 ms | 2.68 | 0 / 448 |
| Xeon E3-1271 v3 | 6 | 6.75 ms | 8.64 ms | 2.66 | 0 / 224 |
| Xeon E3-1271 v3 | 8 | 6.75 ms | 8.32 ms | 2.65 | 0 / 224 |
| i7-13700KF | 4 | 5.02 ms | 8.11 ms | 1.61 | 0 / 640 |
| i7-13700KF | 8 | 4.09 ms | 6.84 ms | 2.13 | 0 / 640 |
| i7-13700KF | 12 | 4.49 ms | 5.98 ms | 3.42 | 0 / 320 |
| i7-13700KF | 16 | 4.69 ms | 6.82 ms | 4.05 | 0 / 320 |

## OpenVINO mono on the i7 validation clip

| CPU | Threads | Mean call | Mean run p99 | CPU cores | Over budget |
|---|---:|---:|---:|---:|---:|
| i7-13700KF | 3 | 5.97 ms | 10.91 ms | 1.47 | 22 / 640 |
| i7-13700KF | 4 | 5.13 ms | 8.35 ms | 1.68 | 0 / 640 |
| i7-13700KF | 6 | 4.30 ms | 6.69 ms | 1.87 | 0 / 640 |
| i7-13700KF | 8 | 4.13 ms | 6.37 ms | 2.10 | 0 / 640 |

## OpenVINO with two independent stereo channels

| CPU | Threads | Mean call | Mean run p99 | CPU cores | Over budget |
|---|---:|---:|---:|---:|---:|
| Xeon E-2236 | 4 | 8.52 ms | 20.55 ms | 3.36 | 5 / 224 |
| Xeon E-2236 | 6 | 7.41 ms | 9.62 ms | 4.45 | 2 / 224 |
| Xeon E3-1271 v3 | 3 | 13.54 ms | 14.76 ms | 3.81 | 224 / 224 |
| Xeon E3-1271 v3 | 4 | 12.16 ms | 13.92 ms | 4.56 | 224 / 224 |
| i7-13700KF | 4 | 9.79 ms | 16.78 ms | 3.17 | 141 / 640 |
| i7-13700KF | 6 | 7.92 ms | 12.56 ms | 3.59 | 30 / 640 |
| i7-13700KF | 8 | 8.45 ms | 12.55 ms | 4.07 | 50 / 640 |

## ONNX Runtime mono

| CPU | Threads | Mean call | Mean run p99 | CPU cores | Over budget |
|---|---:|---:|---:|---:|---:|
| Xeon E-2236 | 2 | 7.66 ms | 14.26 ms | 1.19 | 7 / 224 |
| Xeon E-2236 | 4 | 6.93 ms | 19.33 ms | 1.66 | 9 / 224 |
| Xeon E-2236 | 6 | 6.75 ms | 21.94 ms | 2.07 | 10 / 224 |
| Xeon E3-1271 v3 | 2 | 9.62 ms | 10.23 ms | 1.52 | 2 / 224 |
| Xeon E3-1271 v3 | 3 | 8.69 ms | 9.43 ms | 1.82 | 1 / 224 |
| Xeon E3-1271 v3 | 4 | 8.34 ms | 9.76 ms | 2.13 | 1 / 224 |
| i7-13700KF | 4 | 6.32 ms | 9.26 ms | 1.67 | 0 / 640 |
| i7-13700KF | 6 | 5.32 ms | 7.98 ms | 1.83 | 0 / 640 |
| i7-13700KF | 8 | 6.14 ms | 12.56 ms | 2.57 | 21 / 640 |

## Reading the data

Each table gives the mean callback duration and mean of run-level 99th
percentiles. Over-budget counts pool the measured calls. They count
individual calls longer than 10.67 ms, excluding backlog. Most physical-core
mono OpenVINO settings were tested twice in reversed order. Each Xeon
also had two physical-core-count trials with SMT available and a single
trial at each higher setting. Other short tests are exploratory.

In the CSV, pc denotes performance cores, hybrid adds efficiency cores,
synthetic denotes the i7 test on the common input, physical denotes
one logical CPU per physical core on a Xeon, and smt allows both logical
CPUs on Xeon cores. Cores lists the eligible CPUs, not the workers
actually active. The recorded CPU cost includes helper work and idle
spinning. load is the one-minute OS load average when collected.
Hash values are short SHA-256 prefixes per rendered channel where retained.
Compare hashes only within the same machine, runtime, input and layout.
A different CPU can select different numerical kernels.
