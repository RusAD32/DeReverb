# Concurrent CUDA playback in DeReverb

18 December 2026 · [GPU setup](../../gpu-acceleration.md) · [Timings](timing.csv) · [Per-clip scores](quality.csv)

## What changed

On Linux, two stereo Maximum instances now allocate two CUDA graph sessions
instead of four. Each track keeps its own session, stream and submission
thread. Left and right already run sequentially within a track. The graph
can serve both because the active channel restores its recurrent bank when
the stream revision changes. Its delay lines, room estimator, correction
filter and saved room live outside the graph. The linked dual-mono path
still skips the second inference. Mono tracks already allocated one graph.

No model weights, numerical precision, latency, parameters or project format
changed. This applies to automatic Linux CUDA graph selection with the default
wait policy. The explicit graph and blocking-wait environment overrides
keep the old behavior for troubleshooting.

## Audio and room isolation

We used 24 twelve-second mono inputs at 48 kHz drawn from the balanced full
panel, 15 speakers and 24 distinct impulses. Each room size has four measured
and four simulated responses. The comparison used synchronous processing,
Auto Learn and the Full room filter where supported. Fast has no learned
room. The quality window is samples [256000, 448000) after delay compensation.
The relative waveform error uses all 576000 samples, including startup,
and is 20 log10 of the RMS difference divided by CPU output RMS. The
scores below apply to this subset only. Lower reconstruction score is better.

| Model | CPU score | GPU score | CPU SI-SDR (dB) | GPU SI-SDR (dB) | Worst absolute SI-SDR change (dB) | Median waveform error (dB) |
|---|---:|---:|---:|---:|---:|---:|
| Fast | 0.1849930 | 0.1849930 | 2.43367 | 2.43367 | 0.000009 | −113.3 |
| Quality A | 0.1267703 | 0.1267717 | 6.03010 | 6.02993 | 0.001829 | −79.3 |
| Quality B | 0.1266737 | 0.1266735 | 5.98224 | 5.98215 | 0.002669 | −77.9 |
| Maximum | 0.1095275 | 0.1095290 | 7.42374 | 7.42376 | 0.002864 | −87.6 |

The CPU reference used the default Linux CPU path and the same inputs.
The original GPU comparison ran four independent mono processors at a time.
All 24 Maximum channels were then rerun as pairs of concurrent stereo
processors with different rooms on each side. All matched the original GPU
samples exactly. For the other three models the execution path is unchanged.

- The first four mono examples for each model matched their solo CUDA renders
  and serialized project state byte for byte.
- Freezing and resetting one processor midway through rendering changed its
  output. The other processors retained their exact audio and state. This
  test covered all three models with room learning.
- For Maximum we also checked identical stereo, two distinct channels, and
  identical inputs splitting into different channels after six seconds.
  The split matched the original build in audio and saved state.

## Test method

The [harness](../../Tests/MultiInstanceBenchmark.cpp) instantiates the same
JUCE processor as the VST3 in one process. It waits for the requested device
and checks its route again after rendering. The machine was a Core i7-13700KF
with an RTX 3060 12 GB. Host workers were restricted to one hardware thread
per performance core. A separate GPU evaluation was running, so timings
describe contention and vary with its workload. No editor, audio hardware
or REAPER anticipative processing was involved.

Setup includes reading the input and initializing processors. The render
column covers 12 s plus the latency flush, which is 84992 samples for Maximum.
Steady-state CPU and deadline statistics exclude the first six seconds.
Process CPU counts all threads relative to one core. Each paced block starts
on a common clock, and the timing ends when every track returns. This includes
scheduler jitter and the coordination cost of the harness. A late block
indicates risk to playback. A DAW may schedule the same work differently.
VRAM is the highest sampled GPU memory for the test process from nvidia-smi.

## Maximum timing results

The table shows peak sampled process memory, time for an offline render
(mean of two paired trials), and late group callbacks for paced playback.
All four stereo channels in the two-track case carried distinct inputs.

| Test | Original | Updated |
|---|---:|---:|
| 2 stereo, offline, memory | 926 MiB | 546 MiB |
| 2 stereo, offline, render | 5.230 s | 5.116 s |
| 2 stereo, 128 samples | 216 / 2914 | 242 / 2914 |
| 2 stereo, 256 samples | 0 / 1457 | 0 / 1457 |
| 2 stereo, 512 samples | 0 / 728 | 0 / 728 |
| 4 stereo, 512 samples, memory | 1744 MiB | 990 MiB |
| 4 stereo, 512 samples | 1 / 728 | 1 / 728 |

An additional four-track run (heavy) had three late blocks out of 728.
The variance between runs is large enough that there is no convincing speedup.
The reliable benefit is lower VRAM per stereo instance. At 512 samples the
paired four-track process CPU readings were 86.6% and 89.1% of one core.
The processor can submit the last hop early, so the DAW's callback meter
can show a smaller number. Small blocks give that work less time to finish.

For four stereo tracks, increasing the block to 1024 gave 4 / 364 late
groups. Each callback needs two model hops, and only the last is eligible
for early submission. With four dual-mono tracks at 512, the count fell
to 0 / 728 and process CPU was 41.9% of one core. All paced renders
matched their offline references exactly.

## Alternatives checked

- One shared graph for all four mono Maximum tracks serialized their work.
  An exploratory render took 7.02 s versus 4.15 s with separate sessions.
- Restoring the two Wide models' preview queues when switching channels raised
  CPU use. One experimental Quality A initialization also failed CUDA capture.
  Fast had little measurable benefit. These three models retain the original path.
- Direct submission from changing host threads and manual graph capture hit
  CUDA capture errors. Expanding one-step GRUs into individual ONNX operations
  reduced memory but slowed rendering. Enabling TF32 gave no clear speedup.
  None of these trials changed the shipped model or execution precision.

## Repeat the isolation test

Build the optional target with Linux CUDA, the local four-model set and
DEREVERB_BUILD_TESTS enabled. Supply a directory containing 0.f32 through
3.f32, each 576000 raw mono float32 samples at 48 kHz. Use four distinct
reverberant voice clips with enough early speech to learn a room within
six seconds. The helper uses a temporary settings directory and deletes
its renders when it finishes.

```sh
cmake --build build --target DeReverbMultiBenchmark
python3 validation/gpu-multi-20261218/check.py build/DeReverbMultiBenchmark /path/to/inputs --model D
```

For direct timings place the inputs in ./input and run from a separate
working directory with a private HOME. The final argument is an output
prefix, or a dash to skip file writes. Two stereo tracks read four files.
The raw RESULT fields follow the timing CSV from model through delay_samples,
then include the device status. The sample audio and learned rooms stay local.

```sh
HOME="$PWD/home" /path/to/DeReverbMultiBenchmark D gpu live 2 stereo 512 0 -
```
