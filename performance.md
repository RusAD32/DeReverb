# Trained FastEnhancer checkpoint comparison — 2026-10-24

Both user checkpoints use the same 48 kHz Small architecture. The best file is
from update 1,900; latest is from update 128,000. Every tensor is finite; all
144 model-state tensors differ between the files. The saved best loss is
0.0308092 in both. Source revision and architecture configuration are verified
against their embedded training contracts. The downloaded original 48 kHz
initialization checkpoint also matches the recorded SHA256 exactly.

Each model has 209,683 training parameters, or **207,282 deployment parameters**
after the author's weight-normalization removal and BatchNorm folding. Each
exported FP32 spec-to-spec ONNX graph is **873,417 bytes**. File sizes of the
full checkpoints (8/23 MB) include training state and provenance and must not
be treated as inference weight sizes.

Candidate reference inference; the VST remains on its existing model.

M3 Pro / arm64 macOS, mono 48 kHz, the same three-second synthetic nonzero
input, median of three warm processing runs:

| Model | Neural threads | CPU ms per audio second | Wall RTF |
|---|---:|---:|---:|
| FastEnhancer Best, step 1,900 | 1 | 53.0 | 0.053 |
| FastEnhancer Latest, step 128,000 | 1 | 53.0 | 0.053 |
| DPDFNet-2 | 1 | 115.6 | 0.116 |
| DPDFNet-8 | 1 | 310.4 | 0.310 |
| UVR-0.7-112 | 2 | 1499.2 | 0.774 |
| UVR-0.7-64 | 2 | 1503.4 | 0.777 |
| UVR-0.6 | 4 | 2856.2 | 0.744 |

FastEnhancer uses Python/ONNX frame calls plus PyTorch STFT/ISTFT in this
reference; DPDFNet/UVR use the existing native renderer including its PDC flush.
Model/session loading is excluded from processing timers. These are deployment
feasibility comparisons across these implementations, not architecture lower
bounds or REAPER CPU percentages. Both trained checkpoints have effectively
the same cost: about **2x less CPU than DPDFNet-2**, **6x less than DPDFNet-8**,
and **28x less than optimized UVR** on this fixture. Native C++ integration of
FastEnhancer is pending.

The exporter carries all three GRU states between frames: each is float32
[1,48,48], totaling 27,648 bytes. Batch/streaming PyTorch-vs-ONNX waveform errors
are below 5e-7 across the tested 1/2/4-thread settings. One thread gives the
lowest total CPU use; typical network frames cost about 0.54 ms for a 10.667 ms
hop budget. More threads offer little wall-time benefit and increase CPU work.
The 1,024-sample analysis window is 21.33 ms; this model needs no UVR-style
multi-second context buffer. Actual VST PDC still requires adapter/alignment
validation and is not measured by this reference benchmark.

## Speech quality smoke test

Three EARS demonstration speakers, each with dry input, a direct-plus-three-
early-echo RIR, and a diffuse-tail room RIR: nine conditions. Speech is cropped
to four seconds, faded, peak-normalized to 0.18 and followed by one second of
silence. No noise is added. Every model receives the same signals. These are
out-of-corpus, artificial-room checks rather than the training validation set.
SI-SDR measures waveform similarity with its standard gain projection; it is
not a listening score. Main scores do not automatically time-align outputs.

| Check | Initial denoiser | Best | Latest |
|---|---:|---:|---:|
| Dry speech SI-SDR, dB (higher preserves waveform better) | 49.10 | 24.38 | 1.95 |
| Early-echo SI-SDR improvement, dB | -0.00 | -0.57 | -6.61 |
| Room-tail SI-SDR improvement, dB | -0.54 | +0.37 | -6.44 |

`latest` introduces substantial dry-speech error; `best` preserves it better
but has no consistent dereverb improvement in these six wet cases. The same
behavior occurs in PyTorch reference inference, which numerically matches the
streaming export. A dry-level sweep at peaks 0.05/0.18/0.5 and a ±2,048-sample
correlation-lag check leave this concern unresolved: simple gain or delay
compensation does not explain latest's errors. Keep both files; best is the
safer listening candidate. The current results do not establish a production-
ready dereverberator. One example improves at high RMS in an additional RMS
sweep, but latest remains poor on the other two. Training-specific preprocessing
is unverified: the custom adapter/evaluation code was not provided, so replaying
these signals through that exact path is important before attributing a cause.

The training contract records 25% identity examples and 32 validation examples;
the actual manifest/pairs and validation report were not supplied here. A useful
next check is to replay these saved dry/early/room WAVs through the training
machine's evaluation path, then audit the validation coverage and actual target
alignment/gains before extending training or selecting latest by update count.

## Reproduction and local artifacts

- Descriptive checkpoint copies: `Dependencies/fastenhancer-evaluation/checkpoints/`.
- Reusable ONNX exports and hashes: `Models/fastenhancer_pilot_manifest.json`.
- All results: `validation/fastenhancer-pilot-comparison-2026-10-24.json`.
- Listening WAVs: `validation-output/fastenhancer-comparison/`.
- Export/streaming benchmark: `scripts/benchmark_fastenhancer_checkpoints.py`.
- Native comparisons, synthetic RIR recipe and diagnostics: `scripts/compare_fastenhancer_audio.py`.

The checkpoint benchmark downloads the pinned author source if absent. Supply
`--config` with the exact training architecture YAML and `--checkpoints` with
the desired local files. Dependencies are pinned in
`scripts/requirements-fastenhancer-benchmark.txt`. The comparison script's defaults use the renamed
copies and original release config downloaded into Dependencies. Its native
UVR calls need the same CPU JIT permissions as the current plugin. EARS demo
speech is CC BY-NC 4.0, used only for local evaluation; WAVs are separate from
the plugin and are not pushed to the repository. Attribution and modifications
are recorded in the listening folder's SOURCES.txt.

Earlier plugin measurements below remain unchanged.

---

# CPU performance — optimized FP32 prototype 0.7

Version 0.7 keeps the same weights and context windows, partitions the ONNX
waveform graph, and runs only the neural mask network on OpenVINO CPU FP32.
ONNX Runtime retains analysis and synthesis on one thread; these transforms
were cheap there and very slow/incorrect through the full OpenVINO graph on
this ARM machine. Both crops of the split pipeline match the original graph
within 8e-8 peak amplitude in the runtime probe. No quantized model is shipped.

On the M3 Pro, a three-second 48 kHz mono fixture, including the same PDC flush,
produced the following renderer measurements. Model load, compilation and
warmup occur before these processing timers:

| Version | Neural threads | Processing wall s | Process CPU s |
|---|---:|---:|---:|
| 0.6 ONNX Runtime | 4 | 2.235 | 8.589 |
| 0.7 OpenVINO + ORT DSP | 2 | 2.386 | 4.617 |

This is **46.25% less CPU / 1.86x lower CPU cost**, while wall time is slightly
longer. Both finish each isolated call within the realtime budget. The 24-bit
rendered outputs differ by at most one LSB (1.1921e-7). This is not a measured
fourfold gain and is not an Intel/REAPER benchmark. See
`validation/uvr-comparison-0.7-macos-arm64.json`.

The raw waveform microbenchmark measured approximately:

| Runtime | Threads | Wall s/call | CPU s/call |
|---|---:|---:|---:|
| ONNX Runtime full graph | 4 | 0.251 | 0.964 |
| Split FP32 pipeline | 1 | 0.493 | 0.497 |
| Split FP32 pipeline | 2 | 0.262 | 0.507 |
| Split FP32 pipeline | 4 | 0.149 | 0.550 |

Each call produces 417.96 ms of audio. One thread does not sustain realtime on
this Mac. Two threads minimize CPU among the tested realtime configurations;
four give additional scheduling margin, useful for independent true stereo.
CPU pinning is disabled to let the OS schedule separate instances. OpenVINO
primitive caches are warmed before the first audio deadline. Its compilation
and warmup increase preparation cost. Dataset generation and Python are absent
from runtime; no GPU, NPU or AUTO plugin is bundled.

Concurrent **offline** two-thread render jobs on the same fixture:

| Instances | Per-instance processing wall s | Maximum worker packet ms |
|---:|---:|---:|
| 1 | 2.382 | 268 |
| 5 | 3.693–3.798 | 447 |
| 8 | 5.394–5.567 | 646 |

Outputs match exactly across these jobs, but the loaded packet times exceed
the roughly 366 ms scheduling margin. These runs do not certify five/eight
live instances on this Mac. Intel i7-13700KF/CachyOS capacity still requires
measurements; these costs must not be translated directly to REAPER's CPU %.
The report includes model startup separately in batch wall time.

Reproduce the runtime probe with `scripts/benchmark_uvr_runtime.py` and the
native concurrent probe with `scripts/benchmark_inference_threads.py --model
112 --threads 2 --instances 1 5 8 speech.wav`. Full results are preserved in
`validation/uvr-runtime-0.7-macos-arm64.json` and
`validation/uvr-concurrency-0.7-macos-arm64.json`. The prior implementation can
be built using `DEREVERB_UVR_OPENVINO=OFF` and `DEREVERB_UVR_THREADS=4`.

The earlier 0.6 and DPDF measurements below are historical.

---

# CPU performance — UVR comparison 0.6

The current plugin uses UVR-De-Reverb-aufr33-jarredou at 44.1 kHz. Both modes
run the same 160-frame graph once per 32 frames / 417.96 ms of output.
The complete float32 ONNX waveform graph on this M3 Pro measured about
881 ms with one inference thread and 247 ms with four threads (one warmup,
four timed calls). These include spectral analysis, the network and waveform
reconstruction. Four threads are the UVR default; `DEREVERB_UVR_THREADS` changes
that independently of the retained DPDF setting.

This is an audio audition prototype, substantially heavier than the former
DPDF modes. A 247 ms four-thread wall time is not 247 ms of total CPU time:
it can occupy several cores. Sustaining five/eight instances, true stereo and
Linux/13700KF performance are not established by this single-instance test.
Threads stop spinning between calls. Mono and exact dual-mono use one call;
independent stereo channels run sequentially and may exceed realtime capacity.

The native scheduler uses 4-frame / 52.24 ms packets while the backend caches
each 32-frame prediction. A complete standard-mode window is available at
57,600 input samples. Its first output is due at 73,728 samples, leaving about
366 ms of wall time for inference without increasing the shared PDC. Further
packets read the cached output; they do not rerun the model. Mode switching and
the residual output also add no network calls. ONNX scratch work is worker-side.

For target measurements, use the renderer's `threads` argument (1/2/4), its
paced realtime flag, and check late/dropped counters and output parity. The
JSON distinguishes wall time, process CPU time and reported PDC. At 48 kHz the
host boundary adds r8brain buffering. Numerical validation results live in
`validation-output/uvr/validation.json` after running `scripts/validate_uvr.py`.

The earlier DPDF measurements below are retained as historical context.

---

# CPU performance — prototype 0.5

The user tests recorded dialogue on CachyOS, Intel i7-13700KF, with REAPER
converting mono sources to dual-mono stereo tracks; typically five instances,
occasionally eight. The corrected Economy model is subjectively usable. Exact
digital-zero gaps are common between edited phrases. These facts change the
priority from finding a bigger model to reducing redundant and idle processing.

## Exact dual-mono optimization

The old stereo path ran two independent networks even on identical channels.
The new path runs one while both input histories are bit-identical. On the first
different hop, it copies the neural, analysis and synthesis histories **before**
processing that hop and continues independently thereafter. It does not relink
merely because current inputs become equal: their recurrent histories can still
differ. Stream resets can link them again. Mode transitions are copied too.

Five-second stereo renders, one inference thread, local arm64 Mac Release build:

| Model/rate | Independent L/R | Optimized dual-mono | Speedup |
|---|---:|---:|---:|
| Economy, 48 kHz | 1.118 s | 0.591 s | 1.89× |
| Economy, 44.1 kHz | 1.167 s | 0.573 s | 2.04× |
| CPU, 48 kHz | 3.260 s | 1.584 s | 2.06× |
| CPU, 44.1 kHz | 3.201 s | 1.624 s | 1.97× |

All outputs were identical to the independent baseline in these 24-bit WAV
comparisons. Split/rejoin cases also matched exactly; unrelated stereo retained
roughly the old processing cost. Separate actual-model tests require exact float
output equality when copying during Economy, CPU and a mode crossfade. Scheduler
tests verify the expected reduction in backend calls and no relinking after
histories diverge. These measurements isolate DSP; they exclude processor-level
silence suspension. They do not predict exact REAPER CPU percentages on Intel.

Reproduce after generating the reference fixture:

```sh
.venv/bin/python scripts/validate_reference.py --model 2
.venv/bin/python scripts/validate_dual_mono.py
```

## Digital-zero suspension and tails

Only an exact zero on every input channel counts as silence. The processor waits
for the reported tail to drain and output to become zero, then skips inference.
It checks each sample to wake at the first nonzero input; no amplitude threshold
is used. A fresh recurrent stream starts there, with the existing PDC latency.
This intentionally clears context across long edited gaps. It is not equivalent
to continuously evolving the network through every silent frame; the next clip's
subjective startup should still be checked in REAPER. The Reverb/delta path does
not run an additional network.

Latency previously doubled as the reported tail. That omitted deep-filter
support beyond the nominal delay. Native 48 kHz now reports a conservative
160 ms tail while retaining 120 ms PDC. Other rates include model support and a
conservative bound on the linear-phase resamplers' FIR support. The tail tests
render a non-hop-aligned end followed by zeros, in both models:

| Rate | Latency | Reported tail | Longest measured tail, 24-bit output |
|---|---:|---:|---:|
| 44.1 kHz | 160 ms | 255.44 ms | 198.37 ms |
| 48 kHz | 120 ms | 160 ms | 158.40 ms |
| 96 kHz | 150 ms | 222.81 ms | 187.61 ms |

The bounds include availability buffering and are deliberately conservative.
Host suspension behavior still depends on REAPER's settings. Internal skipping
does not depend on the host detecting silence. The realtime worker still has a
light polling wakeup; sleeping means no neural work, not zero process overhead.
Regression tests cover sleeping, waking on 1e-12 input, dry reconstruction at
sample-exact PDC, and equivalent sleep/wake output with 257/4097-sample blocks at
44.1/48 kHz.

A loaded-VST3 five-second digital-zero comparison gave prefetch total process
CPU of **1.226 CPU-seconds in 0.4 versus 0.0493 in 0.5**. Paced realtime totals
were **2.255 versus 0.188 CPU-seconds**. Measurements include initial tail drain,
worker polling and the test host; they are not steady-state neural work or
predictions of host-meter percentages. Both versions produced the same zeros.
Reproduce with the factory test executable's `--profile-zero` argument.

## More inference threads

`DEREVERB_INFERENCE_THREADS=1|2|4` selects the compiled session thread count.
The graph is sequential, with parallelism inside supported operators. Threads
briefly spin between small operators, with a 200 µs cap, and stop spinning when
Run completes. Inactive sessions do not keep cores busy. Separate instances can
already execute on separate host cores.

A local five-second dual-mono Economy render gave:

| Threads/session | Processing wall time | Total process CPU |
|---|---:|---:|
| 1 | 0.564 s | 0.564 CPU-seconds |
| 2 | 0.482 s | 0.948 CPU-seconds |
| 4 | 0.446 s | 1.728 CPU-seconds |

Two threads reduced processing time by about 15%, four by about 21%, with higher
total CPU cost. With five/eight concurrent renderer processes, this local Mac
became slower with extra per-session threads. This is a hardware/scheduling
measurement, not a reason to rule out a benefit on the user's 13700KF. The
single-thread default is retained while making the alternatives testable.
Threaded outputs differed from the one-thread baseline by at most 1.20e-7 in the
fixture. Runs are short and order/frequency effects can affect the timing.

Use `scripts/benchmark_inference_threads.py speech.wav --instances 1 5 8` with
the Linux renderer path. It reports individual processing wall times and summed
CPU-seconds; batch wall time also includes startup. Separate processes are an
approximation to host-parallel instances, not a DAW benchmark. Linux has not been
built or profiled on this development Mac.

## Remaining model cost

The ONNX graph is already optimized by ONNX Runtime. A diagnostic ORT profile
shows substantial GRU, dense matrix and convolution cost alongside many small
reshape/transpose/dispatch operations. Increasing thread counts does not remove
that work. A fused native implementation or quantized model could reduce it, but
quantization needs speech-quality validation and actual Intel measurements;
there is no assumed tenfold gain. No weight precision or model was changed here.

## FastEnhancer refinement quality check — 2026-10-24

The restarted run is learning, and does not reproduce the severe degradation of
the previous step-128000 checkpoint. Keep this run and both new checkpoints;
there is no evidence that another reset to the pretrained weights is necessary.
However, the improvement does not generalize consistently enough to recommend
unattended completion or deployment. Audit the training/evaluation preprocessing
and add external rooms/speakers to validation before spending the remaining run.
Continuing to the next validation checkpoint is reasonable; a full restart is
not the first remedy.

The new `best` is step 13000, `latest` step 15000. Both have finite weights,
match the pinned architecture, and export with passing PyTorch/ONNX parity.
FP32 deployment size and CPU cost remain approximately 0.87 MB and 0.054
CPU-seconds per audio second on this M3 Pro; these are not REAPER measurements.
The descriptive checkpoint copies are under
`Dependencies/fastenhancer-evaluation/checkpoints/refinement_2026-10-24_seed24680/`.

The supplied initial/best validation JSON reports contain the same 256 examples,
including matching crops, gains and input SI-SDR. Wet speech improves from
-7.96 to -1.23 dB output SI-SDR: +6.74 dB, with 184/192 examples improving.
Compared with unprocessed wet input, the supplied best report improves by
5.34 dB on average, with 186/192 examples improving. Dry output SI-SDR remains
high, averaging 43.71 dB (initial 45.51 dB). The reports do not contain checkpoint
hashes or steps, so they cannot be definitively matched to the supplied 13000-step
weights. The objective changed from the previous run; raw loss values across
the two runs are not comparable.

Independent tests use the published inference path, without any assumed
training-specific normalization: 9 repeated cases on three EARS demo speakers,
plus 36 additional cases on six speakers, including quiet/loud dry speech,
early echoes, and short/long simulated rooms. The six additional source hashes
do not occur in the checkpoint's training-file manifest. This is a small
synthetic smoke test, not a perceptual listening study or a representative
benchmark of real rooms.

Mean STOI on the six additional speakers (higher is better):

| Condition | Input | Old best, 1900 | New best, 13000 | New latest, 15000 |
|---|---:|---:|---:|---:|
| Dry, normal level | 1.000 | 0.986 | 0.988 | 0.989 |
| Dry, quiet | 1.000 | 0.968 | 0.983 | 0.989 |
| Early echoes | 0.907 | 0.894 | 0.878 | 0.882 |
| Short room | 0.881 | 0.874 | 0.862 | 0.863 |
| Long room | 0.720 | 0.751 | 0.764 | 0.762 |

The new latest is generally preferable to new best on this external suite, but
does not dominate it or the old best on every condition. Long-room intelligibility
improves despite worse SI-SDR; phase-sensitive waveform error alone would give
an incomplete verdict. Early/short-room STOI and spectral errors are worse,
so those failures also cannot be dismissed as a waveform-metric artifact.
Dry normal-level SI-SDR is 18.98 dB for new latest versus 20.73 for old best and
1.79 for old latest. High dry STOI does not establish transparent audio quality
or prove that individual consonants are preserved.

Before deciding on further training, compare the exact refinement adapter's
normalization, RIR direct-path trimming/alignment, target gain, and streaming
state handling with the published inference path. These are audit targets,
not diagnosed bugs. Include held-out early-reflection cases and diverse source
recordings in validation, and listen to the saved comparisons. No subjective
listening assessment was performed here. Preserve both 13000/15000 checkpoints
rather than trusting the training loss alone to pick the deployment model.

Detailed metrics and checkpoint provenance:
`validation/fastenhancer-refinement-comparison-2026-10-24.json`.
Run `scripts/check_fastenhancer_refinement.py`, followed by
`scripts/score_fastenhancer_refinement.py --initial-validation PATH --best-validation PATH`
in the pinned benchmark environment after generating the checkpoint exports and
the previous comparison fixtures. Local listening WAVs and the listening ZIP in
`build/package/` contain EARS CC BY-NC 4.0 material and are excluded from Git.

## Completed FastEnhancer training — 2026-10-25

Evaluated Downloads `best (1).pt` (step 103000, SHA256
`2d8a4e5a95477c68db361d09de3f6623e0e3cfe2395f99425a57e9f07758612f`)
and `latest (1).pt` (step 128000, SHA256
`c90bc39f9e82c2948485c6e50061432e5d4ba10695dffbc06fe66e7cdb4323b3`).
Frozen descriptive copies are in
`Dependencies/fastenhancer-evaluation/checkpoints/refinement_full_2026-10-25_seed24680/`.
Both strictly load into the same architecture, have finite weights, and pass
full-waveform PyTorch versus one-frame-stateful ONNX checks at 1/2/4 threads.
Maximum waveform disagreement in the export fixture is below 1.1e-7.
Both remain 209683 training / 207282 deployment parameters and 873417-byte
FP32 ONNX files. The 27.6/30.7 MB checkpoint sizes include optimizer/RNG/training
history, rather than representing a larger deployment network.

Local M3 Pro CPU measurements include STFT/ISTFT and Python frame-call overhead,
mono 48 kHz, three timed repetitions of three seconds after warmup. These short
measurements do not establish realtime deadlines, plugin latency, or REAPER CPU
percentages on Intel. Core model cost is unchanged from preliminary checkpoints.

| Checkpoint | Threads | Wall seconds / audio second | CPU seconds / audio second |
|---|---:|---:|---:|
| Best 103000 | 1 | 0.0525 | 0.0525 |
| Latest 128000 | 1 | 0.0528 | 0.0528 |
| Best 103000 | 2 | 0.0502 | 0.0791 |
| Latest 128000 | 2 | 0.0501 | 0.0788 |
| Best 103000 | 4 | 0.0561 | 0.1133 |
| Latest 128000 | 4 | 0.0565 | 0.1140 |

At one thread, network-frame p95 is 0.59/0.60 ms for best/latest, against a
10.67 ms audio hop. One thread remains the CPU-efficient choice here. Archived
measurements of the earlier FastEnhancer checkpoints are approximately
0.053–0.054 CPU-seconds/audio-second; this is a historical comparison, not an
interleaved timing experiment. No plugin code was changed or installed.

Quality uses the exact same 45 saved fixtures from October 24, without
regenerating or changing reference/input WAVs. Earlier models' outputs are
retained; the two full-cycle models are run anew with reset state per case.
Source hashes remain absent from the supplied training manifest. As before,
these are synthetic-room smoke tests, not real-room validation or listening.
No new official validation report was supplied with these weights; the earlier
initial/best validation results must not be attributed to these checkpoints.

Mean STOI on the six additional speakers, higher is better:

| Condition | Input | Preliminary latest 15000 | Full best 103000 | Full latest 128000 |
|---|---:|---:|---:|---:|
| Dry, normal | 1.000 | 0.989 | 0.991 | 0.991 |
| Dry, quiet | 1.000 | 0.989 | 0.991 | 0.990 |
| Dry, loud | 1.000 | 0.986 | 0.990 | 0.991 |
| Early echoes | 0.907 | 0.882 | 0.881 | 0.885 |
| Short room | 0.881 | 0.863 | 0.862 | 0.862 |
| Long room | 0.720 | 0.762 | 0.764 | 0.766 |

The additional training gives modest intelligibility-proxy gains, particularly
on loud dry speech, rather than a consistent improvement in dereverberation.
Early/short-room output remains below the unprocessed input on STOI. On the
three original speakers, room STOI is 0.767/0.772 versus preliminary latest
0.770 and current UVR 0.806. No confidence intervals or subjective preferences
are inferred from these small differences.

Waveform/spectral tradeoffs remain: on the six extra speakers, full best/latest
dry normal SI-SDR is 19.54/17.96 dB, versus preliminary latest 18.98 dB;
quiet dry is 21.70/18.58 versus 18.95 dB. On the original three speakers, dry
SI-SDR falls to 16.42/15.91 from 19.57 dB. Full latest improves early STOI a
little, but early SI-SDR remains about 5 dB below input. High dry STOI alone
does not establish transparent sound. Phase-sensitive SI-SDR alone also does
not establish perceived quality.

Keep both final checkpoints: latest has a slight edge in wet STOI, while best
preserves quiet dry speech better in waveform/spectral measures. There is no
clear overall winner. More steps alone are not supported as a remedy for the
generalization gap. Audit the refinement adapter/target definition against
deployment, and validate on more early-reflection and real-room pairs before
planning another run. The stored best loss improves only from 0.0248384 at the
preliminary checkpoint to 0.0241511 (2.8%); it is not a substitute for external
quality assessment. Contract metadata still specifies a 48000-update schedule;
both final scheduler states and last timing rows show LR 2e-7. This is an
observation, not evidence of a scheduler bug.

Reproduce with `scripts/benchmark_fastenhancer_checkpoints.py` using the frozen
copies and `--output validation-output/fastenhancer-full-2026-10-25/exports`,
then `scripts/evaluate_fastenhancer_full.py`, then
`scripts/score_fastenhancer_refinement.py --output validation-output/fastenhancer-full-2026-10-25`.
Detailed report: `validation/fastenhancer-full-comparison-2026-10-25.json`.
Listening ZIP: `build/package/FastEnhancer-full-listening-2026-10-25.zip`.
Checkpoints and EARS CC BY-NC 4.0 audio stay local and are excluded from Git.

## FastEnhancer DAW comparison build — 0.8

The plugin now embeds the completed step-103000 and step-128000 models behind
the existing backend interface. Native analysis uses a periodic Hann, centered
1024-point FFT with reflected startup, hop 512, and normalized overlap-add.
All three GRU caches persist across hops. Both checkpoints share 2560 samples
PDC at 48 kHz (53.33 ms): one hop of intrinsic transform delay and four hops
of worker allowance. At 44.1 kHz, PDC is 4410 samples (100 ms); at 96 kHz,
8640 samples (90 ms), including r8brain buffering. Native 48 kHz tail reporting
is 3584 samples (74.67 ms). Mode changes warm the incoming model for 29 hops
and crossfade for 10 hops, about 416 ms total; ordinary playback runs only one
model per independent channel. Clean/Reverb uses this same model output.

The native frontend agrees with the retained Python/ONNX benchmark WAVs across
18 renders (nine fixtures, both checkpoints): worst peak difference 1.214e-5
full scale and minimum signal-to-error ratio 83.61 dB. Startup is included.
The native KissFFT and PyTorch FFT use different FP32 rounding; equivalence is
numerical rather than bit-exact. Block sizes 257 versus 4097 and optimized
dual-mono state forks versus independent stereo give identical 24-bit rendered
WAVs at 44.1/48/96 kHz. Paced realtime output matches offline exactly in those
mono checks, with no late or dropped hops.

The four CTest suites pass: scheduler, host resampling, actual-model processor
and loaded VST3 factory. Processor checks cover both checkpoint selections
against direct backends, replay resets, stem reconstruction, bypass, silence
sleep/wake, mode-transition state forks, state recall, and supported rates.
The editor preview was inspected. These checks validate implementation and
loading, not subjective sound or Linux/REAPER performance.

Offline mono reference renders take about 0.26 CPU-seconds for five seconds of
audio, consistent with the earlier network measurements. The paced renderer
on this Mac consumed 2.26–2.33 CPU-seconds over about five seconds, much higher
than offline; scheduling, worker execution and wakeups make the offline number
an unreliable predictor of DAW CPU usage. The cause has not been established.
No late/dropped hops occurred, but Intel/REAPER CPU must still be measured.
The loaded-VST3 five-second dual-mono profile takes 0.179/0.180 CPU-seconds
offline/prefetch and 1.616 paced realtime, with sample-identical outputs.

Reproduce with `scripts/validate_fastenhancer_plugin.py` and
`ctest --preset macos-release-arm64`. Machine-readable native results are in
`validation/fastenhancer-0.8-macos-arm64.json`; model hashes are checked during
preparation and CMake configuration. The local Mac package contains the model
assets for a Linux source build, without training checkpoints or evaluation
audio. The plugin preserves its ID: use fresh instances, and retain the 0.7
binary for older projects whose mode values referred to UVR.

## Current checkpoints versus public models — 2026-10-26

Tested the current manifest: Small expressive-vocal v3 steps 3000/7750 and
original Medium expressive steps 36000/46750. No training or plugin code was
changed. The workload is 45 retained 48 kHz synthetic-room cases: nine core
cases from three EARS speakers (dry, early echoes, room), plus 36 from six
additional speakers (normal/quiet/loud dry, early echoes, short/long rooms).
Own models and DPDFNet run on all 45; UVR/MossFormer on the nine core cases;
RE-USE on the three p002 conditions only. Overlap with the latest training
corpora is unverified. This is a diagnostic, not a held-out leaderboard.

### Controlled CPU cost and common three-speaker quality test

M3 Pro/macOS, CPU FP32, mono, one inference thread. Native cost uses the median
of three three-second renders, excluding session preparation but including
transforms/PDC flush. This is throughput, not a REAPER percentage or realtime
scheduling guarantee. STOI is an intelligibility proxy; higher is better but
does not establish preservation of every intended sound. Main metrics use
known sample alignment without hidden lag or gain correction.

| Model | CPU seconds/audio second | Dry STOI | Early STOI | Room STOI |
|---|---:|---:|---:|---:|
| Small best 3000 | 0.057 | 0.991 | 0.898 | 0.773 |
| Small latest 7750 | 0.057 | 0.990 | 0.896 | 0.777 |
| Medium best 36000 | 0.212 | 0.988 | 0.924 | 0.829 |
| Medium latest 46750 | 0.214 | 0.989 | 0.925 | 0.833 |
| Public DPDFNet-2 | 0.117 | 0.992 | 0.905 | 0.807 |
| Public DPDFNet-8 | 0.327 | 0.986 | 0.900 | 0.836 |
| Public UVR, 112+32+16 | 1.499* | 1.000 | 0.914 | 0.806 |
| Public UVR, 64+32+64 | 1.503* | 1.000 | 0.914 | 0.803 |
| Public MossFormer2, fixed 15s | 0.242** | 0.992 | 0.920 | 0.785 |

*UVR CPU is the archived October 24 native OpenVINO/ORT measurement (two neural
threads), not a new interleaved timing run or a bound for other adapters. Its
retained audio is rescored on identical inputs. Existing plugin PDC is about
1.72 seconds at 48 kHz. Different window/overlap configurations change cost.

**MossFormer CPU is a fresh full-frontend 15-second measurement, one warmup and
three repetitions. Short files still incur a complete padded window, so a
five-second clip costs roughly three times as much per useful second. This
adapter is not a low-latency VST candidate. Primary results use stock Kaldi
dither=1, fixed seed. The export manifest's dither=0 adapter scored differently
on padded silence (room STOI 0.686 versus 0.785); it is retained separately and
is not used to judge the primary checkpoint result. Static padding also
differs from the author's dynamic short-utterance path.

Medium costs 3.72x Small here and improves synthetic dereverb. It also improves
preservation of the user's aspiration relative to Small, as measured below;
it must not be described as showing no relationship between better scores
and better preservation. It still falls short of the user's preferred Acon
result. DPDFNet-2 is cheaper than Medium but intentionally preserves early
reflections and does not consistently beat it here. DPDFNet-8 improves room
STOI at higher cost. UVR preserves these dry clips especially well, with the
previously rejected latency/cost tradeoff.

### Larger public references: one speaker, three conditions

All rows below use identical p002 signals. This is explicitly limited coverage,
not an Acon comparison. RE-USE uses the official whole-file frontend/network
with a previously validated float32 CPU selective-scan replacement. RT RE-USE
uses exit12 with zero look-ahead in its causal tensor implementation. No GPU
speed or optimized vendor CPU implementation is measured.

| Model | Dry STOI | Early STOI | Room STOI |
|---|---:|---:|---:|
| Small best | 0.984 | 0.877 | 0.747 |
| Medium best | 0.988 | 0.923 | 0.829 |
| DPDFNet-2 | 0.988 | 0.903 | 0.783 |
| DPDFNet-8 | 0.966 | 0.881 | 0.818 |
| UVR 112+32+16 | 1.000 | 0.913 | 0.791 |
| Real-time RE-USE exit12 | 0.998 | 0.970 | 0.877 |
| NemotronLabs RE-USE-laughter | 0.994 | 0.985 | 0.941 |

The stronger reference demonstrates a plausible quality target, but the tested
CPU research paths are orders of magnitude outside the current budget. They
are not architecture speed limits. Longer whole-file runs also cost more per
second than the earlier half-second probes. Some quality-only jobs shared
the machine with other diagnostics; their raw timings are approximate and
are excluded from the controlled CPU table. Earlier dense-operation counts
and streaming benchmarks remain in `model-evaluation.md`.

RE-USE-laughter also changes the dry waveform substantially (SI-SDR 8.21 dB
despite STOI 0.994, best global lag zero), whereas RT exit12 gives 27.92 dB.
High wet STOI therefore does not establish transparency. It must be auditioned
on all intended sounds before use as a teacher; its name alone does not prove
breaths/grunts/cries survive. Nemotron has OpenMDW-1.1 terms, while RT RE-USE
has separate noncommercial terms.

### Actual DAW renders and confirmed aspiration failure

The four user FLACs are mono 48 kHz/24-bit, 520660 samples (10.847 seconds) each,
with zero measured global lag relative to bypass. They include the same
post-slot EQ/compression/de-essing. This is an end-to-end chain comparison;
there is no anechoic reference, exact pre-slot signal, or pre-roll. No Acon
runtime measurement or agent listening assessment is claimed.

The user identifies 5.72–5.80s as intended aspiration. In its final 40 ms:

| DAW render | RMS level change versus bypass, 5.76–5.80s |
|---|---:|
| Acon DeVerberate 3 | -0.78 dB |
| Small best | -9.36 dB |
| Medium best | -5.93 dB |

Medium preserves more than Small but both attenuate it much more than Acon.
At 0.36–0.40s, changes are +0.01/-8.39/-1.77 dB for Acon/Small/Medium. Whole-file
RMS changes are only -0.23/-0.13/-0.14 dB, hiding this local error. At a quiet
interval (3.60–3.70s), Acon reduces energy 6.49 dB versus Small/Medium 0.19/0.17.
Energy alone cannot prove that all removed content is reverb; the user reports
Acon's result is preferable. Intended aspiration must survive dereverberation;
this is not a denoising objective or a special exception to it.

Public auditions on the bypass file change the processing order: dereverb runs
after the already applied post-effects. They are not a fair numerical Acon
ranking. In that order even our Small/Medium retain the aspiration, around
0 dB change. Gain sweeps -30.5 to +9.5 dB, gain undone after inference, do not
recreate the original loss. This prevents a confident diagnosis of absolute
level, architecture, initialization or runtime as its cause. The author's
initial denoiser also preserves the processed aspiration; that alone does not
establish that initialization caused the DAW failure.

### Next experiments, in priority order

1. Reproduce exact pre-slot input/pre-roll through direct inference and the
   loaded plugin, including silence resets. Separate learned behavior from
   runtime/context differences. A gain boost or code change is not proven here.
2. Audit the current pair generator and loss rather than just adding more
   non-verbal examples or epochs. The user already added such examples with
   moderate improvement. Confirm complete source targets, direct-path timing,
   shared gain, and absence of unintended early-reflection retention or
   preprocessing that strips aspiration. Their code is unavailable here;
   those are audit targets, not diagnosed defects.
3. Measure local preservation of aspiration/breaths/grunts/laughs/cries and
   onsets, in dry and reverberant pairs, including quiet sounds inside louder
   phrases. Audit per-frame/band loss contributions; whole-crop energy losses
   can underweight quiet events even when the examples exist. Test bounded
   relative losses/hard-example weighting and checkpoint constraints, alongside
   a separate reverb-removal score. Do not solve deletion by leaving all reverb.
4. Expand validation to real rooms, realistic DRR/coloration/mic distances and
   within-phrase dynamics. Avoid selecting checkpoints solely by scalar loss,
   STOI or ASR transcription. Synthetic scores cannot establish performance on
   the user's acted dialogue.
5. Evaluate a Small-sized student with actual 50–150 ms future context within
   the accepted latency budget. Current PDC mostly covers transforms/buffering;
   increasing it alone does not add network look-ahead. This needs a new trained
   context/target path. A validated RE-USE-laughter teacher is worth testing,
   subject to preservation checks and distillation/redistribution terms. Keep
   known clean targets authoritative instead of blindly copying teacher errors.
6. For CPU, benchmark 2/4/8-frame sequence exports with carried GRU state,
   reducing 94/150 calls per second. This adds tens of milliseconds buffering
   and may reduce dispatch overhead without retraining, but speed and sample
   equivalence must be measured: no promised 4x gain. Changing Medium's hop
   from 320 to 512 is different and needs quality validation/retraining.

[Acon's official page](https://acondigital.com/products/deverberate/) describes
deep-learning dialogue processing and a separate statistical early-reflections
filter; its architecture/training recipe are not public. A hybrid early-filter
approach is a research option, not a demonstrated quick patch.

Detailed metrics: `validation/public-model-comparison-2026-10-26.json`.
Local listening ZIP: `build/package/Public-dereverb-comparison-2026-10-26.zip`.
Actual-render plot: `validation-output/public-comparison-2026-10-26/user/daw-comparison.png`.
Audio/plots stay local and are not pushed to Git. Run
`scripts/benchmark_public_dereverb.py` phases sequentially against the retained
fixtures. RE-USE setup: `scripts/fetch_reuse_benchmark.py`; environment pins:
`scripts/requirements-public-benchmark.txt`. Model hashes, per-case coverage,
source identities, adapter qualifications and the user's level probe are in
the machine-readable report.


## 0.8.1: exact-input bug fix and silence suspension — 2026-10-26

The exact pre-slot `snippet_clean.flac` supplied after the comparison above
reveals a processor bug. The old silence path reset the transforms/recurrent
state and restarted its analysis grid at phrase boundaries. With no late or
dropped hops, Small Best attenuated the annotated aspiration at 5.76–5.80 s
by 11.96 dB and Medium Best by 9.00 dB. Continuous inference attenuated it by
only 0.005/0.032 dB. Changing only digital zeroes to 1e-12 prevented suspension
and matched continuous to one 24-bit step. This supersedes the earlier
uncertain diagnosis of that deletion; it does not prove residual reverb or
all preservation errors are solved, or establish parity with Acon.

The fix removes processor resets at zero boundaries for FastEnhancer. A new
Silence control selects Continuous, Pause after 1 s, or Pause after 2 s
(default). Pause feeds complete zero analysis frames through the network for
the selected tail, then skips neural inference and holds the existing GRU
memory. Transform history, overlap-add, resamplers and FIFO timing continue.
The next nonzero analysis frame resumes inference without an extra wake delay
or amplitude threshold. PDC remains 3,584 samples at 48 kHz for normal blocks.
Weights and active-speech inference are unchanged. Other backends retain their
existing silence handling.

### Validation against content and clean targets

All four checkpoints reproduce continuous inference on the original input to
one 24-bit step (blocks 257/4097; both Best checkpoints also paced realtime).
This recording is plugin input, not an anechoic target. An inserted 5.013 s
zero gap tests the annotated aspiration with enough silence to activate pause;
its report separately records continuous and one/two-second hold levels.

A separate diagnostic uses six clean-reference cases per checkpoint: dry
whisper, regular/loud speech, early echoes, short room and long room. Across
24 pairs, mean STOI is 0.9419 for hold-2s versus 0.9407/0.9410 for continuous
5/60 s. Mean SI-SDR is 11.68 dB versus 12.15/13.58 dB. Hold-2s has 611 active
40 ms frames over 6 dB below target, versus 484/322 for continuous 5/60 s
(see JSON for authoritative counts). These are mixed quality results, not
proof of transparent suspension. Quiet-frame energy measures also include
intended dereverberation; no single score determines success.

Replacing memory with a cached 200 ms neutral warm state improved average
synthetic scores (STOI 0.9477, SI-SDR 18.67 dB), but the native extended user
clip showed Medium Best aspiration attenuation of 1.59 dB versus about 0.03 dB
with hold-2s. That alternative was rejected for deployment. The default is the
conservative tested hold policy; Continuous remains available for comparison
and material where suspension sounds worse. Broader acted-vocalization listening
is still needed. No subjective listening judgment by the agent is claimed.

Native one/two-second hold tests across 5/10/30/60 s gaps produce identical
resumed phrases on a common-hop-aligned frame grid. This answers the long-gap
consistency question under controlled alignment; arbitrary gap lengths can
change the transform phase. Native output also agrees with an independent
Python policy reference. CTest passes engine, resampling, processor and VST3
factory suites; processor checks cover all four checkpoints, mono/dual-mono,
state persistence, non-finite output and scheduler counters.

### CPU savings

M3 Pro, mono 48 kHz, one inference thread; mean process CPU seconds over two
30 s digital-zero renders, excluding preparation and output encoding:

| Checkpoint | Continuous | Pause 1 s | Pause 2 s | Pause 2 s saving |
|---|---:|---:|---:|---:|
| Small Best | 1.672 | 0.069 | 0.125 | 92.5% |
| Small Latest | 1.668 | 0.070 | 0.137 | 91.8% |
| Medium Best | 6.207 | 0.225 | 0.431 | 93.1% |
| Medium Latest | 6.233 | 0.232 | 0.432 | 93.1% |

Ten-second paced silent checks save about 77% (Small Best) and 86% (Medium Best)
of measured process CPU, with no late/dropped hops. Paced scheduler overhead
varies; these are local measurements, not predictions of REAPER percentages
on the Intel machine. Active-speech CPU is unchanged. Short gaps under the
selected tail receive continuous inference and provide no neural CPU saving.

For validation, disable REAPER automatic FX bypass on this instance: a host
that stops callbacks bypasses the internal timing policy, and that behavior
has not been validated. Linux 0.8.1 has not been built here. Reports:
`validation/exact-input-silence-fix-2026-10-26.json`,
`validation/silence-policy-0.8.1-macos-arm64.json`, and
`validation/silence-strategy-quality-2026-10-26.json`. Local listening files
are packaged separately and user audio is excluded from Git.


## 0.8.2: host tail and callback suspension — 2026-10-26

0.8.1 left host tail reporting at the old pipeline-only value (117.33 ms at
48 kHz). It therefore did not ensure a host would feed the neural silence tail
before automatic suspension. 0.8.2 reports **two seconds plus pipeline drain**:
2.11733 s at 48 kHz with normal maximum blocks. This is a stable conservative
maximum across all Silence choices, including the one-second choice; it avoids
hosts caching an unsafe shorter value when parameters change. PDC is unchanged.

The processor counts consecutive exact-zero INPUT samples before in-place
processing. After the reported tail and a zero OUTPUT block, a forward timeline
gap during uninterrupted playback preserves the stream. There is no replay of
the missing silence and no catch-up inference burst. Both neural memory and
pipeline buffers remain frozen during omitted callbacks. Unlike internal-only
pause, transform/resampler phase can therefore differ after a non-aligned gap;
quality is measured separately from waveform identity.

Stop/start, backward jumps, explicit resets and jumps before the tail drains
still discard the old stream. A forward seek from drained silence is ambiguous
without an explicit host reset, so it retains the state. Deactivation or
re-preparation still resets the instance. This is not a guarantee that every
host's suspension implementation preserves state. Continuous mode continues
all supplied callbacks; disable host auto-bypass to guarantee every silent
frame is supplied in that comparison.

All four CTest suites pass. Processor tests cover all four checkpoints at
48/44.1 kHz, both pause modes, stable tail across parameter changes, exact
state retention across a forward callback gap, and seek resets. The loaded
VST3 factory verifies the exported tail at 48/44.1/96/192 kHz.

An additional 64 native renders simulate a host omitting callbacks after tail
and zero-output drain. The user's extended-gap aspiration remains within
0.04 dB of input for Small Best and 0.05 dB for Medium Best at 48/44.1 kHz in
default mode, with no late/dropped hops. Sixteen known-clean comparisons use
whisper and early-echo speech, four checkpoints and both pause modes. Relative
to always supplying callbacks under the same internal pause policy, STOI
changes range from -0.00161 to +0.00101 and SI-SDR changes from -0.157 to
+0.405 dB. These support resuming safely on the tested material; they do not
establish universal transparency or actual REAPER/Linux integration.
Paced realtime checks for Small Best and Medium Best also match the offline
suspend/resume output exactly, with no late/dropped hops.
Report: `validation/host-silence-0.8.2-macos-arm64.json`.

### One silent frame after reset

The user's proposed initialization was tested in reference inference as (a)
one zero-spectrum GRU update before audio, and (b) one zero audio hop through
the complete frontend, cropped from the result. Across 24 clean-reference
pairs, mean STOI is 0.94498/0.94624/0.94610 for current/cache-step/audio-hop;
mean SI-SDR is 14.33/14.09/14.04 dB. The full user recording is essentially
unchanged. In the isolated aspiration crop, Small improves by about 0.03–0.04
dB, but Medium Best's key 40 ms changes from -0.17 dB to -1.14/-1.52 dB.
Consequently no warmup is added to production. Startup priming is separate
from preserving state across host suspension; it would not substitute for
correct tail reporting. Report: `validation/reset-warmup-2026-10-26.json`.


## Weak removal on exact plugin input — 2026-10-26

After the silence fixes, the user still reports barely audible removal and
confirms Strength 100%, Clean 0 dB, Reverb muted. This is reproducible with
the same pre-slot recording: Small Best's difference stem is 45.93 dB below
input RMS, Medium Best's 39.23 dB below. Those are difference magnitudes, not
measures of removed reverb. At full Strength the plugin already outputs the
network result; its Strength control is a dry/wet interpolation, not a model
conditioning parameter. Runtime fixes did not change the learned mapping.

The old public auditions used post-FX bypass as input. This follow-up gives
public references the exact pre-slot input instead, with alignment/PDC trimmed
and no downstream FX. The quiet interval is not a clean-labelled reverb tail;
its attenuation is an audition lead, not an objective winner ranking:

| Model | Quiet interval 3.60–3.70 s change | Intended aspiration 5.76–5.80 s change |
|---|---:|---:|
| Small Best | -0.005 dB | -0.005 dB |
| Medium Best | -0.058 dB | -0.032 dB |
| DPDFNet-2 | -5.54 dB | -0.41 dB |
| DPDFNet-8 | -4.50 dB | -0.34 dB |
| UVR 112+32+16 | +0.02 dB | +0.02 dB |
| MossFormer2 stock frontend | -2.20 dB | +0.06 dB |

DPDFNet-2 is the practical candidate to audition next. Archived controlled
CPU cost is 0.117 CPU-s/audio-s, versus 0.057 for Small and 0.212 for Medium.
The fresh raw-input render is consistent with that cost, but is a single
throughput measurement. DPDFNet intentionally retains early reflections; it
is not established as the desired final dereverb solution. Its first-onset
40 ms changes by -1.22 dB versus -0.20/-0.21 dB for Small/Medium, another
reason to check the full performance by ear. No public model here has been
fairly compared to Acon on this raw input: the available Acon file includes
nonlinear downstream processing.

Additional inference-only experiments use all four trained checkpoints on six
known-clean cases and the user clip. Reapplying the network roughly doubles
work with almost no additional room removal: mean gain-compensated tail
attenuation across eight room outputs changes only 15.50 to 15.57 dB; mean
STOI across 24 dry/wet pairs drops 0.94498 to 0.94204. This is not a useful
CPU/quality exchange. Linear residual extrapolation also fails: 1.5x/2x/4x
subtraction reduces average STOI to 0.90935/0.86470/0.78531. In regions where
the model already removes the tail, extrapolation can reintroduce it with
inverted polarity, rather than supply a stronger reverb estimate.

Input-gain-and-undo sweeps (0.1/3/10/30x) do not establish a remedy either.
Medium still changes the quiet interval by less than 0.2 dB; Small's larger
input gains produce larger differences but at 30x delete 12–20 dB of the key
aspiration. No gain correction, over-strength control, cascade, checkpoint
change or plugin code change is deployed from these experiments.

The current checkpoints have stronger synthetic results than their behavior
on this clip suggests. Generalization to this room/microphone/level is a
leading hypothesis; these tests cannot identify a specific training defect
or establish a capacity limit. Before enlarging the network, audit actual
training input/target pairs, dry/weak-reverb sampling balance, early-reflection
patterns, DRR and gain distribution, and evaluate on held-out real recordings.
Keep preservation checks and removal checks separate: near-identity output
can preserve speech perfectly while failing the dereverb task. Any teacher
or pseudo-target must first demonstrate useful removal on the actual room
without deleting intended vocalizations.

Detailed report: `validation/removal-strength-2026-10-26.json`.
Reproduction: `scripts/probe_dereverb_strength.py` (uses retained local fixtures).
Local aligned listening ZIP:
`build/package/DeReverb-exact-input-removal-comparison-2026-10-26.zip`.
It contains raw-input/public/current renders, crops and difference stems;
user audio remains local and is excluded from Git. No subjective listening
judgment by the agent is claimed.


## Tiny BS/Mel-Band RoFormer CPU sizing — 2026-10-28

No minimum useful parameter count for 48 kHz acted-dialogue dereverberation
is established by these tests or the sources inspected. We benchmark random
weights to qualify compute before training; this is not an audio-quality
comparison or evidence that switching architecture solves the training problem.

Pinned source: ZFTurbo/Music-Source-Separation-Training
`6fdad13686bb7e84d029ec66f9dbe76e65c93ebf` (MIT), source SHA256 values and Python
package versions recorded in `validation/tiny-roformer-sizing-2026-10-28.json`.
Mono 48 kHz, batch one, FP32, eager CPU PyTorch, 2,048 FFT / 512 hop; timings
include STFT, complete noncausal network and ISTFT. Five warm timed calls per
shape/thread/context, no network or file IO in timers. No CPU affinity is set.
One inference thread uses approximately one core while executing; it may migrate.

The practical candidates below all use 32 bands, one time Transformer and one
frequency Transformer per outer block, four attention heads, head width dim/4,
and a compact nonlinear mask decoder with hidden expansion two. BS mask depth
two and Mel mask depth one give the same one-hidden-layer topology in this
source (the two implementations interpret decoder depth differently):

| Architecture | Width / outer blocks | Parameters | FP32 weights | CPU-s/output-s | Call wall time |
|---|---:|---:|---:|---:|---:|
| BS compact | 64 / 2 | 1,129,958 | 4.52 MB | 0.0770 | 19.24 ms |
| BS compact | 96 / 3 | 2,259,222 | 9.04 MB | 0.1269 | 31.73 ms |
| Mel compact | 64 / 2 | 1,708,966 | 6.84 MB | 0.0816 | 20.41 ms |
| Mel compact | 96 / 3 | 3,125,238 | 12.50 MB | 0.1431 | 35.76 ms |

One thread, one-second input context, hypothetically emit 250 ms of useful
new output per call: cost includes the resulting 4x context recomputation.
These are estimates for a rolling wrapper, not a measured streaming VST;
seam/crossfade/host overhead and deadline jitter need a margin. Parameter
memory excludes activations, gradients, optimizer state and allocator overhead.
Fresh separate native ORT baseline medians (three timed three-second renders,
one warmup, one inference thread, prep/encoding excluded): Small Best 0.0572,
Medium Best 0.2121 and DPDFNet-2 0.1138 CPU-s/audio-s. Frameworks and workloads
differ, so these are feasibility comparisons, not backend-independent limits
or predicted REAPER CPU percentages on the i7-13700KF.

Even smaller linear-decoder configurations run: BS 32/2 is 254k and BS 64/2 is
601k parameters; Mel 32/2 is 424k and Mel 64/2 is 951k. These are more speculative
quality candidates. At the other end, a 128-wide six-block/62-band BS variant
with a nonlinear decoder uses 8.85M parameters and about 0.65 CPU-s/output-s
for the same 1s/250ms rolling scenario. Shrinking only dim is insufficient:
leaving 8 heads x 64 dimensions in the 128/4 model raises the tested rolling
CPU cost from roughly 0.20 to 0.46. Depth, band count, decoder and context
reuse all matter. Mel's overlapping bands expand encoder/decoder work; it
is not automatically the faster family.

Multithreading reduces completion time, not necessarily total CPU. For BS
64/2 compact, 1/2/4 threads take 19.24/13.77/11.43 ms per one-second window,
while total rolling CPU cost is 0.0770/0.0794/0.0908 CPU-s/output-s. Across
independent plugin instances this tradeoff needs testing on the actual Intel
machine, including p95/p99 deadlines, rather than extrapolating medians.

Context and latency must be designed before training. One possible framing
is 625 ms past + 250 ms emitted block + 125 ms future = one second of context.
It requires about 375 ms buffering to make the first emitted sample available,
plus execution/scheduling time. Past context need not count as future latency.
This is an unimplemented candidate policy. Stock whole-window noncausal models
cannot simply reuse old hidden states as unchanged: later layers' old states
depend on newly available future context. Causal/bounded-lookahead caching
requires an explicit architecture/inference/training policy. Pilot quality
must be tested at deployment context and boundaries, not only on long files.

Suggested first training pilots: BS compact 64/2 (~1.13M) and Mel compact 64/2
(~1.71M), alongside 96/3 only if needed. Architecture-only YAML files are in
`validation/roformer-pilot-{bs,mel}-architecture.yaml`; they deliberately omit
a dataset loader, loss and training schedule. Both YAML files instantiate to
the recorded parameter counts with pinned source. Their topology is runnable,
but no trained checkpoint or quality floor is demonstrated. A short overfit
and held-out room evaluation should precede a long training run. Your RTX3060
12GB is a plausible pilot training device at these sizes, but batch size and
CUDA memory/throughput have not been measured here.

Published reference points do not establish a usable minimum for this task:
[HiDolen Mini-BS-RoFormer](https://huggingface.co/HiDolen/Mini-BS-RoFormer)
reports 8.8M parameters and music-separation validation scores, not dereverb.
[Edge-BS-RoFormer](https://www.mdpi.com/2504-446X/9/6/386) reports 8.534 MB storage
and Jetson inference, but its [released configuration](https://github.com/NonTrivialLiu/Edge-BS-RoFormer-DroneNoise-LibriMix/blob/main/configs/3_FA_RoPE(64).yaml)
is 16 kHz denoising and has eight 64-dimensional heads despite hidden width
48. Do not transfer that speed or quality to our 48 kHz CPU dereverb use case.
[Mel-Band's paper](https://arxiv.org/abs/2310.01809) supports its overlapping-band
music-separation design, not a proven advantage at these tiny speech sizes.
The exact public Anvuew dereverb_room config contains 29,437,462 parameters
when instantiated here; a shallow pilot cannot reuse its weights directly.

Reproduce with `.venv/bin/python scripts/benchmark_tiny_roformer.py`. Source
is downloaded at the pinned commit if missing and verified by hashes. Native
comparison is optional when the local Mac renderer is absent. Requirements:
PyTorch, numpy, einops, rotary-embedding-torch, beartype, librosa, PyYAML and
soundfile; exact measured versions are in the JSON. The script can be run on
the Intel machine before training to qualify its actual CPU path. No plugin
weights, behavior or build dependencies are changed by this diagnostic.


## 1.13M BS-RoFormer: past-context sweep — 2026-10-28

The requested smallest practical BS pilot is the compact nonlinear-decoder
64-wide/two-block variant, 1,129,958 parameters, rather than the exploratory
254k linear-decoder micro shape. Source/shape hashes match the earlier sizing
report. Mono 48 kHz FP32 on this M3 Pro, eager CPU PyTorch, random weights;
this measures speed only. Keep emitted output at 250 ms and explicit right
lookahead at 125 ms, and vary past history. Each forward recomputes the whole
noncausal window and crops/copies the useful 250 ms. Full STFT/network/ISTFT
are timed; history-buffer assembly, seams and DAW scheduling are not.

| Past history | Total input window | 1-thread CPU equivalent | 1-thread call median | 2-thread call median | 4-thread call median |
|---|---:|---:|---:|---:|---:|
| 0.3 s | 0.675 s | 4.77% of one core | 11.92 ms | 10.26 ms | 9.01 ms |
| 0.6 s | 0.975 s | 6.98% | 17.44 ms | 13.41 ms | 11.38 ms |
| 1.2 s | 1.575 s | 11.75% | 29.38 ms | 21.24 ms | 15.69 ms |
| 2.0 s | 2.375 s | 19.07% | 47.68 ms | 32.09 ms | 24.49 ms |
| 3.0 s | 3.375 s | 30.33% | 75.82 ms | 48.09 ms | 35.27 ms |
| 4.0 s | 4.375 s | 42.74% | 106.86 ms | 68.41 ms | 48.98 ms |

CPU equivalent is total process CPU-seconds per useful output second times
100, not system CPU or REAPER's diagnostic percentage. At 2 s past, one/two/
four threads cost 0.1907/0.2044/0.2328 CPU-s/output-s. More threads finish a
block faster while increasing total CPU work. At 4 s past, the corresponding
costs are 0.4274/0.4612/0.5280. Thread affinity is not set; OS migration is
possible. macOS blocks the CPU-brand sysctl query in this sandbox, so the JSON
records architecture/fallback metadata; M3 Pro identity is the known workstation.
No Intel/Linux timing or simultaneous-instance contention is measured.

Each of the 18 conditions uses 60 forwards in three rounds, changing input
windows by 250 ms and rotating context order between rounds. Warmups, thread
pool changes, finite-value checks and operation-count instrumentation are
outside timers. All 1,080 calls produced finite crops of the intended size;
no measured call exceeded the 250 ms output period. This is NOT a DAW deadline
guarantee. One-thread observed p99 call times for 0.3/0.6/1.2/2/3/4 s past
are 13.36/18.88/30.78/49.98/82.96/118.78 ms. Four-thread p99 values are
9.93/12.81/18.63/26.71/38.16/53.86 ms. Only 60 observations per condition;
these empirical tails do not bound worst-case scheduling or long-session load.

The framing's nominal buffering remains 250+125 = 375 ms at every history
length. Arithmetic buffering plus median compute at 2 s past is about 423 ms
with one thread, 400 ms with four, before seam/host overhead. These are timing
budgets for the proposed rolling design, not an implemented/reported VST PDC.
Stock whole-file output would not automatically have this streaming latency.
Longer past consumes more compute, but does not need to become future delay.

For cost context, the prior fresh native baselines were 0.0572 CPU-s/audio-s
for FastEnhancer Small, 0.1138 for DPDFNet-2 and 0.2121 for Medium. Thus 1.2 s
past is near DPDFNet-2's measured CPU budget and 2 s is near Medium's, across
different implementations. Starting quality pilots at 1.2/2 s is reasonable;
3/4 s are viable compute experiments if longer history earns an audible gain.
All these configurations use the same untrained weights: quality versus
history remains to be tested with trained checkpoints and deployment framing.

Report: `validation/bs-context-sizing-2026-10-28.json` (raw per-call wall/CPU
timings, summaries, operation counts, source hashes and dependency versions).
Reproduce on this Mac or the Intel machine with
`python scripts/benchmark_bs_context.py --past 0.3 0.6 1.2 2 3 4 --threads 1 2 4 --report validation/bs-context-local.json`.
The 1.13M shape and 250/125 ms output/lookahead are defaults. No plugin source,
model weights or runtime behavior changed in this benchmark.


## BS inference optimization and the 10%-core target — 2026-10-28

The preceding eager PyTorch timings are not an optimized deployment limit.
The 1.13M mono 48 kHz BS pilot was profiled and optimized in FP32 without
changing weights, shortening history, quantization or activation replacement.
A five-forward CPU profile at 2 s history attributes 37.29% of self CPU time
to CPU flash attention, 14.83% to GELU, 10.26% to addmm, 8.65% to elementwise
multiplication and 5.22% to mask-decoder tanh. Python/transform overhead is not
the sole or main explanation for the measured cost.

### Output dependency pruning preserves the prediction function

The stock code predicts a whole context window but only a short emitted region
is used. The optimized spectral graph retains the complete earlier block and
all last-temporal-layer keys/values. It computes only the required last-layer
queries, frequency-stage outputs, mask-decoder frames and inverse transforms.
An extra STFT guard frame beyond complete Hann support on either side keeps
cropped reconstruction equivalent to full-window ISTFT. It does NOT cache old
noncausal hidden representations as if they were unchanged. Earlier layers
still process the full context. The current prototype specifically requires
the tested one temporal sublayer per outer block and mono/single-mask shape.

A real-valued spectral graph enables ONNX/JIT experiments. A direct CPU SDPA
wrapper avoids the upstream deprecated CUDA context manager, which prevented
full-graph Dynamo capture. This retains the CPU attention math/backends.
TorchInductor compilation is warmed outside timers, with caches in build/.
The largest saving comes from eliminating unused predictions; compilation
adds a smaller improvement. Pure output dependency pruning can be applied to
the same trained weights later, subject to checkpoint parity checks.

One CPU thread on this M3 Pro, full STFT/network/cropped ISTFT/output copy,
40 warm timed calls per variant/context. CPU columns below are process
CPU-seconds per useful output second expressed as a percentage of ONE core:

| Past | Stock, 250 ms output | Optimized, 250 ms output | Optimized, 500 ms output |
|---|---:|---:|---:|
| 1.2 s | 12.28% | 7.04% | 4.66% |
| 1.6 s | 16.13% | 9.07% | not measured |
| 2.0 s | 19.98% | 11.03% | 6.75% |
| 3.0 s | 31.39% | 16.80% | 9.67% |
| 4.0 s | 44.57% | 23.59% | 13.17% |

Optimized is compiled + output dependency pruning. At 2 s past/250 ms output,
eager pruning alone uses 11.53%, and compilation lowers that to 11.03%.
JIT and ORT were also tested in an earlier 12-call 2 s probe: JIT-pruned is
about 11.49%, while ORT-pruned is 17.42% versus eager-pruned 11.96%. ORT-full
is 29.68% versus stock 19.89%; it did not help this Mac implementation. These
are not predictions about x86 ORT. A separate math-SDPA-kernel probe is slower
in eager mode and roughly tied after compilation; it does not solve the
short-buffer 2 s case. No tested path establishes a global optimum.

Right lookahead remains 125 ms. The 250 ms output configuration has nominal
buffering 375 ms; 500 ms output has 625 ms. Longer output blocks amortize
context recomputation, but change the available-context framing. Each optimized
variant is compared against stock with the SAME framing, not asserted equal
to the other output-block configuration. Training/quality validation must use
or cover the intended framing. At 2 s past, optimized median computation is
27.52 ms per 250 ms block, or 33.78 ms per 500 ms block. Buffering plus these
compute medians is about 403/659 ms respectively, before host/seam overhead;
this is not an implemented VST PDC report.

### Equivalence and practical limits

Additional checks cover silence, very quiet/loud random audio and the retained
user aspiration context, as well as random windows. Across 150 non-stock
comparisons in the final 250/500 ms runs and expanded 250 ms validation, maximum
absolute waveform discrepancy is 9.31e-8; minimum signal-to-difference ratio is
127.39 dB (silence is exactly zero). This supports FP32 equivalence of the
optimization, not the quality of the untrained model. No actual trained
RoFormer checkpoint, dereverb improvement or subjective audition is claimed.
The different output-block policies still need quality comparisons separately.

The desired sub-10% compute point is demonstrated at 1.6 s history/375 ms
nominal buffering (~9.1%), or 2 s/625 ms (~6.8%). Three seconds/625 ms is
marginal at ~9.7%, with little budget left for real integration. Four seconds
does not meet 10% in these tested paths. Further native/vectorization work may
help, but no speedup is promised. Cacheable streaming/block-causal attention
is an architectural route to reducing repeated historical work; it needs an
explicit training/inference policy and is not a drop-in KV cache for this
stock noncausal model. Approximate precision/activation changes are another
possible research direction, but were not used to produce these results.

These are warmed prototype medians, not a VST update or a REAPER guarantee.
Chunk assembly, seam blending, DAW scheduling, native backend packaging and
concurrent instances remain to be measured. Compile/export must occur ahead
of audio processing; runtime compilation is not an audio-thread operation.
An AOT/native integration and actual Intel 13700KF/Linux timings are required
before choosing the final CPU budget. Current plugin weights and runtime
remain unchanged; no new plugin binary is produced from these experiments.

Combined results: `validation/bs-optimization-2026-10-28.json`. Scripts:
`scripts/benchmark_bs_optimization.py` and
`scripts/probe_bs_attention_kernel.py`. Reproduction examples:

```sh
python scripts/benchmark_bs_optimization.py --past 1.2 1.6 2 3 4 --calls 40 --compile --pruned-only --report validation-output/bs-optimized-250.json
python scripts/benchmark_bs_optimization.py --past 1.2 2 3 4 --calls 40 --compile --pruned-only --output-ms 500 --report validation-output/bs-optimized-500.json
python scripts/probe_bs_attention_kernel.py --past 2 --calls 12 --compile
```

Requirements are the earlier pinned RoFormer sizing environment; ORT/ONNX
are optional unless testing `--onnx`. Fixed-shape numerical export parity is
checked in the benchmark. Generated ONNX/compiler artifacts and private audio
remain local under ignored validation-output/ and build/.


## Runnable recurrent-memory BS prototype — 2026-10-28

Implemented `dereverb_roformer/` and the training-PC handoff at
`training/roformer/README.md`. The user's intended order is regular BS training
with the accepted FastEnhancer data/loss first, then hybrid fine-tuning. No
change to the existing data recipe is presumed necessary. The user reports
FastEnhancer is subjectively 75–80% of Acon overall, strongest in small rooms;
the hybrid is a capacity/history experiment, not a rescue of failed training.

The regular backbone has 1,129,958 parameters. The hybrid has 1,221,224: a single
shared GRU maintains independent 64D states for 32 bands, and each temporal
stage reads four projected memory tokens via gated cross-attention. Runtime
state is [batch,32,64] FP32: 8192 bytes per mono stream. These tokens are views
of one per-band state, not four independent old-frame caches. Gates initialize
at zero, making regular checkpoint transfer output-equivalent at matching
framing. Update-gate biases seed 0.25–4 s nominal retention scales; actual
forgetting remains learned/input-dependent. The benchmark sets gates to 0.25
and carries live nonzero state so memory work cannot be optimized away.

Only newly emitted pre-attention band frames update the GRU, after prediction.
Overlapping context/lookahead is not repeatedly committed. The native GRU/state
remain FP32 under AMP. Prediction can be compiled separately; it preserves the
full-context keys/values while omitting discarded final outputs, as in the
previous optimized regular graph. The model is stateless internally: callers
own and explicitly carry/reset/detach stream tensors.

### Correct global framing and training

Prototype chunks are hop-aligned: 24 x 512 samples output = 256 ms, and 12 raw
lookahead hops = 128 ms. Nominal buffering is 384 ms, not the prior 375 ms
250/125 research setup. Analysis follows one global grid, never independently
reflecting each chunk. Negative-center STFT frames whose Hann support reaches
recording start are included. A startup implementation error discovered by
testing was corrected before the final run; exact first/last-sample identity
reconstruction is tested. The spectral window is bounded so its latest Hann
support never reads beyond the declared raw lookahead. The earliest past frame
has an additional 21.33 ms analysis support before its center.

Regular and hybrid use the same framing when benchmarked/compared. The training
adapter accepts existing aligned input/target tensors, loss and optimizer;
concatenates emitted chunks for the loss; supports chronological warmup,
TBPTT, accumulation and successful-update callbacks for existing scheduler/EMA.
A real right-context tail is required when explicitly requesting a supervised
span; it is excluded from loss. Short/fresh-start vocalizations remain valid
training cases and must not be discarded by a blanket warmup requirement.

Strict checkpoints support model/optimizer, optional scheduler/scaler/EMA and
Torch RNG; regular-to-hybrid initialization copies only the backbone and resets
gates. It does not reuse regular optimizer state or pretend to restore a
mid-recording stream without its data cursor. Model imports use a private
namespace to coexist with an existing trainer's `models` package. Full handoff
explains data-loader RNG/cursor limitations and reuse of existing resume logic.

### Final CPU benchmark

M3 Pro, mono48k FP32, one inference thread, untrained regular/shared backbone
and active untrained hybrid memory, same 256/128 ms framing. FFT, prediction,
native GRU update and cropped reconstruction/copy included; raw-window view
assembly, compile/warmup, seams and DAW scheduling excluded. 60 timed calls per
row, 12 chronological warmup blocks. Both eager and compiled-prediction paths:

| Model | Explicit past | Eager CPU/core | Compiled CPU/core | Compiled median call |
|---|---:|---:|---:|---:|
| Regular | 0.299 s | 3.61% | 3.34% | 8.55 ms |
| Regular | 0.597 s | 4.85% | 4.48% | 11.47 ms |
| Regular | 1.195 s | 7.74% | 7.17% | 18.35 ms |
| Regular | 1.600 s | 9.95% | 8.48% | 21.72 ms |
| Regular | 2.005 s | 10.46% | 11.76% | 30.11 ms |
| Hybrid | no explicit past | 3.06% | 2.65% | 6.78 ms |
| Hybrid | 0.299 s | 4.21% | 3.75% | 9.59 ms |
| Hybrid | 0.597 s | 5.34% | 4.95% | 12.68 ms |

CPU/core is median total process CPU-seconds per emitted second x100, not
REAPER/system CPU. Compilation is not uniformly faster: the regular 2.005 s
case favors eager in this run. All 960 timed calls finished inside the 256 ms
output period (largest 30.48 ms), without a realtime DAW scheduling guarantee.
Compiled/eager same-state checks have waveform peak error <=9.32e-9 and next-state
peak error <=1.79e-7. Source file hashes, contracts, versions and raw timings are
recorded in `validation/hybrid-roformer-benchmark-2026-10-28.json`.

### Validation and remaining work

18 Python semantic tests pass: upstream regular spectral mapping; full/pruned
waveform and gradient agreement; identity startup/tail; global-window analysis;
strict raw lookahead; zero-gate regular transfer; active and lane-isolated
memory; one-time commits independent of overlapping past; gradient carry and
TBPTT detach; slow-gate initialization; optimizer/accumulation callbacks;
checkpoint contract/component restoration and identical next optimizer update.

Separate regular and regular-initialized hybrid CPU smoke runs each complete
four optimizer updates and model/optimizer/scaler checkpoint round-trips.
Synthetic SMOKE_ONLY checkpoints remain ignored under validation-output/ and
are not usable quality checkpoints. `validation/hybrid-roformer-validation-2026-10-28.json`
records the bounded checks. No dataset training, CUDA/VRAM measurement, trained
memory benefit or VST integration is claimed. The user's RTX3060 training agent
should run the CUDA smoke, preserve the working recipe, and evaluate regular
long/short contexts versus hybrid with normal, disabled, reset or shuffled
memory before concluding that recurrence replaces explicit history.

## Independent memory per Transformer stage — 2026-10-28

Added `BSPrototype(hybrid=True, stage_memory=True)`: two independent 64D
per-band GRUs, read by their respective stages. Stage one commits encoder
features; stage two commits the first contextual stage's output, rather than
duplicating the early encoder summary. State is `[batch,2,32,64]` FP32:
**16 KiB per mono stream**, versus the shared variant's 8 KiB. Parameters rise
from 1,221,224 to **1,246,184** (24,960 extra, about 2%). Incoming states condition
prediction; afterward each GRU consumes only its own newly emitted frame
centers once. Deeper features include the permitted contextual lookahead.
Warmup reproduces those stage computations. Existing shared-memory checkpoints
retain their contract; staged checkpoints have an explicit topology distinction.

Matched M3 Pro one-thread FP32 benchmark, mono 48 kHz, 256 ms output and 128 ms
raw lookahead, live gates at 0.25, 12 chronological warmup blocks, **100 timed
calls per row**. Values below are median CPU as a percentage of one core;
compiled prediction includes native GRU updates and FFT/reconstruction:

| Explicit past | Regular compiled | Shared 8 KiB compiled | Staged 16 KiB compiled | Staged eager | Staged compiled call |
|---|---:|---:|---:|---:|---:|
| 0 s | 2.24% | 2.64% | 2.92% | 3.46% | 7.48 ms |
| 0.299 s | 3.29% | 3.71% | 4.02% | 4.81% | 10.28 ms |
| 0.597 s | 4.24% | 4.95% | 5.37% | 5.63% | 13.74 ms |

Separate stage memory adds **8.3–10.8% relative CPU** to the compiled shared
hybrid, or 0.28–0.42 percentage points of one core. Nominal buffering remains
384 ms plus execution/host overhead. Across all 18 eager/compiled cases,
1,800 timed calls finished inside the 256 ms output period (maximum 20.37 ms).
Compiled/eager waveform error was at most 9.32e-9, next-state error 4.18e-7.
Compilation took approximately 22–37 s per new staged shape and is excluded.
These are untrained cost measurements, not Intel, DAW or quality validation.

All **21 semantic tests pass**, including staged feature provenance, once-only
updates, both active memory reads, full/pruned gradients, lane isolation/reset,
zero-gate transfer, warmup agreement and strict checkpoint topology. A separate
CPU synthetic staged training smoke completed four optimizer updates and
model/optimizer/scaler checkpoint restoration. CUDA remains untested here.

Reproduce:

```sh
python scripts/benchmark_hybrid_roformer.py --calls 100 --compile --regular-past 0 28 56 --report validation-output/stage-memory-roformer-benchmark.json
python scripts/train_roformer_smoke.py --mode stage-hybrid --steps 2 --out validation-output/stage-roformer-training-smoke
```

Raw timings/contracts/hashes: `validation/stage-memory-roformer-benchmark-2026-10-28.json`.
Validation evidence: `validation/stage-memory-roformer-validation-2026-10-28.json`.
Training configuration: `training/roformer/stage-hybrid.yaml`; existing data/loss
recipe and regular-first training plan remain applicable. The VST is unchanged.

### One-second history with stage-specific memory

An additional matched one-thread M3 Pro run used **94 past hops = 1.002667 s**
with the same two GRUs / 16 KiB state, 256 ms output, 128 ms raw lookahead,
active gates, 12 warmup blocks and 100 timed calls per backend. Median CPU was
**7.05% of one core compiled**, or **7.59% eager**. The compiled median call
took **18.05 ms** per 256 ms emitted audio. Nominal buffering is still 384 ms
plus execution/host overhead; past history adds no future buffering. Both
backends completed every measured call inside the output period, and the
compiled/eager waveform/state equivalence checks passed. These remain untrained
prototype timings, with no Intel or trained quality claim.

Report: `validation/stage-memory-roformer-1s-benchmark-2026-10-28.json`.

```sh
python scripts/benchmark_hybrid_roformer.py --calls 100 --compile --kinds stage-hybrid --hybrid-past 94 --report validation-output/stage-memory-roformer-1s.json
```

## Cacheable chunkwise BS-RoFormer — 2026-10-29

Added a separate `CachedBSPrototype` with the existing 1,129,958-parameter
backbone and **no recurrent branch**. Each stage's attention sees all current
chunk frames and a bounded past of finalized earlier chunks. Cached per-stage
K/V therefore remain valid. This is a new attention rule, not a behavior-preserving
optimization of the old bidirectional model. It needs matching training masks
or fine-tuning. No proprietary DeRoom code or weights are used.

The causal Hann STFT/continuous WOLA frontend uses FFT2048/hop512 at mono48k.
There is 32 ms intrinsic analysis/reconstruction delay; no separate 128 ms
preview is used. With 256 ms chunks, the conservative chunk accumulation plus
analysis budget is **288 ms**, plus compute/host scheduling. No VST adapter/PDC
or trained audio quality is claimed.

Matched M3 Pro FP32, one thread, **100 timed calls per row**, warm caches. FFT,
network, cache/history updates, WOLA and output included; compile, warmup and
raw source slicing excluded:

| Per-layer past | Cached eager CPU/core | Cached compiled CPU/core | Uncached eager CPU/core | Uncached compiled CPU/core | Cache/mono |
|---|---:|---:|---:|---:|---:|
| 1.003 s | 2.96% | 2.69% | 7.15% | 7.38% | 2.94 MiB |
| 2.005 s | 3.67% | 3.90% | 14.28% | 15.12% | 5.88 MiB |
| 4.011 s | 4.65% | 6.00% | 37.91% | 37.19% | 11.75 MiB |

The uncached comparison uses **identical weights and the identical chunk mask**,
retains input spectral history, and recursively prunes unused temporal queries,
FFNs, frequency processing and decoder outputs at every stage. Its input
history covers the dependency chain across both stages, rather than comparing
the cache against a shorter window that changes the answer. Cached/current
spectral outputs agree within **7.16e-7** after coherent warmup. This isolates
cache savings from architecture, weights or omitted frontend work.

At one second, cached compiled versus uncached compiled costs 2.69% versus
7.38% of one core (2.74x less CPU). At two seconds, eager costs 3.67% versus
14.28% (3.89x less CPU). At four seconds, eager costs 4.65% versus 37.91%
(8.16x less CPU). Compilation is slower than eager at the longer cached
contexts; select by measured backend, not an assumption that compilation wins.

For historical context, the previous one-second **bidirectional + two GRU**
prototype costs 7.05% compiled with 384 ms buffering. Current native FastEnhancer
Small baseline is about 5.72% of one core. These are different architectures,
attention/future-access rules and implementations; only the table's matched
cached/uncached pairs isolate the effect of caching.

The attention cache retains explicit features, costing much more RAM than the
old 16 KiB GRU summary. Deeper cached features themselves encode earlier chunks,
so total receptive field can exceed the stated single-layer cache duration;
it remains finite. Chunk size changes the mask and should match training.

**31 Python tests pass**, covering all old regular/hybrid regressions plus
cached/full-sequence outputs and gradients, optimized window recomputation,
future-chunk exclusion, lane isolation/reset, gradient detach, causal WOLA
identity and stream/full-sequence agreement, exact waveform loss alignment,
right-context rejection, fresh starts and strict checkpoint/optimizer resume.
Separate CPU synthetic cached training completes four optimizer updates and
model/optimizer/scheduler/scaler restoration with identical rendered output.
CUDA AMP/VRAM, Intel, multi-instance DAW performance and trained quality remain
unverified. Training speedup is not inferred from these inference results.

Code: `dereverb_roformer/cached.py`, `cached_training.py`.
Training handoff/config: `training/roformer/CACHEABLE.md`, `cached.yaml`.
Benchmark: `scripts/benchmark_cached_roformer.py`.
Report: `validation/cached-roformer-benchmark-2026-10-29.json`.

A second run at **128 ms chunks**, keeping 2.005 s of per-stage history, gives
**4.85% of one core eager / 5.74% compiled**, versus 25.15% / 27.37% for the
matched pruned uncached baseline. Median cached calls take 6.20 / 7.35 ms per
128 ms output. Chunk accumulation plus analysis budget is **160 ms**, plus
execution/host overhead. This is a different within-chunk attention mask from
the 256 ms version and needs corresponding training. See
`validation/cached-roformer-128ms-benchmark-2026-10-29.json`.
