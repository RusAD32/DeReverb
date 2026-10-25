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
