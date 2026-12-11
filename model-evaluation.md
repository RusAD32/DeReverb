# CPU model comparison — 2026-10-23

The original DPDFNet-2 remains **Economy**. Version 0.3 adds **CPU (DPDFNet-8)**
for direct comparison. Both are native 48 kHz streaming networks under
Apache-2.0. This does not establish a perceptual quality improvement; both
combine denoising with dereverberation and can suppress desired speech.

| Model | Parameters | Weight file | Published compute | Measured mono inference / 10 ms hop |
|---|---:|---:|---:|---:|
| DPDFNet-2 HR | 2.58M | 10.49 MB | 2.42 G MACs | median 1.06 ms; p99 1.14 ms |
| DPDFNet-8 HR | 3.63M | 14.86 MB | 7.17 G MACs | median 2.95 ms; p99 3.26 ms |

The isolated Python ORT benchmark used one CPU inference thread, 250 frames and
20 discarded startup frames. Native C++ stereo tests measured roughly 2.3 ms
and 6.2 ms respectively per 10 ms hop. These are local hardware measurements,
not predictions from REAPER's callback CPU meter. Models execute on a separate
worker in realtime mode; DAW callback meters can omit that work. The editor's
Inference budget includes both channels' inference, excluding resampling and
most callback work. Both sessions remain in memory to allow safe mode changes.

Sources: [official code/profile](https://github.com/ceva-ip/DPDFNet),
[official weights](https://huggingface.co/Ceva-IP/DPDFNet/tree/dd6818d00f50c836fed43a6243ebe49116de5964/onnx).

## Larger CPU candidate: MossFormer2_SE_48K

[Official model](https://huggingface.co/alibabasglab/MossFormer2_SE_48K),
[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio).
Approximately 55M parameters, native 48 kHz, Apache-2.0 code/weight declarations.
The training recipe includes reverberant speech. It is a general speech
enhancer; that alone does not prove better preservation of the user's speech.

**Target audit (2026-10-23):** the public training data generator defaults to
keeping the first 100 ms of the RIR in its target (`target_rt=0.1`, described
as keeping early reverb). This is not checkpoint-specific proof of how the
released weights were trained, but it makes this a poor priority for the
current goal of removing early reflections. See the [official generator](https://github.com/modelscope/ClearerVoice-Studio/blob/main/train/data_generation/speech_enhancement/generate_reverb_noisy_speech/step2_gen_reverb_speech.py).

A [published ONNX conversion](https://huggingface.co/mhavo/mossformer2-se-48k-onnx)
was downloaded and hash-verified for evaluation, **not embedded in the plugin**:

- Revision: `756a27efab37e53fb083aa397418707a4af5ccf7`.
- File: `mossformer2_se_48k.onnx`, 227,418,161 bytes.
- SHA256: `aae40fc53171d0f35f3b433283a58c1ee03d8a51ba330490d8961b8c7143e7c1`.
- Fixed 15-second export: features `[1,1871,180]`, mask `[1,1871,961]`.
- ONNX Runtime CPU 1.31.0, random features, three passes per thread count;
  median of the final two passes on this arm64 development machine:

| Threads | Network time / 15 seconds | Network RTF | Process peak RSS |
|---|---:|---:|---:|
| 1 | 3.685 s | 0.246 | 760 MiB |
| 4 | 1.045 s | 0.070 | 987 MiB |

RTF below 1 means faster than incoming audio for this window. These timings
exclude the Kaldi fbank/deltas frontend, STFT/ISTFT, overlapping-window overhead,
resampling and plugin scheduling. Memory is a process high-water mark, not
isolated model RAM; the four-thread measurement follows the one-thread run.
Reproduce after downloading the pinned export:

```sh
.venv/bin/python scripts/benchmark_mossformer.py /path/to/mossformer2_se_48k.onnx
```

**CPU throughput looks promising; latency remains unresolved.** This export
hardcodes 1,871-frame reshape constants, positional buffers and normalization
lengths. Changing only its input dimensions is insufficient. Official decoding
uses a 4-second window, also above the preferred latency budget. A new export
and measured 0.5/1/2/4-second context comparisons are needed, with exact frontend
parity, overlap/crossfade tests and listening on speech. Subsecond windows can
change both global normalization and noncausal attention behavior. A faster GPU
would shorten execution time, but would not remove future-context requirements.

## Deferred candidates

Gilliaan and Anvuew BS-Roformer remain deferred as requested. Their roughly
204 MB checkpoints use 44.1 kHz and long noncausal windows; Gilliaan declares
CC-BY-NC-SA-4.0 and Anvuew GPL-3.0. They are not interchangeable with permissive
48 kHz speech checkpoints. GPU integration and short-context quality have not
been validated here.

## Alternatives targeting a drier result — 2026-10-23

Current criteria: native 48 kHz preferred, 44.1 kHz acceptable through r8brain;
16 kHz processing excluded. Vocal checkpoints are eligible for dialogue.
Prefer recent architectures AND recent trained checkpoints, distinguishing
these from upload dates. Dates guide audition order, not proof of quality.
Aim for similar or lower CPU cost than DPDFNet-2; parameter counts alone cannot
establish this. No alternative below has been integrated or listening-tested.

### NVIDIA RE-USE family: strongest recent explicit dry-target lead

The [2026 paper, latest revision October 6](https://arxiv.org/html/2603.02641v4)
explicitly compares preserving early reflections against anechoic targets and
favours anechoic clean speech aligned to the direct-path arrival. Alignment is
important: simply training against unshifted clean speech performed worse.

- [NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE)
  and its [laughter-preserving variant](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE-laughter)
  list October 22, 2026 releases; both have 9,607,747 float32 parameters, about
  38.4 MB of tensor data. Native 44.1/48 kHz inputs supported. The supplied
  OpenMDW-1.1 licence permits commercial use and redistribution with licence
  and notices retained. This differs from the older noncommercial RE-USE.
  Thirty bidirectional Mamba blocks and supplied 5-second chunks with 50%
  overlap mean neither low latency nor cheap CPU inference is established.
  Official code targets CUDA/Mamba; a CPU port/export and shorter-window
  quality evaluation would be separate work. Prioritize for quality/GPU
  evaluation; the laughter variant is relevant to expressive dialogue.
- [Real-time RE-USE](https://huggingface.co/nvidia/Real-time_RE-USE), associated
  with the [June 2026 streaming paper](https://arxiv.org/html/2606.25621v1), has
  native 44.1/48 kHz support and 40/60/80 ms algorithmic latency. Actual CPU
  cost is unverified; official online inference requires CUDA. The paper's
  16 kHz costs are 19.15/25.41/31.67 G MAC/s at exits 4/8/12; these are NOT
  fullband CPU measurements. Its reported 12-layer online execution exceeds
  real time even on A100 in the tested unoptimized implementation. Licence is
  NVIDIA NSCLv1 noncommercial; do not substitute the Nemotron licence.
  The full checkpoint contains 13,475,815 parameters because it includes
  multiple decoders. Direct safetensors-header inspection confirms a selected
  encoder + exit decoder + first N blocks contains 1,826,371 / 2,034,883 /
  2,868,931 / 3,702,979 parameters at exits 3 / 4 / 8 / 12 respectively.
  Thus the advertised 3.7M selected-path count is consistent with the code.

### Vocal candidate: Anvuew dereverb_room

[Author model](https://huggingface.co/anvuew/dereverb_room), repository created
September 9, 2025 and last modified September 17, 2025. Distinct from the older
generic Anvuew checkpoint previously deferred. Native 44.1 kHz mono,
118,128,452-byte checkpoint, 16-block dim-128 BS-Roformer. Author specifically
targets room reverb generated by pyroomacoustics; config target is `noreverb`.
No explicit early-reflection preservation policy was found, but the published
recipe does not establish a strictly anechoic reference either. GPL-3.0 is
copyleft, not permissive and not a noncommercial restriction. Configured
384,000-sample chunk is 8.707 s; acceptable quality at subsecond windows and
CPU cost remain unknown. Worth an audio-quality A/B before integration work.

### FastEnhancer: attractive CPU training base, missing suitable released weights

[Official project](https://github.com/aask1357/fastenhancer), MIT, offers tiny
48 kHz models (28k/101k/207k parameters). Its standard fullband configs disable
reverb augmentation, so they are not established dereverb replacements.
The [July 3, 2026 experimental dereverb release](https://github.com/aask1357/fastenhancer/releases/tag/ckpt-dereverb-v0.1.0)
does contain a real `s_rts0.15` checkpoint, but its embedded config specifies
16 kHz. It therefore fails the fullband requirement as released. Its RTS
target attenuates reflections from onset rather than preserving an untouched
early window, but retains short reverb and leaves sufficiently short rooms
unchanged. Source also supports anechoic targets. Fullband training toward
aligned dry speech is a plausible CPU route, not a ready checkpoint.

### Older/heavier reference: Resemble Enhance

[Author weights](https://huggingface.co/ResembleAI/resemble-enhance), December
2023; MIT, 44.1 kHz, approximately 713 MB checkpoint. The complete enhancer
trains against undistorted foreground with RIR/reverb applied to its input.
It is a relevant dry-restoration reference, but multi-evaluation generative
inference and vocoder synthesis make it low priority for this CPU plugin.
Importantly, `denoise_only` is not a cheap substitute: its denoiser trains
against distorted foreground, including reverberation. See [training code](https://github.com/resemble-ai/resemble-enhance/blob/main/resemble_enhance/denoiser/train.py).

Recommendation: retain DPDFNet as the working baseline. First audition the
2026 NemotronLabs RE-USE variants for the desired dry sound and the 2025
Anvuew room checkpoint for vocal-model transfer to dialogue. Neither is yet a
qualified CPU replacement. If neither meets CPU/context requirements, evaluate
fullband dry-target training or distillation of a compact streaming network.

## Measured RE-USE CPU feasibility — 2026-10-23

**The evaluated RE-USE implementations do not fit the current CPU budget.**
This is a measured deployment comparison, not an optimized CPU port or a proof
that all future implementations must have these timings.

Machine: Apple M3 Pro, 12 physical/logical cores, 36 GiB RAM, macOS 26.7.1 arm64.
All models: native 48 kHz, mono, float32, no GPU, no quantization. Nonzero random
spectral inputs exercise active inference; these are not listening tests.
Times exclude weight loading, FFT/ISTFT, audio resampling and DAW scheduling.
RE-USE uses 0.5-second windows; realtime tests process 25 successive 20 ms hops,
with zero look-ahead. DPDF uses 500 successive 10 ms hops. Each RE-USE/DPDF
setting has one excluded warmup plus three timed passes; tables show medians.

### Elapsed time and total CPU consumption

Units are seconds per second of input audio; **lower is better**. Elapsed RTF
must be below 1 for sustained realtime. CPU seconds sum all process threads;
1 CPU-second per audio-second consumes one whole core on average. These values
are not REAPER callback percentages.

| Model / execution mode | 1-thread elapsed RTF | 1-thread CPU s/audio-s | 4-thread elapsed RTF | 4-thread CPU s/audio-s |
|---|---:|---:|---:|---:|
| DPDFNet-2 HR, streaming ORT | 0.112 | 0.112 | 0.085 | 0.343 |
| DPDFNet-8 HR, streaming ORT | 0.308 | 0.308 | 0.248 | 0.989 |
| NemotronLabs RE-USE, 0.5 s chunks | 31.197 | 31.197 | 18.202 | 33.173 |
| NemotronLabs RE-USE-laughter, 0.5 s chunks | 31.323 | 31.323 | 18.268 | 33.318 |
| Real-time RE-USE, exit 3, streaming | 2.540 | 2.540 | 2.145 | 4.351 |
| Real-time RE-USE, exit 8, streaming | 5.359 | 5.359 | 4.856 | 9.463 |
| Real-time RE-USE, exit 12, streaming | 7.621 | 7.621 | 7.005 | 13.538 |
| MossFormer2, fixed 15 s ORT window | 0.240 | 0.240 | 0.069 | 0.277 |

MossFormer2 is a throughput reference, not a latency-equivalent alternative:
its fixed export needs 15-second inputs. Its three passes discard the first
and take the median of the last two, matching the existing benchmark method.
The configurable official decoder uses a different, four-second window; those
numbers are not measured by this export.

For completeness, offline batched Real-time RE-USE RTFs at 0.5-second context
are 2.488 / 6.172 / 9.148 (one thread, exits 3/8/12), versus
1.524 / 3.719 / 5.481 (four threads). Four-thread total CPU costs are
2.742 / 6.703 / 9.882 CPU-seconds/audio-second. These offline values must not
be substituted for frame-by-frame timings when assessing a streaming plugin.

At one thread, streaming RE-USE exits 3/8/12 average 50.8 / 107.2 / 152.4 ms
of work per 20 ms hop. Four threads average 42.9 / 97.1 / 140.1 ms. These are
means, not worst-case deadlines. Extra PDC/look-ahead cannot cure sustained
RTF above 1 without changing execution strategy or processing throughput.

Separate five-second mono native plugin renders confirm the DPDF baseline:
DPDFNet-2 takes 0.541 CPU-seconds (one thread) or 0.450 s elapsed / 1.740
CPU-seconds (four threads); DPDFNet-8 takes 1.568 CPU-seconds or 1.281 s
elapsed / 5.053 CPU-seconds. Threading preserves rendered output within
1.2e-7 peak error. These include the plugin's processing/flush overhead and
are separate from the network-only table.

### Backend qualification and correctness

DPDFNet and MossFormer2 use their optimized ONNX Runtime CPU graphs (ORT
1.31.0). NVIDIA's supplied RE-USE scripts explicitly reject CPU execution and
depend on CUDA Mamba kernels. For evaluation, we use the unmodified author
model layers and trained weights in PyTorch 2.14.1, with Mamba's author
unfused implementation and a small C++ float32 selective-scan replacement.
The kernel builds with clang++ -O3 -ffast-math and Accelerate vector math;
macOS parallel scans use GCD with the requested task count. This is not an
ONNX export, torch.compile run, or production inference engine.

The scan is checked against the upstream PyTorch reference (maximum absolute
error 1.34e-5), and a complete Mamba module agrees within 1.5e-8 on its fixture.
The author's streaming wrapper agrees with its offline model at all three
depths and both thread settings: maximum complex-spectrum discrepancy 4.09e-5.
All timed output tensors are checked finite. Numerical parity validates the
evaluation path; it does not establish perceptual quality on dialogue.

Dense convolution/matrix operation counts at the measured 0.5-second input:

| RE-USE model | Dense conv/matmul G MAC/audio-s, excluding selective scan |
|---|---:|
| NemotronLabs RE-USE / laughter | 291.90 |
| Real-time RE-USE, exit 3 | 54.27 |
| Real-time RE-USE, exit 8 | 78.49 |
| Real-time RE-USE, exit 12 | 97.86 |

Counts use PyTorch FlopCounterMode's dispatched conv/matmul FLOPs divided by
two. They exclude the C++ scan, normalization, activations and other
elementwise work, and include finite-window boundaries. They are not total
model MACs under the DPDF paper's profiling convention. Nevertheless, this
substantial dense work supports treating RE-USE as a heavier architecture,
not assuming the entire wall-time gap is an inefficient Python scan loop.
The standard model's C++ scan accounts for about 5.97 of 15.60 elapsed seconds
per half-second input at one thread. Weight count alone is a poor CPU proxy.

### Reproduction and provenance

Run from the DeReverb repository root with development dependencies `torch`,
`einops`, `huggingface_hub`, `safetensors`, `numpy` and `onnxruntime` installed:

```sh
.venv/bin/python scripts/fetch_reuse_benchmark.py
.venv/bin/python scripts/benchmark_reuse.py --threads 1 4 --seconds 0.5 --repeats 3 --stream-frames 25
.venv/bin/python scripts/benchmark_mossformer.py Dependencies/mossformer-evaluation/mossformer2_se_48k.onnx --output Dependencies/reuse-benchmark/mossformer-benchmark.json
```

The fetch script checks pinned weight hashes, preserves author licence files,
and builds the CPU scan; do not rebuild the library while a benchmark is using
it. The Linux fallback uses temporary std::threads for the scan, so it remains
an evaluation implementation rather than a tuned Linux inference backend.

Pinned HF revisions:

- NemotronLabs RE-USE: `31f82f2efad1095034492f236e8dac9239ba713b`.
- NemotronLabs RE-USE-laughter: `1b1521dd659608e1e063ada83e0acfe1da473a8b`.
- Real-time RE-USE: `4c0c186272ca853cd18d832fc5c28777b62f32d1`.
- Upstream Mamba: `e9594ce1c732d97440f0332fdc43170a2294dbfa`.

Raw timing arrays, runtime versions, numerical checks, source hashes and
operation counts are in `Dependencies/reuse-benchmark/benchmark.json`;
the MossFormer refresh is alongside it. Native render records are under
`validation-output/reuse-benchmark/dpdf2-native` and `dpdf8-native`.
Downloads and raw local artifacts are ignored by version control.

Decision: keep RE-USE on the quality/GPU research list. A tuned CPU export
could improve these results, but neither the standard nor shallow streaming
checkpoint is currently a qualified CPU replacement for DPDFNet. No GPU
timings or Intel/REAPER timings were measured. No plugin engine changed.

## FastEnhancer fullband training estimate — 2026-10-23

User training hardware: desktop RTX 3060 12 GB, or this M3 Pro MacBook.
For Base/Small, prefer the existing CUDA trainer on the RTX 3060. Its 12 GB
should be workable with mixed precision and a tuned batch size, but peak
training memory has not been measured. No training was launched.

Inspected the [author's 48 kHz release](https://github.com/aask1357/fastenhancer/releases/tag/ckpt-v1.0.0-48khz),
specifically `fastenhancer_b.zip`. Retrieved only the configuration and train
TensorBoard event file using ZIP range reads. Logged epochs 1..500 span
17.832 hours (2026-02-22 13:37:05 UTC to 2026-02-23 07:27:00 UTC). Median gap
between epochs is 127.64 seconds, range 125.42..155.08 seconds. Those gaps
include the training loop's validation/periodic work. Release notes specify
one GPU for Base/Small/Tiny; the GPU model for this fullband run is not stated.
Do not label this an RTX 3060 measurement or assume the RTX 3090 attribution
for a separate 16 kHz release also applies here.

Embedded config: 48 kHz, two-second crops, batch 64, fp16, 16,384 random clips
per nominal epoch, 500 epochs. This means 256 updates/epoch and 128,000 total
updates, about 4,551 hours of sampled audio exposure including repeated draws.
A nominal epoch is not a pass through the entire source corpus.

Planning estimates for one RTX 3060, assuming similar two-second crops and
efficient data loading, with dataset preparation excluded:

| Experiment | Base | Small |
|---|---:|---:|
| Exploratory dereverb fine-tune / early listening checkpoint | a few hours | a few hours |
| Substantial fine-tuning from existing 48 kHz denoising weights | 8–24 h | 12–48 h |
| Full training run from scratch, roughly the published schedule | 2–4 days | 3–7 days |

These are deliberately broad engineering budgets, not measured 3060 speeds or
guarantees of convergence. Changing a denoising checkpoint to dry dereverb
could require as much work as scratch training. Longer crops, smaller batches,
CPU RIR convolution, storage and repeated experiments can materially change
elapsed time. Several candidate runs should be budgeted separately from one
successful training run. A 500–1,000-step throughput/memory pilot followed by
validation timing would replace this estimate with a hardware-specific one.

The [current trainer](https://github.com/aask1357/fastenhancer/blob/main/train.py)
asserts CUDA availability, selects CUDA devices and initializes NCCL, even
for single-GPU training. The Mac would need an MPS port plus validation of
recurrent, FFT/complex-loss and mixed-precision paths. No credible Mac GPU
training-time estimate is available yet; do not assume its inference speed
predicts training speed. The Mac is useful for preparation, CPU inference
benchmarks and listening evaluation while the desktop trains.

Downloaded evidence and derived timing summary are under
`Dependencies/alternative-research/fast48-b-*` and
`fast48-b-training-time.json`.

## Additional ready to run compact checkpoint search — 2026-10-23

No new checkpoint was fully qualified as a replacement combining DPDFNet-2's
CPU budget, subsecond context, fullband audio and demonstrated removal of
early reflections. Two additional legacy options were verified runnable with
their existing weights; distinguish them from a recommendation to ship.

### UVR De Reverb by aufr33 and jarredou

This is **UVR-De-Reverb-aufr33-jarredou.pth**, not the older 223.7 MB
UVR-DeEcho-DeReverb. The [available mirror](https://huggingface.co/Politrees/UVR_resources/blob/main/models/VR_Arch/UVR-De-Reverb-aufr33-jarredou.pth)
holds a 58,928,133-byte checkpoint, SHA256
`fff726b0adf09f2eadc2151645557db81e1a01fe15d91f9bbbfa9b50a007f1fd`.
It was publicly mirrored by February 2025; a 2026 conversion/upload must not
be mistaken for a new trained model. Original training/release date is unclear.

Strict loading into the author VR 5.1 architecture succeeds with 14,637,906
trainable parameters, capacity 32/128 and 896 combined frequency bins. Its
multiband mid/side frontend uses 44.1 kHz in the top band, a 576-sample hop,
and a fullband configuration. It accepts stereo/dual-mono audio through the
existing UVR or python-audio-separator pipeline; perceptual results on our
dialogue material have not been established. It separates dry audio, but a
formal early-reflection target policy was not located.

[UVR's author README](https://github.com/Anjok07/ultimatevocalremovergui#license)
permits third-party use of its models under MIT with credit. Aufr33 is a UVR
developer; the mirror also declares MIT. Retain model-specific attribution to
aufr33 and jarredou and preserve the licence evidence with any distribution.
Do not generalize this licence to arbitrary community models in the zoo.

Native author PyTorch CPU network timings on the M3 Pro, float32, one warmup
and median of three timed passes, with unchanged weights:

| Input window | Kept output | 1-thread CPU s/audio-s | 4-thread elapsed RTF | 4-thread CPU s/audio-s |
|---|---|---:|---:|---:|
| 512 frames, about 6.69 s | 384 frames, 5.016 s | 0.189 | 0.140 | 0.280 |
| 160 frames, about 2.09 s | 32 frames, 0.418 s | 0.721 | 0.490 | 0.970 |

The unmodified predictor discards **64 frames at each edge**. All costs above
are divided by kept output duration, not the larger input duration. Reducing
windows therefore increases repeated computation. A 64-frame margin is about
0.836 seconds, but this is not the complete plugin latency: bidirectional
LSTMs require the selected window and chunk scheduling/computation add delay.
No subsecond operating latency or short-window perceptual quality is proven.
The default-window cost is about 1.7x the earlier DPDFNet-2 ORT measurement;
the smaller-window cost is about 6.4x. This is a credible audio audition
candidate, with a significant latency/efficiency tradeoff.

### Microsoft NSNet2 fullband baseline

The original 2020/2021 family includes an actual native 48 kHz ONNX model.
It is recoverable from [Microsoft's archived source revision](https://github.com/microsoft/DNS-Challenge/tree/a052ad5a7714bcc6069b515666e837bf973099de/NSNet2-baseline):
`nsnet2-20ms-48k-baseline.onnx`, 24,674,693 bytes. Model/data licence is
CC-BY-4.0; the code has a separate MIT licence. The 48 kHz graph takes
`[batch,time,513]` features and returns masks of the same shape. The actual
published frontend uses a 960-sample window, 1024-point FFT and 512-sample hop.

It runs unchanged with ONNX Runtime 1.31.0 CPU:

| Sequence | 1-thread CPU s/audio-s | 4-thread elapsed RTF | 4-thread CPU s/audio-s |
|---|---:|---:|---:|
| 47 frames, 0.501 s | 0.0186 | 0.0060 | 0.0236 |
| 469 frames, 5.003 s | 0.0180 | 0.0057 | 0.0223 |

This is a low-cost ready-to-run comparison baseline, **not a verified dry
dereverb replacement**. The [original paper](https://arxiv.org/html/2008.06412v1)
explicitly defines a noise-suppression objective that may retain reverberant
speech. A later paper's generic description of NSNet2 as denoise/dereverb is
insufficient proof of the exact 48 kHz checkpoint's target or early-reflection
behaviour. Its age also makes it lower priority than a current, validated model.

The shipped graph exposes only feature input and mask output: recurrent state
is internal and resets between sequence calls. Continuous VST processing would
need a state-preserving export or a validated overlap/warmup strategy. This is
a graph-interface issue, not an ONNX Runtime inability to carry recurrent state.

### Recent leads checked and excluded

- **U-DREAM / phase-invariant FullSubNet (2026):** public MIT weights exist on
  Zenodo. Inspected the actual archived configurations for supervised EARS
  BiLSTM and FullSubNet: the dataset explicitly resamples to **16 kHz**. The
  existence of 48 kHz RIR configs in the source does not qualify these speech
  checkpoints as fullband. [Author code](https://github.com/Louis-Bahrman/UDREAM),
  [checkpoint archive](https://zenodo.org/records/19672464).
- **Audiojs dereverb-room ONNX (October 2026):** ready 60.2 MB export of the
  existing September 2025 Anvuew room checkpoint, not a newly trained small
  model. Still 29.4M parameters and a fixed 8.7-second window; fp16 storage is
  cast to float32 computation. GPL-3.0. Converter reports removal of early
  reflections in speech tests, making this a quality reference, not a newly
  qualified economical low-latency model. [Export card](https://huggingface.co/audiojs/dereverb-room).
- **SoundsRight / sound-of-silence 48 kHz community checkpoints (2025):** the
  inspected releases contain roughly 1.3 GB SGMSE-family diffusion checkpoints,
  not compact streaming replacements. Checkpoint size includes training state;
  shrinking that file does not eliminate iterative inference cost.
- **Sparse NSNet2 compression checkpoints:** the attractive tiny structured
  models inspected are trained on VoiceBank-DEMAND at **16 kHz**.
  [Author card](https://huggingface.co/claroche1/sparse-nsnet2-checkpoints).
- **LAFUFU:** source supports fullband latent diffusion, but official evaluation
  instructions require supplied AE/score checkpoints; no ready public weight
  download was found in that repository. [Author code](https://github.com/SamsungLabs/LAFUFU).
- **MDX23C De-Reverb by aufr33/jarredou:** available mirror checkpoint is
  448.1 MB. FoxJoy Reverb HQ is 66.8 MB and dates to 2023; neither establishes
  a smaller current model meeting our mono-room/context requirements.

### Local reproduction

`scripts/benchmark_small_dereverb.py` repeats the two network probes and
checks the VR weight hash, strict weight loading and finite output. Downloads
are held in `Dependencies/vr-dereverb-evaluation` and `nsnet2-evaluation`;
each has `benchmark.json`. The VR probe needs unmodified author `nets_new.py`
and `layers_new.py` in a local `vr` package, plus upstream `crop_center` from
`spec_utils.py`. UVR source revision inspected:
`a5f88453bfb2b38b05a965bcf67727243e0cbf19`. The matching frontend parameters
are in python-audio-separator's `4band_v4_ms_fullband.json` (896 bins).
NSNet2 files are preserved from Microsoft's archived revision linked above.
Supporting cards, metadata, licences and extracted U-DREAM configs are in
`Dependencies/alternative-research`. These tests exclude audio frontends,
resampling and host scheduling and do not measure dialogue quality. No plugin
model or engine was changed, and no model training is required for either probe.


## UVR audition implementation (0.6)

UVR-De-Reverb-aufr33-jarredou is now available in the experimental plugin with
112+32+16 and 64+32+64 frame windows. It uses the released Dry-stem weights,
a new ONNX multiband waveform wrapper and native context retention/cropping.
The earlier research-only statements above describe their original evaluation.
See README, performance.md and validation.md for current behavior: CPU-only,
four inference threads by default and shared 1.720 s PDC at a 48 kHz host.
This comparison establishes a way to audition the crops; it does not establish
that this model meets the desired multi-instance CPU budget or speech quality.
