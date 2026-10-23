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
