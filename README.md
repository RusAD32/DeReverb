# DeReverb 0.8 — FastEnhancer checkpoint comparison

CPU-only speech dereverberation VST3 and standalone, comparing the two completed
48 kHz FastEnhancer Small checkpoints supplied on October 25:

- **Best (103000)** — best checkpoint, step 103,000.
- **Latest (128000)** — final checkpoint, step 128,000.

Both FP32 models are embedded. Playback needs no Python, downloads, GPU or
OpenVINO. One inference thread is the default. The model runs at 48 kHz;
r8brain converts other supported host rates. Each deployed network is 0.87 MB.
This is a listening prototype; the full training cycle did not consistently
solve early-reflection removal in the external smoke tests. See [performance.md](performance.md).

## Comparing in the DAW

Choose the checkpoint in **Mode**. Both modes have identical PDC: **2,560 samples
at 48 kHz (53.33 ms)**. Other rates include resampler buffering. After switching,
allow about 420 ms of processed audio for recurrent warmup and crossfade, then
compare. Only the active model runs during steady playback; both briefly run
while switching. For repeatable comparisons, select a mode and restart playback
from the same point, allowing the same preceding speech context.

- **Strength:** delayed original to cleaned audio, 0–100%.
- **Clean level:** cleaned signal after Strength, default 0 dB.
- **Reverb level:** aligned original minus cleaned signal, default mute. To hear
  what is removed, mute Clean and set Reverb to 0 dB. Both at 0 dB reconstruct
  the original. The -60 dB endpoint is exact mute.
- **Output:** smoothed master gain, no limiter.

Mono and exact dual-mono use one inference. When stereo channels diverge, the
second channel receives a copy of the complete transform/recurrent state before
independent processing begins. Delta monitoring uses the same network output.
Exact digital-zero gaps sleep after the reported tail drains; quiet nonzero
speech is not gated. Transport changes reset histories. Realtime inference uses
a worker; offline and VST3 prefetch drain synchronously. Late/dropped counters
remain visible; missed deadlines fall back to aligned dry audio.

**Use a fresh instance.** This prototype retains the DeReverb plugin ID and
parameter IDs while replacing the previous UVR mode meanings. Keep the 0.7
binary for existing projects. Packaging does not install or overwrite anything
in the system plugin directory.

## Build and try

Locally verified: macOS 14+, Apple Silicon. VST3:
`build/macos-release-arm64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`.
The sibling `Standalone/DeReverb.app` is also built. The Mac bundle is ad-hoc
signed for local testing and is not notarized. Linux/Windows builds require
native compilation; they have not been tested on this Mac.

On a Linux machine with this source checkout, CMake 3.22+, Ninja, C++20 and the
usual JUCE dependencies (ALSA, X11 extensions, fontconfig):

```sh
python3 scripts/fetch_dependencies.py
# Copy the two ONNX files and manifest from the 0.8 package's Models directory
# into this checkout's Models directory. Training checkpoints are not in Git.
cmake --preset linux-release-x64 -DDEREVERB_FASTENHANCER_PROTOTYPE=ON -DDEREVERB_INFERENCE_THREADS=1
cmake --build --preset linux-release-x64 -j 6
ctest --preset linux-release-x64
```

Use `macos-release-arm64` on this Mac. To stage the exact local exports instead
of copying package assets, run `python3 scripts/prepare_fastenhancer_plugin.py`.
It verifies pinned checkpoint identities and ONNX hashes. The model manifest is
`Models/fastenhancer_manifest.json`. No training is performed during the build.

```sh
build/macos-release-arm64/DeReverbRender input.wav best.wav 257 0 1 103000
build/macos-release-arm64/DeReverbRender input.wav latest.wav 257 0 1 128000
.venv/bin/python scripts/validate_fastenhancer_plugin.py
python3 scripts/package_macos.py
```

Renderer arguments: input, output, block size, realtime (0/1), strength, model
(103000/128000; legacy 2/8 also available), clean gain, reverb gain,
force independent stereo (0/1), inference threads (0 = build default). WAV
output is trimmed for PDC and retains the input sample rate.

To build the previous UVR backend, configure
`-DDEREVERB_FASTENHANCER_PROTOTYPE=OFF -DDEREVERB_UVR_PROTOTYPE=ON` and follow its
export/split/OpenVINO preparation scripts. For DPDFNet use both prototype flags
OFF. The generic backend interface remains available for a future Quality/GPU
mode; this comparison uses CPU only.

## Implementation and licensing

The native frontend reproduces the author's periodic Hann, 1024-point centered
STFT, reflected startup, 512-sample hop, three persistent GRU caches and
window-square-normalized overlap-add. It retains context across ordinary hops.
There is one hop of intrinsic transform latency plus four hops of worker
allowance. The native output is checked against the retained benchmark WAVs;
KissFFT and PyTorch FFT differ slightly in FP32 rounding.

FastEnhancer by AHN Sung Hwan is MIT-licensed, source revision
`85d98a689a85b956dec384f258b075859ca50263`. These are user-trained refinement
weights, not the author's original denoising checkpoint. The local comparison
build does not establish redistribution rights for every training source;
review the training-data licenses before publishing trained weights. No EARS
evaluation audio is included in the plugin package.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for FastEnhancer, ONNX
Runtime, KissFFT, r8brain, legacy backends, and JUCE's separate AGPLv3/commercial
terms. Validation results: `validation/fastenhancer-0.8-macos-arm64.json`.
