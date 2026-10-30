# DeReverb 0.8.2

CPU speech dereverberation VST3 with exactly two embedded 48 kHz models:

| Choice | Checkpoint | Runtime |
| --- | --- | --- |
| Model B | 64,000 | ONNX Runtime, dynamic INT8 dense/GRU weights; FP32 signal and state |
| Model A (default) | 96,000, completed original training without subsequent refinement | OpenVINO CPU FP32, 24 explicit convolution caches |

The editor follows the RusAD purple palette and logo used by PeakGuard and
SmartDucking. Its only controls are **Clean**, **Reverb**, two independent
**Enable** buttons and a **Model A / Model B** selector. Architecture names,
checkpoint numbers and runtime diagnostics are omitted from the editor.
The compact editor is 640 × 380, with an Input peak meter in the header and
Clean/Reverb meters below the dials.

Developer mapping: Model A is the final TCN; Model B is Fresh Small. Internal
model values stay 1=TCN and 0=FastEnhancer, preserving saved model selections.

Choose either model in the single **Model** dropdown. Previous Small Latest and
Medium variants are omitted from this build. Historical ONNX exports remain in
the source tree for earlier experiments. The postfilter remains removed.
No Python, downloads or GPU are required during playback. PFFFT performs the
1024-point transforms; r8brain handles other supported host sample rates.
The TCN has 3,097,411 parameters, 1.92 seconds of causal history, and predicts
real suppression gains while retaining input phase. Provenance and export
checks are recorded in `Models/tcn_manifest.json` and
`validation-output/fresh-tcn-final-20261030/`.

The version stays **0.8.2**. Both choices retain common PDC of **3,584 samples
at 48 kHz (74.67 ms)** for normal maximum host blocks. Larger advertised blocks
increase scheduling PDC; other sample rates include resampler buffering. Only
the selected model runs in steady playback; both run briefly during switching.
For comparisons, select the model before restarting playback with the same
preceding audio. The TCN needs up to 1.92 seconds to fill its full history.
New presets round-trip the two-model choice. Existing mode automation now
addresses Fresh Small / TCN Final. Older Best/Latest + Small/Medium
presets migrate to Fresh Small; deleted model choices cannot be restored.
The weights retain the previously accepted noncommercial training-data scope,
including EARS. This local build is not a new strict-acceptance release.

## Comparing in the DAW

![DeReverb editor](Resources/DeReverb-editor.png)

- **Clean / Reverb:** rotary level controls from exact mute (`-inf`) to +6 dB.
  Their gain taper places **0 dB exactly at the middle**. Both default to 0 dB;
  double-click restores 0 dB, and the numeric readout is editable.
- **Enable:** Clean starts enabled, Reverb starts disabled. Switching a stem off
  keeps its dial value. Both paths use the existing smoothed mixing; no second
  neural inference is introduced for the removed signal.
- **Model:** Model A / Model B, with A selected in a fresh instance.
- **Meters:** Input, Clean and Reverb sample peaks, combined across channels.
  Stem readings are after Strength but **before their levels, Enable switches
  and master gain**, so Reverb activity stays visible when monitoring is off.
  The scale is -60 to +6 dBFS, with a 0 dBFS tick, a held peak marker and a red
  over-zero indicator. Meter capture stops when the editor closes; metering
  uses the already calculated stems, with no additional inference or buffers.

To audition the removed signal, disable Clean and enable Reverb. With both
stems enabled at 0 dB, the output reconstructs the aligned original. Both off
mute the output. Host bypass still passes the delayed original.

Strength, master Output and the silence policy are removed from the editor.
Their parameter IDs remain available for existing sessions and host automation.
Fresh instances use full strength, unity master gain and a two-second silent
tail before inference pauses. Existing digital-zero handling, resampling and
model-switch crossfades are unchanged.

Old presets migrate dial-based mute into the corresponding Enable state, with
that muted dial reset to unity. Existing model indices remain stable. Saved
stem levels above +6 dB are capped to the new maximum. The stem parameter
ranges now end at +6 instead of +12; old normalized gain automation should be
reviewed when opening a project with this updated prototype.

Mono and exact dual-mono use one inference. When stereo channels diverge, the
second channel receives a copy of the complete transform/recurrent state before
independent processing begins. Delta monitoring uses the same network output.
Quiet nonzero speech is not gated. Silence pause is managed by the backend;
the processor no longer resets it at zero boundaries. Continuous retains the
complete recurrent history. Transport changes reset histories. Realtime inference uses
a worker; offline and VST3 prefetch drain synchronously. Late/dropped counters
remain available through developer diagnostics; missed deadlines fall back to aligned dry audio.

For the pause modes, a host may auto-bypass after the reported tail: **2.1173 s
at 48 kHz** for normal maximum blocks. The report stays conservatively at the
two-second maximum for either pause choice, so cached host values remain safe.
Other rates/block sizes include their own pipeline/filter drain. This does not
increase PDC. After enough exact-zero input and a zero output block, a forward
timeline gap resumes the saved stream instead of resetting it. While the host
omits callbacks the entire pipeline freezes, so analysis phase can differ from
continuously clocked processing. Known-clean and annotated-aspiration checks
found only small metric changes; see [performance.md](performance.md).

Stop/start, backward jumps, jumps before drain and explicit host resets still
reset state. A forward seek from drained silence cannot be distinguished from
auto-bypass without an explicit host reset; it retains state. Host deactivation
or re-preparation can also reset the plugin. The tests simulate omitted
callbacks; actual REAPER/Linux behavior needs confirmation. To compare truly
continuous inference through every silent frame, disable host auto-bypass and
set the host Silence parameter to Continuous. The 1/2 s setting changes silent CPU work, not latency.
Restart playback from the same point when comparing policies.

**Use a fresh instance.** This prototype retains the DeReverb plugin ID and
parameter IDs while replacing the previous UVR mode meanings. Keep the 0.7
binary for existing projects. Packaging does not install or overwrite anything
in the system plugin directory.

## Build and try

Locally verified: macOS 14+, Apple Silicon. VST3:
`build/macos-release-arm64/DeReverb_artefacts/Release/VST3/DeReverb.vst3`.
The sibling `Standalone/DeReverb.app` is also built. The Mac bundle is ad-hoc
signed for local testing and is not notarized. The earlier 0.8.0 four-model build
was verified on Linux x86_64; the 0.8.2 fix/pause/host-tail policy is validated on this Mac.
Linux 0.8.2 and Windows require separate native validation.

On a Linux machine with this source checkout, CMake 3.22+, Ninja, C++20 and the
usual JUCE dependencies (ALSA, X11 extensions, fontconfig):

```sh
python3 scripts/fetch_dependencies.py
# Original FP32 and separate dynamic INT8 exports are included in Models/.
# Training checkpoints and training audio are not in Git.
cmake --preset linux-release-x64 -DDEREVERB_FASTENHANCER_PROTOTYPE=ON -DDEREVERB_INFERENCE_THREADS=1
cmake --build --preset linux-release-x64 -j 6
ctest --preset linux-release-x64
```

Use `macos-release-arm64` on this Mac. To stage the exact local exports instead
of copying package assets, run `python3 scripts/prepare_fastenhancer_plugin.py`.
It verifies pinned checkpoint identities and ONNX hashes. The model manifest is
`Models/fastenhancer_manifest.json`; `Models/fastenhancer_int8_manifest.json`
records the quantized exports and their source hashes. To regenerate INT8 exports
in the local development workspace, run `.venv-export/bin/python scripts/prepare_fastenhancer_int8.py`.
No training is performed during the build.

```sh
build/macos-release-arm64/DeReverbRender input.wav best.wav 257 0 1 64000
build/macos-release-arm64/DeReverbRender input.wav latest.wav 257 0 1 7750
.venv/bin/python scripts/validate_fastenhancer_plugin.py
.venv/bin/python scripts/check_exact_plugin_input.py
.venv/bin/python scripts/validate_silence_policy.py
.venv/bin/python scripts/validate_host_silence.py
.venv/bin/python scripts/probe_reset_warmup.py
python3 scripts/package_macos.py
```

Renderer arguments: input, output, block size, realtime (0/1), strength, model
(64000/7750/36000/46750; legacy 2/8 also available), clean gain, reverb gain,
force independent stereo (0/1), inference threads (0 = build default). WAV
output is trimmed for PDC and retains the input sample rate.

To build the previous UVR backend, configure
`-DDEREVERB_FASTENHANCER_PROTOTYPE=OFF -DDEREVERB_UVR_PROTOTYPE=ON` and follow its
export/split/OpenVINO preparation scripts. For DPDFNet use both prototype flags
OFF. The generic backend interface remains available for a future Quality/GPU
mode; this comparison uses CPU only.

`DeReverbRender` remains the continuous model reference. The latter two scripts
exercise the full processor/pause path with the `--render-input` option on
`DeReverbProcessorTests`. See the validation scripts for its arguments.

## Implementation and licensing

The native frontend reproduces the author's periodic Hann, 1024-point centered
STFT, reflected startup and window-square-normalized overlap-add. Small uses
a 512-sample hop and three persistent GRU caches; TCN uses the same hop
and 24 causal convolution caches. Both retain context across ordinary hops. A buffered adapter
aligns both models to 1,536 samples of intrinsic latency plus 2,048 samples
of worker allowance for normal host buffers. The native output is checked against the retained benchmark WAVs;
PFFFT performs the native neural FFTs in FP32; the resampler uses double precision. Plans and aligned scratch buffers are prepared outside processing.
DC/Nyquist packing and the existing inverse normalization are preserved; PFFFT
and PyTorch FFT differ slightly in FP32 rounding.

FastEnhancer by AHN Sung Hwan is MIT-licensed, source revision
`85d98a689a85b956dec384f258b075859ca50263`. These are user-trained refinement
weights, not the author's original denoising checkpoint. The local comparison
build does not establish redistribution rights for every training source;
review the training-data licenses before publishing trained weights. No EARS
evaluation audio is included in the plugin package.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for FastEnhancer, ONNX
Runtime, PFFFT, KissFFT (test reference), r8brain, legacy backends, and JUCE's separate AGPLv3/commercial
terms. Validation results: `validation/fastenhancer-0.8-macos-arm64.json`.


## RoFormer training research prototype

The regular 1.13M BS-RoFormer and 1.22M recurrent-memory hybrid are separate
Python research models; they do not replace the VST's FastEnhancer checkpoints.
Train regular BS first using the established data/loss, then initialize the
hybrid's shared backbone from that checkpoint. Zero-initialized memory gates
preserve the regular output at matching framing before hybrid fine-tuning.

See the [training-PC handoff](training/roformer/README.md) for model/config APIs,
CUDA smoke commands, chronological-state training, checkpoint transfer and CPU
benchmarking. Local CPU semantic tests and synthetic training/checkpoint smokes
pass. CUDA training and actual hybrid dereverb quality remain unverified.
