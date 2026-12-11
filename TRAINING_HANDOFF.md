# FastEnhancer fullband dereverb training handoff

Prepare a reproducible training setup and run a bounded pilot on an **RTX 3060
12 GB, Intel i7-13700KF, CachyOS Linux**. The goal is a compact CPU model for a
free dialogue dereverb VST3. Complete setup and report pilot results; leave a
long training run ready to launch rather than starting one automatically.

## Model and product requirements

- Start by fine-tuning **FastEnhancer Small at 48 kHz**, about 207k parameters.
  Base at 48 kHz, about 101k parameters, is the fallback for faster experiments.
- Use the existing fullband **denoising** weights as initialization. The
  experimental dereverb checkpoint inspected so far is **16 kHz** and is not
  suitable initialization for an unchanged fullband architecture.
- Remove early and late reflections while preserving consonants, voice identity,
  expressive speech and already-dry speech. Avoid adding unnecessary denoising.
- Keep native 48 kHz input/output and streaming inference. The plugin already
  supports resampling through r8brain; eventual 44.1 kHz models are acceptable.
- Current usable baseline is Apache-2.0 DPDFNet-2 HR, 2.58M parameters, published
  2.42 G MACs. DPDFNet-8 and RE-USE were too costly for the intended CPU budget.
  FastEnhancer quality on this task remains to be established.

Project: [private DeReverb repository](https://github.com/RusAD32/DeReverb).
The setup can live separately if repository access is unavailable. The plugin
does not need modification for this task.

## Environment and initialization

1. Inspect `nvidia-smi`, driver compatibility, Python and available disk space.
   Use an isolated environment and pin the FastEnhancer source commit and package
   versions. The author's tested setup includes **Python 3.13, PyTorch 2.7.1,
   matching torchaudio, CUDA 12.8**; select a compatible CUDA wheel for the actual
   driver. Install project dependencies and record the working environment.
2. Download `fastenhancer_s.zip` from the **48 kHz** checkpoint release below.
   Preserve its configuration, licence/provenance, URL and SHA256. Instantiate
   its exact architecture and require a strict weight load before adapting data.
3. Implement explicit **weights-only initialization** for fine-tuning. In the
   inspected wrapper, `load()` also restores epoch, optimizer, scheduler and
   scaler; a release checkpoint may already be at epoch 500. Reset these for a
   new experiment. Preserve full-state resume for continuing our own runs.
4. Start with mixed precision, two-second crops, microbatch **8 or 16**, and
   tune upward after checking peak VRAM. A provisional fine-tuning learning rate
   is **1e-4**; preserve the author's optimizer grouping initially. Record crop
   length, microbatch, accumulation and optimizer-update count explicitly.

## Dataset and target correctness

Locate the supplied dataset and establish its manifest and usable terms. Split
by **speaker and room/RIR** to prevent leakage. If paths or licences are missing,
finish environment setup and a synthetic smoke test, then report what is needed.

Use paired reverberant input and **anechoic/dry target**. For synthesized pairs,
convolve clean speech with a full room impulse response; shift the dry target
to the direct-path arrival, typically using the RIR peak as the alignment
reference. Keep gain consistent between input and target. Convolve with enough
preceding context before taking aligned crops so reverberation tails are intact.
Include identity pairs and varied early-reflection patterns and decay times.

**Audit the tensors entering the loss.** An untouched early-reflection window
is not the desired target. The repository supports several target policies in
different loaders; adding `rir_target_type: anechoic` to an unrelated YAML file
does not establish that the selected loader actually uses it. The standard
48 kHz configuration disables reverb augmentation. Use a suitable loader or a
small paired-data adapter and save several actual input/target examples for
inspection. All model training and inference audio must remain 48 kHz.

## Pilot and validation

1. Overfit a tiny fixed batch to establish that the data, losses, gradients and
   weight updates work. Check finite losses and gradients, and save/reload a
   checkpoint with optimizer, scheduler, scaler and step counters intact.
2. Run **500–1,000 timed training steps, capped at 30 minutes**, with a warmup
   excluded from throughput statistics. If the cap is reached, report completed
   steps. Measure actual data loading/augmentation as well as GPU work, peak VRAM,
   seconds per optimizer update and a representative validation pass.
3. Save held-out input, target and output WAVs at 48 kHz. Compare the initial
   checkpoint with the pilot on dry speech, short reflective rooms, long tails
   and quiet consonants. Use aligned SI-SDR and listening; do not select solely
   by a generic denoising score. A short pilot validates setup, not final quality.
4. Report a hardware-specific estimate for a substantial fine-tune and a longer
   run. The author's Base release logs span about 18 hours for epochs 1–500 on
   an unspecified single GPU. Its recipe samples 16,384 two-second clips per
   epoch, batch 64: about 128,000 optimizer updates overall. That is a reference,
   not a measured RTX 3060 speed or required convergence schedule.

## Deliverables

Return the pinned environment, source/checkpoint hashes, dataset manifest/split,
final config, setup and pilot commands, and a resumable launch command. Include
the pilot checkpoint, timing/VRAM report, sample WAVs, and any unresolved issues.
Keep best-validation and latest checkpoints separately and use a resumable log.
Document the later path to streaming **spec-to-spec ONNX export** with external
STFT, followed by CPU benchmarking against DPDFNet-2 before plugin integration.

## Primary references

- [FastEnhancer source and MIT licence](https://github.com/aask1357/fastenhancer)
- [48 kHz weights and training logs](https://github.com/aask1357/fastenhancer/releases/tag/ckpt-v1.0.0-48khz)
- [Small fullband configuration](https://github.com/aask1357/fastenhancer/blob/main/configs/fastenhancer_48khz/s.yaml)
- [Training environment](https://aask1357.github.io/fastenhancer/installation/training/)
- [Training commands](https://aask1357.github.io/fastenhancer/train/fastenhancer/)
- [Why align anechoic targets to direct arrival](https://arxiv.org/html/2603.02641v4)

In the DeReverb checkout, `model-evaluation.md` contains the earlier model
research and CPU measurements. Research state: October 23, 2026.
