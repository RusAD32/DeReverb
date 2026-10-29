# Regular BS first, recurrent-memory hybrid second

This is the handoff for the training PC: **RTX 3060 12 GB, i7-13700KF, CachyOS**.
The code is a runnable research prototype for benchmarking and training, independent
of the current DeReverb VST. It does not contain trained RoFormer weights.

The later **cacheable chunkwise variant**, without GRUs and with explicit
per-stage attention caches, has its own [handoff](CACHEABLE.md) and `cached.yaml`.
Its attention rule and causal frontend differ from the regular/shared/staged
models described below; use the corresponding training and rendering adapter.

The user's FastEnhancer training recipe is already producing subjectively about
75–80% of Acon's quality, with the larger gap in larger rooms. **Reuse that dataset,
augmentation, clean targets, loss, validation split and training method.** This task
is an architecture comparison, not a request to redesign the established recipe.
Adapt sequence/framing/state handling as described below.

## Files

- `dereverb_roformer/model.py`: regular 1,129,958-parameter BS and hybrid 1,221,224-parameter model.
- `dereverb_roformer/framing.py`: aligned global STFT and emitted waveform regions.
- `dereverb_roformer/training.py`: existing-loss adapter and chronological rendering.
- `dereverb_roformer/checkpoint.py`: strict resume and regular-to-hybrid initialization.
- `training/roformer/regular.yaml`, `hybrid.yaml`: architecture/framing candidates, not replacement data/loss recipes.
- `scripts/train_roformer_smoke.py`: synthetic CPU/CUDA wiring check only.
- `scripts/benchmark_hybrid_roformer.py`: active-memory CPU timing, eager and optionally compiled.
- `Tests/Python/test_hybrid_roformer.py`: semantic, state, checkpoint and training regressions.

The backbone is ZFTurbo's MIT BS-RoFormer implementation pinned to
`6fdad13686bb7e84d029ec66f9dbe76e65c93ebf`. `dereverb_roformer/source.py` downloads
only the pinned files if absent, verifies SHA256, and imports them under a private
namespace. It does not replace an existing trainer's `models` package. Source and
upstream licence cache under ignored `Dependencies/roformer-sizing/`.

## Setup and bounded verification

Use the established training environment if compatible, or an isolated environment.
Install the driver-compatible CUDA build of PyTorch separately, then dependencies:

```sh
python -m pip install -r training/roformer/requirements.txt
python -m unittest discover -s Tests/Python -p test_hybrid_roformer.py -v
python scripts/train_roformer_smoke.py --mode regular --device cuda --steps 2 --out validation-output/cuda-roformer-smoke
python scripts/train_roformer_smoke.py --mode hybrid --device cuda --steps 2 --init-from validation-output/cuda-roformer-smoke/SMOKE_ONLY_regular.pt --out validation-output/cuda-roformer-smoke
```

CPU wiring was verified on this Mac (Python 3.14, PyTorch 2.14.1); CUDA AMP and
peak VRAM **have not been measured here**. Use `--no-amp` to isolate FP32 CUDA
behavior if the AMP smoke fails. Run the CUDA smoke, record versions,
check finite losses/gradients and checkpoint restoration, and tune the microbatch
on the 12 GB card. The GRU and persistent state stay FP32 under autocast; keep model
weights FP32 and use autocast/GradScaler, not `model.half()`.

Smoke checkpoints are named **SMOKE_ONLY** and are not a starting point for real
training or evidence of quality. Their simple L1 demonstration does not replace
the actual established loss. No long training is launched by the local work.

## Architecture and framing contract

Both models share: mono 48 kHz, 2048 FFT, 512 hop, 32 bands, width 64, two outer
blocks, one temporal and one frequency Transformer per block, four heads of
width 16, one mask output and compact nonlinear mask decoder (expansion two).
The regular RoFormer starts fresh; FastEnhancer weights are not compatible.

The hybrid adds one GRU shared across frequency bands, with an independent
64-dimensional hidden state for each band, and gated memory cross-attention after
each temporal stage. Each reader projects the state into four memory tokens.
These are four views of one state, not four independent full-resolution history
buffers. State is `[batch,32,64]` FP32, **8192 bytes per mono stream**.

An additional **stage-specific hybrid** is selected with
`BSPrototype(config, hybrid=True, stage_memory=True)`; see `stage-hybrid.yaml`.
It has 1,246,184 parameters and two independent GRUs, each with weights shared
across bands. State is `[batch,depth,32,64]` FP32: **16,384 bytes per mono stream**
at depth two. Each stage reads only its own incoming state and commits only its
own input features at newly emitted centers. Stage one sees encoder embeddings;
stage two sees the preceding temporal/memory/frequency stage's output. These
deeper features can contain the current block's permitted lookahead; they are
not causal early embeddings. No future centers or overlapping past centers are
committed. All stage updates occur after prediction, from the captured inputs.
Warmup runs the contextual stages to reproduce normal state evolution, unlike
the cheaper encoder-only warmup for the shared-memory variant. Its checkpoints
have a distinct topology contract and cannot be resumed as shared-memory ones.
The regular-to-hybrid initializer supports either topology. Quality is untested.

Memory gates are `tanh(gate)` and start at zero. Thus transferring the regular
backbone gives the same emitted output **at the same framing**, even with nonzero
memory. The new branch learns during hybrid fine-tuning. GRU update biases seed a
logarithmic range of nominal 0.25–4 s retention constants. Gates remain learned and
input-dependent; these are not promises about effective learned history.

Use a global STFT clock. Output is **24 hops = 256 ms**, with **12 raw lookahead
hops = 128 ms**: nominal buffering **384 ms**, plus execution/host/seam overhead.
This deliberately differs slightly from earlier 250/125 ms research timings so
frames can be committed exactly once. Past choices:

| Past frames | Time |
|---:|---:|
| 0 | 0 s |
| 28 | 0.298667 s |
| 56 | 0.597333 s |
| 112 | 1.194667 s |
| 150 | 1.600000 s |
| 188 | 2.005333 s |

`ChunkLayout.lookahead_frames` bounds **raw future access**, including STFT support.
A window has `past + output + lookahead - 1` spectral frames. Past counts frame
centers; the earliest frame has an additional 21.33 ms of raw analysis support.
The global analysis includes negative-center boundary frames needed for correct
startup overlap-add, with constant-zero recording boundaries. Never reflect or
restart STFT separately for each internal block. `ChunkFrontend` handles this;
its first/last-sample identity and strict right-boundary behavior are tested.

For each block, the **incoming** state conditions prediction. In the shared-memory
variant, the GRU then consumes only that block's newly emitted **pre-attention band features**. Never feed it the
whole overlapping window or commit lookahead frames repeatedly. A committed
centered STFT frame itself uses a little permitted raw lookahead; this remains
inside the stated horizon. Explicit state makes resets and TBPTT visible to the
trainer, rather than hidden in the module.

## Stage A: train and validate regular BS

Use `regular.yaml` and the current data/loss. Model construction:

```python
from pathlib import Path
import yaml
from dereverb_roformer import BSPrototype, ModelConfig, ChunkLayout
from dereverb_roformer.training import optimize_sequence
from dereverb_roformer.checkpoint import save_checkpoint

cfg = yaml.safe_load(Path('training/roformer/regular.yaml').read_text())
model = BSPrototype(ModelConfig(**cfg['model']), hybrid=False).to(device)
layout = ChunkLayout(past_frames=112, output_frames=24, lookahead_frames=12)
# Construct optimizer, existing_loss, scheduler/EMA and GradScaler with the
# established recipe. Existing data returns aligned mono tensors [batch,samples].

def after_update():
    scheduler.step()       # if the existing recipe steps per optimizer update
    ema.update_parameters(model)  # if EMA is part of that recipe

result = optimize_sequence(
    model, noisy, clean, layout, optimizer,
    lambda pred, target: existing_loss(pred, target),
    warmup_blocks=8, supervised_blocks=8, tbptt_blocks=4,
    gradient_accumulation=1,
    autocast_dtype=amp_dtype, scaler=scaler,
    on_optimizer_step=after_update,
)
```

The snippet's `device`, optimizer/loss, AMP and optional scheduler/EMA refer to
existing trainer objects. Adapt the loss's shape/return wrapper as needed; e.g.
add a singleton channel dimension if it expects `[B,1,N]`, or select its scalar
from a loss/breakdown tuple. Do not substitute the smoke L1 objective.

The adapter concatenates emitted chunks within a TBPTT group before calling the
loss, so a four-block group supervises 1.024 s, including inter-block joins.
Scheduler/EMA callbacks run immediately after successful optimizer updates;
AMP-overflow-skipped updates do not advance them. It supports gradient accumulation
within one supplied sequence and flushes an incomplete final bucket. For full
buckets, supervised audio per update is `batch * 1.024s * accumulation` with the
default four-block groups. Log actual update/audio counts when comparing training
budgets; this differs from treating every overlapping context as new supervised
audio. For accumulation across sequences or custom multi-optimizer training, use
the exposed chunk API inside the existing trainer rather than pretending the
reference adapter covers all trainer features.

Sample past history per sequence from the intended range. Start with the regular
longer contexts, and validate each length separately. Keep output/lookahead fixed
unless explicitly testing a different CPU/latency framing.

## Stage B: initialize the hybrid from the real regular checkpoint

```python
from dereverb_roformer.checkpoint import initialize_hybrid
hybrid = BSPrototype(ModelConfig(**cfg['model']), hybrid=True).to(device)
initialize_hybrid(hybrid, 'path/to/REAL_regular_best.pt')
# Create a NEW optimizer/scaler/scheduler training run; do not restore the regular
# optimizer into a model with new parameters. Exact same-kind resume is separate.
```

For `stage-hybrid.yaml`, construct the hybrid with
`stage_memory=cfg.get('stage_memory', False)`. The remaining training adapter,
lane resets, TBPTT, AMP and checkpoint API are unchanged. A wiring check is:

```sh
python scripts/train_roformer_smoke.py --mode stage-hybrid --device cuda --steps 2 --init-from validation-output/cuda-roformer-smoke/SMOKE_ONLY_regular.pt --out validation-output/cuda-roformer-smoke
```

Prefer a regular checkpoint produced with this wrapper/contract. Original external
MSST state dicts have different key prefixes; convert and verify their exact
architecture explicitly rather than using a permissive partial load. Current
helpers reject an unverified external format or incompatible shared shapes.

First confirm zero-gate agreement with regular at identical context. This does
not imply that shortening a 2 s regular context to 0.3 s already preserves its
quality. Fine-tune the hybrid with coherent sequences and include the intended
short-history settings (0/28/56 frames); retain a matched-context control so gains
can be attributed to memory. All shared modules can be trained; any temporary
freezing or new-parameter LR schedule should be recorded as a separate experiment.

A new call to `optimize_sequence` starts new streams. Within it, memory carries
chronologically across blocks, is warmed without gradients, and detaches at TBPTT
boundaries while retaining its values. The GRU sees every committed frame once.
Warmup/sequence extraction must reuse the same source and room/RIR throughout a
sequence. Keep the existing augmentation policy; do not independently regenerate
a room for every 256 ms block.

For default 8 warmup + 8 supervised blocks, supply at least **4.224 s** of paired
48 kHz audio: 2.048 s warmup, 2.048 s scored output and 128 ms real right context.
`supervised_blocks` excludes that right-context tail from the loss and rejects
insufficient input instead of silently training on fabricated future samples.
Longer warmups can be explored. **Also retain fresh-start/zero-state batches and
short vocalizations**: use warmup zero and the existing short-example padding
policy. Do not discard breaths/grunts/short performances merely because they
are shorter than a warmup prefix. The established data/targets remain authoritative.

Batch lanes must remain on the same recording until reset. Use `reset_mask` for
lane reuse, or start a fresh state. Never carry states between unrelated shuffled
examples. Incoming state can be detached for TBPTT but should not be reset there.
Do not cache earlier noncausal Transformer representations as unchanged.

## Checkpoint/resume

```python
from dereverb_roformer.checkpoint import save_checkpoint, load_checkpoint
components = {'scheduler': scheduler, 'scaler': scaler, 'ema': ema}
save_checkpoint('checkpoints/hybrid_latest.pt', hybrid, optimizer=optimizer,
                step=global_step, components=components,
                extra={'experiment': experiment_config, 'data_manifest_sha256': manifest_sha})
load_checkpoint('checkpoints/hybrid_latest.pt', hybrid,
                optimizer=optimizer, components=components, restore_rng=True)
```

Pass only the components actually used by the existing trainer. Helpers save
model/optimizer/component states, step, Torch CPU/CUDA RNG and JSON metadata,
with strict same-kind/config checks and an atomic file replacement. They do not
restore arbitrary data-loader worker/sampler, Python/NumPy-generator state, or an
in-progress audio-stream cursor. Save at sequence boundaries and reset stream
state on resume unless the outer trainer explicitly restores the corresponding
stream/cursor state. Preserve the existing trainer's fuller data/experiment
resume machinery where available. Keep real best/latest checkpoints in clearly
named experiment directories, separate from synthetic SMOKE_ONLY files.

## Evaluation and CPU benchmark

Compare on the same retained pairs and actual dialogue:

1. Existing FastEnhancer Small.
2. Regular BS at long and matched short context.
3. Hybrid at short context, with memory enabled.
4. Hybrid with reads disabled, with state reset every block, and with shuffled
   state where useful. These determine whether learned history contributes,
   instead of only extra parameters or constant memory-token conditioning.

`render_recording()` preserves state chronologically and provides read-disabled
and reset-every-block modes. It keeps the recording's original length. Use the
same input/pre-roll, output framing and loss/metrics. Score small/large rooms and
early/late removal separately, and audition the acted performance including
aspiration. Check phrase starts after digital-zero gaps and seek/reset behavior;
a future VST suspension policy is not implemented by this prototype.

CPU timing on the actual 13700KF:

```sh
python scripts/benchmark_hybrid_roformer.py --calls 60 --compile --report validation-output/hybrid-13700KF.json
```

The benchmark now includes ordinary BS, shared-memory hybrid, and stage-specific
hybrid. Select a subset with `--kinds regular hybrid stage-hybrid`. For a matched
0/0.3/0.6 s context comparison, use `--regular-past 0 28 56 --hybrid-past 0 28 56`.
Use a new `--report` path to retain older measurements. Default report filename
is retained for compatibility and is overwritten by a new run.

The benchmark includes FFT, cropped prediction/reconstruction, and the native
FP32 GRU state update. Memory gates are explicitly active (parameter 0.25), so
zero-initialized gates cannot make the cost look artificially cheap. It measures
raw-input histories against regular baselines with identical 256/128 ms framing.
Compilation and warmup are excluded, and full-graph prediction compilation is
optional; state update remains a native GRU call. Compile/export ahead of audio
processing if later integrating the VST. Cache/artifact generation can be slow
on first use. Record eager and compiled results, including failed compilation.

Do not infer trained quality from random-weight CPU timings. The goal is to
establish whether short explicit history plus learned memory can match a long
regular context within approximately 10% of one core. CUDA training throughput,
VRAM limits, quality benefits and native VST integration remain to be validated.
