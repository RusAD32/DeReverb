# Cacheable chunkwise BS-RoFormer prototype

This is an independent research/training prototype, **not a VST update and not
an implementation of DeRoom**. It uses the same pinned MIT BS backbone as our
regular prototype, with **1,129,958 parameters** and no GRUs. The established
FastEnhancer data, dry targets, loss and augmentation recipe remain applicable.
It has no trained weights; improved speech/reverb quality is not established.

## Attention rule and exact cache

Each stage's temporal query may attend to **all frames in its own chunk**, plus
at most `past_frames` frames of finalized earlier chunks. It cannot attend to
later chunks. Frequency attention still acts independently at each frame.
This makes deeper representations stable once their chunk is finalized.

`CachedBSPrototype(spec, state)` consumes one new spectral chunk. State contains
unrotated K/V tensors for each temporal stage, and a validity mask for empty or
reset lanes. Only new K/V are projected; the oldest entries are evicted. Keys
are rotated at use in a fixed relative coordinate system so absolute positions
do not grow and cache keys are not repeatedly rotated. No hidden global stream
state or repeated history commitment is used. `reset_mask` resets selected lanes;
call `CausalWOLA.reset_lanes` as well when reusing the corresponding audio lane.

`model.sequence(spec)` is the differentiable **one-pass training/reference path**
using the same block attention mask over a sequence of complete chunks. Cached
streaming matches its outputs and gradients. Chunk size affects the attention
rule and therefore needs to match training; history lengths can be sampled
within the range intended for deployment. Validate each length independently.
The inference path can be compiled separately with fixed tensor shapes.
If sampling cache lengths during training, select the layout at a fresh sequence
boundary and recreate its state; do not reinterpret an existing cache shape.
For a different deployment history length, first restore the training model
strictly, then explicitly copy its backbone weights into the chosen layout and
validate that setting. Strict checkpoint resume intentionally rejects a changed
layout; weights-only inference transfer does not restore optimizer or stream state.

`sequence(spec, last_chunk_only=True)` recursively prunes unused temporal queries,
FFNs and frequency outputs at every stage. It provides an **optimized uncached
baseline**, not a naive baseline that decodes all discarded outputs. A rolling
baseline must include `model.recompute_past_frames` aligned old spectral frames
to reproduce cached current outputs; using only one layer's history can change
results. The benchmark verifies these two different strategies numerically.

A cache of one second means one second of K/V **at each layer**. Deeper cached
representations themselves contain earlier context; the total receptive field
can exceed that single-layer horizon. It is still finite, not a GRU-like
potentially unlimited learned summary.

## Framing and latency

Use `CausalWOLA`, not the older centered-window `ChunkFrontend`. FFT 2048, hop
512, mono48k; Hann analysis/synthesis and normalization share a continuous
stream. Analysis uses the latest 2048 raw samples, with a 1536-sample zero prefix
at startup. Each call consumes and emits exactly `chunk_frames*512` samples.
The output contains **1536 samples (32 ms) of intrinsic frontend delay**. Startup
negative-time samples are explicitly zeroed rather than allowing modified
spectra to be amplified by tiny Hann denominators.

This variant has **no additional 128 ms preview**. Future access is confined to
its current chunk and causal analysis windows. With 24-frame chunks (256 ms),
a conservative chunk-accumulation + analysis buffering budget is **288 ms**, plus
execution/host scheduling. With 12-frame chunks, it is **160 ms**. These are
prototype buffering budgets; an actual VST callback adapter and reported PDC
are not implemented or measured. This differs from the previous bidirectional
prototype's 384 ms buffering and future-access rule; quality needs comparison.

State cost (FP32 K/V for two stages, 32 bands, four heads of width16):
`past_frames * 32 * 64 * 2(K/V) * 2(stages) * 4(bytes)` plus boolean validity.
For 94 / 188 / 376 past frames, approximately **2.94 / 5.88 / 11.75 MiB per
mono stream**. Frontend overlap/analysis state is additional and small. This is
larger than the old 16 KiB recurrent summary, but retains explicit features.

## Training setup

```python
from pathlib import Path
import yaml
from dereverb_roformer import ModelConfig
from dereverb_roformer.cached import CachedBSPrototype, CacheLayout
from dereverb_roformer.cached_training import optimize_cached_sequence
from dereverb_roformer.checkpoint import save_checkpoint, load_checkpoint

cfg = yaml.safe_load(Path('training/roformer/cached.yaml').read_text())
model = CachedBSPrototype(ModelConfig(**cfg['model']),
                          CacheLayout(**cfg['cache_layout'])).to(device)
# Construct the existing optimizer/loss/scheduler/EMA/AMP setup, then:
result = optimize_cached_sequence(
    model, noisy, clean, optimizer, existing_loss,
    warmup_blocks=8, supervised_blocks=8, tbptt_blocks=4,
    gradient_accumulation=1, autocast_dtype=amp_dtype, scaler=scaler,
    on_optimizer_step=after_successful_update,
)
```

The chunked adapter follows coherent recording/room sequences, warms caches
without gradients and detaches cache plus overlap state at TBPTT boundaries.
It preserves lane chronology; do not carry states between unrelated examples.
Connected caches must not cross an optimizer update. Detached caches carried
across updates retain features computed with slightly older weights, as in
ordinary stateful TBPTT; this is a training approximation, not inference error.
For full sequence gradients, use `model.sequence` with the same mask; no KV
cache is needed to eliminate duplicate work in this full-sequence training path.
Training speedups are not assumed from the inference benchmark.

The adapter aligns waveform loss to recording time, excluding warmup and
requiring enough **real right-context chunks to drain the 32 ms frontend delay**.
For 24-hop chunks and default 8 warmup + 8 scored blocks, provide at least
**17 chunks = 4.352 s** of aligned audio. Only 8 chunks = 2.048 s are scored.
For very short chunks, use TBPTT groups long enough to contain scored samples
after the frontend delay; empty scored groups are rejected. Retain fresh-start
batches (`warmup_blocks=0`) and short acted vocalizations, using the established
short-example padding policy. Extra real right-context audio is not a new target.

Persistent K/V stay FP32 under autocast. Keep model weights FP32 and use
GradScaler/autocast for CUDA, not `.half()`. CPU wiring and exact checkpoint
resume have tests; CUDA throughput, AMP and VRAM require measurement on the
training PC. Scheduler/scaler/EMA use the existing strict checkpoint component
API. Checkpoints distinguish this attention/frontend/layout from old regular
and hybrid models. Stream tensors are not checkpointed without their cursor;
resume at sequence boundaries unless the outer trainer restores both.

An existing regular checkpoint can be loaded into a matching `BSPrototype`
with `load_checkpoint`, then passed to `initialize_cached(cached, regular)`.
This copies backbone weights only. **It does not preserve bidirectional output
behavior**, and a new optimizer/training run is required. Old FastEnhancer
weights are incompatible. The cached model can also be trained from scratch.

## Verification and reproduction

```sh
python -m unittest discover -s Tests/Python -p 'test_*roformer.py' -v
python scripts/train_cached_roformer_smoke.py --device cpu
python scripts/train_cached_roformer_smoke.py --device cuda
python scripts/benchmark_cached_roformer.py --compile --past 94 188 376 --chunks 24 --calls 100 --report validation-output/cached-13700KF.json
```

The smoke test is synthetic wiring only; its L1 demonstration is not the
recommended real loss and `SMOKE_ONLY` weights must not start real training.
`render_cached_recording` renders chronologically, zero-pads the recording end,
drains overlap and removes the frontend delay. It preserves the input length.
The benchmark includes FFT, neural processing, cache updates and WOLA. It
excludes compile/warmup/source slicing; input-spectrum history is cached even
for its uncached neural baseline. Both implementations use identical weights
and chunk masks. Compare active audio, not only silence or empty caches.
