# Energy-conditioned cached RoFormer experiment

`dereverb_roformer.energy.EnergyCachedBSPrototype` extends the chunk-causal model
with a causal side channel for information discarded by BandSplit RMSNorm.
This is an experimental model architecture; it is not integrated into the VST.

Eight input-derived features per band: absolute log power, relative log power,
40/200/800 ms EMA log powers, instantaneous log-power change, and fast/medium
and medium/slow envelope differences. Power uses Parseval scaling of the
Hann-windowed input spectrum. Logs have a -120 dB floor and 40 dB scaling.
EMA states and the previous log power carry between chunks and reset per lane.
Features never use clean targets, recording-wide normalization or future chunks.

A shared zero-initialized 8-to-64 linear projection is added after band splitting.
This adds 512 parameters and preserves the plain cached model's initial output
exactly. The projection receives gradients on the first backward pass. It lets
training learn how to interpret decays; it does not force decaying bands to be
suppressed. Voiced speech can also decay, so quality needs listening tests.

`sequence()` evaluates the complete chunk-masked graph for training. `forward()`
uses explicit KV/envelope state for streaming. Both include the same energy
features. Do not recompute just a short spectral window with freshly initialized
EMA state and expect equivalence; use the full sequence or carry envelope state.
`last_chunk_only=True` is deliberately refused for the energy variant until a
matching envelope-state recompute adapter is provided.

The training campaign is frozen independently under
`FastEnhancerTraining/runs/bs-roformer-cached-energy-20261029`, with its own copy
of the implementation, saved random initial weights, optimizer states and previews.
It uses the same random backbone as the prior baseline, with FP32, 4x2 batching,
static data mix and one raw-MSE loss over the complete 3.84 scored seconds.
It does not use the sample TBPTT optimizer adapter: that adapter separately
normalizes and equally weights groups, including short drain-only groups.

141 history frames per stage and 12-frame chunks give 1.504 seconds of KV
history per stage, 128 ms chunks and a conservative 160 ms buffering-plus-WOLA
budget at 48 kHz. Per-stage history is not the total receptive field. Actual VST
latency/PDC and realtime performance must be validated separately. Cached
inference reduces repeated historical work; full-sequence masked training is a
parallel equivalent, without detaching intermediate chunks.

Restarting tests this attention/frontend/conditioning package together. It does
not isolate the benefit of the energy features. Existing checkpoints and runs
are retained for rollback and listening comparisons. No quality improvement is
established by correctness or throughput checks alone.
