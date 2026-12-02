# TISC v7.9.0 single-H100 inference experiment

The target is a mean end-to-end latency of **0.490 s or less** for 1,000 futures,
with the model's existing quality gates passing. The paired benchmark uses
the v7.9.0 checkpoint and original validation split.

The 8.9% handoff reports a reduction from 0.988 s to 0.901 s on one H100.
The historical acceptance JSON shipped in the ZIP records a 0.995 s mean.
The benchmark compares both arms live because the saved JSON predates the
pilot's documented timing. The saved four-H100 result is 0.306 s under a
different deployment configuration.

## Measured results

One paired block per configuration, with 40 plays and 1,000 futures per play
in each arm. All timed GPUs were H100 80 GB HBM3.

| Candidate | H100s | Pilot mean | Candidate mean | Candidate p90 | Distribution | Forcing, branching, determinism | Teacher-forced heads |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| BF16, pre-normalized projections | 1 | 0.894 s | 0.720 s | 0.838 s | Pass | Pass | Pass |
| BF16, pipelined projections and stable KV | 1 | 0.895 s | 0.627 s | 0.727 s | Pass | Pass | Pass |
| Pipelined BF16 projections and FP8 KV | 1 | 0.882 s | 0.581 s | 0.661 s | Pass | Pass | Pass |
| Tuned BF16 projections, FP8 KV, fused sampling | 1 | 0.901 s | 0.561 s | 0.642 s | Pass | Pass | Pass |
| Grouped attention and projections, shared first row | 1 | 0.889 s | 0.502 s | 0.579 s | Pass | Pass | Pass |
| Grouped attention with extended tiles and tighter compaction | 1 | 0.897 s | 0.500 s | 0.567 s | Pass | Pass | Pass |
| Grouped attention with faster feed-forward normalization | 1 | 0.896 s | 0.487 s | 0.575 s | Pass | Pass | Pass |
| Split attention, original normalization, packed replies | 1 | 0.913 s | 0.488 s | 0.565 s | Pass | Pass | Pass |
| Split attention with faster feed-forward normalization and packed replies | 1 | 0.904 s | **0.473 s** | 0.561 s | Pass | Pass | Pass |
| BF16 pipeline and stable KV, sharded 500 + 500 | 2 | 0.473 s | 0.373 s | 0.437 s | Pass | Pass | Pass |

In the BF16 pipelined run, generated rows increased from 2.035 million to
2.047 million and latency fell by 29.9%. The teacher-forced check scored all
3,009 validation plays. The pilot and candidate generate independently
with the same seed policy.

The first tuned configuration reduced mean latency by 37.8%. The grouped
configuration reduced it by 43.5% and came within 12 ms of the 0.490 s
single-H100 target. The fastest one-H100 configuration reduced mean latency
by 47.6% against its paired pilot and cleared the target by 16.6 ms. The
two-H100 candidate reduced mean latency by 21.0% against its two-H100 pilot.

FP8 KV passed history replay when ordinary rollouts and history replay used the
same graph path. The FP8 projection and KV combination took 1.124 s and
failed distribution and history replay. FP16 residuals with FP8 KV took 0.553 s
and also failed both checks.

A later run with the custom normalization enabled on both projection paths,
extended tiles, and compaction checks every two rows reached 0.483 s. It
failed the distribution gate for rollout lengths and frame-10 position means.

## Runtime changes

| Option | What changes |
| --- | --- |
| `triton-prenorm` | Normalizes each token once before QKV and gate/up. The fused kernels consume the BF16 result and retain their FP32 epilogues. The original kernels repeat normalization in each output tile. |
| `triton-pipeline`, `triton-tuned` | Pipeline projection tile loads. The tuned variant adds measured H100 tile selections for batch sizes 384, 768, and 1,000. |
| `cublas-ffn`, `cublas` | Use BF16 inputs and FP32 outputs with cuBLAS, first for the FFN and then for the attention projections as well. This tests faster GEMMs against the cost of materializing their intermediate tensors. |
| `fp8` projection | Packs E4M3 model weights once and scales each activation matrix before an FP8 cuBLASLt GEMM with FP32 output. |
| `shared_prefix` | Reads the identical pre-snap KV rows from a shared cache on repeated-play queries. On mixed-play queries each sample still uses its own prefix. |
| `stable_kv`, `fine_buckets` | Keep KV rows at stable future IDs and shrink the batch in finer increments. Compaction only packs the live model state. |
| `fp8` KV cache | Stores time-block keys and values in E4M3 and converts them to FP32 when evaluating attention. At the original 1,000-future pool geometry, the KV buffers themselves are half the size. |
| `plain_rollouts` | Specializes the graph for requests without history, forced agent coordinates, or forced events. Legality and terminal masks still apply. |
| `fused_sampling` | Samples player and ball tokens directly from their masked logits and reuses the original random draws. |
| `fp16` residuals | Store residual activations in FP16 with FP32 projection accumulation. This precision experiment failed rollout checks. |
| `shared_snap`, `broadcast_inputs`, `reuse_pos_embedding` | Compute the common first grid once, transfer one copy of repeated play inputs, and reuse each sampled position's embedding in the following row. |
| `grouped` and `split` attention | Run multiple temporal heads per block. The split kernel handles the shared prefix in the first tile and uses the same per-head reductions in later tiles. |
| `grouped_projections`, `wide_qkv`, `extended_tiles` | Improve residual projection tile order, compute two QKV heads in a projection tile, and apply measured launch settings at more batch sizes. |
| `fast_norm_ffn` | Use the row-tiled BF16 normalization kernel before feed-forward projections and retain the original attention normalization. |
| `async_compaction`, `fused_row_writes`, `packed_replies` | Use a fixed-size live-index gather, fuse the row's state and output writes, and pack bounded integer arrays across the worker queue. The coordinator restores the original dtypes within the existing timed request. |

The supplied fused engine remains the default for existing callers. The
benchmark's first candidate uses `triton-prenorm`, shared prefix and
specialized rollouts with BF16 cache storage. The FP8 projection and FP8
cache are separate options because they change different parts of the
model's inference numerics.

The archived B250 H100 replay spent 1.95 ms of 3.37 ms in projection kernels
and 0.78 ms in temporal attention. These are profile measurements of the
supplied engine, and they identify where the candidate spends its optimization
effort. The paired benchmark measures the result at B1000.

## Reproduce

From this directory, in a Modal session with read access to
`tisc-sim-product-demo` in the `main` environment, run the BF16 candidate first:

```bash
pip install "modal==1.7.0" "numpy<2.3" pytest
python -m pytest src/tisc_traj/fastgen/tests -q
export MODAL_IMAGE_BUILDER_VERSION=2025.06
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment
```

The BF16 pipeline configuration from the measured results uses:

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --projection triton-pipeline --stable-kv --fine-buckets
```

The passing FP8 KV configuration uses the full graph for ordinary rollouts
and history replay:

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --projection triton-pipeline --kv-cache fp8 --stable-kv --fine-buckets --no-plain-rollouts
```

The 0.561 s configuration adds measured projection tiles and fused token sampling:

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --projection triton-tuned --kv-cache fp8 --stable-kv --fine-buckets \
  --no-plain-rollouts --fused-sampling
```

The 0.502 s configuration shares the first grid calculation across futures,
broadcasts repeated inputs, and uses grouped attention and wider projections:

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --projection triton-tuned --kv-cache fp8 --stable-kv --fine-buckets \
  --no-plain-rollouts --fused-sampling --attention-backend grouped \
  --grouped-projections --wide-qkv --shared-snap --broadcast-inputs \
  --async-compaction --reuse-pos-embedding
```

The split attention configuration keeps the original normalization and adds
fused row writes and lossless reply packing.

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --projection triton-tuned --kv-cache fp8 --stable-kv --fine-buckets \
  --no-plain-rollouts --fused-sampling --attention-backend split \
  --grouped-projections --wide-qkv --shared-snap --broadcast-inputs \
  --async-compaction --reuse-pos-embedding --fused-row-writes --packed-replies
```

Add `--extended-tiles --sync-interval 2 --bucket-step 32 --fast-norm-ffn`
to either command to reproduce its run with faster feed-forward normalization.
For each normalization configuration, the grouped and split runs produced
identical saved summaries and rollout-length sequences on all 40 plays.

To isolate the original FP8 precision experiments:

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment --kv-cache fp8
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment --projection fp8
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment --projection fp8 --kv-cache fp8
```

Use `--projection cublas-ffn` or `--projection cublas` for the BF16 cuBLAS
arms. Use `--no-shared-prefix` or `--no-plain-rollouts` to isolate those
changes. `--repeats 1` runs one full pair for initial verification.

Each pair runs the pilot and candidate sequentially in alternating order. A
timed request covers dispatch, the full rollout, and return of the existing
validation arrays. Each arm uses one H100 80 GB HBM3 by default, the same 40 plays, all
1,000 futures, and seed set 44. Every arm runs `gate_v2` and `part_c`.
The candidate also runs `tf_heads` over the full 3,009-play validation split.
The report records per-play timings, percentiles, and gate details under
`results/fastgen/experiment_*.json`. Model load, compile and graph capture
are reported outside latency. `target_pass` requires a passing candidate and
a paired mean at or below 0.490 s.

`--gpus 2` measures two H100s with 500 futures per GPU and uses both
responses in the timed query. Its paired control also uses two H100s.

```bash
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment \
  --gpus 2 --projection triton-pipeline --stable-kv --fine-buckets --no-plain-rollouts
```

The bundled demo server accepts the candidate as
`FuturesService(..., engine_options={"projection_backend": "triton-prenorm", "shared_prefix": True, "plain_rollouts": True})`.
Its own API returns more data than the acceptance runner and its bundled
engine retains its original compaction ladder.

## Local verification

All 28 local tests passed with Torch 2.8 and the Triton CPU interpreter.
Synthetic checks covered projection math, shared-prefix attention, stable
KV addressing, FP8 cache conversion, and masked token sampling. The modified
kernels also compiled offline for Hopper.
