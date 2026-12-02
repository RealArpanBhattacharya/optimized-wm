# Change summary

## Files modified

| File | Change |
|---|---|
| `src/tisc_traj/fastgen/graphs.py` | +119 / −62 lines (the full diff is `OPTIMIZATION.patch`) |

No other file differs from commit `3feae57c29f1b31d9305db1cd38632fdd5c96d89`.

## What the change does

All of it is in the CUDA-graph decode loop (`graphs.py`), which the fused engine used by
`stage6_regular` runs.

1. **Finer compaction buckets.** Ended samples are dropped at a ladder of batch sizes that adds
   1.5 × 2^k between the existing power-of-two sizes. A 1,000-future query now steps
   1,000 → 768 → 512 → 384 → 256 → 192 → … instead of 1,000 → 512 → 256 → …. Fewer graphed rows
   are spent on ended or padding samples.
2. **Single-pass KV-cache compaction.** When the batch is compacted, a small Triton kernel copies
   the alive samples' KV-cache rows that have been written so far into the other ping-pong pool in
   one pass. This replaces the advanced-indexing copy and its intermediate temporary. If Triton is
   unavailable, the code falls back to the original indexing expression.
3. **Startup capture for the added sizes.** CUDA graphs for the extra bucket sizes, plus a
   per-size initial-state template, are built during warm-up. Capture is untimed, as before, and
   adds about 20–30 s to container start.

Per-row model math, RNG keying (seed, sample id, row), termination logic and all output arrays are
unchanged. Every alive sample still runs every row. Because batch composition at each row
differs, individual bf16 futures can differ from the previous build's, just as they already do
between fresh containers. The unchanged distribution checks (`gate_v2`, `part_c`, `tf_heads`)
establish equivalence.

## Unchanged

- Model weights, checkpoint and architecture; the vendored model code under `product_demo/sim/`.
- Training code; no retraining.
- The benchmark, clock and checks: `modal_app.py`, `multigpu.py`, `stats.py`, `validate.py`,
  `tune.py`, `fused_configs.json` and the stored references in `results/fastgen/`.
- Seeds, plays, validation data and quality thresholds.
