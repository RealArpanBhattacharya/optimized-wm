# TISC v7.9.0 single-H100 inference experiment

The target is a mean end-to-end latency of **0.490 s or less** for 1,000 futures,
with the model's existing quality gates passing. This checkout contains
candidate engines and a paired benchmark. Candidate latency and full-model
quality require a run with the real checkpoint and validation split.

The 8.9% handoff reports a reduction from 0.988 s to 0.901 s on one H100.
The historical acceptance JSON shipped in the ZIP records a 0.995 s mean.
The benchmark compares both arms live because the saved JSON predates the
pilot's documented timing. The saved four-H100 result is 0.306 s under a
different deployment configuration.

## Runtime changes

| Option | What changes |
| --- | --- |
| `triton-prenorm` | Normalizes each token once before QKV and gate/up. The fused kernels consume the BF16 result and retain their FP32 epilogues. The original kernels repeat normalization in each output tile. |
| `cublas-ffn`, `cublas` | Use BF16 inputs and FP32 outputs with cuBLAS, first for the FFN and then for the attention projections as well. This tests faster GEMMs against the cost of materializing their intermediate tensors. |
| `fp8` projection | Packs E4M3 model weights once and scales each activation matrix before an FP8 cuBLASLt GEMM with FP32 output. |
| `shared_prefix` | Reads the identical pre-snap KV rows from a shared cache on repeated-play queries. On mixed-play queries each sample still uses its own prefix. |
| `fp8` KV cache | Stores time-block keys and values in E4M3 and converts them to FP32 when evaluating attention. At the original 1,000-future pool geometry, the KV buffers themselves are half the size. |
| `plain_rollouts` | Specializes the graph for requests without history, forced agent coordinates, or forced events. Legality and terminal masks still apply. |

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
modal run --env main src/tisc_traj/fastgen/modal_app.py::stage6_experiment
```

To measure either FP8 change independently and then both together:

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
validation arrays. Each arm uses one H100 80 GB HBM3, the same 40 plays, all
1,000 futures, and seed set 44. Every arm runs `gate_v2` and `part_c`.
The candidate also runs `tf_heads` over the full 3,009-play validation split.
The report records per-play timings, percentiles, and gate details under
`results/fastgen/experiment_*.json`. Model load, compile and graph capture
are reported outside latency. `target_pass` requires a passing candidate and
a paired mean at or below 0.490 s.

The bundled demo server accepts the candidate as
`FuturesService(..., engine_options={"projection_backend": "triton-prenorm", "shared_prefix": True, "plain_rollouts": True})`.
Its own API returns more data than the acceptance runner and its bundled
engine retains its original compaction ladder.

## Local verification

The repository's unit tests passed. Synthetic tests exercised the pre-normalized
Triton projection kernels, shared-prefix attention, and FP8 cache conversion.
The GPU code was also compiled offline for Hopper. These checks cover kernel
compilation, shapes, and selected numerical behavior. A real H100 run with the
original checkpoint and validation data is still required.
