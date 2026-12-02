# TISC inference optimization handoff

This handoff describes the original pilot ZIP. See [the inference experiment](EXPERIMENT.md)
for the candidate code and the live pilot comparison in this checkout.

This directory is based on TISC source commit:

`3feae57c29f1b31d9305db1cd38632fdd5c96d89`

It is your `code_3feae57.zip` tree with one source file changed
(`src/tisc_traj/fastgen/graphs.py`). Every other file you sent is byte-identical. The only additions
are these top-level handoff files: `README_HANDOFF.md`, `RESULTS.md`, `CHANGE_SUMMARY.md`,
`OPTIMIZATION.patch` and `SHA256SUMS.txt`.

## Result

On the existing 1× H100, 40-play × 1,000-future workload (`stage6_regular`):

- original: approximately 0.99 s per query;
- optimized: approximately 0.90 s per query;
- end-to-end improvement: approximately 8.9%.

Details: `RESULTS.md`.

## What changed

The optimization is entirely in the inference/runtime path:

- more granular batch compaction as samples finish;
- more efficient KV-cache compaction/copy behavior.

Details: `CHANGE_SUMMARY.md`. The exact diff against your commit is `OPTIMIZATION.patch`
(for review only; it is already applied in this directory).

## What did not change

- model weights;
- checkpoint;
- model architecture;
- training code;
- seeds;
- validation data;
- quality thresholds.

No retraining is required.

## Validation

The existing TISC checks pass unchanged:

- gate_v2: PASS
- part_c: PASS
- tf_heads: PASS

## Running

Use the same model/data assets and environment as the original handoff: the Modal Volume
`tisc-sim-product-demo` holding `/models/v7.9.0` and `/data/dataset_v78`, and
`pip install modal numpy pytest` on the laptop. From the root of this directory:

```bash
python -m pytest src/tisc_traj/fastgen/tests -q     # torch-free unit tests
modal run src/tisc_traj/fastgen/modal_app.py::stage6_regular
```

As before, the run prints one latency line and one PASS/FAIL line per check, and it writes
`results/fastgen/acceptance_v7.9.0.json`, overwriting the stored copy. Container start is about 20–30 s
longer than before, because CUDA graphs for the extra batch sizes are captured at startup. That is
untimed.

Modal can serve a `gpu="H100"` request on an H200. To confirm you got an H100, check that
`ready[0].env.gpu` in the written JSON reads `NVIDIA H100 80GB HBM3`.

`SHA256SUMS.txt` lists a checksum for every file (`shasum -a 256 -c SHA256SUMS.txt`).
