# fastgen — fast batched rollouts

Goal, plan, and decisions: `AGENT.md` §3 2026-11-18 (fastgen). Results: `AGENT.md` §4 (fastgen
entries) and `results/fastgen/*.json`.

**Isolation rule:** this package edits nothing outside itself. `src/tisc_traj/worldmodel/` and
`product_demo/` are read-only references; the demo's Modal Volume is mounted read-only. Our Modal
app is `tisc-fastgen-bench` (never `tisc-sim-product-demo`).

**Nothing torch runs locally.** Locally: edit, `py_compile`, torch-free tests, and `modal run`
(the image builds and runs on Modal).

```bash
source .venv/bin/activate
python -m pytest src/tisc_traj/fastgen/tests -q                      # torch-free unit tests
modal run src/tisc_traj/fastgen/modal_app.py::stage0 --smoke         # tiny end-to-end check
modal run src/tisc_traj/fastgen/modal_app.py::stage0                 # baseline: ~5 H100s, ~20 min
```

| file | stage | what |
|---|---|---|
| `modal_app.py` | all | Modal app, image (torch 2.8.0 cu128, the demo's stack), one function per stage |
| `bench_baseline.py` | 0 | the CURRENT loop (`product_demo/sim/generate.py`): batch sweep, per-pass microbench (fp32 / tf32 / bf16), profiler, 1,000-rollout length distribution |
| `engine.py` | 1 | the exact fast engine (shared trunk, readout = last block only, hoisted constants, deferred all-ended check); bit-identical to the product loop |
| `parity.py` | 1 | GPU gate: engine vs product loop, 8 cases x 2 seeds x 2 sync intervals, + speed (`modal run ...::stage1`) |
| `fast.py`, `sampling.py` | 2 | bf16 engine (fp32 residual), hashed counter-based RNG, vectorised forcing |
| `validate.py` | 2 | statistical gates: teacher-forced KL/CE, rollout distributions, forcing / determinism (`::stage2`, `::stage2b`) |
| `graphs.py`, `kernels.py` | 3 | CUDA-graph engine: per-row graphs, dropping ended samples, Triton decode attention, `torch.compile` fusion |
| `bench3.py` | 3 | stage-3 harness: latency on 40 plays, variants, checks, distribution gate (`::stage3`, `::stage3_profile`) |
| `tune.py` | 4 | decode-kernel grid, engine variants (TF32, max-autotune) (`::stage4_tune`) |
| `multigpu.py` | 4 | one query on N GPUs: a worker process + engine per GPU, samples sharded by id (`::stage4 --gpus 1,2,4`) |
| `stats.py` | all | torch-free summaries (lockstep vs compacted work, KV rows read); `gate_v2` = the distribution gate (permutation test over plays, Holm) |
| `validate.py` `run_ref` | gate v2 | the exact fp32 reference: 3 exact runs + 2 degraded (temperature) runs, per-play seeds (`::ref_exact`) |
| `modal_app.py::stage6_regular` | acceptance | fused engine, 1 H100: latency + forcing checks + gate v2 vs `ref_exact_*.json` + teacher-forced heads |
| `tests/` | all | torch-free tests of `stats.py` |
