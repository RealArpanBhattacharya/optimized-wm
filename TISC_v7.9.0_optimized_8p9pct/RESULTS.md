# Results

## Setup

| | |
|---|---|
| Hardware | 1× NVIDIA H100 80GB HBM3 on Modal (`stage6_g1`); torch 2.8.0+cu128, the `image` in `modal_app.py` |
| Workload | `stage6_regular`: fused engine, 40 fixed plays (`play_ids` of `results/fastgen/ref_exact_v7.9.0.json`), 1,000 futures each, seeds `44 × 100003 + play` |
| Model | `v7.9.0` (`best.ckpt` sha256 `25be75d1…`), `dataset_v78` val. Unchanged. |
| Metric | your `wall_1000.mean` (`MultiGPU.query`, request → all responses), same clock and timing boundary |

## Primary measurement

12 paired blocks. Each block is one fresh run of the original tree and one fresh run of the optimized
tree, launched together, with order alternated and fixed in advance.

| | original | optimized |
|---|---|---|
| mean latency per 1,000-future query | **988.4 ms** | **900.8 ms** |
| p50 / p90 per play | 1,021 / 1,155 ms | 922 / 1,039 ms |
| generated rows per run (40 × 1,000 futures) | 2.036 M | 2.036 M |
| peak GPU memory allocated | 65.8 GiB | 65.8 GiB |

**−87.5 ms per query (−8.86%).** The optimized tree was faster in all 12 blocks (exact two-sided
sign-flip test, p = 0.0005). Total work is unchanged.

## Verification of this package

This exact directory was re-run against a fresh extraction of `code_3feae57.zip`: 4 paired blocks,
all on H100 80GB HBM3, with order alternated.

| block | original | this package | difference |
|---|---|---|---|
| 1 | 984.1 ms | 901.6 ms | −82.5 ms (−8.4%) |
| 2 | 987.7 ms | 894.1 ms | −93.6 ms (−9.5%) |
| 3 | 986.6 ms | 898.8 ms | −87.8 ms (−8.9%) |
| 4 | 979.3 ms | 896.8 ms | −82.5 ms (−8.4%) |
| **mean** | **984.4 ms** | **897.8 ms** | **−86.6 ms (−8.8%)** |

This package was faster in 4/4 blocks. The run-to-run spread (SD) of each tree was 3–4 ms. Generated
rows averaged 2,035,811 (original) and 2,035,816 (this package) per run. Every run had the same 40
plays with 1,000 futures each.

## Your acceptance command

`modal run src/tisc_traj/fastgen/modal_app.py::stage6_regular`, run from this package, tf on,
H100 80GB HBM3 for both the timed run and tf_heads:

```
latency     1,000 futures: {'mean': 0.895, 'p50': 0.924, 'p90': 1.053, 'max': 1.149, 'min': 0.384}
gate_v2     PASS {'len_mean': (-0.11, 'mde', 0.354), 'events_per_rollout': (0.01, 'mde', 0.025)}
checks      PASS
tf_heads    PASS {'kl_terminal': 9.89e-07, 'kl_event': 2.19e-06} 0.00135
```

| check | verdict |
|---|---|
| gate_v2 (distribution gate vs the exact reference) | PASS |
| part_c (forcing / determinism checks) | PASS |
| tf_heads (teacher-forced heads, 3,009 val plays) | PASS |

gate_v2 and part_c also passed in every verification run of both trees.

## Notes

- **Startup.** Container start (load + compile + graph capture) is about 20–30 s longer, because
  graphs for the extra batch sizes are captured up front: ~93 s → ~119 s in the verification runs.
  This happens once per container and is untimed, as before.
- **Run-to-run variation.** As with the original, fresh containers agree statistically, not
  bit-for-bit. Compare speed using the 40-play mean, preferably across 2–3 runs.
- **Weights and training.** Model weights, checkpoint, architecture and training code are
  unchanged. No retraining is needed.
