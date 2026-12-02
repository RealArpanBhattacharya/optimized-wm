"""FASTGEN BENCH ON MODAL (H100). Separate app name -- never `tisc-sim-product-demo`, the shared
workspace's demo app; the demo's Volume is mounted READ-ONLY (weights + val data only).

    source .venv/bin/activate
    modal run src/tisc_traj/fastgen/modal_app.py::stage0                 # baseline + profile + lengths
    modal run src/tisc_traj/fastgen/modal_app.py::stage0 --smoke         # tiny end-to-end check first

Results: one JSON per stage written locally under `results/fastgen/`.

The image is the demo's stack (Python 3.12, torch 2.8.0 cu128, numpy<2.3, scipy 1.13.1) plus
`product_demo/sim/` (the vendored model code the weights were trained with, `_vendor/VENDOR.json`)
and this package. Nothing torch runs locally.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

NAME = "tisc-fastgen-bench"
VOLUME = "tisc-sim-product-demo"          # read-only mount, owned by product_demo
GPU = os.environ.get("FG_GPU", "H100")
HERE = Path(__file__).resolve().parent
# In the container this file sits at /root/modal_app.py, so the repo path only resolves locally
# (the image's local dirs are uploaded from the laptop; the container never re-reads them).
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE
RESULTS = REPO / "results" / "fastgen"
N_VAL = 3009                               # dataset_v78/val plays (MODEL_INTEGRATION.md §3)

app = modal.App(NAME)
volume = modal.Volume.from_name(VOLUME)
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.8.0", extra_index_url="https://download.pytorch.org/whl/cu128")
         .pip_install("numpy<2.3", "scipy==1.13.1")
         .add_local_dir(REPO / "product_demo" / "sim", "/root/sim", ignore=["**/__pycache__"])
         .add_local_dir(HERE, "/root/fastgen", ignore=["**/__pycache__", "tests"]))
VOL = {"/vol": volume.with_mount_options(read_only=True)}


def _safe(fn, *a, **k) -> dict:
    """Return a traceback STRING on failure: a raised torch exception cannot be unpickled by the
    torch-free laptop client, which hides the real error behind a DeserializationError."""
    import json as _json
    import traceback
    try:
        return _json.loads(_json.dumps(fn(*a, **k)))          # plain JSON types only
    except Exception:
        return {"error": traceback.format_exc()[-4000:]}


def _paths(model: str):
    return Path("/vol/models") / model, Path("/vol/data/dataset_v78")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage0_sweep(model: str = "v7.9.0", play: int = 0, smoke: bool = False) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import bench_baseline as BB
    return _safe(BB.run_sweep, *_paths(model), play=play, smoke=smoke)


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage0_lengths(play_ids: list[int], model: str = "v7.9.0", n: int = 1000, B: int = 250) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import bench_baseline as BB
    return _safe(BB.run_lengths, *_paths(model), play_ids=play_ids, n=n, B=B)


@app.local_entrypoint()
def stage0(model: str = "v7.9.0", n_plays: int = 20, n: int = 1000, batch: int = 250, chunks: int = 4,
           seed: int = 0, smoke: bool = False):
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    if smoke:
        n_plays, n, batch, chunks = 2, 16, 8, 1
    ids = sorted(int(i) for i in np.random.default_rng(seed).choice(N_VAL, n_plays, replace=False))
    parts = [ids[k::chunks] for k in range(chunks) if ids[k::chunks]]
    t0 = time.time()
    sweep = stage0_sweep.spawn(model=model, play=ids[0], smoke=smoke)
    lens = list(stage0_lengths.map(parts, kwargs={"model": model, "n": n, "B": batch}))
    rep = {"stage": 0, "model": model, "gpu_request": GPU, "play_ids": ids, "n": n, "B": batch,
           "sweep": sweep.get(), "lengths": lens}
    rep["summary"] = ST.summarise_stage0(rep)
    rep["wall_total_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage0_{model}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["summary"], indent=1))
    print(f"wrote {out}")



@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage1_parity(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import parity as PY
    return _safe(PY.run_stage1, *_paths(model))


@app.local_entrypoint()
def stage1(model: str = "v7.9.0"):
    """Bit-identity of `engine.generate` vs the product loop + speed at B 1 / 64 / 256."""
    rep = {"stage": 1, "model": model, **stage1_parity.remote(model=model)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage1_{model}.json"
    out.write_text(json.dumps(rep, indent=1))
    if "error" in rep:
        print(rep["error"])
    print(json.dumps({"all_identical": rep.get("all_identical"),
                      "mismatches": [(r["case"], r["seed"], r["sync_every"], r["mismatch"])
                                     for r in rep.get("parity", []) if not r["identical"]],
                      "speed": rep.get("speed")}, indent=1))
    print(f"wrote {out}")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage2_part(part: str, model: str = "v7.9.0", ids: list[int] | None = None) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import validate as VA
    fn = {"a": VA.run_a, "cd": VA.run_cd, "smoke": VA.run_smoke}.get(part)
    if part == "b":
        return _safe(VA.run_b, *_paths(model), ids=ids)
    if part == "b2":
        return _safe(VA.run_b2, *_paths(model), ids=ids)
    return _safe(fn, *_paths(model))


@app.local_entrypoint()
def stage2(model: str = "v7.9.0", smoke: bool = False, chunks: int = 4):
    """Statistical gates of the bf16 / hashed-RNG engine (`validate.py`)."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    t0 = time.time()
    if smoke:
        rep = {"stage": 2, "smoke": True, **stage2_part.remote("smoke", model)}
    else:
        ids = sorted(int(i) for i in np.random.default_rng(0).choice(N_VAL, 20, replace=False))
        fa = stage2_part.spawn("a", model)
        fcd = stage2_part.spawn("cd", model)
        parts = [ids[k::chunks] for k in range(chunks)]
        bs = [f.get() for f in [stage2_part.spawn("b", model, p) for p in parts]]
        rep = {"stage": 2, "model": model, "play_ids": ids, "a": fa.get(), "cd": fcd.get(), "b": bs}
        per = [p for b in bs if "B" in b for p in b["B"]]
        if per:
            rep["gate_B"] = ST.gate_stage2(per)
    rep["wall_total_s"] = round(time.time() - t0, 1)
    if smoke and "B" in rep:
        rep["gate_B"] = ST.gate_stage2(rep["B"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage2_{model}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(rep, indent=1))
    errs = {k: v["error"][-1500:] for k, v in rep.items() if isinstance(v, dict) and "error" in v}
    errs.update({f"b{j}": b["error"][-1500:] for j, b in enumerate(rep.get("b", [])) if "error" in b})
    print(json.dumps({"errors": errs, "gate_B_all_pass": rep.get("gate_B", {}).get("all_pass")}, indent=1))
    print(f"wrote {out}")


@app.local_entrypoint()
def stage2b(model: str = "v7.9.0", chunks: int = 8, n_new: int = 20):
    """The length diagnostic: 40 plays (stage 0/2's 20 + 20 new) x 5 arms (`validate.part_b2`)."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    old = sorted(int(i) for i in np.random.default_rng(0).choice(N_VAL, 20, replace=False))
    new = [int(i) for i in np.random.default_rng(1).choice(N_VAL, 3 * n_new, replace=False) if int(i) not in old][:n_new]
    ids = old + sorted(new)
    t0 = time.time()
    parts = [ids[k::chunks] for k in range(chunks)]
    outs = [f.get() for f in [stage2_part.spawn("b2", model, p) for p in parts]]
    plays = [p for o in outs if "B2" in o for p in o["B2"]]
    rep = {"stage": "2b", "model": model, "play_ids": ids, "errors": [o["error"][-1500:] for o in outs if "error" in o]}
    if plays:
        rep["lengths"] = ST.diagnose_lengths(plays)
        rep["gate_AB_vs_fast"] = ST.gate_stage2([{"AB": ST.compare(p["arms"]["A"], p["arms"]["B"]),
                                                  "AC": ST.compare(p["arms"]["A"], p["arms"]["C"]),
                                                  "BC": ST.compare(p["arms"]["B"], p["arms"]["D"])} for p in plays])
        rep["gate_AB_vs_fp32fast"] = ST.gate_stage2([{"AB": ST.compare(p["arms"]["A"], p["arms"]["B"]),
                                                      "AC": ST.compare(p["arms"]["A"], p["arms"]["F"]),
                                                      "BC": ST.compare(p["arms"]["B"], p["arms"]["F"])} for p in plays])
        rep["per_play_T_mean"] = [{"i": p["i"], **{k: round(float(np.mean(v["T"])), 2) for k, v in p["arms"].items()}}
                                  for p in plays]
        rep["plays"] = plays
    rep["wall_total_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage2b_{model}.json"
    out.write_text(json.dumps(rep))
    print(json.dumps({k: rep.get(k) for k in ("errors", "lengths")}, indent=1))
    print(f"wrote {out}")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage3_run(model: str = "v7.9.0", ids: list[int] | None = None) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import bench3 as B3
    return _safe(B3.run, *_paths(model), ids=ids)


@app.local_entrypoint()
def stage3(model: str = "v7.9.0", smoke: bool = False):
    """CUDA-graph engine: agreement with stage 2, forcing checks, 1,000-future latency on stage 2b's 40
    plays, and the distribution gate against stage 2b's exact arms (local)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    ref = json.loads((RESULTS / f"stage2b_{model}.json").read_text())
    ids = ref["play_ids"][:2] if smoke else ref["play_ids"]
    t0 = time.time()
    rep = {"stage": 3, "model": model, "smoke": smoke, **stage3_run.remote(model=model, ids=ids)}
    if "timing" in rep:
        by_i = {p["i"]: p for p in ref["plays"]}
        per = []
        for p in rep["timing"]["plays"]:
            a = by_i[p["i"]]["arms"]
            per.append({"AB": ST.compare(a["A"], a["B"]), "AC": ST.compare(a["A"], p["summary"]),
                        "BC": ST.compare(a["B"], p["summary"])})
        rep["gate_dist"] = ST.gate_stage2(per)
        rep["lengths_vs_exact"] = ST.diagnose_lengths([{"arms": {"A": by_i[p["i"]]["arms"]["A"], "B": by_i[p["i"]]["arms"]["B"],
                                                                  "C": p["summary"], "D": p["summary"], "F": p["summary"]}}
                                                       for p in rep["timing"]["plays"]]) if len(per) > 2 else None
        for p in rep["timing"]["plays"]:
            p.pop("summary")
    rep["wall_total_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage3_{model}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(rep, indent=1))
    if "error" in rep:
        print(rep["error"])
    print(json.dumps({k: rep.get(k) for k in ("kernel", "warmup_s", "n_graphs", "agree")}, indent=1))
    print(json.dumps({"timing": rep.get("timing", {}).get("wall_1000"), "variants": rep.get("variants"),
                      "checks_ok": rep.get("checks", {}).get("all_ok"),
                      "gate_all_pass": rep.get("gate_dist", {}).get("all_pass")}, indent=1))
    print(f"wrote {out}")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=1800)
def stage3_profile_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import bench3 as B3
    return _safe(B3.profile_rows, *_paths(model))


@app.local_entrypoint()
def stage3_profile(model: str = "v7.9.0"):
    rep = stage3_profile_fn.remote(model=model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"stage3_profile_{model}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1)[:8000])


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage4_tune_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU
    return _safe(TU.run, *_paths(model))


@app.local_entrypoint()
def stage4_tune(model: str = "v7.9.0"):
    rep = stage4_tune_fn.remote(model=model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"stage4_tune_{model}.json").write_text(json.dumps(rep, indent=1))
    if "error" in rep:
        print(rep["error"])
    print(json.dumps({"decode_best_n30": rep.get("decode_best_n30"), "engine": rep.get("engine")}, indent=1))


def _stage4_body(model: str, n_gpu: int, ids: list[int]) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import multigpu as MG
    return _safe(MG.run, *_paths(model), n_gpu=n_gpu, ids=ids)


@app.function(image=image, gpu="H100", volumes=VOL, timeout=3600)
def stage4_g1(model: str, ids: list[int]) -> dict:
    return _stage4_body(model, 1, ids)


@app.function(image=image, gpu="H100:2", volumes=VOL, timeout=3600)
def stage4_g2(model: str, ids: list[int]) -> dict:
    return _stage4_body(model, 2, ids)


@app.function(image=image, gpu="H100:4", volumes=VOL, timeout=3600)
def stage4_g4(model: str, ids: list[int]) -> dict:
    return _stage4_body(model, 4, ids)


@app.local_entrypoint()
def stage4(model: str = "v7.9.0", gpus: str = "1,2,4", smoke: bool = False):
    """1,000 futures on 1 / 2 / 4 H100s (parallel containers), gate vs stage 2b's exact arms."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    ref = json.loads((RESULTS / f"stage2b_{model}.json").read_text())
    ids = ref["play_ids"][:2] if smoke else ref["play_ids"]
    fns = {1: stage4_g1, 2: stage4_g2, 4: stage4_g4}
    calls = {g: fns[g].spawn(model, ids) for g in (int(x) for x in gpus.split(","))}
    by_i = {p["i"]: p for p in ref["plays"]}
    rep = {"stage": 4, "model": model, "smoke": smoke, "runs": {}}
    for g, c in calls.items():
        r = c.get()
        if "plays" in r:
            per = [{"AB": ST.compare(by_i[p["i"]]["arms"]["A"], by_i[p["i"]]["arms"]["B"]),
                    "AC": ST.compare(by_i[p["i"]]["arms"]["A"], p["summary"]),
                    "BC": ST.compare(by_i[p["i"]]["arms"]["B"], p["summary"])} for p in r["plays"]]
            r["gate_dist"] = ST.gate_stage2(per)
            mT = [float(np.mean(p["summary"]["T"])) - (float(np.mean(by_i[p["i"]]["arms"]["A"]["T"])) +
                                                      float(np.mean(by_i[p["i"]]["arms"]["B"]["T"]))) / 2 for p in r["plays"]]
            r["length_vs_exact"] = {"mean": float(np.mean(mT)), "se": float(np.std(mT, ddof=1) / np.sqrt(len(mT)))} if len(mT) > 1 else None
            for p in r["plays"]:
                p.pop("summary")
        rep["runs"][str(g)] = r
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"stage4_{model}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(rep, indent=1))
    for g, r in rep["runs"].items():
        print(g, "GPU:", r.get("error", "")[-2000:] or json.dumps({k: r.get(k) for k in ("startup_s", "wall_1000", "gpu_max_1000",
                                                                                         "variants", "length_vs_exact")}))
        print("   gate:", r.get("gate_dist", {}).get("all_pass"), " checks:", (r.get("checks") or {}).get("all_ok"))
    print(f"wrote {out}")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage5_profile_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU
    return _safe(TU.profile_shard, *_paths(model))


@app.local_entrypoint()
def stage5_profile(model: str = "v7.9.0"):
    """Profile one GPU's shard (250 samples) of a 4-GPU 1,000-future query."""
    rep = stage5_profile_fn.remote(model=model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"stage5_profile_{model}.json").write_text(json.dumps(rep, indent=1))
    print(rep.get("error", "")[-3000:] or "ok")


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage5_fused_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU
    return _safe(TU.fused_check, *_paths(model))


@app.local_entrypoint()
def stage5_fused(model: str = "v7.9.0"):
    rep = stage5_fused_fn.remote(model=model)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"stage5_fused_{model}.json").write_text(json.dumps(rep, indent=1))
    print(rep.get("error", "")[-4000:] or json.dumps({k: v for k, v in rep.items() if not k.startswith("fused_kernels")}, indent=1))



@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage6_tune_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU
    return _safe(TU.tune_dump, *_paths(model))


@app.local_entrypoint()
def stage6_tune(model: str = "v7.9.0"):
    """Autotune the fused kernels at every bucket size (4-GPU and 1-GPU layouts) and PIN the winners in
    src/tisc_traj/fastgen/fused_configs.json."""
    rep = stage6_tune_fn.remote(model=model)
    if "error" in rep:
        print(rep["error"])
        return
    (HERE / "fused_configs.json").write_text(json.dumps(rep["configs"], indent=1) + "\n")
    print(json.dumps(rep["warmup_s"]), {k: len(v) for k, v in rep["configs"].items()})


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def stage6_tf_fn(model: str = "v7.9.0") -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU
    return _safe(TU.tf_heads, *_paths(model))


def _s6(model, n_gpu, ids, engine, seed_sets, checks, variants):
    import sys
    sys.path.insert(0, "/root")
    from fastgen import multigpu as MG
    return _safe(MG.run, *_paths(model), n_gpu=n_gpu, ids=ids, engine=engine, seed_sets=tuple(seed_sets),
                 checks=checks, variants=variants)


@app.function(image=image, gpu="H100:4", volumes=VOL, timeout=3600)
def stage6_g4(model: str, ids: list[int], engine: str, seed_sets: list[int], checks: bool, variants: bool) -> dict:
    return _s6(model, 4, ids, engine, seed_sets, checks, variants)


@app.local_entrypoint()
def stage6(model: str = "v7.9.0"):
    """Validate the fused engine (pinned configs) against the stage-4 engine on 4 H100s, per-play seeds:
    current engine at seed sets X, Z (floor); fused at Y (+ forcing checks, variants, timing); and the
    teacher-forced heads of fused vs exact fp32 on all val (1 H100)."""
    import importlib.util
    import numpy as np
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    ref = json.loads((RESULTS / f"stage2b_{model}.json").read_text())
    ids = ref["play_ids"]
    f_tf = stage6_tf_fn.spawn(model)
    f_cur = stage6_g4.spawn(model, ids, "graph", [11, 33], False, False)
    f_fus = stage6_g4.spawn(model, ids, "fused", [22], True, True)
    cur, fus, tf = f_cur.get(), f_fus.get(), f_tf.get()
    rep = {"stage": 6, "model": model, "tf_heads": tf, "current": cur, "fused": fus}
    if "plays" in cur and "plays" in fus:
        X = {p["i"]: p["summary"] for p in cur["plays"]}
        Z = {p["i"]: p["summary"] for p in cur["by_seed_set"]["33"]}
        Y = {p["i"]: p["summary"] for p in fus["plays"]}
        per = [{"AB": ST.compare(X[i], Z[i]), "AC": ST.compare(X[i], Y[i]), "BC": ST.compare(Z[i], Y[i])} for i in ids]
        rep["gate_fused_vs_current"] = ST.gate_stage2(per)
        by_i = {p["i"]: p for p in ref["plays"]}
        per2 = [{"AB": ST.compare(by_i[i]["arms"]["A"], by_i[i]["arms"]["B"]), "AC": ST.compare(by_i[i]["arms"]["A"], Y[i]),
                 "BC": ST.compare(by_i[i]["arms"]["B"], Y[i])} for i in ids]
        rep["gate_fused_vs_exact"] = ST.gate_stage2(per2)
        # signed per-play differences (per-play seeds -> valid across-play t): fused - mean(current X, Z)
        sig = {}
        for name, f in (("len_mean", lambda s: float(np.mean(s["T"]))),
                        ("events_per_rollout", lambda s: float(s["events_per_rollout"]))):
            d = np.array([f(Y[i]) - (f(X[i]) + f(Z[i])) / 2 for i in ids])
            f0 = np.array([f(X[i]) - f(Z[i]) for i in ids])
            sig[name] = {"fused_minus_current": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
                         "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
                         "floor_X_minus_Z_t": float(f0.mean() / (f0.std(ddof=1) / np.sqrt(len(f0))))}
        for c in range(1, 10):
            share = lambda s: s["term_hist"][c] / max(sum(s["term_hist"]), 1)  # noqa: E731
            d = np.array([share(Y[i]) - (share(X[i]) + share(Z[i])) / 2 for i in ids])
            if d.std() > 0:
                sig[f"ending_share_{c}"] = {"diff": float(d.mean()), "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))}
        rep["signed"] = sig
        for r in (cur, fus):
            for p in r.get("plays", []):
                p.pop("summary", None)
            r.pop("by_seed_set", None)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"stage6_{model}.json").write_text(json.dumps(rep, indent=1))
    for k in ("current", "fused"):
        r = rep[k]
        print(k, r.get("error", "")[-1500:] or {kk: r.get(kk) for kk in ("startup_s", "wall_1000", "gpu_max_1000")})
    print("tf", {k: tf.get(k) for k in ("kl", "mean_hazard", "fused_vs_exact_rel", "pass", "error")})
    print("gate vs current", rep.get("gate_fused_vs_current", {}).get("all_pass"),
          " vs exact", rep.get("gate_fused_vs_exact", {}).get("all_pass"), " checks", (fus.get("checks") or {}).get("all_ok"))
    print(json.dumps(rep.get("signed"), indent=1))


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=3600)
def ref_part(ids: list[int], model: str = "v7.9.0", n: int = 1000) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import validate as VA
    return _safe(VA.run_ref, *_paths(model), ids=ids, n=n)


def _load_stats():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fastgen_stats", HERE / "stats.py")
    ST = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ST)
    return ST


@app.local_entrypoint()
def ref_exact(model: str = "v7.9.0", chunks: int = 8, smoke: bool = False):
    """THE GATE-v2 REFERENCE (`validate.REF_ARMS`): on stage 2b's 40 val plays, three runs of the exact fp32
    engine (R1, R2 = the reference; R3 = calibration) and two deliberately degraded runs (fast engine at
    temperature 1.02 / 1.05 = power), 1,000 futures each, every run with its own seed per play. Writes
    results/fastgen/ref_exact_{model}.json and gates R3, T102, T105 against (R1, R2).
    PRE-REGISTERED (2026-11-22, before the run): R3 PASSES; T105 FAILS; T102 FAILS on at least one signed test."""
    ST = _load_stats()
    ids = json.loads((RESULTS / f"stage2b_{model}.json").read_text())["play_ids"]
    n = 1000
    if smoke:
        ids, n, chunks = ids[:2], 50, 1
    t0 = time.time()
    parts = [ids[k::chunks] for k in range(chunks) if ids[k::chunks]]
    outs = list(ref_part.map(parts, kwargs={"model": model, "n": n}))
    errs = [o["error"] for o in outs if "error" in o]
    plays = sorted((p for o in outs for p in o.get("plays", [])), key=lambda p: ids.index(p["i"]))
    rep = {"model": model, "n": n, "play_ids": ids, "smoke": smoke, "arms": "validate.REF_ARMS",
           "env": [o.get("env") for o in outs], "errors": [e[-2000:] for e in errs]}
    if plays and not errs:
        rep["gates"] = {c: ST.gate_v2(plays, cand=c) for c in ("R3", "T102", "T105")}
    rep["plays"] = plays
    rep["wall_total_s"] = round(time.time() - t0, 1)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"ref_exact_{model}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(rep))
    for e in errs:
        print(e[-2000:])
    for c, g in rep.get("gates", {}).items():
        print(c, "PASS" if g["all_pass"] else "FAIL", g["failed"],
              {k: round(v["cand_minus_ref"], 3) for k, v in g["signed"].items()})
    print(f"wrote {out}  ({rep['wall_total_s']} s)")


@app.function(image=image, gpu="H100", volumes=VOL, timeout=3600)
def stage6_g1(model: str, ids: list[int], engine: str, seed_sets: list[int], checks: bool, variants: bool) -> dict:
    return _s6(model, 1, ids, engine, seed_sets, checks, variants)


@app.local_entrypoint()
def stage6_regular(model: str = "v7.9.0", tf: bool = True):
    """THE BASELINE + ACCEPTANCE RUN: the fused engine in the 1-GPU (regular, B 1,000) layout on the 40 reference
    plays -> latency (`wall_1000`), the forcing / determinism checks, the distribution gate v2 against the exact
    reference (`ref_exact_{model}.json`, from `::ref_exact`), and (tf=True, a second H100 in parallel) the
    teacher-forced heads on all 3,009 val plays. Prints one PASS / FAIL line per check."""
    ST = _load_stats()
    ref = json.loads((RESULTS / f"ref_exact_{model}.json").read_text())
    ids = ref["play_ids"]
    f_tf = stage6_tf_fn.spawn(model) if tf else None
    r = stage6_g1.remote(model, ids, "fused", [44], True, False)
    if "error" in r:
        print(r["error"])
        return
    by_i = {p["i"]: p for p in ref["plays"]}
    plays = [{"i": p["i"], "R1": by_i[p["i"]]["R1"], "R2": by_i[p["i"]]["R2"], "C": p["summary"]} for p in r["plays"]]
    r["gate_v2"] = ST.gate_v2(plays)
    r.pop("by_seed_set", None)
    if f_tf is not None:
        r["tf_heads"] = f_tf.get()
    out = RESULTS / f"acceptance_{model}.json"           # stage6_regular_{model}.json = the 2026-11-19 record
    out.write_text(json.dumps(r, indent=1))
    print(f"wrote {out}")
    g, ch, th = r["gate_v2"], r.get("checks") or {}, r.get("tf_heads") or {}
    print("latency     1,000 futures:", {k: round(v, 3) for k, v in r["wall_1000"].items()})
    print("gate_v2    ", "PASS" if g["all_pass"] else f"FAIL {g['failed']}",
          {k: (round(v["cand_minus_ref"], 3), "mde", round(v["mde"], 3)) for k, v in g["signed"].items()})
    print("checks     ", "PASS" if ch.get("all_ok") else f"FAIL {ch}")
    if f_tf is not None:
        print("tf_heads   ", "PASS" if th.get("pass") else "FAIL", th.get("kl"), th.get("fused_vs_exact_rel"), th.get("error", ""))


def _experiment_arm(model: str, ids: list[int], options: dict, n_gpu: int) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import multigpu as MG

    engine_options = dict(options)
    packed_replies = engine_options.pop("packed_replies", False)
    return _safe(MG.run, *_paths(model), n_gpu=n_gpu, ids=ids, engine="fused", seed_sets=(44,),
                 checks=True, variants=False, engine_options=engine_options, require_h100=True,
                 packed_replies=packed_replies)


@app.function(image=image, gpu="H100!", volumes=VOL, timeout=3600)
def stage6_experiment_arm(model: str, ids: list[int], options: dict) -> dict:
    return _experiment_arm(model, ids, options, 1)


@app.function(image=image, gpu="H100!:2", volumes=VOL, timeout=3600)
def stage6_experiment_arm_g2(model: str, ids: list[int], options: dict) -> dict:
    return _experiment_arm(model, ids, options, 2)


@app.function(image=image, gpu="H100!", volumes=VOL, timeout=3600)
def stage6_experiment_tf(model: str, options: dict) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fastgen import tune as TU

    engine_options = dict(options)
    engine_options.pop("packed_replies", None)
    return _safe(TU.tf_heads, *_paths(model), engine_options=engine_options, require_h100=True)


@app.local_entrypoint()
def stage6_experiment(model: str = "v7.9.0", projection: str = "triton-prenorm", kv_cache: str = "bf16",
                      shared_prefix: bool = True, plain_rollouts: bool = True, stable_kv: bool = False,
                      fine_buckets: bool = False, repeats: int = 2, candidate_first: bool = False, gpus: int = 1,
                      residual_dtype: str = "fp32", fused_sampling: bool = False,
                      shared_snap: bool = False, broadcast_inputs: bool = False, async_compaction: bool = False,
                      reuse_pos_embedding: bool = False, attention_backend: str = "triton",
                      grouped_projections: bool = False, wide_qkv: bool = False,
                      sync_interval: int = 4, bucket_step: int = 64, fast_norm: bool = False,
                      extended_tiles: bool = False, fast_norm_ffn: bool = False, fused_row_writes: bool = False,
                      packed_replies: bool = False):
    """Pair a candidate with the supplied 8.9% pilot on one H100, or measure two-H100 sharding."""
    from statistics import mean

    if projection not in {"triton", "triton-prenorm", "triton-pipeline", "triton-tuned", "cublas-ffn", "cublas", "fp8"}:
        raise ValueError(f"unknown projection backend: {projection!r}")
    if kv_cache not in {"bf16", "fp8"} or repeats < 1:
        raise ValueError("choose a bf16 or fp8 KV cache and at least one paired repeat")
    if gpus not in {1, 2}:
        raise ValueError("choose one or two H100s")
    if residual_dtype not in {"fp32", "fp16"}:
        raise ValueError("choose fp32 or fp16 residuals")
    run_arm = stage6_experiment_arm if gpus == 1 else stage6_experiment_arm_g2
    options = {"projection_backend": projection, "kv_cache": kv_cache,
               "shared_prefix": shared_prefix, "plain_rollouts": plain_rollouts,
               "stable_kv": stable_kv, "fine_buckets": fine_buckets, "residual_dtype": residual_dtype,
               "fused_sampling": fused_sampling, "shared_snap": shared_snap, "broadcast_inputs": broadcast_inputs,
               "async_compaction": async_compaction, "reuse_pos_embedding": reuse_pos_embedding,
               "attention_backend": attention_backend, "grouped_projections": grouped_projections, "wide_qkv": wide_qkv,
               "sync_interval": sync_interval, "bucket_step": bucket_step, "fast_norm": fast_norm,
               "extended_tiles": extended_tiles, "fast_norm_ffn": fast_norm_ffn, "fused_row_writes": fused_row_writes,
               "packed_replies": packed_replies}
    ST = _load_stats()
    ref = json.loads((RESULTS / f"ref_exact_{model}.json").read_text())
    ids = ref["play_ids"]
    if len(ids) != 40 or len(set(ids)) != 40 or ref["n"] != 1000:
        raise ValueError("the paired experiment requires the 40-play, 1,000-future reference")
    by_i = {p["i"]: p for p in ref["plays"]}
    pairs = []
    out = RESULTS / f"experiment_{model}_{projection}_{kv_cache}_{time.time_ns()}.json"
    report = {"model": model, "n_gpus_per_query": gpus, "n_futures": 1000, "play_ids": ids, "seed_set": 44,
              "candidate_options": options, "target_s": 0.49, "pairs": pairs}

    for i in range(repeats):
        order = ("candidate", "pilot") if bool(i % 2) != candidate_first else ("pilot", "candidate")
        pair = {"order": order}
        pairs.append(pair)
        for label in order:
            result = run_arm.remote(model, ids, options if label == "candidate" else {})
            pair[label] = result
            if "error" in result:
                out.write_text(json.dumps(report, indent=1))
                raise RuntimeError(f"{label} failed in pair {i + 1}\n{result['error']}")
            plays = [{"i": p["i"], "R1": by_i[p["i"]]["R1"], "R2": by_i[p["i"]]["R2"], "C": p["summary"]}
                     for p in result["plays"]]
            result["gate_v2"] = ST.gate_v2(plays)
            print(f"pair {i + 1} {label} mean {result['wall_1000']['mean']:.3f} s, "
                  f"gate_v2 {result['gate_v2']['all_pass']}, part_c {result['checks'].get('all_ok', False)}")
            out.write_text(json.dumps(report, indent=1))

    report["tf_heads"] = stage6_experiment_tf.remote(model, options)
    tf = report["tf_heads"]
    print(f"tf_heads {tf.get('pass', False)}", tf.get("kl", {}), tf.get("error", ""))
    pilot_s = mean(pair["pilot"]["wall_1000"]["mean"] for pair in pairs)
    candidate_s = mean(pair["candidate"]["wall_1000"]["mean"] for pair in pairs)
    rollout_checks = all(pair[label]["gate_v2"]["all_pass"] and pair[label]["checks"].get("all_ok", False)
                         for pair in pairs for label in ("pilot", "candidate"))
    quality_pass = rollout_checks and tf.get("pass", False) and tf.get("n_plays") == N_VAL
    report["summary"] = {"pilot_mean_s": pilot_s, "candidate_mean_s": candidate_s,
                         "reduction_vs_pilot": 1.0 - candidate_s / pilot_s, "quality_pass": quality_pass,
                         "target_pass": quality_pass and candidate_s <= report["target_s"]}
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=1))
    print(f"wrote {out}")
    if not quality_pass:
        raise RuntimeError("one or more required quality checks failed or did not complete")


EXAMPLE_PLAY, EXAMPLE_SEED_SET = 2913, 44   # 2913: acceptance wall 0.996 s (= the 40-play mean), mean length 52.0 (= median)


@app.function(image=image, gpu=GPU, volumes=VOL, timeout=1800)
def example_batch_fn(model: str = "v7.9.0", play: int = EXAMPLE_PLAY, n: int = 1000) -> bytes:
    """The exact input of one timed query in `::stage6_regular` (1 GPU): `parity.query(rt, [play], n)` moved to
    CPU + the call arguments. Returned as torch.save bytes (the laptop client never unpickles tensors)."""
    import io
    import sys
    sys.path.insert(0, "/root")
    import torch
    from fastgen import bench_baseline as BB
    from fastgen import parity as PY
    rt, env = BB.load(*_paths(model))
    batch, hist, comp = PY.query(rt, [play], n)
    cpu = lambda v: v.cpu() if torch.is_tensor(v) else v  # noqa: E731
    blob = {"batch": {k: cpu(v) for k, v in batch.items()}, "hist": hist, "force": comp,
            "call": {"seed": EXAMPLE_SEED_SET * 100_003 + play, "sample_id": "torch.arange(0, %d)" % n},
            "play": play, "split": "val", "n": n, "model": model, "env": env,
            "how": "engine.generate(batch, seed=call['seed'], sample_id=torch.arange(n), hist=None, force=None) -- "
                   "as multigpu._worker; built by parity.query(rt, [play], n) from dataset_v78/val"}
    buf = io.BytesIO()
    torch.save(blob, buf)
    return buf.getvalue()


@app.local_entrypoint()
def example_batch(model: str = "v7.9.0", play: int = EXAMPLE_PLAY):
    """Writes results/fastgen/example_batch_play{play}_{model}.pt (load with torch.load(..., weights_only=False))."""
    b = example_batch_fn.remote(model=model, play=play)
    out = RESULTS / f"example_batch_play{play}_{model}.pt"
    out.write_bytes(b)
    print(f"wrote {out} ({len(b) / 1e6:.1f} MB)")
