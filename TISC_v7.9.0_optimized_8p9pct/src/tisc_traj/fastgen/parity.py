"""GPU PARITY CHECKS for the fast engine (runs in the Modal container; torch).

STAGE 1 GATE -- BIT-IDENTITY: `engine.generate` vs the product loop `sim.generate.generate` on the SAME
batch, seed and spec. Every output array must be EXACTLY equal (NaN == NaN for the residuals).
Cases cover every code path the product uses: from the snap (one play x B samples, and a batch of
different plays), a slot forced along its TRUE route, a forced event that the look-ahead must make
reachable, a forced ending, a truth-history replay + a route edit after it, and the deferred
all-ended check (`sync_every` 8). Plus a speed comparison at B = 1 / 64 / 256.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

KEYS = ("pos", "T_hat", "term", "tokens", "ok", "term_prob", "nonterm", "event", "phase", "event_prob",
        "force_resid", "hist_rows")


def _expand(b: dict, B: int, dev, *, broadcast: bool = False) -> dict:
    import torch
    if broadcast:
        return {k: (v.to(dev).expand(B, *v.shape[1:])
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v) for k, v in b.items()}
    return {k: (v.expand(B, *v.shape[1:]).contiguous().to(dev)
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v) for k, v in b.items()}


def query(rt, plays: list[int], B: int = 1, spec: dict | None = None, truth_rows: int = 0,
          *, broadcast: bool = False) -> tuple:
    """-> (batch, hist, compiled force) for len(plays) == 1 repeated B times, or several plays x 1.
    Mirrors `sim.runtime.Runtime.rollout`'s input construction (history, ForceSpec compile)."""
    import torch
    from sim import forcing as FO
    from sim._vendor import data as DA
    from sim._vendor import vocab as V
    batch = DA.collate([rt.ds["val"][i] for i in plays], n_emit=23)
    if len(plays) == 1:
        batch = _expand(batch, B, rt.dev, broadcast=broadcast)
    hist, start_phase, R = None, V.PHASE_START, 0
    if truth_rows:
        if len(plays) != 1:
            raise ValueError("truth history needs one play")
        p = rt.play("val", plays[0])
        R = int(truth_rows)
        src = {"tokens": p["tokens"][:R], "ok": p["ok"][:R], "pos": p["pos"][:R + 1],
               "event": p["event"][:R], "phase": p["phase"][:R + 1]}
        hist = {k: torch.as_tensor(np.asarray(v))[None].expand(B, *np.asarray(v).shape).contiguous()
                for k, v in src.items()}
        start_phase = int(src["phase"][R])
    comp = None
    if spec is not None:
        comp = FO.compile_spec(FO.ForceSpec.from_dict(spec), h_cap=rt.h_cap, start_row=R,
                               start_phase=start_phase)
    return batch, hist, comp


def _same(a: dict, b: dict) -> dict:
    out = {}
    for k in KEYS:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        out[k] = bool(x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))
    return out


def _run_pair(rt, eng, batch, hist, comp, seed: int, sync_every: int) -> dict:
    import torch
    from sim import generate as GE
    from fastgen import engine as EN
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    a = GE.generate(rt.model, batch, rt.cb, h_cap=rt.h_cap, seed=seed, hist=hist, force=comp)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    b = EN.generate(eng, batch, h_cap=rt.h_cap, seed=seed, hist=hist, force=comp, sync_every=sync_every)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    same = _same(a, b)
    rows = int(min(rt.h_cap, int(np.max(a["T_hat"]))))
    return {"identical": all(same.values()), "mismatch": [k for k, v in same.items() if not v],
            "rows": rows, "T_hat_mean": float(np.mean(a["T_hat"])), "vendored_s": round(t1 - t0, 3),
            "engine_s": round(t2 - t1, 3), "speedup": round((t1 - t0) / max(t2 - t1, 1e-9), 2)}


def _clean_slot(play, rows: int) -> int:
    for s in range(1, 12):
        if play.step_ok[:rows, s].all():
            return s
    raise RuntimeError("no clean offence slot")


def _run_play(rt) -> int:
    from sim._vendor import vocab as V
    FWD, SHOVEL = V.EVENT_CODE["pass_forward"], V.EVENT_CODE["pass_shovel"]
    for i in range(len(rt.ds["val"])):
        p = rt.play("val", i)
        if p["T"] > 40 and FWD not in p["event"].tolist() and SHOVEL not in p["event"].tolist():
            return i
    raise RuntimeError("no run play")


def cases(rt) -> list[dict]:
    from sim import forcing as FO
    from sim import paths as PA
    from sim._vendor import vocab as V
    p3 = rt.ds["val"][3]
    s = _clean_slot(p3, 25)
    route_true = FO.ForceSpec([FO.AgentForce(s, 0, p3.pos[1:26, s].astype(np.float64))]).to_dict()
    here = p3.pos[20, 3].astype(np.float64)
    vel = (p3.pos[20, 3] - p3.pos[19, 3]) / PA.DT
    rt_ = PA.route_targets([here, here + np.array([8.0, 15.0])], here, vel, 7.0, rt.h_cap - 20)
    route_after_hist = FO.ForceSpec([FO.AgentForce(3, 20, rt_["xy"])]).to_dict()
    run = _run_play(rt)
    return [
        {"name": "snap_B1", "plays": [0], "B": 1},
        {"name": "snap_B8", "plays": [0], "B": 8},
        {"name": "snap_B64", "plays": [7], "B": 64},
        {"name": "snap_8plays", "plays": list(range(8)), "B": 1},
        {"name": "route_true_B16", "plays": [3], "B": 16, "spec": route_true},
        {"name": "event_catch_r30_B16", "plays": [run], "B": 16,
         "spec": {"events": {"30": V.EVENT_CODE["pass_outcome_caught"]}}},
        {"name": "terminal_T30_B16", "plays": [5], "B": 16, "spec": {"terminal": [30, V.TERM_CODE["END_TACKLE"]]}},
        {"name": "truth_hist15_route20_B16", "plays": [3], "B": 16, "truth_rows": 15, "spec": route_after_hist},
    ]


def run_stage1(model_dir: Path, data_dir: Path) -> dict:
    import torch
    from fastgen import bench_baseline as BB
    from fastgen import engine as EN
    rt, env = BB.load(model_dir, data_dir)
    eng = EN.Engine(rt.model, rt.cb)
    BB.gen(rt, BB.make_batch(rt, 0, 8), seed=0, h_cap=10)       # warm-up
    rep = {"env": env, "parity": [], "speed": []}
    for c in cases(rt):
        batch, hist, comp = query(rt, c["plays"], c["B"], c.get("spec"), c.get("truth_rows", 0))
        for seed in (0, 1):
            for se in (1, 8):
                r = _run_pair(rt, eng, batch, hist, comp, seed, se)
                rep["parity"].append({"case": c["name"], "seed": seed, "sync_every": se, **r})
    for B in (1, 64, 256):
        torch.cuda.empty_cache()
        batch, hist, comp = query(rt, [0], B)
        for seed in (11, 12):
            r = _run_pair(rt, eng, batch, hist, comp, seed, 8)
            rep["speed"].append({"B": B, "seed": seed, **r,
                                 "vendored_ms_per_row": round(1e3 * r["vendored_s"] / max(r["rows"], 1), 2),
                                 "engine_ms_per_row": round(1e3 * r["engine_s"] / max(r["rows"], 1), 2)})
    rep["all_identical"] = all(r["identical"] for r in rep["parity"] + rep["speed"])
    return rep
