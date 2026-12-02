"""STAGE 3 HARNESS (GPU, Modal): the CUDA-graph engine (`graphs.py`).

  agree     graph engine vs fast engine (stage 2) on the same batch / seed / sample ids, no dropping
            difference in semantics for rows < T: fraction of samples with IDENTICAL futures and the
            first row where they diverge (rounding differences flip a token eventually). Plus the decode
            kernel vs SDPA on random data (max abs error).
  checks    stage 2's forcing / determinism checks (`validate.part_c`) run through the graph engine.
  timing    after warm-up (graph capture timed separately): 1,000 futures of one play for every one of
            the 40 diagnostic plays (stage 2b's set) -- wall per query (clock stops at synchronize, futures
            on the GPU), the bucket path, and forced / replayed variants on a few plays.
  dist      `stats.rollout_summary` of those same 1,000-future queries, compared LOCALLY with stage 2b's
            exact fp32 arms (A, B) -> `stats.gate_stage2`.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def _load(model_dir, data_dir, B_max=1024):
    from fastgen import bench_baseline as BB
    from fastgen import graphs as GR
    from fastgen import fast as FA
    rt, env = BB.load(model_dir, data_dir)
    ge = GR.GraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=B_max)
    return rt, env, ge, FA.FastEngine(rt.model, rt.cb)


class _GAdapter:
    """`validate.part_c` calls FA.generate(fe, batch, h_cap=..., **kw) -> numpy; route that here."""
    def __init__(self, ge):
        self.ge = ge

    def __call__(self, batch, **kw):
        kw.pop("h_cap", None)
        return self.ge.generate(batch, to_numpy=True, **kw)


def kernel_check(dev) -> dict:
    import torch
    import torch.nn.functional as F
    from fastgen.kernels import decode_attention
    out = {}
    for M, T, n in ((1000, 245, 0), (2600, 245, 63), (64, 128, 127)):
        q = torch.randn(M, 5, 64, device=dev, dtype=torch.bfloat16)
        K = torch.randn(M, 5, T, 64, device=dev, dtype=torch.bfloat16)
        V = torch.randn(M, 5, T, 64, device=dev, dtype=torch.bfloat16)
        n_t = torch.tensor([n], device=dev)
        a = decode_attention(q, K, V, n_t)
        b = F.scaled_dot_product_attention(q.unsqueeze(2), K[:, :, :n + 1], V[:, :, :n + 1])[:, :, 0]
        out[f"M{M}_n{n}"] = float((a.float() - b.float()).abs().max())
    out["ok"] = all(v < 2e-2 for v in out.values())
    return out


def agree(rt, ge, fe, play: int = 49, B: int = 64, seeds=(1, 2)) -> list[dict]:
    import torch
    from fastgen import fast as FA
    from fastgen import parity as PY
    res = []
    for seed in seeds:
        batch = PY.query(rt, [play], B)[0]
        a = FA.generate(fe, batch, h_cap=rt.h_cap, seed=seed)
        b = ge.generate(batch, seed=seed, to_numpy=True)
        same, first = [], []
        for j in range(B):
            Ta, Tb = int(a["T_hat"][j]), int(b["T_hat"][j])
            L = min(Ta, Tb)
            neq = np.nonzero((a["tokens"][j, :L] != b["tokens"][j, :L]).any(-1))[0]
            first.append(int(neq[0]) if len(neq) else (L if Ta != Tb else -1))
            same.append(bool(Ta == Tb and len(neq) == 0 and a["term"][j] == b["term"][j]))
        div = [f for f in first if f >= 0]
        res.append({"seed": seed, "B": B, "identical_frac": float(np.mean(same)),
                    "first_divergence_row_median": float(np.median(div)) if div else None,
                    "T_mean": {"fast": float(a["T_hat"].mean()), "graph": float(b["T_hat"].mean())},
                    "buckets": b["buckets"]})
        torch.cuda.empty_cache()
    return res


def timing_and_dist(rt, ge, ids: list[int], n: int = 1000, seed: int = 7) -> dict:
    import torch
    from fastgen import parity as PY
    from fastgen import stats as ST
    from fastgen import validate as VA
    plays = []
    for i in ids:
        batch = PY.query(rt, [i], n)[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = ge.generate(batch, seed=seed + i)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        T = o["T_hat"]
        rows = int(T.max())
        on = {k: (v.float().cpu().numpy() if k == "pos" else v.cpu().numpy()) for k, v in o.items()
              if k in ("T_hat", "term", "event", "pos")}
        plays.append({"i": int(i), "wall_s": round(wall, 4), "rows": rows, "buckets": o["buckets"],
                      "summary": VA._summ(on, ST)})
    return {"plays": plays}


def variants(rt, ge, play: int = 3, n: int = 1000) -> list[dict]:
    """Forced route from the snap, a forced ending, and a 20-row truth history + edit."""
    import torch
    from fastgen import parity as PY
    from sim import forcing as FO
    from sim import paths as PA
    from sim._vendor import vocab as V
    p = rt.ds["val"][play]
    s = PY._clean_slot(p, 25)
    here = p.pos[20, 3].astype(np.float64)
    vel = (p.pos[20, 3] - p.pos[19, 3]) / PA.DT
    route = FO.ForceSpec([FO.AgentForce(3, 20, PA.route_targets([here, here + np.array([8.0, 15.0])], here, vel,
                                                                 7.0, rt.h_cap - 20)["xy"])]).to_dict()
    cases = [("route_true_snap", {"spec": FO.ForceSpec([FO.AgentForce(s, 0, p.pos[1:26, s].astype(np.float64))]).to_dict()}),
             ("terminal_T30", {"spec": {"terminal": [30, V.TERM_CODE["END_TACKLE"]]}}),
             ("truth_hist20_route", {"spec": route, "truth_rows": 20})]
    out = []
    for name, c in cases:
        batch, hist, comp = PY.query(rt, [play], n, c.get("spec"), c.get("truth_rows", 0))
        ge.generate(batch, seed=0, hist=hist, force=comp)                  # first call may capture graphs
        walls = []
        for seed in (1, 2):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = ge.generate(batch, seed=seed, hist=hist, force=comp)
            torch.cuda.synchronize()
            walls.append(round(time.perf_counter() - t0, 4))
        out.append({"case": name, "wall_s": walls, "rows": int(o["T_hat"].max()), "buckets": o["buckets"]})
    return out


def run(model_dir: Path, data_dir: Path, ids: list[int]) -> dict:
    import torch
    from fastgen import validate as VA
    rt, env, ge, fe = _load(model_dir, data_dir)
    rep = {"env": env, "kernel": kernel_check(ge.dev)}
    t0 = time.time()
    rep["warmup_s"] = {"unforced_1000": round(ge.warmup(1000, forced=False), 2)}
    rep["warmup_s"]["forced_1000"] = round(ge.warmup(1000, forced=True), 2)
    rep["n_graphs"] = len(ge.graphs)
    rep["agree"] = agree(rt, ge, fe)
    rep["checks"] = VA.part_c(rt, None, None, gen=_GAdapter(ge))
    rep["timing"] = timing_and_dist(rt, ge, ids)
    rep["variants"] = variants(rt, ge)
    rep["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    rep["wall_s"] = round(time.time() - t0, 1)
    w = [p["wall_s"] for p in rep["timing"]["plays"]]
    rep["timing"]["wall_1000"] = {"mean": float(np.mean(w)), "p50": float(np.median(w)), "p90": float(np.percentile(w, 90)),
                                  "max": float(np.max(w)), "min": float(np.min(w))}
    return rep


def profile_rows(model_dir: Path, data_dir: Path, play: int = 49) -> dict:
    """Where a graphed row's time goes: (1) replay time per bucket size at cache row 30; (2) kernel
    breakdown of ONE eager `_row` at B 1000 (same kernels as the graph, minus launch gaps)."""
    import torch
    from torch.profiler import ProfilerActivity, profile as tprof
    from fastgen import bench_baseline as BB
    from fastgen import parity as PY
    rt, env, ge, fe = _load(model_dir, data_dir)
    t0 = time.time()
    ge.warmup(1000)
    warm = round(time.time() - t0, 1)
    # compiled RNG == eager reference (int64 wrap-around / shifts inside Inductor's Triton code)
    from fastgen import graphs as GR
    from fastgen import sampling as SA
    sid = torch.arange(4096, device=ge.dev)
    st_ = torch.arange(25, device=ge.dev)
    cu = torch.compile(GR._uniforms_t, dynamic=True)
    ok_rng = bool(torch.equal(cu(torch.tensor(12345, device=ge.dev), sid, torch.tensor([77], device=ge.dev), st_),
                              SA.uniforms(12345, sid, 77, st_)))
    batch = PY.query(rt, [play], 1000)[0]
    ge.generate(batch, seed=0)                                    # fills realistic state / cache
    rep = {"env": env, "compiled": ge.compiled, "warmup_s": warm, "compiled_rng_equal": ok_rng, "replay_ms": {}}
    ge.s_n.fill_(30)
    ge.s_r.fill_(25)
    for key, (g, st, cache, T) in sorted(ge.graphs.items(), key=lambda kv: -kv[0][0]):
        if key[2]:
            continue
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        rep["replay_ms"][f"b{key[0]}_pool{key[1]}"] = round(e0.elapsed_time(e1) / 20, 3)
    g, st, cache, T = ge.graphs[(1000, 0, False)]
    with torch.no_grad():
        ge._row(st, cache, 1000, False)
        torch.cuda.synchronize()
        with tprof(activities=[ProfilerActivity.CUDA]) as prof:
            ge._row(st, cache, 1000, False)
            torch.cuda.synchronize()
    ka = prof.key_averages()

    def dev_us(e):
        v = getattr(e, "self_device_time_total", None)
        return float(v if v is not None else getattr(e, "self_cuda_time_total", 0.0))
    kern = sorted([e for e in ka if dev_us(e) > 0], key=dev_us, reverse=True)
    rep["eager_row_gpu_ms"] = round(sum(dev_us(e) for e in kern) / 1e3, 3)
    rep["n_kernels"] = int(sum(e.count for e in kern))
    rep["top"] = [{"name": e.key[:140], "count": int(e.count), "ms": round(dev_us(e) / 1e3, 3)} for e in kern[:30]]
    return rep
