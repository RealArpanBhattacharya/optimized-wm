"""STAGE 4: ONE QUERY ON N GPUs. The 1,000 samples of a query are split by sample id across N GPUs in
one container; each GPU runs its own `GraphEngine` (own process, own CUDA graphs, own KV pools) on
its shard. The hashed RNG is keyed by (seed, sample id, row), so sample k's draws are the same whichever
GPU runs it (its exact future still depends on its shard's batch size -- rounding; stage 2's finding).

Wall time = slowest shard + dispatch. Workers start SEQUENTIALLY so GPU 1.. reuse GPU 0's Inductor
cache (compile once). Request -> each worker builds its own inputs from the play index / spec (the
data split is on every worker), runs, and answers with its GPU wall and (optionally) its futures.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def shards(n: int, n_gpu: int) -> list[tuple[int, int]]:
    base, extra = divmod(n, n_gpu)
    out, lo = [], 0
    for g in range(n_gpu):
        hi = lo + base + (1 if g < extra else 0)
        out.append((lo, hi))
        lo = hi
    return out


def _pool_rows(b: int) -> tuple[int, int]:
    p = 1
    while p < b:
        p *= 2
    return (p * 128, max(4, p // 2) * 245)


def _worker(rank: int, model_dir: str, data_dir: str, b_local: int, req_q, resp_q, engine: str = "graph",
            engine_options: dict | None = None, require_h100: bool = False, packed_replies: bool = False):
    import sys
    sys.path.insert(0, "/root")
    import torch
    torch.cuda.set_device(rank)
    try:
        from fastgen import bench_baseline as BB
        from fastgen import graphs as GR
        from fastgen import parity as PY
        t0 = time.time()
        gpu = torch.cuda.get_device_name(rank)
        if require_h100 and gpu != "NVIDIA H100 80GB HBM3":
            raise RuntimeError(f"paired timing requires NVIDIA H100 80GB HBM3, got {gpu}")
        rt, env = BB.load(Path(model_dir), Path(data_dir))
        options = {"h_cap": rt.h_cap, "B_max": b_local, "tf32": True, "pool_rows": _pool_rows(b_local)}
        options.update(engine_options or {})
        if engine == "fused":
            from fastgen import fused_engine as FG
            ge = FG.FusedGraphEngine(rt.model, rt.cb, **options)
        else:
            ge = GR.GraphEngine(rt.model, rt.cb, **options)
        integer_dtypes = {}
        if packed_replies:
            # Graph results write lengths in [0, h_cap] and codes in their vocabulary, with -1 for padding.
            if ge.h_cap <= torch.iinfo(torch.int16).max:
                integer_dtypes["T_hat"] = torch.int16
            if ge.V.N_TERM - 1 <= torch.iinfo(torch.int8).max:
                integer_dtypes["term"] = torch.int8
            if ge.V.N_EVENT - 1 <= torch.iinfo(torch.int8).max:
                integer_dtypes["event"] = torch.int8
        w_un = ge.warmup(b_local, forced=False)
        w_fo = ge.warmup(b_local, forced=True)
        resp_q.put({"ready": rank, "env": env, "load_compile_s": round(time.time() - t0, 1),
                    "warmup_s": [round(w_un, 1), round(w_fo, 1)], "n_graphs": len(ge.graphs)})
    except Exception:
        import traceback
        resp_q.put({"ready": rank, "error": traceback.format_exc()[-3000:]})
        return
    while True:
        msg = req_q.get()
        if msg is None:
            break
        try:
            if msg.get("kind") == "checks":
                from fastgen import validate as VA

                def gen(batch, **kw):
                    kw.pop("h_cap", None)
                    return ge.generate(batch, to_numpy=True, **kw)
                resp_q.put({"rank": rank, "checks": VA.part_c(rt, None, None, gen=gen, max_b=b_local)})
                continue
            lo, hi = msg["shard"]
            batch, hist, comp = PY.query(rt, [msg["play"]], hi - lo, msg.get("spec"), msg.get("truth_rows", 0),
                                         broadcast=ge.broadcast_inputs)
            sid = torch.arange(lo, hi, device=ge.dev)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            o = ge.generate(batch, seed=msg["seed"], sample_id=sid, hist=hist, force=comp)
            torch.cuda.synchronize()
            gpu_s = time.perf_counter() - t1
            out = {"rank": rank, "gpu_s": gpu_s, "buckets": o["buckets"]}
            want_arrays = msg.get("want_arrays")
            if not packed_replies or not want_arrays:
                out["rows"] = int(o["T_hat"].max())
            if want_arrays:
                arrays = {}
                for key in ("T_hat", "term", "event"):
                    tensor = o[key]
                    if key in integer_dtypes:
                        tensor = tensor.to(integer_dtypes[key])
                    arrays[key] = tensor.cpu().numpy()
                arrays["pos_frames"] = o["pos"][:, [10, 20, 40]].cpu().numpy()
                out["arrays"] = arrays
                if packed_replies:
                    out["rows"] = int(arrays["T_hat"].max())
            resp_q.put(out)
        except Exception:
            import traceback
            resp_q.put({"rank": rank, "error": traceback.format_exc()[-3000:]})


class MultiGPU:
    def __init__(self, model_dir: Path, data_dir: Path, n_gpu: int, n_total: int = 1000, engine: str = "graph",
                 *, engine_options: dict | None = None, require_h100: bool = False, packed_replies: bool = False):
        import torch.multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.n_gpu, self.n_total = n_gpu, n_total
        self.packed_replies = packed_replies
        self.shards = shards(n_total, n_gpu)
        b_local = max(hi - lo for lo, hi in self.shards)
        self.req = [ctx.Queue() for _ in range(n_gpu)]
        self.resp = ctx.Queue()
        self.procs, self.ready = [], []
        for g in range(n_gpu):                     # sequential: later workers hit the Inductor cache
            p = ctx.Process(target=_worker, args=(g, str(model_dir), str(data_dir), b_local, self.req[g], self.resp,
                                                 engine, engine_options, require_h100, packed_replies), daemon=True)
            p.start()
            self.procs.append(p)
            r = self.resp.get()
            self.ready.append(r)
            if "error" in r:
                raise RuntimeError(r["error"])

    def query(self, play: int, seed: int, spec: dict | None = None, truth_rows: int = 0,
              want_arrays: bool = False) -> dict:
        t0 = time.perf_counter()
        for g in range(self.n_gpu):
            self.req[g].put({"play": play, "seed": seed, "spec": spec, "truth_rows": truth_rows,
                             "shard": self.shards[g], "want_arrays": want_arrays})
        parts = sorted((self.resp.get() for _ in range(self.n_gpu)), key=lambda r: r.get("rank", 0))
        if self.packed_replies:
            for part in parts:
                if "arrays" in part:
                    for key in ("T_hat", "term", "event"):
                        part["arrays"][key] = part["arrays"][key].astype(np.int64, copy=False)
        wall = time.perf_counter() - t0
        errs = [p["error"] for p in parts if "error" in p]
        if errs:
            raise RuntimeError(errs[0])
        return {"wall_s": wall, "gpu_s": [p["gpu_s"] for p in parts], "parts": parts}

    def checks(self) -> dict:
        self.req[0].put({"kind": "checks"})
        return self.resp.get()

    def close(self):
        for q in self.req:
            q.put(None)
        for p in self.procs:
            p.join(timeout=30)


def run(model_dir: Path, data_dir: Path, n_gpu: int, ids: list[int], n: int = 1000, engine: str = "graph",
        seed_sets: tuple = (7,), checks: bool = True, variants: bool = True,
        engine_options: dict | None = None, require_h100: bool = False, packed_replies: bool = False) -> dict:
    """Latency of 1,000-future queries on n_gpu GPUs for every play in `ids` (+ variants), the futures'
    summaries for the distribution gate, and the forcing checks on GPU 0's engine."""
    from fastgen import stats as ST
    t0 = time.time()
    mg = MultiGPU(model_dir, data_dir, n_gpu, n, engine=engine,
                  engine_options=engine_options, require_h100=require_h100, packed_replies=packed_replies)
    rep = {"n_gpu": n_gpu, "engine": engine, "shards": mg.shards, "ready": mg.ready, "startup_s": round(time.time() - t0, 1)}
    if packed_replies:
        rep["packed_replies"] = True
    mg.query(ids[0], seed=1)                                   # one warm query (lazy buckets, allocator)
    rep["by_seed_set"] = {}
    for ss in seed_sets[1:]:                                   # extra seed sets: summaries only (floors)
        extra = []
        for i in ids:
            q = mg.query(i, seed=ss * 100_003 + i, want_arrays=True)
            arr = {k: np.concatenate([p["arrays"][k] for p in q["parts"]]) for k in ("T_hat", "term", "event", "pos_frames")}
            T = np.minimum(arr["T_hat"], arr["event"].shape[1])
            extra.append({"i": int(i), "summary": ST.rollout_summary(T, arr["term"], arr["event"], arr["pos_frames"])})
        rep["by_seed_set"][str(ss)] = extra
    plays = []
    for i in ids:
        q = mg.query(i, seed=seed_sets[0] * 100_003 + i, want_arrays=True)
        arr = {k: np.concatenate([p["arrays"][k] for p in q["parts"]]) for k in ("T_hat", "term", "event", "pos_frames")}
        T = np.minimum(arr["T_hat"], arr["event"].shape[1])
        summ = ST.rollout_summary(T, arr["term"], arr["event"], arr["pos_frames"])
        plays.append({"i": int(i), "wall_s": round(q["wall_s"], 4), "gpu_s": [round(x, 4) for x in q["gpu_s"]],
                      "rows": [p["rows"] for p in q["parts"]], "summary": summ})
    rep["plays"] = plays
    w = np.array([p["wall_s"] for p in plays])
    gmax = np.array([max(p["gpu_s"]) for p in plays])
    rep["wall_1000"] = {"mean": float(w.mean()), "p50": float(np.median(w)), "p90": float(np.percentile(w, 90)),
                        "max": float(w.max()), "min": float(w.min())}
    rep["gpu_max_1000"] = {"mean": float(gmax.mean()), "p50": float(np.median(gmax)), "p90": float(np.percentile(gmax, 90)),
                           "max": float(gmax.max())}
    if not variants:
        if checks:
            ch = mg.checks()
            rep["checks"] = ch.get("checks") or {"error": ch.get("error")}
        mg.close()
        rep["total_s"] = round(time.time() - t0, 1)
        return rep
    # variants on play 3 (as stage 3); the specs need the play's positions -> dataset on the coordinator
    from sim import forcing as FO
    from sim import paths as PA
    from sim._vendor import vocab as V
    from sim._vendor import data as DA
    ds = DA.PlayDataset(Path(data_dir), "val", with_ball=True)
    p = ds[3]
    from fastgen import parity as PY
    s = PY._clean_slot(p, 25)
    here = p.pos[20, 3].astype(np.float64)
    vel = (p.pos[20, 3] - p.pos[19, 3]) / PA.DT
    route = FO.ForceSpec([FO.AgentForce(3, 20, PA.route_targets([here, here + np.array([8.0, 15.0])], here, vel,
                                                                 7.0, 240 - 20)["xy"])]).to_dict()
    cases = [("route_true_snap", {"spec": FO.ForceSpec([FO.AgentForce(s, 0, p.pos[1:26, s].astype(np.float64))]).to_dict()}),
             ("terminal_T30", {"spec": {"terminal": [30, V.TERM_CODE["END_TACKLE"]]}}),
             ("truth_hist20_route", {"spec": route, "truth_rows": 20})]
    rep["variants"] = []
    for name, c in cases:
        mg.query(3, seed=0, **c)
        qs = [mg.query(3, seed=sd, **c) for sd in (1, 2)]
        rep["variants"].append({"case": name, "wall_s": [round(q["wall_s"], 4) for q in qs],
                                "gpu_max_s": [round(max(q["gpu_s"]), 4) for q in qs]})
    if checks:
        ch = mg.checks()
        rep["checks"] = ch.get("checks") or {"error": ch.get("error")}
    mg.close()
    rep["total_s"] = round(time.time() - t0, 1)
    return rep
