"""K FUTURES OF ONE INPUT ON N GPUs (torch; runs inside the Modal `Futures` container).

One query = one input (a play from the snap, a ForceSpec, and/or a replayed history -- the same inputs
`runtime.Runtime.rollout` takes) -> K complete futures (default 1,000): every agent's positions and
tokens, events, phases, ending, length, per-row P(end), force residuals. The K samples are split by
sample id across the container's GPUs; each GPU runs its own CUDA-graph engine in its own process --
by default the FUSED one (`_fastgen/fused_engine.py`: five Triton kernels per transformer block, tile
configs pinned in `_fastgen/fused_configs.json`), `engine="graph"` the stage-4 one; both frozen from
`src/tisc_traj/fastgen/` (AGENT.md §4 2026-11-19 (fastgen stages 4-6)).

WARM-UP NEEDS NO PLAY: each worker compiles and captures every graph a K-sample query can visit on
dummy state at start (`GraphEngine.warmup`), so the first real query is as fast as any other. What a
user can still wait for is the CONTAINER start itself (boot + load + compile, minutes) when no
container is up.

SEMANTICS vs the single-rollout loop (`generate.py`): same model and inputs, same forcing / legality,
same history replay; bf16 numerics + a hashed RNG keyed by (seed, sample id, row) -- validated in
distribution against the fp32 loop (fastgen stages 2-4), NOT bit-identical. Future k of a query is
reproducible from (input, seed, k, K, number of GPUs); to open one as a branch, pass its arrays as an
explicit history to `Simulator.rollout` (exact float32 replay).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def mem_gb() -> dict:
    """Host memory: this process's RSS and the container's cgroup usage / limit (GB), for the logs --
    a container killed for memory leaves no traceback, so the last logged numbers are the evidence."""
    out = {}
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                out["rss_gb"] = round(int(line.split()[1]) / 1e6, 2)
    except OSError:
        pass
    for k, f in (("cgroup_used_gb", "/sys/fs/cgroup/memory.current"), ("cgroup_limit_gb", "/sys/fs/cgroup/memory.max")):
        try:
            v = open(f).read().strip()
            out[k] = None if v == "max" else round(int(v) / 1e9, 2)
        except (OSError, ValueError):
            pass
    return out


def _log(*a):
    print("[futures]", time.strftime("%H:%M:%S"), *a, flush=True)


def shards(n: int, n_gpu: int) -> list[tuple[int, int]]:
    base, extra = divmod(n, n_gpu)
    out, lo = [], 0
    for g in range(n_gpu):
        hi = lo + base + (1 if g < extra else 0)
        out.append((lo, hi))
        lo = hi
    return out


def storylines(event, T, term, n_sample: int = 40) -> list[dict]:
    """Group K futures by STORYLINE = (the ordered mid-play events, the ending) -> [{seq: [event ids], term,
    n, T_mean, sample: [future ids < n_sample in the group]}], most frequent first. Futures are i.i.d.
    draws, so n / K is the storyline's estimated probability. event [K, >= max T] (0 none, -1 past end)."""
    T = np.asarray(T).astype(int)
    event, term = np.asarray(event), np.asarray(term).astype(int)
    groups: dict = {}
    for j in range(len(T)):
        e = event[j, :T[j]]
        groups.setdefault((tuple(int(x) for x in e[e > 0]), int(term[j])), []).append(j)
    out = [{"seq": list(seq), "term": tm, "n": len(ix), "T_mean": round(float(T[ix].mean()), 2),
            "sample": [j for j in ix if j < n_sample]} for (seq, tm), ix in groups.items()]
    return sorted(out, key=lambda g: -g["n"])


def _pool_rows(b: int) -> tuple[int, int]:
    p = 1
    while p < b:
        p *= 2
    return (p * 128, max(4, p // 2) * 245)


def build_inputs(rt, split: str, i: int, n: int, spec: dict | None, hist: dict | None, hist_rows: int,
                 *, broadcast: bool = False):
    """-> (batch, hist tensors, compiled force) for n samples of ONE input, exactly as
    `Runtime.rollout` builds them (one history broadcast to every sample)."""
    import torch
    from . import forcing as FO
    from ._vendor import data as DA
    from ._vendor import vocab as V
    pl = rt.play(split, i)
    b1 = DA.collate([pl["_play"]], n_emit=23)
    def expand(value):
        if not torch.is_tensor(value) or value.ndim == 0 or value.shape[0] != 1:
            return value
        if broadcast:
            return value.to(rt.dev).expand(n, *value.shape[1:])
        return value.expand(n, *value.shape[1:]).contiguous().to(rt.dev)

    batch = {key: expand(value) for key, value in b1.items()}
    R, h = 0, None
    if hist is not None:
        if hist.get("source") == "truth":
            R = int(hist_rows)
            if not 0 < R <= pl["T"]:
                raise FO.SpecError(f"truth history of {R} rows on a {pl['T']}-step play")
            src = {"tokens": pl["tokens"][:R], "ok": pl["ok"][:R], "pos": pl["pos"][:R + 1],
                   "event": pl["event"][:R], "phase": pl["phase"][:R + 1]}
        else:
            src = {k: np.asarray(hist[k]) for k in ("tokens", "ok", "pos", "event", "phase")}
            R = int(src["tokens"].shape[0])
        h = {k: torch.as_tensor(np.asarray(v))[None].expand(n, *np.asarray(v).shape).contiguous() for k, v in src.items()}
    start_phase = int(h["phase"][0, R]) if h is not None else V.PHASE_START
    comp = FO.compile_spec(FO.ForceSpec.from_dict(spec), h_cap=rt.h_cap, start_row=R, start_phase=start_phase)
    return batch, h, comp, R


def _worker(rank: int, model_dir: str, data_dir: str, b_local: int, req_q, resp_q, engine: str = "fused",
            engine_options: dict | None = None):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    torch.cuda.set_device(rank)
    try:
        from sim.runtime import Runtime
        from sim._fastgen import graphs as GR
        t0 = time.time()
        rt = Runtime(Path(model_dir), Path(data_dir), "cuda")
        options = {"h_cap": rt.h_cap, "B_max": b_local, "tf32": True, "pool_rows": _pool_rows(b_local)}
        options.update(engine_options or {})
        if engine == "fused":                     # fused Triton blocks, pinned tile configs (AGENT.md fastgen stage 6)
            from sim._fastgen import fused_engine as FG
            ge = FG.FusedGraphEngine(rt.model, rt.cb, **options)
        else:
            ge = GR.GraphEngine(rt.model, rt.cb, **options)
        w = [ge.warmup(b_local, forced=False), ge.warmup(b_local, forced=True)]
        m = mem_gb()
        _log(f"worker {rank} ready in {time.time() - t0:.0f} s", m)
        resp_q.put({"ready": rank, "engine": engine, "gpu": torch.cuda.get_device_name(rank), "start_s": round(time.time() - t0, 1),
                    "warmup_s": [round(x, 1) for x in w], "n_graphs": len(ge.graphs), "h_cap": rt.h_cap, "mem": m})
    except Exception:
        import traceback
        resp_q.put({"ready": rank, "error": traceback.format_exc()[-3000:]})
        return
    from sim import forcing as FO
    while True:
        msg = req_q.get()
        if msg is None:
            break
        try:
            lo, hi = msg["shard"]
            batch, hist, comp, R = build_inputs(rt, msg["split"], msg["i"], hi - lo, msg.get("spec"),
                                                msg.get("hist"), msg.get("hist_rows", 0), broadcast=ge.broadcast_inputs)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            o = ge.generate(batch, seed=msg["seed"], sample_id=torch.arange(lo, hi, device=ge.dev),
                            hist=hist, force=comp, temperature=msg.get("temperature", 1.0))
            torch.cuda.synchronize()
            gpu_s = time.perf_counter() - t1
            L = int(o["T_hat"].max()) + 1
            fr = o["force_resid"][:, :L - 1]
            resp_q.put({"rank": rank, "gpu_s": gpu_s, "R": R, "buckets": o["buckets"],
                        "T": o["T_hat"].cpu().numpy().astype(np.int16), "term": o["term"].cpu().numpy().astype(np.int8),
                        "nonterm": o["nonterm"].cpu().numpy(),
                        "pos": o["pos"][:, :L].cpu().numpy(),                                   # exact float32
                        "tokens": o["tokens"][:, :L - 1].clamp(min=-1).to(torch.int16).cpu().numpy(),
                        "ok": o["ok"][:, :L - 1].cpu().numpy(),
                        "event": o["event"][:, :L - 1].to(torch.int8).cpu().numpy(),
                        "phase": o["phase"][:, :L].to(torch.int8).cpu().numpy(),
                        "p_end": (1.0 - o["term_prob"][:, :L - 1, 0]).to(torch.float16).cpu().numpy(),
                        "force_resid_max": torch.nan_to_num(fr, nan=-1.0).amax(dim=(1, 2)).cpu().numpy()})
        except (FO.SpecError, ValueError) as e:
            resp_q.put({"rank": rank, "error": str(e), "user_error": True})
        except Exception:
            import traceback
            resp_q.put({"rank": rank, "error": traceback.format_exc()[-3000:]})


class FuturesService:
    """Start one worker per visible GPU (sequentially, so later workers reuse the compile cache)."""

    def __init__(self, model_dir: Path, data_dir: Path, n_gpu: int | None = None, k_max: int = 1000,
                 engine: str = "fused", *, engine_options: dict | None = None):
        import torch
        import torch.multiprocessing as mp
        self.n_gpu = int(n_gpu or torch.cuda.device_count())
        self.k_max = int(k_max)
        self.b_local = max(hi - lo for lo, hi in shards(self.k_max, self.n_gpu))
        ctx = mp.get_context("spawn")
        self.req = [ctx.Queue() for _ in range(self.n_gpu)]
        self.resp = ctx.Queue()
        self.procs, self.ready = [], []
        t0 = time.time()
        _log(f"starting {self.n_gpu} worker(s) in parallel", mem_gb())
        for g in range(self.n_gpu):                # all at once: start-up = the slowest worker, not the sum
            p = ctx.Process(target=_worker, args=(g, str(model_dir), str(data_dir), self.b_local, self.req[g], self.resp,
                                                  engine, engine_options),
                            daemon=True)
            p.start()
            self.procs.append(p)
        for _ in range(self.n_gpu):
            r = self.resp.get()
            if "error" in r:
                raise RuntimeError(f"GPU {r.get('ready')} worker failed to start:\n{r['error']}")
            self.ready.append(r)
        self.ready.sort(key=lambda r: r["ready"])
        self.start_s = round(time.time() - t0, 1)
        _log(f"all {self.n_gpu} worker(s) ready in {self.start_s} s", mem_gb())
        import threading

        def _heartbeat():                          # memory trail in the logs, once a minute
            while True:
                time.sleep(60)
                alive = sum(p.is_alive() for p in self.procs)
                _log(f"heartbeat: {alive}/{self.n_gpu} workers alive", mem_gb())
        threading.Thread(target=_heartbeat, daemon=True).start()

    def query(self, split: str, i: int, *, k: int = 1000, seed: int = 0, spec: dict | None = None,
              hist: dict | None = None, hist_rows: int = 0, temperature: float = 1.0, ret: str = "full",
              n_sample: int = 40) -> dict:
        """ret "full": every array for every future (~30 MB per 1,000). ret "lite": per-future T / term /
        nonterm / event counts by class + the full arrays of only the first `n_sample` futures (positions
        float16) -- what a UI needs, ~1-2 MB. Futures are i.i.d., so the first n are a random sample."""
        if not 0 < k <= self.k_max:
            raise ValueError(f"k must be in 1..{self.k_max}")
        sh = [s for s in shards(k, self.n_gpu) if s[1] > s[0]]
        t0 = time.perf_counter()
        for g, s in enumerate(sh):
            self.req[g].put({"split": split, "i": int(i), "seed": int(seed), "spec": spec, "hist": hist,
                             "hist_rows": int(hist_rows), "shard": s, "temperature": float(temperature)})
        dead = [g for g, p in enumerate(self.procs) if not p.is_alive()]
        if dead:
            raise RuntimeError(f"futures worker(s) {dead} died (see the container log's memory trail)")
        import queue as _q
        parts = []
        while len(parts) < len(sh):
            try:
                parts.append(self.resp.get(timeout=5))
            except _q.Empty:
                dead = [g for g, p in enumerate(self.procs) if not p.is_alive()]
                if dead:
                    raise RuntimeError(f"futures worker(s) {dead} died mid-query (see the container log's memory trail)")
        parts.sort(key=lambda r: r.get("rank", 0))
        wall = time.perf_counter() - t0
        errs = [p for p in parts if "error" in p]
        if errs:
            if all(p.get("user_error") for p in errs):
                return {"error": errs[0]["error"]}
            raise RuntimeError(errs[0]["error"])
        L = max(p["pos"].shape[1] for p in parts)

        def cat(key, fill):
            arrs = []
            for p in parts:
                a = p[key]
                if a.ndim >= 2 and a.shape[1] < (L if key in ("pos", "phase") else L - 1):
                    tgt = L if key in ("pos", "phase") else L - 1
                    pad = np.repeat(a[:, -1:], tgt - a.shape[1], axis=1) if key in ("pos", "phase") else \
                        np.full((a.shape[0], tgt - a.shape[1]) + a.shape[2:], fill, a.dtype)
                    a = np.concatenate([a, pad], 1)
                arrs.append(a)
            return np.concatenate(arrs)
        out = {"k": k, "seed": int(seed), "hist_rows": parts[0]["R"], "n_gpu": len(sh),
               "T": cat("T", 0), "term": cat("term", 0), "nonterm": cat("nonterm", False),
               "pos": cat("pos", 0), "tokens": cat("tokens", -1), "ok": cat("ok", False), "event": cat("event", -1),
               "phase": cat("phase", 0), "p_end": cat("p_end", 0), "force_resid_max": cat("force_resid_max", -1.0),
               "gpu_s": [round(p["gpu_s"], 4) for p in parts], "wall_s": round(wall, 4)}
        out["force_resid_max"] = np.where(out["force_resid_max"] < 0, np.nan, out["force_resid_max"])
        out["stories"] = storylines(out["event"], out["T"], out["term"], n_sample if ret == "lite" else k)
        if ret == "lite":
            n = int(min(n_sample, k))
            ev = out["event"]
            counts = np.stack([(ev == e).sum(1) for e in range(1, 15)], 1).astype(np.int16)   # [k, 14] classes 1..14
            out = {kk: out[kk] for kk in ("k", "seed", "hist_rows", "n_gpu", "T", "term", "nonterm", "gpu_s", "wall_s",
                                          "force_resid_max", "stories")} | {
                "event_counts": counts,
                "sample": {"pos": out["pos"][:n].astype(np.float16), "event": out["event"][:n], "phase": out["phase"][:n],
                           "p_end": out["p_end"][:n],
                           "T": out["T"][:n], "term": out["term"][:n], "tokens": out["tokens"][:n], "ok": out["ok"][:n]}}
        return out

    def info(self) -> dict:
        return {"n_gpu": self.n_gpu, "k_max": self.k_max, "start_s": self.start_s, "workers": self.ready}

    def close(self):
        for q in self.req:
            q.put(None)
        for p in self.procs:
            p.join(timeout=30)
