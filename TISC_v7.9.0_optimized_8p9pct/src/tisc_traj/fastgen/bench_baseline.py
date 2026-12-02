"""STAGE 0: THE BASELINE -- what the CURRENT generation path costs on an H100, and where the time goes.
Runs inside the Modal container (`modal_app.py`); torch. Reads the model through the demo's
`sim.runtime.Runtime` (vendored code = the code the weights were trained with) and generates with the
demo's loop `sim.generate.generate` (row seeds on, nothing forced) -- i.e. exactly what the product
runs today, B samples of ONE play per call (the batch is that play repeated B times).

Measures, without editing any generation code:
  sweep     wall / rows / s-per-row / peak memory / rollouts-per-s at B = 1 ... 384 on one play.
  passes    ONE isolated `model.step` (a sampling pass) at B x cache length x precision
            (fp32 = today; tf32; bf16 autocast with a bf16 cache) -- the per-pass cost the fast
            engine has to beat, and how much precision alone buys.
  profile   torch.profiler over a 30-row rollout at B = 1 and 256: GPU-busy fraction (launch-bound
            if low), kernels per row, time by kernel class (GEMM / attention / other), top CPU ops.
  lengths   n = 1,000 rollouts per play on a sample of val plays: the rollout-length distribution,
            which sets the serial depth (max rows) and the gain from dropping finished samples.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

H_PROFILE = 30


# ---------------------------------------------------------------------------------------- setup
def load(model_dir: Path, data_dir: Path):
    import torch
    from sim.runtime import Runtime
    rt = Runtime(model_dir, data_dir, "cuda")
    env = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "cuda": torch.version.cuda, "load_s": rt.load_s, "h_cap": rt.h_cap,
           "allow_tf32_default": bool(torch.backends.cuda.matmul.allow_tf32),
           "mem_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
           "n_params": int(sum(p.numel() for p in rt.model.parameters()))}
    return rt, env


def make_batch(rt, i: int, B: int, split: str = "val") -> dict:
    """ONE play repeated B times -- the '1,000 futures of one input' workload."""
    import torch
    from sim._vendor import data as DA
    b = DA.collate([rt.ds[split][int(i)]], n_emit=23)
    return {k: (v.expand(B, *v.shape[1:]).contiguous().to(rt.dev)
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == 1 else v)
            for k, v in b.items()}


def gen(rt, batch: dict, seed: int, h_cap: int | None = None) -> tuple[dict, float]:
    import torch
    from sim import generate as GE
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = GE.generate(rt.model, batch, rt.cb, h_cap=h_cap or rt.h_cap, seed=seed)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def _rows_run(out: dict, h_cap: int) -> int:
    """Loop iterations actually executed: the loop stops when every sample has ended."""
    return int(min(h_cap, int(out["T_hat"].max())))


# ---------------------------------------------------------------------------------------- sweep
def batch_sweep(rt, play: int, Bs=(1, 8, 64, 128, 256, 384), seeds=(11, 12)) -> list[dict]:
    import torch
    out_rows = []
    gen(rt, make_batch(rt, play, 8), seed=0, h_cap=10)            # warm-up (allocator, RoPE, cuBLAS)
    for B in Bs:
        for s in seeds:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                out, wall = gen(rt, make_batch(rt, play, B), seed=s)
            except torch.cuda.OutOfMemoryError:
                out_rows.append({"B": B, "seed": s, "oom": True})
                torch.cuda.empty_cache()
                break
            rows = _rows_run(out, rt.h_cap)
            out_rows.append({"B": B, "seed": s, "wall_s": round(wall, 3), "rows": rows,
                             "ms_per_row": round(1e3 * wall / max(rows, 1), 3),
                             "rollouts_per_s": round(B / wall, 2),
                             "T_mean": float(out["T_hat"].mean()), "nonterm": int(out["nonterm"].sum()),
                             "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    return out_rows


def _sampling_row(batch: dict) -> dict:
    """A sampling-pass row dict (emission block empty), shaped exactly as `generate` builds it."""
    import torch
    from sim._vendor import vocab as V
    pt, pok = batch["pre_tokens"].long(), batch["pre_ok"].bool()
    ppos, pos0 = batch["pre_pos"].float(), batch["pos"][:, 0].float()
    B, E = pt.shape[0], pt.shape[2]
    dev = pt.device
    z = lambda dt: torch.zeros(B, E, dtype=dt, device=dev)  # noqa: E731
    f = lambda v: torch.full((B,), v, dtype=torch.long, device=dev)  # noqa: E731
    return {"tokens_prev": pt[:, -1], "prev_ok": pok[:, -1], "pos_now": pos0,
            "pos_prev": ppos[:, -1], "pos_prev2": ppos[:, -2],
            "emit_tokens": z(torch.long), "emit_ok": z(torch.bool), "emit_pos": pos0.clone(),
            "role_id": batch["role_id"], "side_id": batch["side_id"], "ctx": batch["ctx"],
            "phase_now": f(V.PHASE_START), "event_prev": f(V.EVENT_NONE), "emit_event": f(V.EVENT_NONE),
            "emit_phase": f(V.PHASE_START),
            "emit_phase_filled": torch.zeros(B, dtype=torch.bool, device=dev)}


def pass_bench(rt, play: int, Bs=(1, 64, 256, 1024), ns=(8, 64, 128),
               modes=("fp32", "tf32", "bf16"), iters: int = 20, max_cache_gb: float = 30.0) -> list[dict]:
    """One `model.step` sampling pass, history of n cached rows, CUDA-event timed."""
    import contextlib
    import torch
    m = rt.model
    N, H, dh = m.n_slot, m.cfg.n_head, m.cfg.head_dim
    n_time = sum(c is not None for c in m.new_cache(1, 1, rt.dev, torch.float32))
    res = []
    for mode in modes:
        tf32_old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = mode == "tf32"
        cdt = torch.bfloat16 if mode == "bf16" else torch.float32
        ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if mode == "bf16" \
            else contextlib.nullcontext
        try:
            for B in Bs:
                row = _sampling_row(make_batch(rt, play, B))
                for n in ns:
                    gb = n_time * 2 * B * N * H * (n + 1) * dh * (2 if mode == "bf16" else 4) / 1e9
                    rec = {"mode": mode, "B": B, "n_cached": n, "cache_gb": round(gb, 2)}
                    if gb > max_cache_gb:
                        res.append(rec | {"skipped": "cache too large"})
                        continue
                    try:
                        torch.cuda.empty_cache()
                        cache = m.new_cache(B, n + 1, rt.dev, cdt)
                        for c in cache:
                            if c is not None:
                                c["len"] = n
                        with torch.no_grad(), ctx():
                            for _ in range(3):
                                m.step(row, row_idx=n, emission_group=0, cache=cache)
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                            e0.record()
                            for _ in range(iters):
                                m.step(row, row_idx=n, emission_group=0, cache=cache)
                            e1.record()
                            torch.cuda.synchronize()
                        ms = e0.elapsed_time(e1) / iters
                        res.append(rec | {"ms_per_pass": round(ms, 3),
                                          "host_ms_per_pass": round(1e3 * (time.perf_counter() - t0) / iters, 3),
                                          "us_per_sample": round(1e3 * ms / B, 3)})
                        del cache
                    except Exception as e:                       # OOM or an autocast dtype clash
                        res.append(rec | {"error": f"{type(e).__name__}: {str(e)[:300]}"})
                        torch.cuda.empty_cache()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32_old
    return res


def _kclass(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("flash", "fmha", "attention", "efficient_attention", "sdpa")):
        return "attention"
    if any(k in n for k in ("gemm", "cutlass", "cublas", "sm90_", "sm80_", "matmul", "xmma", "gemv")):
        return "gemm"
    if any(k in n for k in ("multinomial", "sampl", "cumsum", "scan", "sort", "topk")):
        return "sampling"
    if any(k in n for k in ("memcpy", "memset")):
        return "memcpy"
    return "other"


def profile(rt, play: int, B: int, seed: int = 21) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile as tprof
    batch = make_batch(rt, play, B)
    gen(rt, batch, seed=seed, h_cap=H_PROFILE)                       # warm-up at the same shapes
    with tprof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        out, wall = gen(rt, batch, seed=seed, h_cap=H_PROFILE)
    rows = _rows_run(out, H_PROFILE)
    ka = prof.key_averages()

    def dev_us(e):
        v = getattr(e, "self_device_time_total", None)
        return float(v if v is not None else getattr(e, "self_cuda_time_total", 0.0))

    kern = [e for e in ka if "cuda" in str(getattr(e, "device_type", "")).lower() and dev_us(e) > 0]
    by_cls: dict[str, float] = {}
    n_kern = 0
    for e in kern:
        by_cls[_kclass(e.key)] = by_cls.get(_kclass(e.key), 0.0) + dev_us(e)
        n_kern += int(e.count)
    busy_us = sum(by_cls.values())
    top_k = sorted(kern, key=dev_us, reverse=True)[:15]
    cpu = [e for e in ka if "cpu" in str(getattr(e, "device_type", "")).lower()]
    top_cpu = sorted(cpu, key=lambda e: float(e.self_cpu_time_total), reverse=True)[:15]
    return {"B": B, "rows": rows, "wall_s": round(wall, 4), "ms_per_row": round(1e3 * wall / rows, 3),
            "gpu_busy_frac": round(busy_us / (1e6 * wall), 4),
            "kernels_per_row": round(n_kern / rows, 1),
            "gpu_ms_per_row_by_class": {k: round(v / 1e3 / rows, 3) for k, v in sorted(by_cls.items())},
            "top_kernels": [{"name": e.key[:120], "count": int(e.count), "ms": round(dev_us(e) / 1e3, 2)}
                            for e in top_k],
            "top_cpu_ops": [{"name": e.key[:80], "count": int(e.count),
                             "self_cpu_ms": round(float(e.self_cpu_time_total) / 1e3, 2)} for e in top_cpu]}


def run_sweep(model_dir: Path, data_dir: Path, play: int = 0, smoke: bool = False) -> dict:
    """`smoke`: tiny shapes, to check the whole path end to end before the real run."""
    rt, env = load(model_dir, data_dir)
    rep = {"env": env, "play": play, "smoke": smoke}
    t = time.time()
    rep["sweep"] = batch_sweep(rt, play, Bs=(1, 8) if smoke else (1, 8, 64, 128, 256, 384))
    rep["passes"] = pass_bench(rt, play, Bs=(1, 64) if smoke else (1, 64, 256, 1024),
                               ns=(8,) if smoke else (8, 64, 128))
    rep["profile"] = [profile(rt, play, B) for B in ((8,) if smoke else (1, 256))]
    rep["wall_s"] = round(time.time() - t, 1)
    return rep


# ---------------------------------------------------------------------------------------- lengths
def run_lengths(model_dir: Path, data_dir: Path, play_ids: list[int], n: int = 1000, B: int = 250) -> dict:
    """n rollouts from the snap per play (batches of B, distinct seeds). Raw lengths are returned;
    the summary is computed locally (`stats.py`, torch-free)."""
    rt, env = load(model_dir, data_dir)
    gen(rt, make_batch(rt, play_ids[0], 8), seed=0, h_cap=10)
    plays = []
    for i in play_ids:
        p = rt.play("val", i)
        T, term, nonterm, walls, rows = [], [], [], [], []
        for k in range(int(np.ceil(n / B))):
            b = min(B, n - k * B)
            out, wall = gen(rt, make_batch(rt, i, b), seed=100_000 * int(i) + k)
            T += out["T_hat"].astype(int).tolist()
            term += out["term"].astype(int).tolist()
            nonterm += out["nonterm"].astype(int).tolist()
            walls.append(round(wall, 3))
            rows.append(_rows_run(out, rt.h_cap))
        plays.append({"i": int(i), "T_true": int(p["T"]), "term_true": int(p["term"]),
                      "T_hat": T, "term": term, "nonterm": nonterm, "batch_wall_s": walls,
                      "batch_rows": rows, "wall_n_s": round(sum(walls), 2)})
    return {"env": env, "B": B, "n": n, "plays": plays}
