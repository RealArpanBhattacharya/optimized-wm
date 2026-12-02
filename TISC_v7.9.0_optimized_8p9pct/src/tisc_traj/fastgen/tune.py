"""STAGE 4a TUNING (GPU, Modal): what makes the B-1000 row cheaper, measured, before validating it.

  decode     `kernels.decode_attention` over BLOCK_T x num_warps at the real shapes (M = 1,000 x 26
             sequences, H 5, D 64, a T_cap-131 pool view, n = 10 / 30 / 60) -> us per call and TB/s.
  engine     graph replay ms of the B-1000 bucket (cache row 30) and of the B-4 floor for engine
             variants: default compile; + TF32 input MLPs; + compile mode max-autotune-no-cudagraphs;
             each with the best decode config. Compile time reported (container cold start).
"""
from __future__ import annotations

import time
from pathlib import Path


def decode_grid(dev) -> list[dict]:
    import torch
    from fastgen.kernels import decode_attention
    M, H, D, T = 26000, 5, 64, 131
    pool = torch.randn(2, M * H * T * D, device=dev, dtype=torch.bfloat16)
    K, V = pool[0].view(M, H, T, D), pool[1].view(M, H, T, D)
    q = torch.randn(M, H, D, device=dev, dtype=torch.bfloat16)
    res = []
    for n in (10, 30, 60):
        nt = torch.tensor([n], device=dev)
        for bt in (16, 32, 64):
            for nw in (1, 2, 4, 8):
                try:
                    for _ in range(3):
                        decode_attention(q, K, V, nt, bt, nw)
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(20):
                        decode_attention(q, K, V, nt, bt, nw)
                    e1.record()
                    torch.cuda.synchronize()
                    us = 1e3 * e0.elapsed_time(e1) / 20
                    gb = 2 * M * H * (n + 1) * D * 2 / 1e9
                    res.append({"n": n, "block_t": bt, "num_warps": nw, "us": round(us, 1), "TBps": round(gb / us * 1e3 / 1e3, 3)})
                except Exception as e:
                    res.append({"n": n, "block_t": bt, "num_warps": nw, "error": str(e)[:200]})
    return res


def _replay_ms(ge, key, n_iter=20) -> float:
    import torch
    g = ge.graphs[key][0]
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_iter):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return round(e0.elapsed_time(e1) / n_iter, 3)


def engine_variant(rt, play: int, **kw) -> dict:
    import torch
    from fastgen import graphs as GR
    from fastgen import parity as PY
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    ge = GR.GraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=1024, **kw)
    ge.bucket(1000, 0, False)
    ge.bucket(4, 1, False)
    ge.bucket(512, 1, False)
    warm = time.time() - t0
    batch = PY.query(rt, [play], 1000)[0]
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    o = ge.generate(batch, seed=3)                     # captures the remaining buckets lazily
    torch.cuda.synchronize()
    first = time.perf_counter() - t1
    walls = []
    for seed in (4, 5, 6):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        ge.generate(batch, seed=seed)
        torch.cuda.synchronize()
        walls.append(round(time.perf_counter() - t1, 4))
    ge.s_n.fill_(30)
    ge.s_r.fill_(25)
    out = {"kw": {k: str(v) for k, v in kw.items()}, "compile_capture_s": round(warm, 1),
           "first_query_s": round(first, 3), "query_s": walls,
           "b1000_ms": _replay_ms(ge, (1000, 0, False)), "b512_ms": _replay_ms(ge, (512, 1, False)),
           "b4_ms": _replay_ms(ge, (4, 1, False))}
    import gc
    del o
    torch._dynamo.reset()            # the compiled bound method holds `ge` (and its 68 GB of pools)
    del ge
    gc.collect()
    torch.cuda.empty_cache()
    out["mem_after_free_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    return out


def run(model_dir: Path, data_dir: Path, play: int = 49) -> dict:
    from fastgen import bench_baseline as BB
    from fastgen import kernels as KE
    rt, env = BB.load(model_dir, data_dir)
    rep = {"env": env, "decode": decode_grid(rt.dev)}
    ok = [r for r in rep["decode"] if "us" in r and r["n"] == 30]
    best = min(ok, key=lambda r: r["us"])
    KE.CONFIG.update(block_t=best["block_t"], num_warps=best["num_warps"])
    rep["decode_best_n30"] = best
    rep["engine"] = [engine_variant(rt, play),
                     engine_variant(rt, play, tf32=True),
                     engine_variant(rt, play, tf32=True, compile_mode="max-autotune-no-cudagraphs")]
    return rep


def _kernels(ge, b: int, top: int = 25) -> dict:
    """Kernel breakdown of ONE eager `_row` (same kernels as the graph) for the (b, pool, unforced) bucket."""
    import torch
    from torch.profiler import ProfilerActivity, profile as tprof
    key = next(k for k in ge.graphs if k[0] == b and not k[2])
    g, st, cache, T = ge.graphs[key]
    with torch.no_grad():
        ge._row(st, cache, b, False)
        torch.cuda.synchronize()
        with tprof(activities=[ProfilerActivity.CUDA]) as prof:
            ge._row(st, cache, b, False)
            torch.cuda.synchronize()

    def us(e):
        v = getattr(e, "self_device_time_total", None)
        return float(v if v is not None else getattr(e, "self_cuda_time_total", 0.0))
    ks = sorted([e for e in prof.key_averages() if us(e) > 0], key=us, reverse=True)
    return {"b": b, "gpu_ms": round(sum(us(e) for e in ks) / 1e3, 3), "n_kernels": int(sum(e.count for e in ks)),
            "top": [{"name": e.key[:110], "count": int(e.count), "us": round(us(e), 1)} for e in ks[:top]]}


def profile_shard(model_dir: Path, data_dir: Path, b0: int = 250, n_plays: int = 20) -> dict:
    """Where ONE GPU's time goes in a 4-GPU 1,000-future query (a b0-sample shard)."""
    import numpy as np
    import torch
    from fastgen import bench_baseline as BB
    from fastgen import graphs as GR
    from fastgen import parity as PY
    rt, env = BB.load(model_dir, data_dir)
    p = 1
    while p < b0:
        p *= 2
    ge = GR.GraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=b0, tf32=True, pool_rows=(p * 128, max(4, p // 2) * 245))
    warm = ge.warmup(b0)
    rep = {"env": env, "b0": b0, "warmup_s": round(warm, 1), "replay_ms": {}}
    ids = sorted(int(i) for i in np.random.default_rng(0).choice(3009, n_plays, replace=False))
    queries = []
    for i in ids:
        batch = PY.query(rt, [i], b0)[0]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = ge.generate(batch, seed=11 + i)
        torch.cuda.synchronize()
        queries.append({"i": i, "gpu_s": round(time.perf_counter() - t0, 4), "rows": int(o["T_hat"].max()),
                        "buckets": o["buckets"]})
    rep["queries"] = queries
    for n in (10, 30, 60):
        ge.s_n.fill_(n)
        ge.s_r.fill_(max(0, n - 5))
        rep["replay_ms"][f"n{n}"] = {f"b{k[0]}_p{k[1]}": _replay_ms(ge, k, 10) for k in sorted(ge.graphs, key=lambda k: -k[0])
                                     if not k[2]}
    ge.s_n.fill_(30)
    ge.s_r.fill_(25)
    rep["kernels"] = [_kernels(ge, b0), _kernels(ge, 4)]
    # attribute each query's rows to buckets (rows spent in each bucket x its replay cost at n~30)
    rm = rep["replay_ms"]["n30"]
    att = []
    for q in queries:
        seg = q["buckets"] + [(q["rows"], None)]
        parts = {}
        for (r0, b), (r1, _) in zip(seg[:-1], seg[1:]):
            ms = next(v for k, v in rm.items() if k.startswith(f"b{b}_"))
            parts[b] = parts.get(b, 0.0) + (r1 - r0) * ms
        att.append({"i": q["i"], "gpu_s": q["gpu_s"], "est_s": round(sum(parts.values()) / 1e3, 4),
                    "by_bucket_s": {str(k): round(v / 1e3, 4) for k, v in parts.items()},
                    "rows_by_bucket": {str(b): (r1 - r0) for (r0, b), (r1, _) in zip(seg[:-1], seg[1:])}})
    rep["attribution"] = att
    return rep


def fused_check(model_dir: Path, data_dir: Path, b0: int = 250, n_plays: int = 20) -> dict:
    """Stage 5: (1) each fused kernel vs the reference ops (random data, M = 26 x b0);
    (2) fused vs stage-4 engine on row 0 of the same query (probabilities, token agreement);
    (3) replay ms per bucket + per-query GPU time on a b0 shard (one GPU of a 4-GPU query)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from fastgen import bench_baseline as BB
    from fastgen import fused as FU
    from fastgen import graphs as GR
    from fastgen import fused_engine as FG
    from fastgen import parity as PY
    rt, env = BB.load(model_dir, data_dir)
    torch.backends.cuda.matmul.allow_tf32 = True
    p2 = 1
    while p2 < b0:
        p2 *= 2
    pools = (p2 * 128, max(4, p2 // 2) * 245)
    rep = {"env": env, "b0": b0}
    # ---- (1) kernels
    ge_ref = GR.GraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=b0, tf32=True, pool_rows=pools)
    fe = ge_ref.fe
    w_t = next(w for w in fe.W if w["time"])
    w_s = next(w for w in fe.W[:fe.ls] if not w["time"])
    M = 26 * b0
    g = torch.Generator(device=rt.dev).manual_seed(0)
    x = torch.randn(M, fe.d, device=rt.dev, generator=g)
    kr = {}
    with torch.no_grad():
        gu_i = torch.stack([w_t["gu"][:fe.d_ff], w_t["gu"][fe.d_ff:]], 1).reshape(2 * fe.d_ff, fe.d).contiguous()
        h = fe._rms(x, w_t["n2"], w_t["e2"]).to(torch.bfloat16)
        gg, uu = (h.float() @ w_t["gu"].float().t()).split(fe.d_ff, -1)
        ref = F.silu(gg) * uu
        got = FU.norm_gemm(x, w_t["n2"], float(w_t["e2"]), gu_i, swiglu=True).float()
        kr["swiglu_rel"] = float((got - ref).norm() / ref.norm())
        a = torch.randn(M, fe.d_ff, device=rt.dev, generator=g).to(torch.bfloat16)
        ref = x + a.float() @ w_t["down"].float().t()
        kr["gemm_add_rel"] = float((FU.gemm_add(a, w_t["down"], x) - ref).norm() / ref.norm())
        T = 64
        Kc = torch.zeros(M, fe.H, T, fe.dh, device=rt.dev, dtype=torch.bfloat16)
        Vc = torch.zeros_like(Kc)
        n = torch.tensor([37], device=rt.dev)
        q, _, _ = FU.qkv(x, w_t["n1"], float(w_t["e1"]), w_t["qkv"], w_t["qn"], w_t["kn"], float(w_t["eq"]), fe.H,
                         fe.cos, fe.sin, n, Kc, Vc)
        qr, krr, vr = fe._qkv(w_t, x)
        qr, krr = fe._rope(qr, 37), fe._rope(krr, 37)
        kr["qkv_time_q_rel"] = float((q.float() - qr.float()).norm() / qr.float().norm())
        kr["qkv_time_k_rel"] = float((Kc[:, :, 37].float() - krr.float()).norm() / krr.float().norm())
        kr["qkv_time_v_rel"] = float((Vc[:, :, 37].float() - vr.float()).norm() / vr.float().norm())
        kr["qkv_time_other_rows_zero"] = bool((Kc[:, :, :37] == 0).all() and (Kc[:, :, 38:] == 0).all())
        q, k, v = FU.qkv(x, w_s["n1"], float(w_s["e1"]), w_s["qkv"], w_s["qn"], w_s["kn"], float(w_s["eq"]), fe.H)
        mask = (fe.grid_mask.reshape(26, 26) if fe.grid_mask is not None else torch.ones(26, 26, dtype=torch.bool, device=rt.dev)).contiguous()
        o = FU.space_attn(q, k, v, mask, 26)
        t = lambda z: z.view(b0, 26, fe.H, fe.dh).transpose(1, 2)  # noqa: E731
        orf = F.scaled_dot_product_attention(t(q), t(k), t(v), attn_mask=mask.view(1, 1, 26, 26)).transpose(1, 2).reshape(M, fe.H, fe.dh)
        kr["space_attn_rel"] = float((o.float() - orf.float()).norm() / orf.float().norm())
        mlast = fe.last_mask.reshape(26, 26).contiguous()
        o2 = FU.space_attn(q, k, v, mlast, 26)
        orf2 = F.scaled_dot_product_attention(t(q), t(k), t(v), attn_mask=mlast.view(1, 1, 26, 26)).transpose(1, 2).reshape(M, fe.H, fe.dh)
        kr["space_attn_last_rel"] = float((o2.float() - orf2.float()).norm() / orf2.float().norm())
    kr["ok"] = all(v < 2e-2 for k, v in kr.items() if k.endswith("_rel")) and kr["qkv_time_other_rows_zero"]
    rep["kernels"] = kr
    try:
        _fused_engine_part(rep, rt, ge_ref, pools, b0, n_plays)
    except Exception:
        import traceback
        rep["engine_error"] = traceback.format_exc()[-3000:]
    return rep


def _fused_engine_part(rep, rt, ge_ref, pools, b0, n_plays):
    import numpy as np
    import torch
    from fastgen import fused_engine as FG
    from fastgen import parity as PY
    # ---- (2) engines on the same queries
    t0 = time.time()
    ge = FG.FusedGraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=b0, tf32=True, pool_rows=pools)
    rep["fused_warmup_s"] = round(ge.warmup(b0), 1)
    ge_ref.warmup(b0)
    rep["warm_total_s"] = round(time.time() - t0, 1)
    agree = []
    for i in (0, 49, 122):
        batch = PY.query(rt, [i], b0)[0]
        a = ge_ref.generate(batch, seed=5, to_numpy=True)
        b = ge.generate(batch, seed=5, to_numpy=True)
        agree.append({"i": i, "tp0_maxabs": float(np.abs(a["term_prob"][:, 0] - b["term_prob"][:, 0]).max()),
                      "ep0_maxabs": float(np.abs(a["event_prob"][:, 0] - b["event_prob"][:, 0]).max()),
                      "tok0_agree": float((a["tokens"][:, 0] == b["tokens"][:, 0]).mean()),
                      "T_mean": [float(a["T_hat"].mean()), float(b["T_hat"].mean())]})
    rep["agree_row0"] = agree
    # ---- (3) speed
    ids = sorted(int(i) for i in np.random.default_rng(0).choice(3009, n_plays, replace=False))
    for name, eng in (("ref", ge_ref), ("fused", ge)):
        gs = []
        for i in ids:
            batch = PY.query(rt, [i], b0)[0]
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            eng.generate(batch, seed=11 + i)
            torch.cuda.synchronize()
            gs.append(time.perf_counter() - t1)
        eng.s_n.fill_(30)
        eng.s_r.fill_(25)
        rep[f"{name}_shard_s"] = {"mean": float(np.mean(gs)), "p90": float(np.percentile(gs, 90)), "max": float(np.max(gs))}
        rep[f"{name}_replay_ms_n30"] = {f"b{k[0]}": _replay_ms(eng, k, 10) for k in sorted(eng.graphs, key=lambda k: -k[0])
                                        if not k[2] and k[1] == (0 if k[0] == b0 else 1)}
    rep["fused_kernels_b0"] = _kernels(ge, b0, top=12)
    rep["fused_kernels_b4"] = _kernels(ge, 4, top=12)
    return rep



def tune_dump(model_dir: Path, data_dir: Path, layouts=(250, 1000)) -> dict:
    """Autotune the fused kernels at every bucket size of the given per-GPU layouts (250 = one GPU of a
    4-GPU query, 1,000 = the 1-GPU regular mode) and return the winners (`fused.dump_configs`)."""
    import gc
    import torch
    from fastgen import bench_baseline as BB
    from fastgen import fused as FU
    from fastgen import fused_engine as FG
    FU.MODE["autotune"] = True
    rt, env = BB.load(model_dir, data_dir)
    rep = {"env": env, "warmup_s": {}}
    for b0 in layouts:
        p = 1
        while p < b0:
            p *= 2
        ge = FG.FusedGraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=b0, tf32=True,
                                 pool_rows=(p * 128, max(4, p // 2) * 245))
        t0 = time.time()
        ge.warmup(b0)
        ge.warmup(b0, forced=True)
        rep["warmup_s"][str(b0)] = round(time.time() - t0, 1)
        torch._dynamo.reset()
        del ge
        gc.collect()
        torch.cuda.empty_cache()
    rep["configs"] = FU.dump_configs()
    return rep


def tf_heads(model_dir: Path, data_dir: Path, max_plays: int | None = None, *,
             engine_options: dict | None = None, require_h100: bool = False) -> dict:
    """TEACHER-FORCED heads of the FUSED graph engine vs the fp32 exact engine on val: every play replayed
    through its whole true history (rows < T teacher-forced inside the graph) -> per-row ending
    distribution (unmasked) and event distribution (legality-masked, as generation samples it).
    Mean KL(exact || fused) per head + the mean hazard (model line: 0.019011592)."""
    import numpy as np
    import torch
    from fastgen import bench_baseline as BB
    from fastgen import engine as EN
    from fastgen import fast as FA
    from fastgen import fused_engine as FG
    from fastgen import validate as VA
    from sim._vendor import data as DA
    from sim._vendor import vocab as V
    if require_h100 and torch.cuda.get_device_name(0) != "NVIDIA H100 80GB HBM3":
        raise RuntimeError("paired validation requires NVIDIA H100 80GB HBM3")
    rt, env = BB.load(model_dir, data_dir)
    eng, fe = EN.Engine(rt.model, rt.cb), FA.FastEngine(rt.model, rt.cb)
    B_MAX = 128
    ge = FG.FusedGraphEngine(rt.model, rt.cb, h_cap=rt.h_cap, B_max=B_MAX, tf32=True,
                             pool_rows=(B_MAX * 128, 64 * 245), **(engine_options or {}))
    ds = rt.ds["val"]
    Ts = np.asarray(ds.T)
    idx = np.arange(len(ds)) if max_plays is None else np.arange(max_plays)
    legal = torch.as_tensor(V.legal_events(), device=eng.dev, dtype=torch.bool)
    acc = {"kl_terminal": [0.0, 0], "kl_event": [0.0, 0]}
    haz = {"exact": [0.0, 0], "fused": [0.0, 0]}
    t0 = time.time()
    for T in sorted(set(Ts[idx].tolist())):
        ids = idx[Ts[idx] == T]
        if T + 1 >= rt.h_cap:
            continue
        for c in range(0, len(ids), B_MAX):
            chunk = ids[c:c + B_MAX]
            batch = DA.collate([ds[int(i)] for i in chunk], n_emit=23)
            pls = [rt.play("val", int(i)) for i in chunk]
            hist = {k: torch.as_tensor(np.stack([p[k][:T + (1 if k in ("pos", "phase") else 0)] for p in pls]))
                    for k in ("tokens", "ok", "pos", "event", "phase")}
            with torch.no_grad():
                a = VA._tf_scores("exact", eng, fe, batch, hist, T)
            o = ge.generate(batch, seed=0, hist=hist, to_numpy=False, stop_after=T)
            lt_f = torch.log(o["term_prob"][:, :T].clamp_min(1e-30))
            ph = hist["phase"][:, :T].to(eng.dev).long()
            le_e = a["event"].masked_fill(~legal[ph], float("-inf"))
            le_e = torch.log_softmax(le_e, -1)
            lf_e = torch.log(o["event_prob"][:, :T].clamp_min(1e-30))
            for k, pa, pb in (("kl_terminal", a["terminal"], lt_f), ("kl_event", le_e, lf_e)):
                fin = torch.isfinite(pa)
                kl = (pa.exp() * torch.where(fin, pa - pb, torch.zeros_like(pa))).sum(-1)
                acc[k][0] += float(kl.sum())
                acc[k][1] += kl.numel()
            for w, lp in (("exact", a["terminal"]), ("fused", lt_f)):
                hz = 1.0 - lp[..., V.CONTINUE].exp()
                haz[w][0] += float(hz.sum())
                haz[w][1] += hz.numel()
    mh = {w: v[0] / max(v[1], 1) for w, v in haz.items()}
    REF = 0.019011592492461205
    res = {"env": env, "n_plays": int(len(idx)), "wall_s": round(time.time() - t0, 1),
           "kl": {k: v[0] / max(v[1], 1) for k, v in acc.items()}, "mean_hazard": mh,
           "exact_vs_ref_rel": abs(mh["exact"] - REF) / REF, "fused_vs_exact_rel": abs(mh["fused"] - mh["exact"]) / mh["exact"]}
    res["pass"] = bool(all(v <= 0.005 for v in res["kl"].values()) and res["fused_vs_exact_rel"] <= 0.005)
    return res
