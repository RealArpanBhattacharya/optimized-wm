# VENDORED from src/tisc_traj/fastgen/fused.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""STAGE 5: FUSED TRITON BLOCK KERNELS (GPU only; imported lazily).

Stage-5 profile (one GPU's 250-sample shard of a 4-GPU query): a B-250 row = 3.75 ms over 322 kernels,
~1.5 ms of it elementwise glue around the GEMMs (casts, RMSNorms, QK-norm, RoPE, SiLU*mul, KV writes);
a B-4 row = 0.88 ms over 310 kernels (pure kernel count). Every transformer block here becomes FIVE
kernels:

  time block   qkv(norm + GEMM + QK-norm + RoPE + KV write) -> decode attention -> o-proj + residual
               -> norm + gate/up GEMM + SiLU*mul -> down + residual
  space block  qkv(norm + GEMM + QK-norm) -> 26x26 masked attention per (sample, head) -> o-proj
               + residual -> norm + gate/up + SiLU*mul -> down + residual

Numerics = the stage-2 engine's (bf16 GEMM operands, fp32 accumulation, fp32 residual stream, fp32
norms) except that GEMM outputs feeding a norm / SiLU / residual are consumed in fp32 instead of being
rounded to bf16 first -- slightly MORE precise; validated statistically like every stage.

Each kernel is registered as a torch custom op (`fastgen::*`) so `torch.compile` treats it as opaque.
"""
from __future__ import annotations

_K = {}
_OPS = False


def _cfgs(bns=(32, 64, 128), fixed_bn: bool = False):
    import triton
    out = []
    for bm in (16, 32, 64, 128):
        for bn in ((None,) if fixed_bn else bns):
            for bk in (32, 64):
                for nw in ((2, 4) if bm <= 32 else (4, 8)):
                    for ns in (2, 3):
                        kw = {"BM": bm, "BK": bk} if fixed_bn else {"BM": bm, "BN": bn, "BK": bk}
                        out.append(triton.Config(kw, num_warps=nw, num_stages=ns))
    return out


PINNED_PATH = __import__("pathlib").Path(__file__).with_name("fused_configs.json")
MODE = {"autotune": None}          # None = pinned if fused_configs.json exists, else autotune


def _use_autotune() -> bool:
    if MODE["autotune"] is not None:
        return bool(MODE["autotune"])
    return not PINNED_PATH.exists()


def _build():
    import triton
    import triton.language as tl
    AUTO = _use_autotune()
    TUNE = {"norm_gemm": _cfgs((32, 64, 128)), "gemm_add": _cfgs((32, 64)), "qkv": _cfgs(fixed_bn=True)}

    def tuned(name, keys):
        return (lambda f: triton.autotune(configs=TUNE[name], key=keys)(f)) if AUTO else (lambda f: f)

    @triton.jit
    def _dot_tile(X, W, WN, r, rm, rn, mm, mn, sxm, k0, acc,
                  K: tl.constexpr, BK: tl.constexpr, PRENORM: tl.constexpr):
        rk = k0 + tl.arange(0, BK)
        mk = rk < K
        a = tl.load(X + rm[:, None] * sxm + rk[None, :], mask=mm[:, None] & mk[None, :], other=0.0)
        if not PRENORM:
            wn = tl.load(WN + rk, mask=mk, other=0.0)
            a = (a * r[:, None] * wn[None, :]).to(tl.bfloat16)
        w = tl.load(W + rn[None, :] * K + rk[:, None], mask=mk[:, None] & mn[None, :], other=0.0)
        return tl.dot(a, w, acc)

    @triton.jit
    def _project(X, W, WN, r, rm, rn, mm, mn, sxm,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 PRENORM: tl.constexpr, PIPELINE: tl.constexpr):
        acc = tl.zeros([BM, BN], tl.float32)
        if PIPELINE:
            for k0 in tl.range(0, K, BK, num_stages=3):
                acc = _dot_tile(X, W, WN, r, rm, rn, mm, mn, sxm, k0, acc, K, BK, PRENORM)
        else:
            for k0 in tl.static_range(0, K, BK):
                acc = _dot_tile(X, W, WN, r, rm, rn, mm, mn, sxm, k0, acc, K, BK, PRENORM)
        return acc

    @tuned("norm_gemm", ["M", "N", "K", "SWIGLU"])
    @triton.jit
    def norm_gemm(X, WN, W, Y, M, eps, sxm, sym,
                  K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  SWIGLU: tl.constexpr, PRENORM: tl.constexpr, PIPELINE: tl.constexpr):
        """Y = (rmsnorm(X) * WN).bf16 @ W^T. X fp32 [M, K], W bf16 [N, K].
        SWIGLU: W rows interleaved (2j = gate j, 2j+1 = up j) -> Y [M, N/2] = silu(gate) * up."""
        pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        mm = rm < M
        if PRENORM:
            r = tl.full([BM], 1.0, tl.float32)
        else:
            ss = tl.zeros([BM], tl.float32)
            for k0 in tl.static_range(0, K, BK):
                rk = k0 + tl.arange(0, BK)
                x = tl.load(X + rm[:, None] * sxm + rk[None, :], mask=mm[:, None] & (rk < K)[None, :], other=0.0)
                ss += tl.sum(x * x, 1)
            r = 1.0 / tl.sqrt(ss / K + eps)
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < N
        acc = _project(X, W, WN, r, rm, rn, mm, mn, sxm, K, BM, BN, BK, PRENORM, PIPELINE)
        if SWIGLU:
            g, u = tl.split(tl.reshape(acc, [BM, BN // 2, 2]))
            act = g * tl.sigmoid(g) * u
            rc = pn * (BN // 2) + tl.arange(0, BN // 2)
            tl.store(Y + rm[:, None] * sym + rc[None, :], act.to(tl.bfloat16), mask=mm[:, None] & (rc < N // 2)[None, :])
        else:
            tl.store(Y + rm[:, None] * sym + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & mn[None, :])

    @tuned("gemm_add", ["M", "N", "K"])
    @triton.jit
    def gemm_add(A, W, R, Y, M, sam, srm, sym,
                 K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 PIPELINE: tl.constexpr, GROUP_M: tl.constexpr):
        """Y = R + A @ W^T. The sum accumulates in FP32 and stores in Y's residual dtype."""
        if GROUP_M:
            pid = tl.program_id(0)
            tiles_m, tiles_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
            first_m = (pid // (GROUP_M * tiles_n)) * GROUP_M
            width = tl.minimum(tiles_m - first_m, GROUP_M)
            local = pid % (GROUP_M * tiles_n)
            pm, pn = first_m + local % width, local // width
        else:
            pm, pn = tl.program_id(0), tl.program_id(1)
        rm = pm * BM + tl.arange(0, BM)
        mm = rm < M
        rn = pn * BN + tl.arange(0, BN)
        mn = rn < N
        acc = _project(A, W, A, tl.full([BM], 1.0, tl.float32), rm, rn, mm, mn, sam,
                       K, BM, BN, BK, True, PIPELINE)
        mo = mm[:, None] & mn[None, :]
        res = tl.load(R + rm[:, None] * srm + rn[None, :], mask=mo, other=0.0)
        tl.store(Y + rm[:, None] * sym + rn[None, :], acc + res, mask=mo)

    @tuned("qkv", ["M", "ROPE"])
    @triton.jit
    def qkv(X, WN, W, QN, KN, COS, SIN, NPTR, Q, KO, VO, GID, M, eps, qk_eps, sxm,
            sqm, sqh, skm, skh, skt, svm, svh, svt,
            K: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
            ROPE: tl.constexpr, PRENORM: tl.constexpr,
            CACHE_SLOTS: tl.constexpr, CACHE_ROWS: tl.constexpr, PIPELINE: tl.constexpr):
        """One (row block, output head tile): which = q / k / v of head h. rmsnorm(X) @ W^T, then for q / k
        a per-head RMSNorm (QN / KN) and, if ROPE, the rotary embedding at row n (interleaved pairs);
        q -> Q [M, H, D]; k / v -> KO / VO at time index n (cache, ROPE) or [M, H, D] (space)."""
        pm, pt = tl.program_id(0), tl.program_id(1)
        which = pt // H
        h = pt % H
        rm = pm * BM + tl.arange(0, BM)
        mm = rm < M
        if PRENORM:
            r = tl.full([BM], 1.0, tl.float32)
        else:
            ss = tl.zeros([BM], tl.float32)
            for k0 in tl.static_range(0, K, BK):
                rk = k0 + tl.arange(0, BK)
                x = tl.load(X + rm[:, None] * sxm + rk[None, :], mask=mm[:, None] & (rk < K)[None, :], other=0.0)
                ss += tl.sum(x * x, 1)
            r = 1.0 / tl.sqrt(ss / K + eps)
        rd = tl.arange(0, D)
        rn = pt * D + rd
        acc = _project(X, W, WN, r, rm, rn, mm, tl.full([D], True, tl.int1), sxm,
                       K, BM, D, BK, PRENORM, PIPELINE)
        n = tl.load(NPTR)
        if which < 2:
            g = tl.where(which == 0, tl.load(QN + rd), tl.load(KN + rd))
            rq = 1.0 / tl.sqrt(tl.sum(acc * acc, 1) / D + qk_eps)
            acc = acc * rq[:, None] * g[None, :]
            if ROPE:
                rp = tl.arange(0, D // 2)
                c = tl.load(COS + n * (D // 2) + rp)
                s = tl.load(SIN + n * (D // 2) + rp)
                x1, x2 = tl.split(tl.reshape(acc, [BM, D // 2, 2]))
                y1 = x1 * c[None, :] - x2 * s[None, :]
                y2 = x1 * s[None, :] + x2 * c[None, :]
                acc = tl.reshape(tl.join(y1, y2), [BM, D])
        out = acc.to(tl.bfloat16)
        if CACHE_SLOTS:
            # One global ID per future, with N consecutive world-model slots.
            gid = tl.load(GID + rm // CACHE_SLOTS, mask=mm, other=-1)
            cache_m = gid * CACHE_SLOTS + rm % CACHE_SLOTS
            cache_mask = mm & (gid >= 0) & (cache_m < CACHE_ROWS)
        else:
            cache_m = rm
            cache_mask = mm
        if which == 0:
            tl.store(Q + rm[:, None] * sqm + h * sqh + rd[None, :], out, mask=mm[:, None])
        elif which == 1:
            if KO.dtype.element_ty == tl.float8e4nv:
                key = tl.clamp(out.to(tl.float32), -448., 448.).to(tl.float8e4nv)
            else:
                key = out
            tl.store(KO + cache_m[:, None] * skm + h * skh + n * skt + rd[None, :],
                     key, mask=cache_mask[:, None])
        else:
            if VO.dtype.element_ty == tl.float8e4nv:
                value = tl.clamp(out.to(tl.float32), -448., 448.).to(tl.float8e4nv)
            else:
                value = out
            tl.store(VO + cache_m[:, None] * svm + h * svh + n * svt + rd[None, :],
                     value, mask=cache_mask[:, None])

    @triton.jit
    def space_attn(Q, KK, VV, MASK, O, sqm, sqh, NS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                   NP: tl.constexpr):
        """Masked attention among the NS slots of ONE sample for ONE head. Q / KK / VV / O [B*NS, H, D]
        (same strides), MASK [NS, NS] bool (query, key). Padded to NP (pow2 >= NS)."""
        b, h = tl.program_id(0), tl.program_id(1)
        ri = tl.arange(0, NP)
        mi = ri < NS
        rd = tl.arange(0, D)
        base = (b * NS + ri)[:, None] * sqm + h * sqh + rd[None, :]
        q = tl.load(Q + base, mask=mi[:, None], other=0.0)
        k = tl.load(KK + base, mask=mi[:, None], other=0.0)
        v = tl.load(VV + base, mask=mi[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * (D ** -0.5)
        allow = tl.load(MASK + ri[:, None] * NS + ri[None, :], mask=mi[:, None] & mi[None, :], other=0)
        s = tl.where(allow != 0, s, float("-inf"))
        mx = tl.max(s, 1)
        p = tl.exp(s - mx[:, None])
        p = tl.where(allow != 0, p, 0.0)
        p = p / tl.sum(p, 1)[:, None]
        o = tl.dot(p.to(tl.bfloat16), v)
        tl.store(O + base, o.to(tl.bfloat16), mask=mi[:, None])

    return {"norm_gemm": norm_gemm, "gemm_add": gemm_add, "qkv": qkv, "space_attn": space_attn, "_auto": AUTO}


# Tile configs: AUTOTUNED per key at first call (tuning runs: `MODE["autotune"] = True`), or PINNED from
# `fused_configs.json` (production; written by `dump_configs` after a tuning run): exact key match, else
# the entry with the same non-M keys and the nearest M.
_PIN = {}
KEYS = {"norm_gemm": ("M", "N", "K", "SWIGLU"), "gemm_add": ("M", "N", "K"), "qkv": ("M", "ROPE")}
DEFAULT = {"BM": 64, "BN": 64, "BK": 32, "num_warps": 4, "num_stages": 3}

# H100 SXM measurements for the three tested v7.9.0 buckets at 26 tokens per future.
# Each tuple is (BM, BN, BK, num_warps, num_stages). The GEMM loop stays at three stages.
_TUNED_ROWS = (384 * 26, 768 * 26, 1000 * 26)
_TUNED_PIPELINE = {
    "norm_gemm": {(m, 1728, 320, 1): (128, 128, 64, 8, 2) for m in _TUNED_ROWS},
    "qkv": {(m, rope): (128, 64, 64, 4, 2 if rope else 3) for m in _TUNED_ROWS for rope in (0, 1)},
    "gemm_add": {
        (384 * 26, 320, 864): (128, 128, 64, 4, 2),
        (384 * 26, 320, 320): (128, 64, 32, 4, 2),
        (1000 * 26, 320, 864): (128, 128, 64, 4, 3),
        (1000 * 26, 320, 320): (64, 64, 64, 4, 3),
    },
}

# Second H100 sweep for the larger fine-compaction buckets and stable FP8 temporal QKV.
_EXTENDED_SMALL_ROWS = (512 * 26, 640 * 26)
_EXTENDED_LARGE_ROWS = (832 * 26, 896 * 26, 960 * 26)
_EXTENDED_PIPELINE = {
    "norm_gemm": {
        **{(m, 1728, 320, 1): (128, 128, 64, 8, 3) for m in _EXTENDED_SMALL_ROWS},
        **{(m, 1728, 320, 1): (128, 128, 64, 8, 2) for m in _EXTENDED_LARGE_ROWS},
    },
    "qkv": {
        **{(m, 0): (128, 64, 64, 4, 2) for m in _EXTENDED_SMALL_ROWS},
        **{(m, 0): (128, 64, 64, 4, 3) for m in _EXTENDED_LARGE_ROWS},
        **{(m, 1, "fp8"): (128, 64, 32, 4, 2)
           for m in _TUNED_ROWS + _EXTENDED_SMALL_ROWS + _EXTENDED_LARGE_ROWS},
    },
    "gemm_add": {
        **{(m, 320, 864): (64, 128, 64, 4, 2) for m in _EXTENDED_SMALL_ROWS},
        **{(m, 320, 864): (128, 128, 64, 4, 3) for m in _EXTENDED_LARGE_ROWS},
        **{(m, 320, 320): (64, 128, 64, 4, 3) for m in _EXTENDED_LARGE_ROWS},
        (512 * 26, 320, 320): (64, 64, 64, 4, 2),
        (640 * 26, 320, 320): (64, 128, 64, 4, 2),
    },
}


def _pinned(name: str, key: tuple) -> dict:
    import json
    if not _PIN:
        _PIN.update(json.loads(PINNED_PATH.read_text()))
    rows = _PIN.get(name, [])
    exact = [r for r in rows if tuple(r["key"]) == key]
    if exact:
        return exact[0]["config"]
    same = [r for r in rows if tuple(r["key"][1:]) == key[1:]]
    if same:
        return min(same, key=lambda r: abs(r["key"][0] - key[0]))["config"]
    return DEFAULT


def _launch(name: str, grid_fn, args: tuple, key: tuple, *, tuned: bool = False, extended_tiles: bool = False,
            tuned_key: tuple | None = None, **const):
    k = _k()[name]
    if _k()["_auto"]:
        k[grid_fn](*args, **const)
        return
    tile = None
    if tuned and const.get("PIPELINE"):
        pin_key = key if tuned_key is None else tuned_key
        if extended_tiles:
            tile = _EXTENDED_PIPELINE[name].get(pin_key)
        if tile is None:
            tile = _TUNED_PIPELINE[name].get(pin_key)
    c = (dict(zip(("BM", "BN", "BK", "num_warps", "num_stages"), tile, strict=True))
         if tile is not None else dict(_pinned(name, key)))
    nw, ns = c.pop("num_warps"), c.pop("num_stages")
    if name == "qkv":
        c.pop("BN", None)
    k[grid_fn(c)](*args, **const, **c, num_warps=nw, num_stages=ns)


def dump_configs() -> dict:
    """The autotuners' winners after a tuning run -> {kernel: [{"key": [...], "config": {...}}]}."""
    out = {}
    for name, keys in KEYS.items():
        k = _k()[name]
        rows = []
        for ck, cfg in getattr(k, "cache", {}).items():
            vals = [int(v) if isinstance(v, (bool, int)) else v for v in tuple(ck)[:len(keys)]]
            rows.append({"key": vals, "config": {**cfg.kwargs, "num_warps": cfg.num_warps, "num_stages": cfg.num_stages}})
        out[name] = sorted(rows, key=lambda r: r["key"])
    return out


def _k():
    if not _K:
        _K.update(_build())
    return _K


# ------------------------------------------------------------------ python launchers
def norm_gemm(x, wn, eps: float, W, swiglu: bool = False, *, prenorm: bool = False, pipeline: bool = False,
              tuned: bool = False, extended_tiles: bool = False):
    import torch
    M, K = x.shape
    N = W.shape[0]
    y = torch.empty(M, N // 2 if swiglu else N, device=x.device, dtype=torch.bfloat16)
    _launch("norm_gemm", lambda m: (triton_cdiv(M, m["BM"]), triton_cdiv(N, m["BN"])),
            (x, wn, W, y, M, eps, x.stride(0), y.stride(0)), (M, N, K, int(swiglu)),
            tuned=tuned and prenorm and x.dtype == W.dtype == torch.bfloat16, extended_tiles=extended_tiles,
            K=K, N=N, SWIGLU=swiglu, PRENORM=prenorm, PIPELINE=pipeline)
    return y


def gemm_add(a, W, r, out=None, *, pipeline: bool = False, tuned: bool = False, grouped: bool = False,
             extended_tiles: bool = False):
    import torch
    M, K = a.shape
    N = W.shape[0]
    out = torch.empty(M, N, device=a.device, dtype=r.dtype) if out is None else out
    tuned = tuned and a.dtype == W.dtype == torch.bfloat16 and r.dtype == out.dtype == torch.float32
    key = (M, N, K)
    # Extended tiles were measured with the original (M, N) grid.
    extended_grid = extended_tiles and key in _EXTENDED_PIPELINE["gemm_add"]
    group_m = 0
    if grouped and not extended_grid and tuned and pipeline and M >= 384 * 26 and N == 320 and K in (320, 864):
        group_m = 8 if K == 320 and M >= 768 * 26 else 1

    def grid(meta):
        tiles_m = triton_cdiv(M, meta["BM"])
        tiles_n = triton_cdiv(N, meta["BN"])
        return (tiles_m * tiles_n,) if group_m else (tiles_m, tiles_n)

    _launch("gemm_add", grid,
            (a, W, r, out, M, a.stride(0), r.stride(0), out.stride(0)), key,
            tuned=tuned, extended_tiles=extended_tiles, K=K, N=N, PIPELINE=pipeline, GROUP_M=group_m)
    return out


def qkv(x, wn, eps, W, qn, kn, qk_eps, H: int, cos=None, sin=None, n_ptr=None, Kc=None, Vc=None, *,
        prenorm: bool = False, gid=None, cache_slots: int = 0, pipeline: bool = False, tuned: bool = False,
        wider: bool = False, extended_tiles: bool = False):
    """-> q [M, H, D]; and k, v either written into the time cache at row n (Kc / Vc [M, H, T, D], ROPE)
    or returned [M, H, D] (space)."""
    import torch
    M, K = x.shape
    D = W.shape[0] // (3 * H)
    if (wider and tuned and prenorm and pipeline and M >= 384 * 26 and (K, H, D) == (320, 5, 64)
            and x.dtype == W.dtype == torch.bfloat16 and x.is_contiguous() and W.is_contiguous()
            and (Kc is None or Kc.dtype == torch.float8_e4m3fn)):
        from .wide_qkv import qkv as wide_qkv
        return wide_qkv(x, W, qn, kn, qk_eps, cos, sin, n_ptr, Kc, Vc, gid, cache_slots)
    q = torch.empty(M, H, D, device=x.device, dtype=torch.bfloat16)
    rope = Kc is not None
    if rope:
        ko, vo = Kc, Vc
        skm, skh, skt = Kc.stride(0), Kc.stride(1), Kc.stride(2)
        svm, svh, svt = Vc.stride(0), Vc.stride(1), Vc.stride(2)
    else:
        ko = torch.empty_like(q)
        vo = torch.empty_like(q)
        skm, skh, skt = ko.stride(0), ko.stride(1), 0
        svm, svh, svt = vo.stride(0), vo.stride(1), 0
        n_ptr = torch.zeros(1, dtype=torch.long, device=x.device) if n_ptr is None else n_ptr
        cos = sin = q                                   # unused (ROPE False)
    if gid is None:
        gid, cache_slots, cache_rows = n_ptr, 0, 0
    else:
        assert rope and cache_slots > 0 and M == gid.numel() * cache_slots and Kc.shape == Vc.shape
        cache_rows = Kc.shape[0]
    tuned_key = None
    if tuned and rope:
        stable_layout = cache_slots == 26 and Kc.shape[2] == 245
        fp8_pin = extended_tiles and Kc.dtype == Vc.dtype == torch.float8_e4m3fn
        tuned = stable_layout and (Kc.dtype == Vc.dtype == torch.bfloat16 or fp8_pin)
        if fp8_pin:
            tuned_key = (M, 1, "fp8")
    _launch("qkv", lambda m: (triton_cdiv(M, m["BM"]), 3 * H),
            (x, wn, W, qn, kn, cos, sin, n_ptr, q, ko, vo, gid, M, eps, qk_eps, x.stride(0),
             q.stride(0), q.stride(1), skm, skh, skt, svm, svh, svt), (M, int(rope)),
            tuned=tuned and prenorm and (K, H, D) == (320, 5, 64) and x.dtype == W.dtype == torch.bfloat16,
            extended_tiles=extended_tiles, tuned_key=tuned_key,
            K=K, H=H, D=D, ROPE=rope, PRENORM=prenorm, CACHE_SLOTS=cache_slots, CACHE_ROWS=cache_rows,
            PIPELINE=pipeline)
    return (q, None, None) if rope else (q, ko, vo)


def space_attn(q, k, v, mask, ns: int):
    import torch
    M, H, D = q.shape
    o = torch.empty_like(q)
    NP = 1
    while NP < max(ns, 16):
        NP *= 2
    _k()["space_attn"][(M // ns, H)](q, k, v, mask, o, q.stride(0), q.stride(1), NS=ns, H=H, D=D, NP=NP, num_warps=4)
    return o


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# ------------------------------------------------------------------ custom ops (opaque to torch.compile)
def register_ops():
    global _OPS
    if _OPS:
        return
    import torch
    lib = "fastgen"

    @torch.library.custom_op(f"{lib}::f_norm_gemm", mutates_args=(),
                             schema="(Tensor x, Tensor wn, float eps, Tensor W, bool swiglu, "
                                    "bool prenorm=False, bool pipeline=False, bool tuned=False, "
                                    "bool extended_tiles=False) -> Tensor")
    def _ng(x, wn, eps, W, swiglu, prenorm=False, pipeline=False, tuned=False, extended_tiles=False):
        return norm_gemm(x, wn, eps, W, swiglu, prenorm=prenorm, pipeline=pipeline, tuned=tuned,
                         extended_tiles=extended_tiles)

    @_ng.register_fake
    def _(x, wn, eps, W, swiglu, prenorm=False, pipeline=False, tuned=False, extended_tiles=False):
        return x.new_empty(x.shape[0], W.shape[0] // 2 if swiglu else W.shape[0], dtype=torch.bfloat16)

    @torch.library.custom_op(f"{lib}::f_gemm_add", mutates_args=(),
                             schema="(Tensor a, Tensor W, Tensor r, bool pipeline=False, bool tuned=False, "
                                    "bool grouped=False, bool extended_tiles=False) -> Tensor")
    def _ga(a, W, r, pipeline=False, tuned=False, grouped=False, extended_tiles=False):
        return gemm_add(a, W, r, pipeline=pipeline, tuned=tuned, grouped=grouped, extended_tiles=extended_tiles)

    @_ga.register_fake
    def _(a, W, r, pipeline=False, tuned=False, grouped=False, extended_tiles=False):
        return r.new_empty(a.shape[0], W.shape[0])

    @torch.library.custom_op(f"{lib}::f_qkv_time", mutates_args=("Kc", "Vc"),
                             schema="(Tensor x, Tensor wn, float eps, Tensor W, Tensor qn, Tensor kn, float qk_eps, "
                                    "int H, Tensor cos, Tensor sin, Tensor n, Tensor(a!) Kc, Tensor(b!) Vc, "
                                    "bool prenorm=False, Tensor? gid=None, int cache_slots=0, "
                                    "bool pipeline=False, bool tuned=False, bool wider=False, "
                                    "bool extended_tiles=False) -> Tensor")
    def _qt(x, wn, eps, W, qn, kn, qk_eps, H, cos, sin, n, Kc, Vc, prenorm=False, gid=None, cache_slots=0,
            pipeline=False, tuned=False, wider=False, extended_tiles=False):
        return qkv(x, wn, eps, W, qn, kn, qk_eps, H, cos, sin, n, Kc, Vc, prenorm=prenorm,
                   gid=gid, cache_slots=cache_slots, pipeline=pipeline, tuned=tuned, wider=wider,
                   extended_tiles=extended_tiles)[0]

    @_qt.register_fake
    def _(x, wn, eps, W, qn, kn, qk_eps, H, cos, sin, n, Kc, Vc, prenorm=False, gid=None, cache_slots=0,
          pipeline=False, tuned=False, wider=False, extended_tiles=False):
        return x.new_empty(x.shape[0], H, W.shape[0] // (3 * H), dtype=torch.bfloat16)

    @torch.library.custom_op(f"{lib}::f_qkv_space", mutates_args=(),
                             schema="(Tensor x, Tensor wn, float eps, Tensor W, Tensor qn, Tensor kn, float qk_eps, "
                                    "int H, bool prenorm=False, bool pipeline=False, bool tuned=False, bool wider=False, "
                                    "bool extended_tiles=False) -> (Tensor, Tensor, Tensor)")
    def _qs(x, wn, eps, W, qn, kn, qk_eps, H, prenorm=False, pipeline=False, tuned=False, wider=False,
            extended_tiles=False):
        return qkv(x, wn, eps, W, qn, kn, qk_eps, H, prenorm=prenorm, pipeline=pipeline, tuned=tuned, wider=wider,
                   extended_tiles=extended_tiles)

    @_qs.register_fake
    def _(x, wn, eps, W, qn, kn, qk_eps, H, prenorm=False, pipeline=False, tuned=False, wider=False,
          extended_tiles=False):
        D = W.shape[0] // (3 * H)
        e = lambda: x.new_empty(x.shape[0], H, D, dtype=torch.bfloat16)  # noqa: E731
        return e(), e(), e()

    @torch.library.custom_op(f"{lib}::f_attend", mutates_args=(),
                             schema="(Tensor q, Tensor Kc, Tensor Vc, Tensor n, Tensor? gid=None, "
                                    "int cache_slots=0) -> Tensor")
    def _at(q, Kc, Vc, n, gid=None, cache_slots=0):
        from .kernels import decode_attention
        return decode_attention(q, Kc, Vc, n, gid=gid, cache_slots=cache_slots)

    @_at.register_fake
    def _(q, Kc, Vc, n, gid=None, cache_slots=0):
        return torch.empty_like(q)

    @torch.library.custom_op(f"{lib}::f_attend_shared", mutates_args=(),
                             schema="(Tensor q, Tensor Kc, Tensor Vc, Tensor n, Tensor pk, Tensor pv, "
                                    "Tensor prefix_rows, Tensor? gid=None, int cache_slots=0) -> Tensor")
    def _ats(q, Kc, Vc, n, pk, pv, prefix_rows, gid=None, cache_slots=0):
        from .kernels import decode_attention
        return decode_attention(q, Kc, Vc, n, prefix=(pk, pv), prefix_rows=prefix_rows,
                                gid=gid, cache_slots=cache_slots)

    @_ats.register_fake
    def _(q, Kc, Vc, n, pk, pv, prefix_rows, gid=None, cache_slots=0):
        return torch.empty_like(q)

    @torch.library.custom_op(f"{lib}::f_space_attn", mutates_args=(),
                             schema="(Tensor q, Tensor k, Tensor v, Tensor mask, int ns) -> Tensor")
    def _sa(q, k, v, mask, ns):
        return space_attn(q, k, v, mask, ns)

    @_sa.register_fake
    def _(q, k, v, mask, ns):
        return torch.empty_like(q)

    _OPS = True
