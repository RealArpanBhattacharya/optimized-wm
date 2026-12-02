# VENDORED from src/tisc_traj/fastgen/kernels.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""STAGE 3 KERNELS (Triton; GPU only). Imported lazily: the laptop has no torch / triton.

decode_attention   time-block attention for ONE new query row per sequence, keys = cached rows 0..n,
                   with n READ FROM DEVICE MEMORY -- so the launch is identical every row and the
                   whole row can be CUDA-graphed (SDPA over a slice [:n+1] bakes n into the graph).
                   q [M, H, D], K/V cache [M, H, T, D] (any strides, last dim contiguous), n_ptr [1]
                   int64 = index of the newest row (already written) -> o [M, H, D] (q's dtype).
                   fp32 online softmax; scale 1/sqrt(D) (= SDPA's default).
                   Optional play-level prefix K/V [N, H, P+1, D] share rows 0..P-1 across samples.
                   K/V can be BF16 or E4M3. All attention math reads them as FP32.
"""
from __future__ import annotations

_KERNEL = None
_STORE_KV = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_attn(Q, K, V, O, NPTR, PK, PV, PREFIX_ROWS, GID, scale,
                     sqm, sqh, skm, skh, skt, svm, svh, svt, som, soh,
                     pkm, pkh, pkt, pvm, pvh, pvt,
                     H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr,
                     PREFIX_SLOTS: tl.constexpr, CACHE_SLOTS: tl.constexpr, CACHE_ROWS: tl.constexpr):
        pid = tl.program_id(0)
        m = pid // H
        h = pid % H
        n = tl.load(NPTR) + 1
        d = tl.arange(0, D)
        q = tl.load(Q + m * sqm + h * sqh + d).to(tl.float32) * scale
        acc = tl.zeros([D], dtype=tl.float32)
        m_i = tl.full([1], float("-inf"), tl.float32)
        l_i = tl.zeros([1], dtype=tl.float32)
        if CACHE_SLOTS:
            gid = tl.load(GID + m // CACHE_SLOTS)
            cache_m = gid * CACHE_SLOTS + m % CACHE_SLOTS
            valid = (gid >= 0) & (cache_m < CACHE_ROWS)
        else:
            cache_m = m
            valid = True
        kb = K + cache_m * skm + h * skh
        vb = V + cache_m * svm + h * svh
        if PREFIX_SLOTS:
            prefix_rows = tl.load(PREFIX_ROWS)
            slot = m % PREFIX_SLOTS
            pkb = PK + slot * pkm + h * pkh
            pvb = PV + slot * pvm + h * pvh
        for t0 in range(0, n, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)
            tm = t < n
            kp = kb + t[:, None] * skt + d[None, :]
            vp = vb + t[:, None] * svt + d[None, :]
            if PREFIX_SLOTS:
                if t0 < prefix_rows:
                    shared = (t < prefix_rows)[:, None]
                    kp = tl.where(shared, pkb + t[:, None] * pkt + d[None, :], kp)
                    vp = tl.where(shared, pvb + t[:, None] * pvt + d[None, :], vp)
            k = tl.load(kp, mask=tm[:, None] & valid, other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1)
            s = tl.where(tm, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            p = tl.exp(s - m_new)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(vp, mask=tm[:, None] & valid, other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        o = acc / l_i
        tl.store(O + m * som + h * soh + d, o.to(O.dtype.element_ty))

    return _decode_attn


CONFIG = {"block_t": 32, "num_warps": 1}        # stage-4a tuning (tune.py): 1 warp 367 us vs 4 warps 550 us at n 30


def decode_attention(q, K, V, n_ptr, block_t: int | None = None, num_warps: int | None = None,
                     *, prefix=None, prefix_rows=None, gid=None, cache_slots: int = 0):
    """Read shared prefix rows and optionally address private rows by their global sample IDs."""
    import torch
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _build()
    M, H, D = q.shape
    assert K.stride(-1) == 1 and V.stride(-1) == 1 and q.stride(-1) == 1
    if prefix is None:
        pk, pv, prefix_rows, slots = K, V, n_ptr, 0
    else:
        pk, pv = prefix
        slots = pk.shape[0]
        assert pv.shape == pk.shape and M % slots == 0 and prefix_rows is not None
        assert pk.stride(-1) == 1 and pv.stride(-1) == 1
    cache_rows = K.shape[0] if gid is not None else 0
    if gid is not None:
        assert cache_slots > 0 and M == gid.numel() * cache_slots and K.shape == V.shape
    else:
        gid, cache_slots = n_ptr, 0
    o = torch.empty_like(q)
    _KERNEL[(M * H,)](q, K, V, o, n_ptr, pk, pv, prefix_rows, gid, D ** -0.5,
                      q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
                      V.stride(0), V.stride(1), V.stride(2), o.stride(0), o.stride(1),
                      *pk.stride()[:3], *pv.stride()[:3],
                      H=H, D=D, BLOCK_T=block_t or CONFIG["block_t"], PREFIX_SLOTS=slots,
                      CACHE_SLOTS=cache_slots, CACHE_ROWS=cache_rows,
                      num_warps=num_warps or CONFIG["num_warps"])
    return o


def _build_store_kv():
    import triton
    import triton.language as tl

    @triton.jit
    def store(K, V, KC, VC, N, GID, M,
              KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
              VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
              KCS0: tl.constexpr, KCS1: tl.constexpr, KCS2: tl.constexpr,
              VCS0: tl.constexpr, VCS1: tl.constexpr, VCS2: tl.constexpr,
              H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
              CACHE_SLOTS: tl.constexpr, CACHE_ROWS: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = idx // (H * D)
        h = idx // D % H
        d = idx % D
        active = m < M
        n = tl.load(N)
        k = tl.load(K + m * KS0 + h * KS1 + d * KS2, mask=active, other=0)
        v = tl.load(V + m * VS0 + h * VS1 + d * VS2, mask=active, other=0)
        if KC.dtype.element_ty == tl.float8e4nv:
            k = tl.clamp(k.to(tl.float32), -448., 448.).to(tl.float8e4nv)
        if VC.dtype.element_ty == tl.float8e4nv:
            v = tl.clamp(v.to(tl.float32), -448., 448.).to(tl.float8e4nv)
        if CACHE_SLOTS:
            gid = tl.load(GID + m // CACHE_SLOTS, mask=active, other=-1)
            cache_m = gid * CACHE_SLOTS + m % CACHE_SLOTS
            active = active & (gid >= 0) & (cache_m < CACHE_ROWS)
        else:
            cache_m = m.to(tl.int64)
        tl.store(KC + cache_m * KCS0 + h * KCS1 + n * KCS2 + d, k, mask=active)
        tl.store(VC + cache_m * VCS0 + h * VCS1 + n * VCS2 + d, v, mask=active)

    return store


def store_kv_row(k, v, K, V, n, *, gid=None, cache_slots: int = 0):
    """Write key and value projections to one dynamic time position in a single launch."""
    global _STORE_KV
    if _STORE_KV is None:
        _STORE_KV = _build_store_kv()
    m, h, d = k.shape
    block = 512
    assert K.stride(-1) == V.stride(-1) == 1
    cache_rows = K.shape[0] if gid is not None else 0
    if gid is not None:
        assert cache_slots > 0 and m == gid.numel() * cache_slots and K.shape == V.shape
    else:
        gid, cache_slots = n, 0
    _STORE_KV[((m * h * d + block - 1) // block,)](
        k, v, K, V, n, gid, m, *k.stride(), *v.stride(), *K.stride()[:3], *V.stride()[:3],
        H=h, D=d, BLOCK=block, CACHE_SLOTS=cache_slots, CACHE_ROWS=cache_rows, num_warps=4,
    )


_OPS = False


def register_ops():
    """`torch.ops.fastgen.kv_attend`: write the new row's K/V at cache row n, then decode-attend over
    rows 0..n. A custom op with DECLARED mutation, so `torch.compile` treats it as opaque and in place
    (functionalising an `index_copy_` into a graph input could otherwise copy the whole cache)."""
    global _OPS
    if _OPS:
        return
    import torch

    # explicit schema: this module's `from __future__ import annotations` makes annotations strings
    @torch.library.custom_op("fastgen::kv_attend", mutates_args=("K", "V"),
                             schema="(Tensor q, Tensor k, Tensor v, Tensor(a!) K, Tensor(b!) V, Tensor n, "
                                    "Tensor? gid=None, int cache_slots=0) -> Tensor")
    def kv_attend(q, k, v, K, V, n, gid=None, cache_slots=0):
        if gid is None:
            K.index_copy_(2, n, k.unsqueeze(2))
            V.index_copy_(2, n, v.unsqueeze(2))
        else:
            store_kv_row(k, v, K, V, n, gid=gid, cache_slots=cache_slots)
        return decode_attention(q.contiguous(), K, V, n, gid=gid, cache_slots=cache_slots)

    @kv_attend.register_fake
    def _(q, k, v, K, V, n, gid=None, cache_slots=0):
        return torch.empty_like(q)

    @torch.library.custom_op("fastgen::store_kv_row", mutates_args=("K", "V"),
                             schema="(Tensor k, Tensor v, Tensor(a!) K, Tensor(b!) V, Tensor n, "
                                    "Tensor? gid=None, int cache_slots=0) -> ()")
    def store_row(k, v, K, V, n, gid=None, cache_slots=0):
        store_kv_row(k, v, K, V, n, gid=gid, cache_slots=cache_slots)

    @store_row.register_fake
    def _(k, v, K, V, n, gid=None, cache_slots=0):
        return None

    _OPS = True
