# VENDORED from src/tisc_traj/fastgen/kernels.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""STAGE 3 KERNELS (Triton; GPU only). Imported lazily: the laptop has no torch / triton.

decode_attention   time-block attention for ONE new query row per sequence, keys = cached rows 0..n,
                   with n READ FROM DEVICE MEMORY -- so the launch is identical every row and the
                   whole row can be CUDA-graphed (SDPA over a slice [:n+1] bakes n into the graph).
                   q [M, H, D], K/V cache [M, H, T, D] (any strides, last dim contiguous), n_ptr [1]
                   int64 = index of the newest row (already written) -> o [M, H, D] (q's dtype).
                   fp32 online softmax; scale 1/sqrt(D) (= SDPA's default).
"""
from __future__ import annotations

_KERNEL = None


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_attn(Q, K, V, O, NPTR, scale,
                     sqm, sqh, skm, skh, skt, svm, svh, svt, som, soh,
                     H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr):
        pid = tl.program_id(0)
        m = pid // H
        h = pid % H
        n = tl.load(NPTR) + 1
        d = tl.arange(0, D)
        q = tl.load(Q + m * sqm + h * sqh + d).to(tl.float32) * scale
        acc = tl.zeros([D], dtype=tl.float32)
        m_i = tl.full([1], float("-inf"), tl.float32)
        l_i = tl.zeros([1], dtype=tl.float32)
        kb = K + m * skm + h * skh
        vb = V + m * svm + h * svh
        for t0 in range(0, n, BLOCK_T):
            t = t0 + tl.arange(0, BLOCK_T)
            tm = t < n
            k = tl.load(kb + t[:, None] * skt + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
            s = tl.sum(k * q[None, :], axis=1)
            s = tl.where(tm, s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=0))
            p = tl.exp(s - m_new)
            alpha = tl.exp(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(vb + t[:, None] * svt + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        o = acc / l_i
        tl.store(O + m * som + h * soh + d, o.to(O.dtype.element_ty))

    return _decode_attn


CONFIG = {"block_t": 32, "num_warps": 1}        # stage-4a tuning (tune.py): 1 warp 367 us vs 4 warps 550 us at n 30


def decode_attention(q, K, V, n_ptr, block_t: int | None = None, num_warps: int | None = None):
    import torch
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _build()
    M, H, D = q.shape
    assert K.stride(-1) == 1 and V.stride(-1) == 1 and q.stride(-1) == 1
    o = torch.empty_like(q)
    _KERNEL[(M * H,)](q, K, V, o, n_ptr, D ** -0.5,
                      q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
                      V.stride(0), V.stride(1), V.stride(2), o.stride(0), o.stride(1),
                      H=H, D=D, BLOCK_T=block_t or CONFIG["block_t"],
                      num_warps=num_warps or CONFIG["num_warps"])
    return o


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
                             schema="(Tensor q, Tensor k, Tensor v, Tensor(a!) K, Tensor(b!) V, Tensor n) -> Tensor")
    def kv_attend(q, k, v, K, V, n):
        K.index_copy_(2, n, k.unsqueeze(2))
        V.index_copy_(2, n, v.unsqueeze(2))
        return decode_attention(q.contiguous(), K, V, n)

    @kv_attend.register_fake
    def _(q, k, v, K, V, n):
        return torch.empty_like(q)

    _OPS = True
