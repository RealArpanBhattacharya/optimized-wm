# VENDORED from src/tisc_traj/fastgen/rmsnorm.py.
"""Row-tiled RMS normalization for BF16 GEMM inputs on the H100."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _rms(X, W, Y, M, eps, stride_m,
         K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_K)
    valid = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(X + rows[:, None] * stride_m + cols[None, :], mask=valid, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < K, other=0.0)
    inverse_rms = tl.rsqrt(tl.sum(x * x, axis=1) / K + eps)
    tl.store(Y + rows[:, None] * K + cols[None, :], x * inverse_rms[:, None] * w[None, :], mask=valid)


_OPS = False


def register_ops():
    global _OPS
    if _OPS:
        return
    import torch

    @torch.library.custom_op("fastgen::f_rms_bf16", mutates_args=(),
                             schema="(Tensor x, Tensor weight, float eps) -> Tensor")
    def rms_bf16(x, weight, eps):
        m, k = x.shape
        out = x.new_empty((m, k), dtype=torch.bfloat16)
        assert x.stride(1) == 1 and weight.is_contiguous()
        rows = 2 if m >= 960 * 26 else 4
        _rms[(triton.cdiv(m, rows),)](
            x, weight, out, m, eps, x.stride(0), K=k, BLOCK_K=triton.next_power_of_2(k), BLOCK_M=rows,
            num_warps=1,
        )
        return out

    @rms_bf16.register_fake
    def _(x, weight, eps):
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    _OPS = True
