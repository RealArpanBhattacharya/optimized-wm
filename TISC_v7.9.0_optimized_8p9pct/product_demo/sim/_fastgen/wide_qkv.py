# VENDORED from src/tisc_traj/fastgen/wide_qkv.py.
"""H100 QKV projection with two independently normalized heads per GEMM tile."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _qkv_heads(X, W, QN, KN, COS, SIN, NPTR, Q, KO, VO, GID, M, eps,
               sqm, sqh, skm, skh, skt, svm, svh, svt,
               K: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
               BM: tl.constexpr, BK: tl.constexpr, ROPE: tl.constexpr,
               CACHE_SLOTS: tl.constexpr, CACHE_ROWS: tl.constexpr, GROUP_M: tl.constexpr):
    BN: tl.constexpr = 2 * D
    TILES_N: tl.constexpr = (3 * H + 1) // 2
    if GROUP_M:
        pid = tl.program_id(0)
        tiles_m = tl.cdiv(M, BM)
        first_m = (pid // (GROUP_M * TILES_N)) * GROUP_M
        width = tl.minimum(tiles_m - first_m, GROUP_M)
        local = pid % (GROUP_M * TILES_N)
        pm, pn = first_m + local % width, local // width
    else:
        pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    valid_m, valid_n = rm < M, cols < 3 * H * D
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in tl.range(0, K, BK, num_stages=3):
        rk = k0 + tl.arange(0, BK)
        valid_k = rk < K
        a = tl.load(X + rm[:, None] * K + rk[None, :],
                    mask=valid_m[:, None] & valid_k[None, :], other=0.0)
        w = tl.load(W + cols[None, :] * K + rk[:, None],
                    mask=valid_k[:, None] & valid_n[None, :], other=0.0)
        acc = tl.dot(a, w, acc)

    projection = cols // (H * D)
    head = (cols // D) % H
    dim = cols % D
    norm_weight = tl.where(projection == 0, tl.load(QN + dim), tl.load(KN + dim))
    heads = tl.reshape(acc, (BM, 2, D))
    inv_rms = 1.0 / tl.sqrt(tl.sum(heads * heads, 2) / D + eps)
    normalized = tl.reshape(heads * inv_rms[:, :, None], (BM, BN)) * norm_weight[None, :]
    n = tl.load(NPTR)
    if ROPE:
        pair = tl.arange(0, BN // 2) % (D // 2)
        c = tl.load(COS + n * (D // 2) + pair)
        s = tl.load(SIN + n * (D // 2) + pair)
        x1, x2 = tl.split(tl.reshape(normalized, (BM, BN // 2, 2)))
        normalized = tl.reshape(tl.join(x1 * c[None, :] - x2 * s[None, :],
                                         x1 * s[None, :] + x2 * c[None, :]), (BM, BN))
    out = tl.where(projection[None, :] < 2, normalized, acc).to(tl.bfloat16)

    if CACHE_SLOTS:
        gid = tl.load(GID + rm // CACHE_SLOTS, mask=valid_m, other=-1)
        cache_m = gid * CACHE_SLOTS + rm % CACHE_SLOTS
        valid_cache = valid_m & (gid >= 0) & (cache_m < CACHE_ROWS)
    else:
        cache_m, valid_cache = rm, valid_m
    cache_mask = valid_cache[:, None] & valid_n[None, :]
    q_mask = valid_m[:, None] & valid_n[None, :] & (projection[None, :] == 0)
    if KO.dtype.element_ty == tl.float8e4nv:
        key = tl.clamp(out.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
    else:
        key = out
    if VO.dtype.element_ty == tl.float8e4nv:
        value = tl.clamp(out.to(tl.float32), -448.0, 448.0).to(tl.float8e4nv)
    else:
        value = out
    tl.store(Q + rm[:, None] * sqm + head[None, :] * sqh + dim[None, :], out, mask=q_mask)
    tl.store(KO + cache_m[:, None] * skm + head[None, :] * skh + n * skt + dim[None, :],
             key, mask=cache_mask & (projection[None, :] == 1))
    tl.store(VO + cache_m[:, None] * svm + head[None, :] * svh + n * svt + dim[None, :],
             value, mask=cache_mask & (projection[None, :] == 2))


def qkv(x, weight, qn, kn, eps, cos, sin, n, Kc, Vc, gid, cache_slots):
    """Project a contiguous BF16 input and use the normal QKV cache contract."""
    import torch

    m, k = x.shape
    heads, head_dim = 5, 64
    q = x.new_empty((m, heads, head_dim))
    rope = Kc is not None
    if rope:
        ko, vo = Kc, Vc
        key_strides, value_strides = Kc.stride()[:3], Vc.stride()[:3]
        if m >= 768 * 26:
            bm, group_m = 64, 0
        else:
            bm, group_m = 128, 4
        warps = 4
    else:
        ko, vo = torch.empty_like(q), torch.empty_like(q)
        key_strides, value_strides = (*ko.stride()[:2], 0), (*vo.stride()[:2], 0)
        n = torch.zeros(1, device=x.device, dtype=torch.long)
        cos = sin = q
        bm, group_m, warps = 128, 0, 8
    if gid is None:
        gid, cache_slots, cache_rows = n, 0, 0
    else:
        assert rope and cache_slots > 0 and m == gid.numel() * cache_slots and Kc.shape == Vc.shape
        cache_rows = Kc.shape[0]
    tiles_m, tiles_n = triton.cdiv(m, bm), triton.cdiv(3 * heads, 2)
    grid = (tiles_m * tiles_n,) if group_m else (tiles_m, tiles_n)
    _qkv_heads[grid](
        x, weight, qn, kn, cos, sin, n, q, ko, vo, gid, m, eps,
        *q.stride()[:2], *key_strides, *value_strides, K=k, H=heads, D=head_dim, BM=bm, BK=64,
        ROPE=rope, CACHE_SLOTS=cache_slots, CACHE_ROWS=cache_rows, GROUP_M=group_m,
        num_warps=warps, num_stages=3,
    )
    return (q, None, None) if rope else (q, ko, vo)
