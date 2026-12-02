"""FP8 temporal attention with four independent head reductions per CUDA block."""
from __future__ import annotations

_KERNEL = None
_SPLIT_KERNEL = None
_REGISTERED = False


def _build():
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    @gluon.jit
    def decode(Q, K, V, O, N, PK, PV, P, GID,
               CACHE_ROWS: gl.constexpr, T_CAP: gl.constexpr, P_CAP: gl.constexpr, N_HEADS: gl.constexpr,
               SLOTS: gl.constexpr, HEADS: gl.constexpr):
        HEAD_DIM: gl.constexpr = 64
        GROUP: gl.constexpr = 4
        BLOCK_T: gl.constexpr = 8
        # A warp owns one head and covers four time rows with eight adjacent bytes per lane.
        Layout: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 4, 8], [GROUP, 1, 1], [2, 1, 0])
        Scores: gl.constexpr = gl.SliceLayout(2, Layout)
        Head: gl.constexpr = gl.SliceLayout(1, Scores)
        Time: gl.constexpr = gl.SliceLayout(0, Scores)
        Output: gl.constexpr = gl.SliceLayout(1, Layout)
        OutputHead: gl.constexpr = gl.SliceLayout(1, Output)
        Feature: gl.constexpr = gl.SliceLayout(0, Output)
        KVFeature: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, Layout))

        flat_head = gl.program_id(0) * GROUP + gl.arange(0, GROUP, layout=Head)
        slot = flat_head // HEADS % SLOTS
        head = flat_head % HEADS
        pool_id = gl.load(GID + flat_head // (SLOTS * HEADS), mask=flat_head < N_HEADS,
                          other=gl.full((GROUP,), -1, gl.int64, Head))
        valid = (pool_id >= 0) & (pool_id * SLOTS + slot < CACHE_ROWS)
        private_head = (pool_id * SLOTS + slot) * HEADS + head
        shared_head = slot * HEADS + head

        out_head = gl.convert_layout(flat_head, OutputHead)
        out_d = gl.arange(0, HEAD_DIM, layout=Feature)
        out_offset = out_head[:, None] * HEAD_DIM + out_d[None, :]
        out_mask = (out_head < N_HEADS)[:, None]
        q = gl.load(Q + out_offset, mask=out_mask,
                    other=gl.full((GROUP, HEAD_DIM), 0, gl.bfloat16, Output)).to(gl.float32)
        q *= HEAD_DIM ** -0.5
        n = gl.load(N) + 1
        p = gl.load(P)
        d = gl.arange(0, HEAD_DIM, layout=KVFeature)
        acc = gl.full((GROUP, HEAD_DIM), 0, gl.float32, Output)
        mx = gl.full((GROUP,), float("-inf"), gl.float32, Head)
        den = gl.full((GROUP,), 0, gl.float32, Head)
        zero_kv = gl.full((GROUP, BLOCK_T, HEAD_DIM), 0, gl.int8, Layout).to(gl.float8e4nv, bitcast=True)
        for start in range(0, n, BLOCK_T):
            t = start + gl.arange(0, BLOCK_T, layout=Time)
            in_range = t < n
            mask = valid[:, None, None] & in_range[None, :, None]
            offset = (private_head[:, None, None] * T_CAP + t[None, :, None]) * HEAD_DIM + d[None, None, :]
            kp, vp = K + offset, V + offset
            if start < p:
                shared = (t < p)[None, :, None]
                pref = (shared_head[:, None, None] * P_CAP + t[None, :, None]) * HEAD_DIM + d[None, None, :]
                kp, vp = gl.where(shared, PK + pref, kp), gl.where(shared, PV + pref, vp)

            k = gl.load(kp, mask=mask, other=zero_kv).to(gl.float32)
            scores = gl.where(in_range[None, :], gl.sum(k * q[:, None, :], 2), float("-inf"))
            new_mx = gl.maximum(mx, gl.max(scores, 1))
            weights = gl.exp(scores - new_mx[:, None])
            alpha = gl.exp(mx - new_mx)
            den = den * alpha + gl.sum(weights, 1)
            v = gl.load(vp, mask=mask, other=zero_kv).to(gl.float32)
            acc = acc * gl.convert_layout(alpha, OutputHead)[:, None] + gl.sum(weights[:, :, None] * v, 1)
            mx = new_mx

        norm = gl.convert_layout(den, OutputHead)
        gl.store(O + out_offset, (acc / norm[:, None]).to(gl.bfloat16), mask=out_mask)

    return decode


def _build_split():
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl

    @gluon.jit
    def tile(kp, vp, q, in_range, valid, zero_kv, mx, den, acc,
             OutputHead: gl.constexpr, FIRST: gl.constexpr):
        mask = valid[:, None, None] & in_range[None, :, None]
        k = gl.load(kp, mask=mask, other=zero_kv).to(gl.float32)
        scores = gl.where(in_range[None, :], gl.sum(k * q[:, None, :], 2), float("-inf"))
        tile_max = gl.max(scores, 1)
        if FIRST:
            new_mx = tile_max
        else:
            new_mx = gl.maximum(mx, tile_max)
        weights = gl.exp(scores - new_mx[:, None])
        v = gl.load(vp, mask=mask, other=zero_kv).to(gl.float32)
        tile_den = gl.sum(weights, 1)
        tile_acc = gl.sum(weights[:, :, None] * v, 1)
        if FIRST:
            new_den, new_acc = tile_den, tile_acc
        else:
            alpha = gl.exp(mx - new_mx)
            new_den = den * alpha + tile_den
            new_acc = acc * gl.convert_layout(alpha, OutputHead)[:, None] + tile_acc
        return new_mx, new_den, new_acc

    @gluon.jit
    def decode(Q, K, V, O, N, PK, PV, P, GID,
               CACHE_ROWS: gl.constexpr, T_CAP: gl.constexpr, P_CAP: gl.constexpr,
               SLOTS: gl.constexpr, HEADS: gl.constexpr):
        HEAD_DIM: gl.constexpr = 64
        GROUP: gl.constexpr = 2
        BLOCK_T: gl.constexpr = 8
        Layout: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 4, 8], [GROUP, 1, 1], [2, 1, 0])
        Scores: gl.constexpr = gl.SliceLayout(2, Layout)
        Head: gl.constexpr = gl.SliceLayout(1, Scores)
        Time: gl.constexpr = gl.SliceLayout(0, Scores)
        Output: gl.constexpr = gl.SliceLayout(1, Layout)
        OutputHead: gl.constexpr = gl.SliceLayout(1, Output)
        Feature: gl.constexpr = gl.SliceLayout(0, Output)
        KVFeature: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(1, Layout))

        flat_head = gl.program_id(0) * GROUP + gl.arange(0, GROUP, layout=Head)
        slot = flat_head // HEADS % SLOTS
        head = flat_head % HEADS
        pool_id = gl.load(GID + flat_head // (SLOTS * HEADS)).to(gl.int32)
        valid = (pool_id >= 0) & (pool_id < CACHE_ROWS // SLOTS)
        private_head = (pool_id * SLOTS + slot) * HEADS + head
        shared_head = slot * HEADS + head

        out_head = gl.convert_layout(flat_head, OutputHead)
        out_d = gl.arange(0, HEAD_DIM, layout=Feature)
        out_offset = out_head[:, None] * HEAD_DIM + out_d[None, :]
        q = gl.load(Q + out_offset).to(gl.float32)
        q *= HEAD_DIM ** -0.5
        n = gl.load(N).to(gl.int32) + 1
        p = gl.load(P)
        d = gl.arange(0, HEAD_DIM, layout=KVFeature)
        rows = gl.arange(0, BLOCK_T, layout=Time)
        kb = K + private_head[:, None, None] * (T_CAP * HEAD_DIM) + d[None, None, :]
        vb = V + private_head[:, None, None] * (T_CAP * HEAD_DIM) + d[None, None, :]
        zero_kv = gl.full((GROUP, BLOCK_T, HEAD_DIM), 0, gl.int8, Layout).to(gl.float8e4nv, bitcast=True)

        # The shared bank fits in one tile. Accumulate in the original order, with the prefix
        # pointer selection and initialization outside the private-tile loop.
        prefix_offset = (shared_head[:, None, None] * P_CAP + rows[None, :, None]) * HEAD_DIM + d[None, None, :]
        offset = rows[None, :, None] * HEAD_DIM
        shared = (rows < p)[None, :, None]
        kp = gl.where(shared, PK + prefix_offset, kb + offset)
        vp = gl.where(shared, PV + prefix_offset, vb + offset)
        initial_mx = gl.full((GROUP,), float("-inf"), gl.float32, Head)
        initial_den = gl.full((GROUP,), 0, gl.float32, Head)
        initial_acc = gl.full((GROUP, HEAD_DIM), 0, gl.float32, Output)
        mx, den, acc = tile(kp, vp, q, rows < n, valid, zero_kv, initial_mx, initial_den, initial_acc,
                            OutputHead, True)

        for start in range(BLOCK_T, n, BLOCK_T):
            t = start + rows
            offset = t[None, :, None] * HEAD_DIM
            mx, den, acc = tile(kb + offset, vb + offset, q, t < n, valid, zero_kv, mx, den, acc,
                                OutputHead, False)
        norm = gl.convert_layout(den, OutputHead)
        gl.store(O + out_offset, (acc / norm[:, None]).to(gl.bfloat16))

    return decode


def decode_grouped(q, k, v, n, pk, pv, prefix_rows, gid, slots, *, split: bool = False):
    import torch
    from .kernels import decode_attention

    if (q.shape[-1] != 64 or q.dtype != torch.bfloat16 or
            any(t.dtype != torch.float8_e4m3fn for t in (k, v, pk, pv)) or
            not all(t.is_contiguous() for t in (q, k, v, pk, pv, gid))):
        return decode_attention(q, k, v, n, prefix=(pk, pv), prefix_rows=prefix_rows, gid=gid, cache_slots=slots)
    assert k.shape == v.shape and pk.shape == pv.shape and q.shape[0] == gid.numel() * slots
    global _KERNEL, _SPLIT_KERNEL
    o = torch.empty_like(q)
    total_heads = q.shape[0] * q.shape[1]
    index_limit = 2**31
    if (split and total_heads % 2 == 0 and pk.shape[2] <= 8 and k.shape[0] % slots == 0
            and max(k.numel(), q.numel(), pk.numel()) < index_limit):
        if _SPLIT_KERNEL is None:
            _SPLIT_KERNEL = _build_split()
        _SPLIT_KERNEL[(total_heads // 2,)](
            q, k, v, o, n, pk, pv, prefix_rows, gid, CACHE_ROWS=k.shape[0], T_CAP=k.shape[2],
            P_CAP=pk.shape[2], SLOTS=slots, HEADS=q.shape[1], num_warps=2,
        )
    else:
        if _KERNEL is None:
            _KERNEL = _build()
        _KERNEL[((total_heads + 3) // 4,)](
            q, k, v, o, n, pk, pv, prefix_rows, gid, CACHE_ROWS=k.shape[0], T_CAP=k.shape[2],
            P_CAP=pk.shape[2], N_HEADS=total_heads, SLOTS=slots, HEADS=q.shape[1], num_warps=4,
        )
    return o


def register_ops():
    global _REGISTERED
    if _REGISTERED:
        return
    import torch

    @torch.library.custom_op("fastgen::f_attend_grouped", mutates_args=(),
                             schema="(Tensor q, Tensor k, Tensor v, Tensor n, Tensor pk, Tensor pv, "
                                    "Tensor prefix_rows, Tensor gid, int slots, bool split=False) -> Tensor")
    def grouped(q, k, v, n, pk, pv, prefix_rows, gid, slots, split=False):
        return decode_grouped(q, k, v, n, pk, pv, prefix_rows, gid, slots, split=split)

    @grouped.register_fake
    def _(q, k, v, n, pk, pv, prefix_rows, gid, slots, split=False):
        return torch.empty_like(q)

    _REGISTERED = True
