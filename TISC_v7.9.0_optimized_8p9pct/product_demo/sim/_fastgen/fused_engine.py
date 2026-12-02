# VENDORED from src/tisc_traj/fastgen/fused_engine.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""STAGE 5: `GraphEngine` with every transformer block as FIVE fused Triton kernels (`fused.py`).
Everything else (input encoders, heads, sampling, readout, bookkeeping) is the stage-3/4 code path,
so the only change under test is the block math. See `fused.py` for the numerics."""
from __future__ import annotations

from .graphs import GraphEngine


class FusedGraphEngine(GraphEngine):
    def __init__(self, model, codebooks, **kw):
        import torch
        from . import fused as FU
        FU.register_ops()
        self._fu_ready = False
        super().__init__(model, codebooks, **kw)
        fe = self.fe
        for w in fe.W:
            g, u = w["gu"][:fe.d_ff], w["gu"][fe.d_ff:]
            w["gu_i"] = torch.stack([g, u], 1).reshape(2 * fe.d_ff, fe.d).contiguous()   # rows 2j gate j, 2j+1 up j
            if abs(w["eq"] - w["ek"]) > 0:
                raise ValueError("q / k norm eps differ")
        N = self.N
        gm = fe.grid_mask
        self.mask_grid = (torch.ones(N, N, dtype=torch.bool, device=self.dev) if gm is None
                          else gm.reshape(N, N).contiguous())
        self.mask_last = fe.last_mask.reshape(N, N).contiguous()
        self._fu_ready = True

    def _ffn_f(self, w, x):
        import torch
        act = torch.ops.fastgen.f_norm_gemm(x, w["n2"], float(w["e2"]), w["gu_i"], True)
        return torch.ops.fastgen.f_gemm_add(act, w["down"], x)

    def _time(self, w, x, Kc, Vc):
        import torch
        fe = self.fe
        M = x.shape[0]
        q = torch.ops.fastgen.f_qkv_time(x, w["n1"], float(w["e1"]), w["qkv"], w["qn"], w["kn"], float(w["eq"]),
                                         self.H, fe.cos, fe.sin, self.s_n, Kc, Vc)
        o = torch.ops.fastgen.f_attend(q, Kc, Vc, self.s_n)
        x = torch.ops.fastgen.f_gemm_add(o.view(M, self.d), w["o"], x)
        return self._ffn_f(w, x)

    def _space(self, w, x, b, mask, keep: bool = False, last: bool = False):
        import torch
        M = x.shape[0]
        q, k, v = torch.ops.fastgen.f_qkv_space(x, w["n1"], float(w["e1"]), w["qkv"], w["qn"], w["kn"],
                                                float(w["eq"]), self.H)
        o = torch.ops.fastgen.f_space_attn(q, k, v, self.mask_last if last else self.mask_grid, self.N)
        x = torch.ops.fastgen.f_gemm_add(o.view(M, self.d), w["o"], x)
        x = self._ffn_f(w, x)
        if keep:
            t = lambda z: z.view(b, self.N, self.H, self.dh).transpose(1, 2)  # noqa: E731  [B, H, N, dh]
            return x, (t(q), t(k), t(v))
        return x, None

    def _last(self, x_pre, b):
        x, qkv = self._space(self.fe.W[self.fe.ls], x_pre, b, None, keep=True, last=True)
        return x.view(b, self.N, self.d), qkv
