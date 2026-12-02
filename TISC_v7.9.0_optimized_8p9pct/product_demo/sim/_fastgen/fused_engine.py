# VENDORED from src/tisc_traj/fastgen/fused_engine.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""Fused `GraphEngine` and opt-in transformer projection backends.

The default executes five Triton kernels per block. `triton-prenorm` reuses a
normalized activation across projection tiles. `triton-pipeline` prefetches
GEMM tiles, and `triton-tuned` uses measured H100 tile sizes on supported
batches. `cublas-ffn` uses CUDA BF16 GEMMs with FP32 output for feed-forward,
and `cublas` also substitutes attention projections. `fp8` quantizes projection
inputs.
"""
from __future__ import annotations

from .graphs import GraphEngine


class FusedGraphEngine(GraphEngine):
    def __init__(self, model, codebooks, *, projection_backend: str = "triton",
                 shared_prefix: bool = False, kv_cache: str = "bf16", residual_dtype: str = "fp32",
                 attention_backend: str = "triton", grouped_projections: bool = False,
                 wide_qkv: bool = False, fast_norm: bool = False, extended_tiles: bool = False,
                 fast_norm_ffn: bool = False, **kw):
        import torch
        from . import fused as FU
        if kv_cache not in {"bf16", "fp8"}:
            raise ValueError(f"unknown KV cache dtype: {kv_cache!r}")
        self.kv_cache = kv_cache
        if attention_backend not in {"triton", "grouped", "split"}:
            raise ValueError(f"unknown temporal attention backend: {attention_backend!r}")
        if attention_backend in {"grouped", "split"}:
            if kv_cache != "fp8" or not shared_prefix or not kw.get("stable_kv"):
                raise ValueError("grouped attention requires stable FP8 KV and a shared prefix")
            from .grouped_attention import register_ops
            register_ops()
        self.attention_backend = attention_backend
        self._grouped_projections = bool(grouped_projections)
        self._wide_qkv = bool(wide_qkv)
        self._fast_norm = bool(fast_norm)
        self._fast_norm_ffn = bool(fast_norm_ffn)
        if self._fast_norm or self._fast_norm_ffn:
            from .rmsnorm import register_ops as register_rmsnorm
            register_rmsnorm()
        if projection_backend not in {"triton", "triton-prenorm", "triton-pipeline", "triton-tuned",
                                      "cublas-ffn", "cublas", "fp8"}:
            raise ValueError(f"unknown projection backend: {projection_backend!r}")
        if extended_tiles and projection_backend != "triton-tuned":
            raise ValueError("extended tiles require the triton-tuned projection backend")
        self.projection_backend = projection_backend
        self._pipeline_projection = projection_backend in {"triton-pipeline", "triton-tuned"}
        self._prenorm_projection = projection_backend == "triton-prenorm" or self._pipeline_projection
        if residual_dtype not in {"fp32", "fp16"}:
            raise ValueError(f"unknown residual dtype: {residual_dtype!r}")
        if residual_dtype == "fp16" and not self._prenorm_projection:
            raise ValueError("FP16 residuals require a pre-normalizing Triton projection backend")
        self._residual_dtype = torch.float16 if residual_dtype == "fp16" else torch.float32
        self.shared_prefix = bool(shared_prefix)
        if kw.get("shared_snap") and not self.shared_prefix:
            raise ValueError("shared snap requires a shared prefix")
        FU.register_ops()
        if projection_backend in {"cublas-ffn", "cublas"}:
            _register_projection_op()
        self._fu_ready = False
        super().__init__(model, codebooks, **kw)
        fe = self.fe
        self._tuned_projection = (projection_backend == "triton-tuned" and residual_dtype == "fp32"
                                  and self.N == 26 and torch.cuda.get_device_name(self.dev) == "NVIDIA H100 80GB HBM3")
        self._extended_tiles = bool(extended_tiles and self._tuned_projection)
        for w in fe.W:
            if projection_backend == "triton" or self._prenorm_projection:
                g, u = w["gu"][:fe.d_ff], w["gu"][fe.d_ff:]
                w["gu_i"] = torch.stack([g, u], 1).reshape(2 * fe.d_ff, fe.d).contiguous()
            if abs(w["eq"] - w["ek"]) > 0:
                raise ValueError("q / k norm eps differ")
        if projection_backend == "fp8":
            from .fp8_projection import prepare_weights
            prepare_weights(fe.W)
        N = self.N
        gm = fe.grid_mask
        self.mask_grid = (torch.ones(N, N, dtype=torch.bool, device=self.dev) if gm is None
                          else gm.reshape(N, N).contiguous())
        self.mask_last = fe.last_mask.reshape(N, N).contiguous()
        if self.shared_prefix:
            self._prefix_rows = torch.zeros((), device=self.dev, dtype=torch.int32)
        self._fu_ready = True

    def _grid(self, st):
        return super()._grid(st).to(self._residual_dtype)

    def _normalize(self, x, weight, eps, *, ffn=False):
        if self._fast_norm or (ffn and self._fast_norm_ffn):
            import torch
            return torch.ops.fastgen.f_rms_bf16(x, weight, float(eps))
        return self.fe._rms(x, weight, eps).to(self.fe.bf).contiguous()

    def _ffn_f(self, w, x):
        import torch
        fe = self.fe
        if self.projection_backend in {"cublas-ffn", "cublas", "fp8"}:
            h = fe._rms(x, w["n2"], w["e2"]).to(fe.bf)
            gate, up = self._project(h, w, "gu").split(self.fe.d_ff, dim=-1)
            act = (torch.nn.functional.silu(gate) * up).to(fe.bf)
            return x + self._project(act, w, "down")
        prenorm = self._prenorm_projection
        h = self._normalize(x, w["n2"], w["e2"], ffn=True) if prenorm else x
        act = torch.ops.fastgen.f_norm_gemm(h, w["n2"], float(w["e2"]), w["gu_i"], True,
                                           prenorm, self._pipeline_projection, self._tuned_projection,
                                           self._extended_tiles)
        return torch.ops.fastgen.f_gemm_add(act, w["down"], x, self._pipeline_projection, self._tuned_projection,
                                            self._grouped_projections, self._extended_tiles)

    def _project(self, a, w, key):
        if self.projection_backend == "fp8":
            from .fp8_projection import scaled_mm
            return scaled_mm(a, w[f"{key}_fp8"], w[f"{key}_scale"])
        import torch
        return torch.ops.fastgen.project_fp32(a, w[key])

    def _qkv_fp32(self, w, x):
        h = self.fe._rms(x, w["n1"], w["e1"]).to(self.fe.bf)
        q, k, v = self._project(h, w, "qkv").view(-1, 3, self.H, self.dh).unbind(1)
        return self.fe._rms(q, w["qn"], w["eq"]), self.fe._rms(k, w["kn"], w["ek"]), v

    def _qkv_time(self, w, x, Kc, Vc, gid=None):
        import torch
        fe = self.fe
        if self.projection_backend in {"cublas", "fp8"}:
            q, k, v = self._qkv_fp32(w, x)
            c, s = fe.cos[self.s_n], fe.sin[self.s_n]
            q, k = self._rope(q, c, s), self._rope(k, c, s)
            torch.ops.fastgen.store_kv_row(k, v.to(fe.bf), Kc, Vc, self.s_n, gid, self.N)
            return q
        prenorm = self._prenorm_projection
        h = self._normalize(x, w["n1"], w["e1"]) if prenorm else x
        return torch.ops.fastgen.f_qkv_time(h, w["n1"], float(w["e1"]), w["qkv"], w["qn"], w["kn"],
                                             float(w["eq"]), self.H, fe.cos, fe.sin, self.s_n, Kc, Vc, prenorm,
                                             gid, self.N, self._pipeline_projection, self._tuned_projection,
                                             self._wide_qkv, self._extended_tiles)

    def _attention_output(self, w, x, o):
        import torch
        o = o.view(x.shape[0], self.d)
        if self.projection_backend in {"cublas", "fp8"}:
            return x + self._project(o, w, "o")
        return torch.ops.fastgen.f_gemm_add(o, w["o"], x, self._pipeline_projection, self._tuned_projection,
                                            self._grouped_projections, self._extended_tiles)

    def _prefix_graph(self):
        is_new = self.pre is None
        result = super()._prefix_graph()
        if is_new and self.shared_prefix:
            for w, cache in zip(self.fe.W, result[2]):
                if cache is not None:
                    w["shared_kv"] = cache
        return result

    def bucket(self, b: int, pool: int, forced: bool, *, plain: bool = False, snap: bool = False):
        # Capture the prefix first so all bucket graphs can point to its persistent buffers.
        if self.shared_prefix and self.pre is None:
            self._prefix_graph()
        return super().bucket(b, pool, forced, plain=plain, snap=snap)

    def _select_shared_prefix(self, shared: bool, extra_rows: int = 0) -> bool:
        if self.shared_prefix:
            self._prefix_rows.fill_(self.P + extra_rows if shared else 0)
        return self.shared_prefix and shared

    def _kv_cache_dtype(self, default):
        if self.kv_cache == "bf16":
            return default
        import torch
        if torch.cuda.get_device_capability(self.dev) < (8, 9):
            raise ValueError("FP8 KV cache requires a CUDA GPU with compute capability 8.9 or newer")
        return torch.float8_e4m3fn

    def _prefill_unshared(self, cache, pt, pok, ppos, ctx, constants, batch_size):
        if self.kv_cache == "bf16":
            return super()._prefill_unshared(cache, pt, pok, ppos, ctx, constants, batch_size)
        import torch
        # The eager trunk's SDPA expects Q, K and V in BF16. Convert its prefix once for replay.
        shape = (batch_size * self.N, self.H, self.P, self.dh)
        eager_cache = [tuple(torch.empty(shape, device=self.dev, dtype=self.fe.bf) for _ in layer)
                       if layer is not None else None for layer in cache]
        super()._prefill_unshared(eager_cache, pt, pok, ppos, ctx, constants, batch_size)
        limit = torch.finfo(self.kv_dtype).max
        for src, dst in zip(eager_cache, cache):
            if src is not None:
                for source, target in zip(src, dst):
                    target[:, :, :self.P].copy_(source.clamp(-limit, limit))

    def _time(self, w, x, Kc, Vc, gid=None):
        import torch
        q = self._qkv_time(w, x, Kc, Vc, gid)
        if self.shared_prefix and "shared_kv" in w:
            k, v = w["shared_kv"]
            if self.attention_backend in {"grouped", "split"} and gid is not None:
                o = torch.ops.fastgen.f_attend_grouped(q, Kc, Vc, self.s_n, k, v, self._prefix_rows,
                                                      gid, self.N, self.attention_backend == "split")
            else:
                o = torch.ops.fastgen.f_attend_shared(q, Kc, Vc, self.s_n, k, v, self._prefix_rows, gid, self.N)
        else:
            o = torch.ops.fastgen.f_attend(q, Kc, Vc, self.s_n, gid, self.N)
        x = self._attention_output(w, x, o)
        return self._ffn_f(w, x)

    def _space(self, w, x, b, mask, keep: bool = False, last: bool = False):
        import torch
        fe = self.fe
        if self.projection_backend in {"cublas", "fp8"}:
            q, k, v = (part.to(fe.bf).contiguous() for part in self._qkv_fp32(w, x))
        else:
            prenorm = self._prenorm_projection
            h = self._normalize(x, w["n1"], w["e1"]) if prenorm else x
            q, k, v = torch.ops.fastgen.f_qkv_space(h, w["n1"], float(w["e1"]), w["qkv"], w["qn"], w["kn"],
                                                    float(w["eq"]), self.H, prenorm, self._pipeline_projection,
                                                    self._tuned_projection, self._wide_qkv, self._extended_tiles)
        o = torch.ops.fastgen.f_space_attn(q, k, v, self.mask_last if last else self.mask_grid, self.N)
        x = self._attention_output(w, x, o)
        x = self._ffn_f(w, x)
        if keep:
            t = lambda z: z.view(b, self.N, self.H, self.dh).transpose(1, 2)  # noqa: E731  [B, H, N, dh]
            return x, (t(q), t(k), t(v))
        return x, None

    def _last(self, x_pre, b):
        x, qkv = self._space(self.fe.W[self.fe.ls], x_pre, b, None, keep=True, last=True)
        return x.view(b, self.N, self.d), qkv


_PROJECTION_OP = False


def _register_projection_op():
    global _PROJECTION_OP
    if _PROJECTION_OP:
        return
    import torch

    # Preserve the FP32 accumulator result across Inductor versions that lower regular mm to BF16.
    @torch.library.custom_op("fastgen::project_fp32", mutates_args=(),
                             schema="(Tensor a, Tensor w) -> Tensor")
    def project_fp32(a, w):
        return torch.mm(a, w.t(), out_dtype=torch.float32)

    @project_fp32.register_fake
    def _(a, w):
        return a.new_empty((a.shape[0], w.shape[0]), dtype=torch.float32)

    _PROJECTION_OP = True
