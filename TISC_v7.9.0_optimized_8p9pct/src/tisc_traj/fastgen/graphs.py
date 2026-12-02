"""STAGE 3: THE CUDA-GRAPH ENGINE. `fast.py`'s numerics and RNG (bf16 GEMMs, fp32 residual, hashed
uniforms -- validated in stage 2) executed as ONE CUDA GRAPH PER ROW, with finished samples DROPPED at
a geometric ladder of batch sizes (powers of two and 1.5x powers of two).

WHY: stage 2 is launch-bound -- ~22 ms/row flat from B 1 to 256 (~1,000 small kernels per row, each
paying Python + launch). A graph replays the whole row (trunk, last block, heads, sampling, forcing,
readout, bookkeeping) as one launch. Lockstep wastes 2.8x (stage 0: a 1,000-sample query runs to its
longest sample); dropping ended samples at 1,024 -> 768 -> 512 -> 384 -> 256 -> ... wastes less on
padding rows than a pure power-of-two ladder.

WHAT HAD TO CHANGE FOR STATIC SHAPES (everything a row reads is a fixed-address device tensor):
  row index      n (cache row, RoPE position) and r (output row, RNG key, mask row) are 0-d device
                 tensors updated before each replay; the KV write is `index_copy_` at n; time-block
                 attention is `kernels.decode_attention`, which reads n from memory.
  seed / temp    device scalars (hashed RNG `sampling.uniforms` keyed by tensors).
  masks          event / ending legality and forcing as dense [h_cap, ...] tables indexed by r.
  forcing        every slot's nearest legal codeword is computed each row and selected with
                 `where(f_mask[r])` (no per-row Python list of forced slots); a forced event the same.
                 Unforced queries use a graph without that work.
  relations      the ball-player relation features with DEVICE index tensors.
  outputs        engine-level buffers [B_max + 1, h_cap, ...]; each bucket row scatters into them
                 by global sample id; row B_max is a scratch row for padding slots.

MEMORY: the KV cache lives in two ping-pong pools (a compaction gathers the rows written so far of the
alive samples from one into the other, in a single pass). A bucket of b samples in a pool of C
sample-rows gets T_cap = min(h_cap + P, C // b) rows. A query that would overflow raises.
"""
from __future__ import annotations

import time

import numpy as np

from . import sampling as SA


def _pow2_at_least(c: int, floor: int) -> int:
    b = floor
    while b < c:
        b *= 2
    return b


def _bucket_at_least(c: int, floor: int) -> int:
    """Smallest ladder size >= c; ladder = floor * 2^k and 1.5 * floor * 2^k."""
    b = floor
    while True:
        if b >= c:
            return b
        h = (b * 3) // 2
        if b < h < 2 * b and h >= c:
            return h
        b *= 2


def _ladder_below(floor: int, below: int):
    out = []
    b = floor
    while b < below:
        out.append(b)
        h = (b * 3) // 2
        if b < h < 2 * b and h < below:
            out.append(h)
        b *= 2
    return out


# ---------------------------------------------------------------------- single-pass KV row gather
_GATHER_KERNEL = None
_GATHER_TRIED = False


def _get_gather_kernel():
    global _GATHER_KERNEL, _GATHER_TRIED
    if _GATHER_TRIED:
        return _GATHER_KERNEL
    _GATHER_TRIED = True
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _kv_gather_rows(src, dst, idx, NH, L, TS, TD, START, BLOCK: tl.constexpr):
            pid0 = tl.program_id(0)
            pid1 = tl.program_id(1)
            i = pid0 // NH
            j = pid0 % NH
            s = tl.load(idx + i).to(tl.int64)
            offs = pid1 * BLOCK + tl.arange(0, BLOCK)
            m = offs < L
            src_base = (s * NH + j) * TS
            dst_base = (i.to(tl.int64) * NH + j) * TD
            v = tl.load(src + src_base + START + offs, mask=m)
            tl.store(dst + dst_base + START + offs, v, mask=m)

        _GATHER_KERNEL = (_kv_gather_rows, triton)
    except Exception:
        _GATHER_KERNEL = None
    return _GATHER_KERNEL


class GraphEngine:
    def __init__(self, model, codebooks, *, h_cap: int, B_max: int = 1024, floor: int = 4,
                 pool_rows=(1024 * 128, 512 * 245), compile: bool = True, compile_mode: str | None = None,
                 tf32: bool = False, plain_rollouts: bool = False, stable_kv: bool = False,
                 fine_buckets: bool = False, fused_sampling: bool = False, shared_snap: bool = False,
                 broadcast_inputs: bool = False, async_compaction: bool = False, reuse_pos_embedding: bool = False,
                 sync_interval: int = 4, bucket_step: int = 64, fused_row_writes: bool = False):
        import torch
        from .fast import FastEngine
        self.fe = fe = FastEngine(model, codebooks)
        self.eng, self.m = fe.base, model
        m = model
        if m.geo_mlp is not None or getattr(m, "hold_emb", None) is not None:
            raise ValueError("geometry / possession models are not supported by the graph engine")
        self.V = self.eng.V
        self.dev = fe.base.dev
        self.h_cap, self.B_max, self.floor = int(h_cap), int(B_max), int(floor)
        self.P = int(getattr(m.cfg, "prefix_len", 0) or 0)
        self.T_full = self.h_cap + self.P
        self.N, self.E, self.H, self.dh, self.d = fe.N, fe.E, fe.H, fe.dh, fe.d
        self.n_time = sum(w["time"] for w in fe.W)
        dev = self.dev
        self.kv_dtype = self._kv_cache_dtype(fe.bf)
        if shared_snap and not stable_kv:
            raise ValueError("shared snap requires stable KV")
        if async_compaction and not stable_kv:
            raise ValueError("asynchronous compaction requires stable KV")
        self.async_compaction = bool(async_compaction)
        self.broadcast_inputs = bool(broadcast_inputs)
        self.reuse_pos_embedding = bool(reuse_pos_embedding)
        self.fused_row_writes = bool(fused_row_writes)
        self.shared_snap = bool(shared_snap)
        self.snap = None
        self.stable_kv = bool(stable_kv)
        self.fine_buckets = bool(fine_buckets)
        if sync_interval < 1 or bucket_step not in (16, 32, 64, 128):
            raise ValueError("expected a positive sync interval and bucket step of 16, 32, 64, or 128")
        self.sync_interval, self.bucket_step = int(sync_interval), int(bucket_step)
        self.pool_rows = tuple(int(p) for p in pool_rows)
        if self.stable_kv:
            rows = self.B_max * self.T_full
            if rows > sum(self.pool_rows):
                raise ValueError(f"stable KV needs {rows} sample-rows, budget is {sum(self.pool_rows)}")
            self.pool_rows = (rows,)
        self.pools = [[[torch.empty(pr * self.N * self.H * self.dh, device=dev, dtype=self.kv_dtype)
                        for _ in range(2)]
                       for _ in range(self.n_time)] for pr in self.pool_rows]     # separate storages: no aliasing
        from importlib import import_module
        RL = import_module(type(m).__module__.rsplit(".", 1)[0] + ".relations")
        ball, off, dfn = RL.layout()
        self.rel = {"ball": int(ball), "off": torch.as_tensor(off, device=dev),
                    "dfn": torch.as_tensor(dfn, device=dev), "pl": torch.as_tensor(list(off) + list(dfn), device=dev),
                    "S": float(RL.REL_SCALE)}
        V, E, H_ = self.V, self.E, self.h_cap
        self.t_ev_mask = torch.zeros(H_, V.N_PHASE, V.N_EVENT, dtype=torch.bool, device=dev)
        self.t_term_mask = torch.zeros(H_, V.N_PHASE, V.N_TERM, dtype=torch.bool, device=dev)
        self.t_f_mask = torch.zeros(H_, E, dtype=torch.bool, device=dev)
        self.t_f_xy = torch.zeros(H_, E, 2, device=dev)
        self.t_f_ev = torch.full((H_,), -1, dtype=torch.long, device=dev)
        self.s_n = torch.zeros(1, dtype=torch.long, device=dev)
        self.s_r = torch.zeros(1, dtype=torch.long, device=dev)
        self.s_seed = torch.zeros((), dtype=torch.long, device=dev)
        self.s_invt = torch.ones((), device=dev)
        self.trans = torch.as_tensor(V.TRANSITION, device=dev, dtype=torch.long)
        Bp = self.B_max + 1
        self.out = {"pos": torch.zeros(Bp, H_ + 1, E, 2, device=dev),
                    "tokens": torch.full((Bp, H_, E), -1, dtype=torch.long, device=dev),
                    "ok": torch.zeros(Bp, H_, E, dtype=torch.bool, device=dev),
                    "term_prob": torch.zeros(Bp, H_, V.N_TERM, device=dev),
                    "event": torch.full((Bp, H_), -1, dtype=torch.long, device=dev),
                    "phase": torch.full((Bp, H_ + 1), V.PHASE_START, dtype=torch.long, device=dev),
                    "event_prob": torch.zeros(Bp, H_, V.N_EVENT, device=dev),
                    "force_resid": torch.full((Bp, H_, E), float("nan"), device=dev),
                    "T_hat": torch.full((Bp,), H_, dtype=torch.long, device=dev),
                    "term": torch.zeros(Bp, dtype=torch.long, device=dev)}
        self.s_R = torch.zeros(1, dtype=torch.long, device=dev)
        self.h = {"tokens": torch.zeros(Bp, H_, E, dtype=torch.long, device=dev),
                  "ok": torch.zeros(Bp, H_, E, dtype=torch.bool, device=dev),
                  "pos": torch.zeros(Bp, H_ + 1, E, 2, device=dev),
                  "event": torch.zeros(Bp, H_, dtype=torch.long, device=dev),
                  "phase": torch.zeros(Bp, H_ + 1, dtype=torch.long, device=dev)}
        self.graphs: dict = {}
        self._fresh: dict = {}
        self.gpool = torch.cuda.graph_pool_handle()
        from .kernels import register_ops
        register_ops()
        self.compiled = bool(compile)
        self.plain_rollouts = bool(plain_rollouts)
        self._slot_to_player = None
        if fused_sampling:
            from .sample_agents import make_slot_map, register_ops as register_sampling
            register_sampling()
            self._slot_to_player = make_slot_map(fe.player_slots, self.E)
        self.tf32 = bool(tf32)
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
        self._core_fn = torch.compile(self._core, dynamic=True, mode=compile_mode) if compile else self._core
        self.pre = None
        self.capture_s = 0.0

    # ------------------------------------------------------------------ buckets
    def _kv_cache_dtype(self, default):
        return default

    def _cache_views(self, b: int, pool: int):
        if self.stable_kv:
            b, pool = self.B_max, 0
        T = min(self.T_full, self.pool_rows[pool] // b)
        n = b * self.N * self.H * T * self.dh
        if T < 1:
            raise ValueError("pool too small")
        views, ti = [], 0
        for w in self.fe.W:
            if not w["time"]:
                views.append(None)
                continue
            Kp, Vp = self.pools[pool][ti][0], self.pools[pool][ti][1]
            views.append((Kp[:n].view(b * self.N, self.H, T, self.dh), Vp[:n].view(b * self.N, self.H, T, self.dh)))
            ti += 1
        return views, T

    def _new_state(self, b: int, *, decode: bool = True) -> dict:
        import torch
        dev, E, N, d, V = self.dev, self.E, self.N, self.d, self.V
        state = {"prev_tok": torch.zeros(b, E, dtype=torch.long, device=dev),
                "prev_ok": torch.zeros(b, E, dtype=torch.bool, device=dev),
                "pos_now": torch.zeros(b, E, 2, device=dev), "pos_prev": torch.zeros(b, E, 2, device=dev),
                "pos_prev2": torch.zeros(b, E, 2, device=dev),
                "cur_phase": torch.full((b,), V.PHASE_START, dtype=torch.long, device=dev),
                "prev_event": torch.full((b,), V.EVENT_NONE, dtype=torch.long, device=dev),
                "alive": torch.zeros(b, dtype=torch.bool, device=dev),
                "T_hat": torch.full((b,), self.h_cap, dtype=torch.long, device=dev),
                "term": torch.zeros(b, dtype=torch.long, device=dev),
                "gid": torch.full((b,), self.B_max, dtype=torch.long, device=dev),
                "sid": torch.zeros(b, dtype=torch.long, device=dev),
                "bos": torch.zeros(b, dtype=torch.bool, device=dev),
                "ident": torch.zeros(b, N, d, device=dev), "aux": torch.zeros(b, 2, d, device=dev)}
        if decode and self.reuse_pos_embedding:
            state["pos_embedding"] = torch.zeros(b, E, d, device=dev)
        return state

    def bucket(self, b: int, pool: int, forced: bool, *, plain: bool = False, snap: bool = False):
        """-> (graph, state, cache views, T_cap); captured on first use."""
        import torch
        if self.stable_kv:
            pool = 0
        key = (b, pool, forced, plain, True) if snap else (b, pool, forced, True) if plain else (b, pool, forced)
        if key in self.graphs:
            return self.graphs[key]
        t0 = time.time()
        if snap:
            self._snap_graph()
            _, st, cache, T = self.bucket(b, pool, forced, plain=plain)
        else:
            st = self._new_state(b)
            cache, T = self._cache_views(b, pool)
        self.s_n.fill_(0)
        self.s_r.fill_(0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                self._row(st, cache, b, forced, plain, snap)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.gpool), torch.no_grad():
            self._row(st, cache, b, forced, plain, snap)
        torch.cuda.synchronize()
        self.graphs[key] = (g, st, cache, T)
        self.capture_s += time.time() - t0
        return self.graphs[key]

    def _prefix_graph(self):
        """Trunk-only graph at B 1 over a private (P + 1)-row cache: the shared pre-snap rows."""
        import torch
        if self.pre is not None:
            return self.pre
        st = self._new_state(1, decode=False)
        T = self.P + 1
        cache = [(torch.zeros(self.N, self.H, T, self.dh, device=self.dev, dtype=self.kv_dtype),
                  torch.zeros(self.N, self.H, T, self.dh, device=self.dev, dtype=self.kv_dtype)) if w["time"] else None
                 for w in self.fe.W]

        def body():
            x = self._grid(st)
            for bi in range(self.fe.ls):
                w = self.fe.W[bi]
                if w["time"]:
                    x = self._time(w, x, cache[bi][0], cache[bi][1])
                else:
                    x, _ = self._space(w, x, 1, self.fe.grid_mask)
        self.s_n.fill_(0)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                body()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.gpool), torch.no_grad():
            body()
        torch.cuda.synchronize()
        self.pre = (g, st, cache)
        return self.pre

    def _snap_graph(self):
        """Capture the common first grid and heads over the single-play prefix cache."""
        import torch
        if self.snap is not None:
            return self.snap
        _, state, cache = self._prefix_graph()

        def forward():
            x_pre = self._trunk(state, cache, indexed=False)
            x_out, saved = self._last(x_pre, 1)
            return x_pre.view(1, self.N, self.d), saved, self.fe.heads(x_out)

        self.s_n.fill_(0)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            x, qkv, logits = forward()
            x_buf = x.clone()
            saved_buf = tuple(t.clone() for t in qkv)
            head_buf = {k: t.clone() for k, t in logits.items()}

        def body():
            x, qkv, logits = forward()
            x_buf.copy_(x)
            for dst, value in zip(saved_buf, qkv):
                dst.copy_(value)
            for key, value in logits.items():
                head_buf[key].copy_(value)

        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.gpool), torch.no_grad():
            body()
        torch.cuda.synchronize()
        self.snap = (graph, x_buf, saved_buf, head_buf)
        return self.snap

    def _trunk(self, state, cache, *, indexed: bool):
        fe = self.fe
        b = state["alive"].shape[0]
        x = self._grid(state)
        cache_args = {"gid": state["gid"]} if indexed else {}
        for bi in range(fe.ls):
            w = fe.W[bi]
            if w["time"]:
                x = self._time(w, x, cache[bi][0], cache[bi][1], **cache_args)
            else:
                x, _ = self._space(w, x, b, fe.grid_mask)
        return x

    # ------------------------------------------------------------------ the graphed row
    def _relation_add(self, pos, prev):
        import torch
        m, R = self.m, self.rel
        S = R["S"]
        b = pos[:, R["ball"]]
        vb = b - prev[:, R["ball"]]
        parts = []
        for side in (R["off"], R["dfn"]):
            p = pos[:, side]
            v = p - prev[:, side]
            dxy = p - b.unsqueeze(-2)
            dist = torch.linalg.norm(dxy, dim=-1, keepdim=True)
            f = torch.cat([dxy / S, dist / S, v - vb.unsqueeze(-2)], dim=-1)
            order = torch.argsort(dist[..., 0], dim=-1, stable=True)
            parts.append(torch.gather(f, -2, order.unsqueeze(-1).expand_as(f)))
        fb = torch.cat(parts, dim=-2).flatten(-2)
        p = pos[:, R["pl"]]
        v = p - prev[:, R["pl"]]
        dxy = b.unsqueeze(-2) - p
        dist = torch.linalg.norm(dxy, dim=-1, keepdim=True)
        fp = torch.cat([dxy / S, dist / S, vb.unsqueeze(-2) - v], dim=-1)
        hb = m.rel_ball(fb).unsqueeze(-2)
        hp = m.rel_player(fp) if m.rel_player is not None else hb.new_zeros(fp.shape[:-1] + (self.d,))
        return torch.cat([hb, hp], dim=-2)

    def _grid(self, st):
        import torch
        m, MO = self.m, self.eng.MO
        ids = m._token_ids(st["prev_tok"].unsqueeze(1), st["prev_ok"].unsqueeze(1))[:, 0]
        if not m.cfg.prev_token_input:
            ids = torch.full_like(ids, m.BOS)
        else:
            ids = torch.where(st["bos"].view(-1, 1), torch.full_like(ids, m.BOS), ids)
        pos_embedding = st.get("pos_embedding")
        if pos_embedding is None:
            pos_embedding = m.pos_mlp(MO.normalise_positions(st["pos_now"]))
        g = m.tok(ids) + pos_embedding
        if m.rel_ball is not None:
            g = g + self._relation_add(st["pos_now"], st["pos_prev"]).to(g.dtype)
        parts = [g, m._phase_input(st["cur_phase"], st["prev_event"]).unsqueeze(1), st["aux"]]
        return (st["ident"] + torch.cat(parts, dim=1)).reshape(-1, self.d).float()

    def _time(self, w, x, Kc, Vc, gid=None):
        from .kernels import decode_attention
        fe = self.fe
        M = x.shape[0]
        q, k, v = fe._qkv(w, x)
        c, s = fe.cos[self.s_n], fe.sin[self.s_n]
        q, k = self._rope(q, c, s), self._rope(k, c, s)
        import torch
        o = torch.ops.fastgen.kv_attend(q, k, v, Kc, Vc, self.s_n, gid, self.N)
        x = x + o.reshape(M, self.d) @ w["o"].t()
        return fe._ffn(w, x)

    def _space(self, w, x, b, mask, keep: bool = False):
        """A space block (overridden by `fused_engine.FusedGraphEngine`)."""
        return self.fe._space(w, x, b, mask, keep=keep)

    def _last(self, x_pre, b):
        """Block ls on grid keys -> (x_out [B, N, d], (q, k, v) [B, H, N, dh]) for the readout."""
        return self.fe.last(x_pre, b)

    def _rope(self, x, c, s):
        import torch
        x = x.float()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2).to(self.fe.bf)

    def _row(self, st, cache, b: int, forced: bool, plain: bool = False, snap: bool = False):
        """One graphed row = the compiled pure part (`_core`) + an eager epilogue of in-place writes."""
        import torch
        c = self._core_fn(st, cache, forced, plain, snap)
        o = self.out
        if self.fused_row_writes:
            from .row_writes import write_row
            if write_row(o, st, self.s_r, c, forced):
                if "pos_embedding" in st:
                    st["pos_embedding"].copy_(c["pos_embedding"])
                return
        gid, rr, alive = st["gid"], self.s_r.expand(b), st["alive"]
        o["pos"].index_put_((gid, rr + 1), c["new_pos"])
        o["tokens"].index_put_((gid, rr), c["out_tok"])
        o["ok"].index_put_((gid, rr), c["out_ok"])
        o["event_prob"].index_put_((gid, rr), c["ep"])
        o["event"].index_put_((gid, rr), c["out_ev"])
        o["phase"].index_put_((gid, rr + 1), c["out_ph"])
        o["term_prob"].index_put_((gid, rr), c["tp"])
        if forced:
            o["force_resid"].index_put_((gid, rr), c["resid"])
        st["T_hat"].copy_(c["T_hat"])
        st["term"].copy_(c["term"])
        st["pos_prev2"].copy_(st["pos_prev"])
        st["pos_prev"].copy_(st["pos_now"])
        st["pos_now"].copy_(c["new_pos"])
        if "pos_embedding" in st:
            st["pos_embedding"].copy_(c["pos_embedding"])
        st["prev_tok"].copy_(c["tok"])
        st["prev_ok"].copy_(c["ok"])
        st["prev_event"].copy_(c["ev"])
        st["cur_phase"].copy_(c["cur_next"])
        st["alive"].copy_(c["alive_next"])
        st["bos"].zero_()
        del alive

    def _core(self, st, cache, forced: bool, plain: bool = False, snap: bool = False) -> dict:
        import torch
        fe, eng, V = self.fe, self.eng, self.V
        E = self.E
        b = st["alive"].shape[0]
        r = self.s_r
        if snap:
            _, x, qkv, logits = self.snap
            x_pre = x.expand(b, -1, -1)
            saved = tuple(value.expand(b, -1, -1, -1) for value in qkv)
            hd = {key: value.expand(b, *value.shape[1:]) for key, value in logits.items()}
        else:
            x_pre = self._trunk(st, cache, indexed=self.stable_kv)
            x_out, saved = self._last(x_pre, b)
            hd = fe.heads(x_out)
        u = _uniforms_t(self.s_seed, st["sid"], r, fe.streams_agents)
        if self._slot_to_player is not None:
            tok = torch.ops.fastgen.sample_agent_tokens(
                hd["player"], hd["ball"], self._slot_to_player, fe.bad_agents, u, self.s_invt)
        else:
            lg = torch.empty(b, E, hd["player"].shape[-1], device=self.dev)
            lg[:, fe.player_slots] = hd["player"]
            lg[:, fe.ball] = hd["ball"]
            lg.masked_fill_(fe.bad_agents, float("-inf"))
            tok = _icdf(lg, u, self.s_invt)
        pos_now = st["pos_now"]
        emit_pos = pos_now + fe.C_agents[torch.arange(E, device=self.dev), tok]
        cur = st["cur_phase"]
        evm = self.t_ev_mask.index_select(0, r)[0]
        le = hd["event"].masked_fill(~evm[cur], float("-inf"))
        ev = _icdf(le, _uniforms_t(self.s_seed, st["sid"], r, fe.streams_ev)[:, 0], self.s_invt)
        if not plain:
            f_ev = self.t_f_ev.index_select(0, r)
            ev = torch.where(f_ev >= 0, f_ev.expand_as(ev), ev)
        resid = None
        if forced:
            fm = self.t_f_mask.index_select(0, r)
            tgt = self.t_f_xy.index_select(0, r)
            dd = torch.linalg.norm((tgt - pos_now).unsqueeze(-2) - eng.Cp, dim=-1)
            ftok = dd.masked_fill(eng.bad_p, float("inf")).argmin(-1)
            fpos = pos_now + eng.Cp[ftok]
            tok = torch.where(fm, ftok, tok)
            emit_pos = torch.where(fm.unsqueeze(-1), fpos, emit_pos)
            resid = torch.where(fm, torch.linalg.norm(fpos - tgt, dim=-1), torch.full_like(fpos[..., 0], float("nan")))
        ph_next = self.trans[cur, ev]
        ok = torch.ones(b, E, dtype=torch.bool, device=self.dev)
        rr = r.expand(b)
        if not plain:
            gid = st["gid"]
            rep = r < self.s_R
            tok = torch.where(rep, self.h["tokens"][gid, rr], tok)
            ok = torch.where(rep, self.h["ok"][gid, rr], ok)
            emit_pos = torch.where(rep.view(1, 1, 1), self.h["pos"][gid, rr + 1], emit_pos)
            ev = torch.where(rep, self.h["event"][gid, rr], ev)
            ph_next = torch.where(rep, self.h["phase"][gid, rr + 1], ph_next)
        erow = {"emit_tokens": tok, "emit_ok": ok, "emit_filled": torch.ones_like(ok), "emit_pos": emit_pos,
                "emit_event": ev, "emit_phase": ph_next,
                "emit_phase_filled": torch.ones(b, dtype=torch.bool, device=self.dev)}
        K = {"ident": st["ident"], "aux": st["aux"]}
        pos_embedding = None
        if "pos_embedding" in st:
            pos_embedding = self.m.pos_mlp(eng.MO.normalise_positions(emit_pos))
            emission = eng.emission(erow, K, position_embedding=pos_embedding)
        else:
            emission = eng.emission(erow, K)
        tl = fe.readout(x_pre, saved, emission, b)
        tm = self.t_term_mask.index_select(0, r)[0]
        tlm = tl.masked_fill(~tm[ph_next], float("-inf"))
        term = _icdf(tlm, _uniforms_t(self.s_seed, st["sid"], r, fe.streams_term)[:, 0], self.s_invt)
        alive = st["alive"]
        fired = alive & (term > 0)
        if not plain:
            fired = fired & ~rep
        a1 = alive.view(b, 1)
        alive_next = alive & ~fired
        out = {"new_pos": torch.where(alive.view(b, 1, 1), emit_pos, pos_now),
               "out_tok": torch.where(a1, tok, torch.full_like(tok, -1)), "out_ok": a1 & ok,
               "ep": torch.where(a1, torch.softmax(le * self.s_invt, -1), 0.0),
               "out_ev": torch.where(alive, ev, torch.full_like(ev, -1)),
               "out_ph": torch.where(alive, ph_next, cur),
               "tp": torch.where(a1, torch.softmax(tl, -1), 0.0),
               "T_hat": torch.where(fired, rr + 1, st["T_hat"]), "term": torch.where(fired, term, st["term"]),
               "tok": tok, "ok": ok, "ev": ev, "cur_next": torch.where(alive_next, ph_next, cur),
               "alive_next": alive_next}
        if pos_embedding is not None:
            out["pos_embedding"] = torch.where(alive.view(b, 1, 1), pos_embedding, st["pos_embedding"])
        if resid is not None:
            if not plain:
                resid = torch.where(rep, torch.full_like(resid, float("nan")), resid)
            out["resid"] = torch.where(a1, resid, torch.full_like(resid, float("nan")))
        return out

    # ------------------------------------------------------------------ query
    def _load_tables(self, force, legal_terminals):
        import torch
        V = self.V
        if force is not None:
            self.t_ev_mask.copy_(torch.as_tensor(force["ev_mask"][:self.h_cap], device=self.dev, dtype=torch.bool))
            self.t_term_mask.copy_(torch.as_tensor(force["term_mask"][:self.h_cap], device=self.dev, dtype=torch.bool))
            self.t_f_mask.copy_(torch.as_tensor(force["f_mask"][:self.h_cap], device=self.dev, dtype=torch.bool))
            self.t_f_xy.copy_(torch.as_tensor(force["f_xy"][:self.h_cap], device=self.dev, dtype=torch.float32))
            self.t_f_ev.copy_(torch.as_tensor(force["f_ev"][:self.h_cap], device=self.dev, dtype=torch.long))
            if bool(self.t_f_mask[:, self.m.ball_slot].any()):
                raise ValueError("ball forcing is not implemented (stage v2)")
            return bool(self.t_f_mask.any())
        self.t_ev_mask.copy_(torch.as_tensor(V.legal_events(), device=self.dev, dtype=torch.bool).expand_as(self.t_ev_mask))
        self.t_term_mask.copy_(torch.as_tensor(legal_terminals, device=self.dev, dtype=torch.bool).expand_as(self.t_term_mask))
        self.t_f_mask.zero_()
        self.t_f_ev.fill_(-1)
        return False

    def _select_shared_prefix(self, shared: bool, extra_rows: int = 0) -> bool:
        return False

    def _prefill_unshared(self, cache, pt, pok, ppos, ctx, constants, batch_size):
        import torch
        fe, V, dev = self.fe, self.V, self.dev
        start = torch.full((batch_size,), V.PHASE_START, dtype=torch.long, device=dev)
        none = torch.full((batch_size,), V.EVENT_NONE, dtype=torch.long, device=dev)
        for k in range(self.P):
            row = {"tokens_prev": pt[:, k - 1] if k else torch.zeros_like(pt[:, 0]),
                   "prev_ok": pok[:, k - 1] if k else torch.zeros_like(pok[:, 0]),
                   "pos_now": ppos[:, k], "pos_prev": ppos[:, max(k - 1, 0)],
                   "pos_prev2": ppos[:, max(k - 2, 0)], "ctx": ctx, "phase_now": start, "event_prev": none}
            fe.trunk(fe.grid_input(row, constants, k), cache, k, batch_size)

    def _decode_buckets(self, B0: int):
        sizes = _ladder_below(self.floor, B0)
        if self.fine_buckets:
            step = self.bucket_step
            first = max(128, ((self.floor + step - 1) // step) * step)
            sizes = sorted(set(sizes).union(range(first, B0, step)))
        return sizes

    def warmup(self, B0: int, forced: bool = False) -> float:
        """Capture every bucket graph a B0-sample query can visit -- (B0, pool 0) and every ladder size
        below B0 (>= floor) in both pools -- so capture time is excluded from query latency."""
        t0 = time.time()
        self._prefix_graph()
        plain = self.plain_rollouts and not forced
        self.bucket(B0, 0, forced, plain=plain)
        if self.shared_snap:
            self.bucket(B0, 0, forced, plain=plain, snap=True)
        for b in self._decode_buckets(B0):
            for pool, pool_rows in enumerate(self.pool_rows):
                if pool_rows // b > self.P:
                    self.bucket(b, pool, forced, plain=plain)
                    self._fresh_state(b)
        if not self.stable_kv:
            _get_gather_kernel()
        return time.time() - t0

    def generate(self, batch: dict, *, seed: int = 0, sample_id=None, hist: dict | None = None,
                 force: dict | None = None, temperature: float = 1.0, sync_every: int | None = None,
                 legal_terminals=None, to_numpy: bool = False, stop_after: int | None = None) -> dict:
        """stop_after: run only rows < stop_after (scoring a replayed history; outputs past it unset)."""
        import torch
        sync_every = self.sync_interval if sync_every is None else sync_every
        if sync_every < 1:
            raise ValueError("sync_every must be positive")
        with torch.no_grad():
            return self._generate(batch, seed, sample_id, hist, force, temperature, sync_every,
                                  legal_terminals, to_numpy, stop_after)

    def _generate(self, batch, seed, sample_id, hist, force, temperature, sync_every, legal_terminals, to_numpy,
                  stop_after=None):
        import torch
        from .fast import _is_shared
        fe, eng, V, m = self.fe, self.eng, self.V, self.m
        dev, E, N, P = self.dev, self.E, self.N, self.P
        if P == 0:
            raise ValueError("the graph engine assumes a pre-snap prefix (row 0 = BOS is not graphed)")
        B0 = int(batch["role_id"].shape[0])
        if B0 > self.B_max:
            raise ValueError(f"B {B0} > B_max {self.B_max}")
        if legal_terminals is None and force is None:
            from sim import legality as LG
            legal_terminals = LG.legal_terminals()
        forced = self._load_tables(force, legal_terminals)
        plain = (self.plain_rollouts and not forced and hist is None
                 and (force is None or not bool((self.t_f_ev >= 0).any())))
        self.s_seed.fill_(int(seed) & ((1 << 63) - 1))
        self.s_invt.fill_(1.0 / max(temperature, 1e-6))
        if sample_id is None:
            sample_id = torch.arange(B0, device=dev)
        sample_id = torch.as_tensor(sample_id, device=dev).long()
        for k, v in self.out.items():
            v.fill_({"tokens": -1, "event": -1, "phase": V.PHASE_START, "force_resid": float("nan"),
                     "T_hat": self.h_cap}.get(k, 0))
        o = self.out
        o["pos"][:B0, 0] = batch["pos"][:, 0].to(dev)
        role_id, side_id, ctx = batch["role_id"].to(dev), batch["side_id"].to(dev), batch["ctx"].to(dev)
        player = None
        if getattr(m, "player_in", None) is not None:
            player = {kk: batch[kk].to(dev) for kk in ("player_row", "player_feat", "player_pos") if kk in batch}
        shared_pre = _is_shared(batch, None)
        use_snap = shared_pre and self.shared_snap and (stop_after is None or stop_after > 0)
        separate_prefix = self._select_shared_prefix(shared_pre, int(use_snap))
        use_snap = use_snap and separate_prefix
        b_pre = 1 if shared_pre else B0
        K = eng.consts(role_id[:b_pre], side_id[:b_pre], ctx[:b_pre],
                       None if player is None else {k: v[:b_pre] for k, v in player.items()})

        g, st, cache, T_cap = self.bucket(B0, 0, forced, plain=plain)
        snap_row = self.bucket(B0, 0, forced, plain=plain, snap=True)[0] if use_snap else None
        b, pool = B0, 0
        st["ident"].copy_(K["ident"].expand(B0, -1, -1))
        st["aux"].copy_(K["aux"].expand(B0, -1, -1))
        st["gid"].copy_(torch.arange(B0, device=dev))
        st["sid"].copy_(sample_id)
        st["alive"].fill_(True)
        st["T_hat"].fill_(self.h_cap)
        st["term"].zero_()

        R = 0 if hist is None else int(hist["tokens"].shape[1])
        self.s_R.fill_(R)
        if R:
            if R >= self.h_cap:
                raise ValueError("history as long as h_cap")
            hp = hist["pos"].to(dev).float()
            if not torch.allclose(hp[:, 0], o["pos"][:B0, 0]):
                raise ValueError("history frame 0 is not this play's snap")
            if force is not None and (bool(self.t_f_mask[:R].any()) or bool((self.t_f_ev[:R] >= 0).any())):
                raise ValueError("forcing inside the replayed history")
            self.h["tokens"][:B0, :R] = hist["tokens"].to(dev).long().clamp(min=0)
            self.h["ok"][:B0, :R] = hist["ok"].to(dev).bool()
            self.h["pos"][:B0, :R + 1] = hp
            self.h["event"][:B0, :R] = hist["event"].to(dev).long().clamp(min=0)
            self.h["phase"][:B0, :R + 1] = hist["phase"].to(dev).long()

        pt = batch["pre_tokens"].to(dev).long()
        pok = batch["pre_ok"].to(dev).bool()
        ppos = batch["pre_pos"].to(dev).float()
        # Stable storage reserves all futures; only the current query's IDs need prefill.
        prefill_cache = cache
        if self.stable_kv and B0 < self.B_max and not separate_prefix:
            prefill_cache = [tuple(t[:B0 * N] for t in layer) if layer is not None else None
                             for layer in cache]
        if b_pre == 1:
            pg, pst, c_pre = self._prefix_graph()
            pst["ident"].copy_(K["ident"])
            pst["aux"].copy_(K["aux"])
            for k in range(P):
                pst["prev_tok"].copy_(pt[:1, k - 1] if k else torch.zeros_like(pt[:1, 0]))
                pst["prev_ok"].copy_(pok[:1, k - 1] if k else torch.zeros_like(pok[:1, 0]))
                pst["pos_now"].copy_(ppos[:1, k])
                pst["pos_prev"].copy_(ppos[:1, max(k - 1, 0)])
                pst["bos"].fill_(k == 0)
                self.s_n.fill_(k)
                pg.replay()
            if use_snap:
                pst["prev_tok"].copy_(pt[:1, P - 1])
                pst["prev_ok"].copy_(pok[:1, P - 1])
                pst["pos_now"].copy_(o["pos"][:1, 0])
                pst["pos_prev"].copy_(ppos[:1, P - 1])
                pst["bos"].zero_()
                self.s_n.fill_(P)
                self.snap[0].replay()
            if not separate_prefix:
                for (Kc, Vc), (K1, V1) in ((a, c) for a, c in zip(prefill_cache, c_pre) if a is not None):
                    Kc.view(B0, N, self.H, T_cap, self.dh)[:, :, :, :P] = K1.view(1, N, self.H, -1, self.dh)[:, :, :, :P]
                    Vc.view(B0, N, self.H, T_cap, self.dh)[:, :, :, :P] = V1.view(1, N, self.H, -1, self.dh)[:, :, :, :P]
        else:
            self._prefill_unshared(prefill_cache, pt, pok, ppos, ctx, K, B0)
        st["prev_tok"].copy_(pt[:, P - 1].expand(B0, -1))
        st["prev_ok"].copy_(pok[:, P - 1].expand(B0, -1))
        st["pos_now"].copy_(o["pos"][:B0, 0])
        if "pos_embedding" in st:
            st["pos_embedding"].copy_(m.pos_mlp(eng.MO.normalise_positions(st["pos_now"])))
        st["pos_prev"].copy_(ppos[:, P - 1].expand(B0, -1, -1))
        st["pos_prev2"].copy_(ppos[:, max(P - 2, 0)].expand(B0, -1, -1))
        st["cur_phase"].fill_(V.PHASE_START)
        st["prev_event"].fill_(V.EVENT_NONE)
        st["bos"].zero_()

        # ---- graphed rows, dropping ended samples at ladder buckets (pow2 and 1.5 x pow2)
        n_alive = B0
        log = [(0, B0)]
        r = 0
        r_end = self.h_cap if stop_after is None else min(self.h_cap, int(stop_after))
        while r < r_end:
            if P + r >= T_cap:
                raise RuntimeError(f"KV capacity: bucket {b} holds {T_cap} rows, {n_alive} samples alive at row {r}")
            self.s_n.fill_(P + r)
            self.s_r.fill_(r)
            (snap_row if r == 0 and snap_row is not None else g).replay()
            r += 1
            if r % sync_every == 0 or r == r_end:
                n_alive = int(st["alive"].sum())
                if n_alive == 0:
                    break
                nb = _bucket_at_least(n_alive, self.floor)
                if self.fine_buckets:
                    step = self.bucket_step
                    aligned = ((max(n_alive, self.floor) + step - 1) // step) * step
                    nb = min(nb, max(128, aligned))
                if nb < b:
                    g, st, cache, T_cap, b, pool = self._compact(
                        st, cache, b, pool, nb, P + r, forced, first_row=P if separate_prefix else 0,
                        plain=plain, alive_count=n_alive)
                    log.append((r, b))
        self._finish(st, B0)
        res = {k: v[:B0] for k, v in o.items()}
        nonterm = torch.zeros(B0 + 1, dtype=torch.bool, device=dev)
        nonterm.index_put_((st["gid"].clamp(max=B0),), st["alive"] & (st["gid"] < B0))
        res["nonterm"] = nonterm[:B0]
        res["hist_rows"] = R
        res["buckets"] = log
        if to_numpy:
            res = {k: (v.float().cpu().numpy() if k in ("pos", "term_prob", "event_prob") else v.cpu().numpy())
                   if torch.is_tensor(v) else v for k, v in res.items()}
        return res

    def _fresh_state(self, nb: int) -> dict:
        f = self._fresh.get(nb)
        if f is None:
            f = self._new_state(nb)
            self._fresh[nb] = f
        return f

    def _gather_kv(self, x, x2, idx, b, nb, c, n_rows, first_row=0):
        """Copy the live samples' private KV rows in one pass."""
        N, H, dh = self.N, self.H, self.dh
        T = x.shape[2]
        T2_ = x2.shape[2]
        kern = _get_gather_kernel()
        if kern is not None and x.is_cuda and x.is_contiguous() and x2.is_contiguous():
            fn, triton = kern
            NH = N * H
            L = (n_rows - first_row) * dh
            BLOCK = 1024
            grid = (c * NH, triton.cdiv(L, BLOCK))
            fn[grid](x, x2, idx, NH, L, T * dh, T2_ * dh, first_row * dh, BLOCK=BLOCK, num_warps=4)
            return
        rows = slice(first_row, n_rows)
        x2.view(nb, N, H, T2_, dh)[:c, :, :, rows] = x.view(b, N, H, T, dh)[idx, :, :, rows]

    def _compact(self, st, cache, b, pool, nb, n_rows, forced, *, first_row=0, plain=False, alive_count=None):
        import torch
        if self.async_compaction and alive_count is not None:
            c = alive_count
            idx = torch.nonzero_static(st["alive"], size=c).view(-1)
        else:
            idx = torch.nonzero(st["alive"], as_tuple=True)[0]
            c = int(idx.numel())
        self._writeback(st)
        npool = 0 if self.stable_kv else pool ^ 1
        g2, st2, cache2, T2 = self.bucket(nb, npool, forced, plain=plain)
        if n_rows >= T2 and not self.stable_kv:
            raise RuntimeError(f"KV capacity: bucket {nb} holds {T2} rows, need {n_rows}")
        fresh = self._fresh_state(nb)
        for k, v in st2.items():
            if c < nb:
                v[c:].copy_(fresh[k][c:])
            torch.index_select(st[k], 0, idx, out=v[:c]) if v[:c].is_contiguous() else v[:c].copy_(st[k][idx])
        if self.stable_kv:
            return g2, st2, cache2, T2, nb, npool
        idx = idx.contiguous()
        for a, a2 in zip(cache, cache2):
            if a is None:
                continue
            for x, x2 in zip(a, a2):
                if x.element_size() == 1:
                    x, x2 = x.view(torch.uint8), x2.view(torch.uint8)
                self._gather_kv(x, x2, idx, b, nb, c, n_rows, first_row)
        return g2, st2, cache2, T2, nb, npool

    def _writeback(self, st):
        o = self.out
        o["T_hat"].index_copy_(0, st["gid"], st["T_hat"])
        o["term"].index_copy_(0, st["gid"], st["term"])

    def _finish(self, st, B0: int):
        """Final bookkeeping: lengths / endings back to the global buffers; frames after each
        sample's end frozen at its end frame (positions) / final phase."""
        import torch
        self._writeback(st)
        o = self.out
        T = o["T_hat"][:B0]
        f = torch.arange(self.h_cap + 1, device=self.dev)
        after = f.unsqueeze(0) > T.unsqueeze(1)
        end_pos = o["pos"][torch.arange(B0, device=self.dev), T]
        o["pos"][:B0] = torch.where(after.view(B0, -1, 1, 1), end_pos.unsqueeze(1), o["pos"][:B0])
        end_ph = o["phase"][torch.arange(B0, device=self.dev), T]
        o["phase"][:B0] = torch.where(after, end_ph.unsqueeze(1), o["phase"][:B0])


# ---------------------------------------------------------------------- tensor-keyed RNG / sampling
def _uniforms_t(seed_t, sid, r_t, streams):
    """= `sampling.uniforms` with the seed and the row as 0-d device tensors (graph-capturable)."""
    x = sid.long().unsqueeze(-1) | (r_t << 20) | (streams.long().unsqueeze(0) << 32)
    s = SA._splitmix64(seed_t)
    z = SA._splitmix64(SA._splitmix64(x) ^ s)
    return (SA._lsr(z, 40).double() + 0.5).div(float(1 << 24)).float()


def _icdf(logits, u, inv_t):
    import torch
    p = torch.softmax(logits * inv_t, dim=-1)
    cdf = torch.cumsum(p, dim=-1)
    tgt = (u * cdf[..., -1]).unsqueeze(-1)
    idx = torch.searchsorted(cdf, tgt.contiguous(), right=True).squeeze(-1)
    return idx.clamp_(max=logits.shape[-1] - 1)
