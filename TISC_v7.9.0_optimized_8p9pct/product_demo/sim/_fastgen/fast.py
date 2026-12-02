# VENDORED from src/tisc_traj/fastgen/fast.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""STAGE 2: THE bf16 / BATCHED-SAMPLING ENGINE. Same model, same function in exact arithmetic as
`engine.py` (stage 1, bit-identical to the product loop); different numerics and RNG => validated
STATISTICALLY (`validate.py`), not bit-for-bit.

NUMERICS = TRAINING'S AUTOCAST SPLIT, with the weights pre-cast once: every block GEMM in bf16
(weights bf16, activations cast at the GEMM), the RESIDUAL STREAM fp32 (as under autocast, where
embeddings are fp32 and bf16 sub-layer outputs are added to it), every RMSNorm reduced in fp32,
attention in bf16 (SDPA), logits upcast to fp32 before softmax. Input encoders (token embedding,
position / relation / context MLPs, phase embeddings) run in fp32 through the model's own modules
(`engine.Engine.trunk` code) -- they are a few % of the FLOPs.

STRUCTURE PER GENERATED ROW (r >= R):
  trunk      blocks 0 .. ls-1 on B x N tokens. Time blocks WRITE their K/V into the cache in place
             at row index n and attend over [0, n] -- no per-pass copy of the cache (the vendored
             `torch.cat` was the large-batch cost, stage 0), and no "pending" (the trunk is shared,
             stage 1, so its K/V are final when computed).
  last       block ls on grid keys only. In the sampling pass of a one-group model every emission
             key is masked (`emission_visible_at(group 0)` is all False), so dropping those keys is
             exact; heads: player [B,22,V], ball [B,V], event [B,15].
  sample     ONE inverse-CDF draw per agent / event from hashed uniforms (`sampling.py`).
  force      every forced slot of the row at once (nearest legal codeword to target - position).
  readout    the ending logits need only the EVENT slot's output of block ls with the emission
             block filled: one query, keys = the grid K/V saved from `last` + K/V of the emission
             slots EVENT may see. ~1/26 of a block.

SHARED ROWS (`shared`, auto-detected): when every batch row is the same input (one play x B samples)
the 5 prefix rows and any replayed history rows are identical for all samples -- they are computed
ONCE at B = 1 and their K/V broadcast into the batch cache.

Not in stage 2 (stage 3): CUDA graphs, static-shape decode attention, dropping ended samples,
fused kernels. Hence still launch-bound at small batch.
"""
from __future__ import annotations

import numpy as np

from . import sampling as SA


class FastEngine:
    def __init__(self, model, codebooks, dtype=None):
        """dtype: GEMM / attention / KV precision (default bf16). float32 = the same code path at full
        precision -- the diagnostic that separates numerics from structure / RNG."""
        import torch
        from .engine import Engine
        self.base = Engine(model, codebooks)            # fp32 input encoders, masks, codebooks, checks
        m = self.m = model
        cfg = m.cfg
        if m.pair_nets is not None:
            raise ValueError("pair_bias models are not supported by the fast engine")
        self.bf = torch.bfloat16 if dtype is None else dtype
        self.d, self.H, self.dh, self.N, self.E = cfg.d_model, cfg.n_head, cfg.head_dim, m.n_slot, m.n_emit
        self.ls = self.base.ls
        TIME = self.base.MO.TIME
        self.W = []
        for blk in m.blocks:
            a = blk.attn
            if a.window is not None:
                raise ValueError("time_window models are not supported")
            w = {"time": blk.axis == TIME,
                 "n1": blk.n1.weight.detach().float(), "e1": blk.n1.eps,
                 "qkv": torch.cat([a.q.weight, a.k.weight, a.v.weight], 0).detach().to(self.bf).contiguous(),
                 "kv": torch.cat([a.k.weight, a.v.weight], 0).detach().to(self.bf).contiguous(),
                 "q": a.q.weight.detach().to(self.bf).contiguous(),
                 "o": a.o.weight.detach().to(self.bf).contiguous(),
                 "qn": a.q_norm.weight.detach().float(), "eq": a.q_norm.eps,
                 "kn": a.k_norm.weight.detach().float(), "ek": a.k_norm.eps,
                 "xn": None if a.extra_norm is None else a.extra_norm.weight.detach().float(),
                 "ex": None if a.extra_norm is None else a.extra_norm.eps,
                 "n2": blk.n2.weight.detach().float(), "e2": blk.n2.eps,
                 "gu": torch.cat([blk.ff.gate.weight, blk.ff.up.weight], 0).detach().to(self.bf).contiguous(),
                 "down": blk.ff.down.weight.detach().to(self.bf).contiguous()}
            self.W.append(w)
        self.d_ff = m.blocks[0].ff.gate.weight.shape[0]
        hd = m.heads
        self.Wp = hd.player.weight.detach().to(self.bf).contiguous()
        self.Wb = hd.ball.weight.detach().to(self.bf).contiguous()
        self.We = hd.event.weight.detach().to(self.bf).contiguous()
        self.Wt = hd.terminal.weight.detach().to(self.bf).contiguous()
        self.no = m.norm_out.weight.detach().float()
        self.eo = m.norm_out.eps
        dev = self.base.dev
        rope = next(blk.attn.rope for blk in m.blocks if blk.attn.rope is not None)
        self.T_rope = 1024
        f = torch.outer(torch.arange(self.T_rope, device=dev, dtype=torch.float32), rope.inv_freq.float().to(dev))
        self.cos, self.sin = f.cos(), f.sin()                     # [T, dh/2]
        # masks
        N = self.N
        gm = m.grid_mask4
        self.grid_mask = None if gm is None else gm.view(1, 1, N, N)
        self.last_mask = m.space_mask[:, :N].view(1, 1, N, N)    # sampling pass: grid keys only
        G = len(self.base.groups)
        assert not bool(self.base.smask[0][0, 0, :, N:].any()), "group-0 pass must see no emission"
        ev = m.event_slot
        rm = self.base.smask[G][0, 0, ev]                         # [2N] readout row of EVENT
        self.ev_vis = torch.nonzero(rm[N:], as_tuple=True)[0]      # emission slots EVENT may see
        self.ev_mask = torch.cat([rm[:N], rm[N:][self.ev_vis]]).view(1, 1, 1, -1)
        self.ev_slot, self.ps, self.ball = ev, m.phase_slot, m.ball_slot
        self.player_slots = torch.as_tensor(list(m.slot["offence"]) + list(m.slot["defence"]), device=dev)
        bad = torch.zeros(self.E, self.base.bad_p.shape[0], dtype=torch.bool, device=dev)
        bad[:] = self.base.bad_p
        bad[self.ball] = self.base.bad_b
        self.bad_agents = bad                                     # [23, V] by slot
        self.streams_agents = torch.arange(self.E, device=dev)
        self.streams_ev = torch.tensor([SA.STREAM_EVENT], device=dev)
        self.streams_term = torch.tensor([SA.STREAM_TERM], device=dev)
        # codeword tables by slot: [23, V, 2]
        self.C_agents = self.base.Cp.unsqueeze(0).repeat(self.E, 1, 1)
        self.C_agents[self.ball] = self.base.Cb

    # ------------------------------------------------------------------ primitives
    @staticmethod
    def _rms(x, w, eps):
        import torch
        x32 = x.float()
        return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w

    def _rope(self, x, n: int):
        """x [M, H, dh] bf16 at row n -> rotated, interleaved pairs (= model.RoPE), fp32 math."""
        import torch
        c, s = self.cos[n], self.sin[n]
        x = x.float()
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2).to(self.bf)

    def _ffn(self, w, x):
        import torch.nn.functional as F
        h = self._rms(x, w["n2"], w["e2"]).to(self.bf)
        g, u = (h @ w["gu"].t()).split(self.d_ff, dim=-1)
        return x + (F.silu(g) * u) @ w["down"].t()

    def _qkv(self, w, x):
        """x fp32 [..., d] -> q, k (normed), v bf16 [..., H, dh]."""
        h = self._rms(x, w["n1"], w["e1"]).to(self.bf)
        qkv = (h @ w["qkv"].t()).unflatten(-1, (3, self.H, self.dh))
        q = self._rms(qkv[..., 0, :, :], w["qn"], w["eq"]).to(self.bf)
        k = self._rms(qkv[..., 1, :, :], w["kn"], w["ek"]).to(self.bf)
        return q, k, qkv[..., 2, :, :]

    def _time(self, w, x, Kc, Vc, n: int):
        """x [M, d] fp32; Kc/Vc [M, H, T, dh] bf16; writes row n, attends over [0, n]."""
        import torch.nn.functional as F
        M = x.shape[0]
        q, k, v = self._qkv(w, x)
        q, k = self._rope(q, n), self._rope(k, n)
        Kc[:, :, n] = k
        Vc[:, :, n] = v
        o = F.scaled_dot_product_attention(q.unsqueeze(2), Kc[:, :, :n + 1], Vc[:, :, :n + 1])
        x = x + o.reshape(M, self.d) @ w["o"].t()
        return self._ffn(w, x)

    def _space(self, w, x, B: int, mask, keep: bool = False):
        """x [B*N, d] fp32. keep -> also return (q, k, v) [B, H, N, dh] for the readout."""
        import torch.nn.functional as F
        N = self.N
        q, k, v = self._qkv(w, x.view(B, N, self.d))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))           # [B, H, N, dh]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + o.transpose(1, 2).reshape(B * N, self.d) @ w["o"].t()
        x = self._ffn(w, x)
        return (x, (q, k, v)) if keep else (x, None)

    # ------------------------------------------------------------------ one row
    def grid_input(self, row: dict, K: dict, row_idx: int):
        """fp32 [B*N, d]: the grid row (= `Engine.trunk`'s input embedding)."""
        import torch
        b, m, MO = self.base, self.m, self.base.MO
        prev_ids = m._token_ids(row["tokens_prev"].unsqueeze(1), row["prev_ok"].unsqueeze(1))[:, 0]
        if row_idx == 0 or not m.cfg.prev_token_input:
            prev_ids = torch.full_like(prev_ids, m.BOS)
        g = m.tok(prev_ids) + m.pos_mlp(MO.normalise_positions(row["pos_now"]))
        if m.rel_ball is not None:
            g = g + m._relation_add(row["pos_now"], row["pos_prev"]).to(g.dtype)
        if m.geo_mlp is not None:
            g = g + m._geometry_add(row["pos_now"], row["pos_prev"], row["pos_prev2"], row["ctx"]).to(g.dtype)
        parts = [g, m._phase_input(row["phase_now"].long(), row["event_prev"].long()).unsqueeze(1),
                 K["aux"].to(g.dtype)]
        x = K["ident"] + torch.cat(parts, dim=1)
        del b
        return x.reshape(-1, self.d).float()

    def trunk(self, x, cache, n: int, B: int):
        for bi in range(self.ls):
            w = self.W[bi]
            if w["time"]:
                x = self._time(w, x, cache[bi][0], cache[bi][1], n)
            else:
                x, _ = self._space(w, x, B, self.grid_mask)
        return x

    def last(self, x_pre, B: int):
        """Block ls on grid keys -> (x_out [B, N, d] fp32, saved (q, k, v))."""
        x, qkv = self._space(self.W[self.ls], x_pre, B, self.last_mask, keep=True)
        return x.view(B, self.N, self.d), qkv

    def heads(self, x_out, players: bool = True) -> dict:
        h = self._rms(x_out, self.no, self.eo).to(self.bf)
        out = {"event": (h[:, self.ps] @ self.We.t()).float()}
        if players:
            out["player"] = (h[:, self.player_slots] @ self.Wp.t()).float()     # [B, 22, V]
            out["ball"] = (h[:, self.ball] @ self.Wb.t()).float()              # [B, V]
        return out

    def readout(self, x_pre, saved, emis, B: int):
        """EVENT slot of block ls with the emission block filled -> terminal logits [B, NT] fp32."""
        import torch
        import torch.nn.functional as F
        w = self.W[self.ls]
        q, k, v = saved
        ev = self.ev_slot
        e = self._rms(emis[:, self.ev_vis], w["xn"], w["ex"]).to(self.bf)       # [B, ne, d]
        kv = (e @ w["kv"].t()).unflatten(-1, (2, self.H, self.dh))
        ke = self._rms(kv[..., 0, :, :], w["kn"], w["ek"]).to(self.bf).transpose(1, 2)
        ve = kv[..., 1, :, :].transpose(1, 2)
        keys = torch.cat([k, ke], dim=2)
        vals = torch.cat([v, ve], dim=2)
        o = F.scaled_dot_product_attention(q[:, :, ev:ev + 1], keys, vals, attn_mask=self.ev_mask)
        xe = x_pre.view(B, self.N, self.d)[:, ev] + o.reshape(B, self.d) @ w["o"].t()
        xe = self._ffn(w, xe)
        h = self._rms(xe, self.no, self.eo).to(self.bf)
        return (h @ self.Wt.t()).float()

    def new_cache(self, B: int, T: int):
        import torch
        shape = (B * self.N, self.H, T, self.dh)
        return [(torch.empty(shape, device=self.base.dev, dtype=self.bf),
                 torch.empty(shape, device=self.base.dev, dtype=self.bf)) if w["time"] else None
                for w in self.W]


# ====================================================================== generation
def _is_shared(batch: dict, hist: dict | None) -> bool:
    import torch
    keys = ["pos", "pre_pos", "pre_tokens", "pre_ok", "role_id", "side_id", "ctx",
            "player_row", "player_feat", "player_pos"]
    for k in keys:
        v = batch.get(k)
        if torch.is_tensor(v) and v.shape[0] > 1:
            v0 = v[:, 0] if k == "pos" else v
            if v0.stride(0) == 0:
                v0 = v0[:1]
            if not bool((v0 == v0[:1]).all()):
                return False
    if hist is not None:
        for v in hist.values():
            if v.shape[0] > 1 and not bool((v == v[:1]).all()):
                return False
    return True


def generate(fe: FastEngine, batch: dict, *, h_cap: int, temperature: float = 1.0, decode_mask: bool = True,
             seed: int = 0, sample_id=None, hist: dict | None = None, force: dict | None = None,
             phase_consistent_terminal: bool = True, sync_every: int = 8, shared: bool | None = None,
             to_numpy: bool = True, legal_terminals=None) -> dict:
    """Outputs as `engine.generate` / the product loop. `sample_id` [B] (default arange(B)) keys the
    RNG: sample k of a query gets the same draws whatever the batch."""
    import torch
    with torch.no_grad():
        return _generate(fe, batch, h_cap=h_cap, temperature=temperature, decode_mask=decode_mask,
                         seed=seed, sample_id=sample_id, hist=hist, force=force,
                         phase_consistent_terminal=phase_consistent_terminal,
                         sync_every=max(1, int(sync_every)), shared=shared, to_numpy=to_numpy,
                         legal_terminals=legal_terminals)


def _generate(fe, batch, *, h_cap, temperature, decode_mask, seed, sample_id, hist, force,
              phase_consistent_terminal, sync_every, shared, to_numpy, legal_terminals):
    import torch
    from .engine import _fixup_after_break
    eng, m = fe.base, fe.m
    V = eng.V
    dev = eng.dev
    E, N = fe.E, fe.N
    Bn = batch["role_id"].shape[0]
    if sample_id is None:
        sample_id = torch.arange(Bn, device=dev)
    sample_id = torch.as_tensor(sample_id, device=dev).long()
    # the PREFIX is shared iff the inputs are; replayed rows iff the history is too. Deciding them
    # separately keeps a per-sample history replay (branching) on the SAME prefix computation as the
    # parent rollout, so a no-edit branch reproduces its parent bit for bit.
    shared_pre = _is_shared(batch, None) if shared is None else bool(shared)
    shared = shared_pre and (hist is None or _is_shared({}, hist)) if shared is None else bool(shared)
    b_pre = 1 if shared_pre else Bn
    b0 = 1 if shared else Bn                                     # batch size of the replayed rows

    pos = torch.zeros(Bn, h_cap + 1, E, 2, device=dev)
    pos[:, 0] = batch["pos"][:, 0].to(dev)
    role_id, side_id, ctx = batch["role_id"].to(dev), batch["side_id"].to(dev), batch["ctx"].to(dev)
    player = None
    if getattr(m, "player_in", None) is not None:
        player = {kk: batch[kk].to(dev) for kk in ("player_row", "player_feat", "player_pos") if kk in batch}
    K = eng.consts(role_id, side_id, ctx, player)
    K0 = {k: v[:b0] for k, v in K.items()}

    P = int(getattr(m.cfg, "prefix_len", 0) or 0)
    T_c = h_cap + P
    cache = fe.new_cache(Bn, T_c)
    alive = torch.ones(Bn, dtype=torch.bool, device=dev)
    T_hat = torch.full((Bn,), h_cap, dtype=torch.long, device=dev)
    term_cls = torch.zeros(Bn, dtype=torch.long, device=dev)
    o = {"pos": pos,
         "out_tok": torch.full((Bn, h_cap, E), -1, dtype=torch.long, device=dev),
         "out_ok": torch.zeros(Bn, h_cap, E, dtype=torch.bool, device=dev),
         "out_tp": torch.zeros(Bn, h_cap, V.N_TERM, device=dev),
         "out_ev": torch.full((Bn, h_cap), -1, dtype=torch.long, device=dev),
         "out_ph": torch.full((Bn, h_cap + 1), V.PHASE_START, dtype=torch.long, device=dev),
         "out_ep": torch.zeros(Bn, h_cap, V.N_EVENT, device=dev),
         "f_resid": torch.full((Bn, h_cap, E), float("nan"), device=dev)}
    out_tok, out_ok, out_tp, out_ev, out_ph, out_ep, f_resid = (o[kk] for kk in (
        "out_tok", "out_ok", "out_tp", "out_ev", "out_ph", "out_ep", "f_resid"))
    trans = torch.as_tensor(V.TRANSITION, device=dev, dtype=torch.long)
    cur_phase = torch.full((Bn,), V.PHASE_START, dtype=torch.long, device=dev)
    prev_event = torch.full((Bn,), V.EVENT_NONE, dtype=torch.long, device=dev)

    if force is not None:
        ev_mask = torch.as_tensor(force["ev_mask"], device=dev, dtype=torch.bool)
        term_mask = torch.as_tensor(force["term_mask"], device=dev, dtype=torch.bool)
        f_mask = torch.as_tensor(force["f_mask"], device=dev, dtype=torch.bool)
        f_xy = torch.as_tensor(force["f_xy"], device=dev, dtype=torch.float32)
        if ev_mask.shape[0] < h_cap or f_mask.shape[0] < h_cap:
            raise ValueError("compiled force arrays are shorter than h_cap")
        if bool(f_mask[:, m.ball_slot].any()):
            raise ValueError("ball forcing is not implemented (stage v2)")
        fm = f_mask.cpu().numpy()
        f_slots = {int(r): torch.as_tensor(np.nonzero(fm[r])[0], device=dev) for r in np.nonzero(fm.any(-1))[0]}
        f_ev_h = np.asarray(force["f_ev"])
    else:
        legal = torch.as_tensor(V.legal_events(), device=dev, dtype=torch.bool)
        ev_mask = legal.unsqueeze(0).expand(h_cap, -1, -1)
        if phase_consistent_terminal:
            if legal_terminals is None:
                from sim import legality as LG
                legal_terminals = LG.legal_terminals()
            tm = legal_terminals
        else:
            tm = np.ones((V.N_PHASE, V.N_TERM), bool)
        term_mask = torch.as_tensor(tm, device=dev, dtype=torch.bool).unsqueeze(0).expand(h_cap, -1, -1)
        f_xy, f_slots, f_ev_h = None, {}, None

    R = 0
    if hist is not None:
        h_tok = hist["tokens"].to(dev).long()
        h_ok = hist["ok"].to(dev).bool()
        h_pos = hist["pos"].to(dev).float()
        h_ev = hist["event"].to(dev).long()
        h_ph = hist["phase"].to(dev).long()
        R = int(h_tok.shape[1])
        if R > h_cap or h_pos.shape[1] != R + 1 or h_ev.shape[1] != R or h_ph.shape[1] != R + 1:
            raise ValueError("inconsistent history shapes")
        if not torch.allclose(h_pos[:, 0], pos[:, 0]):
            raise ValueError("history frame 0 is not this play's snap")
        if force is not None and (any(r < R for r in f_slots) or bool((np.asarray(f_ev_h[:R]) >= 0).any())):
            raise ValueError("forcing inside the replayed history")

    # ---- SHARED ROWS: prefix (+ replayed history) at batch b0, then broadcast into the batch cache
    c_pre = cache if b_pre == Bn else fe.new_cache(1, P + R + 1)
    c0 = c_pre if b0 == 1 else cache
    K_pre = {k: v[:b_pre] for k, v in K.items()}
    if P:
        pt = batch["pre_tokens"].to(dev).long()
        pok = batch["pre_ok"].to(dev).bool()
        ppos = batch["pre_pos"].to(dev).float()
        bp = b_pre
        start = torch.full((bp,), V.PHASE_START, dtype=torch.long, device=dev)
        none = torch.full((bp,), V.EVENT_NONE, dtype=torch.long, device=dev)
        for k in range(P):
            row = {"tokens_prev": pt[:bp, k - 1] if k else torch.zeros_like(pt[:bp, 0]),
                   "prev_ok": pok[:bp, k - 1] if k else torch.zeros_like(pok[:bp, 0]),
                   "pos_now": ppos[:bp, k], "pos_prev": ppos[:bp, max(k - 1, 0)],
                   "pos_prev2": ppos[:bp, max(k - 2, 0)], "ctx": ctx[:bp],
                   "phase_now": start, "event_prev": none}
            fe.trunk(fe.grid_input(row, K_pre, k), c_pre, k, bp)
        prev_tok, prev_ok = pt[:, P - 1], pok[:, P - 1]
    else:
        prev_tok = torch.zeros(Bn, E, dtype=torch.long, device=dev)
        prev_ok = torch.zeros(Bn, E, dtype=torch.bool, device=dev)

    def _hist(i: int):
        i = max(i, 0)
        return ppos[:, i] if i < P else pos[:, i - P]

    def _broadcast(n0: int):
        for (Kc, Vc), (K1, V1) in ((a, b) for a, b in zip(cache, c_pre) if a is not None):
            Kc.view(Bn, N, fe.H, T_c, fe.dh)[:, :, :, :n0] = K1.view(1, N, fe.H, -1, fe.dh)[:, :, :, :n0]
            Vc.view(Bn, N, fe.H, T_c, fe.dh)[:, :, :, :n0] = V1.view(1, N, fe.H, -1, fe.dh)[:, :, :, :n0]

    if b_pre < Bn and b0 == Bn:            # shared prefix, per-sample history: broadcast the prefix now
        _broadcast(P)
    for r in range(R):                                            # replayed rows (teacher-forced)
        sl = slice(0, b0)
        none0 = torch.full((b0,), V.EVENT_NONE, dtype=torch.long, device=dev)
        row = {"tokens_prev": prev_tok[sl], "prev_ok": prev_ok[sl], "pos_now": pos[sl, r],
               "pos_prev": _hist(P + r - 1)[sl], "pos_prev2": _hist(P + r - 2)[sl], "ctx": ctx[sl],
               "phase_now": cur_phase[sl], "event_prev": prev_event[sl] if r else none0}
        x_pre = fe.trunk(fe.grid_input(row, K0, P + r), c0, P + r, b0)
        x_out, saved = fe.last(x_pre, b0)
        hd = fe.heads(x_out, players=False)
        erow = {"emit_tokens": h_tok[sl, r], "emit_ok": h_ok[sl, r], "emit_filled": torch.ones_like(h_ok[sl, r]),
                "emit_pos": h_pos[sl, r + 1], "emit_event": h_ev[sl, r], "emit_phase": h_ph[sl, r + 1],
                "emit_phase_filled": torch.ones(b0, dtype=torch.bool, device=dev)}
        tl = fe.readout(x_pre, saved, eng.emission(erow, K0), b0)
        le = hd["event"].masked_fill(~ev_mask[r][h_ph[sl, r]], float("-inf"))
        out_ep[:, r] = torch.softmax(le / max(temperature, 1e-6), dim=-1).expand(Bn, -1) if b0 < Bn else \
            torch.softmax(le / max(temperature, 1e-6), dim=-1)
        out_tp[:, r] = torch.softmax(tl, dim=-1)
        pos[:, r + 1] = h_pos[:, r + 1]
        out_tok[:, r] = h_tok[:, r]
        out_ok[:, r] = h_ok[:, r]
        out_ev[:, r] = h_ev[:, r]
        out_ph[:, r + 1] = h_ph[:, r + 1]
        prev_tok, prev_ok = h_tok[:, r], h_ok[:, r]
        prev_event, cur_phase = h_ev[:, r], h_ph[:, r + 1]
    if b0 < Bn:                            # shared prefix + shared history: broadcast both at once
        _broadcast(P + R)
    del c_pre, c0

    # ---- GENERATED ROWS
    inv_t = 1.0 / max(temperature, 1e-6)
    rb = None
    for r in range(R, h_cap):
        pos_now = pos[:, r]
        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos_now, "pos_prev": _hist(P + r - 1),
               "pos_prev2": _hist(P + r - 2), "ctx": ctx, "phase_now": cur_phase, "event_prev": prev_event}
        x_pre = fe.trunk(fe.grid_input(row, K, P + r), cache, P + r, Bn)
        x_out, saved = fe.last(x_pre, Bn)
        hd = fe.heads(x_out)

        # sample every agent + the event, one draw each
        lg = torch.empty(Bn, E, hd["player"].shape[-1], device=dev)
        lg[:, fe.player_slots] = hd["player"]
        lg[:, fe.ball] = hd["ball"]
        if decode_mask:
            lg.masked_fill_(fe.bad_agents, float("-inf"))
        u = SA.uniforms(seed, sample_id, r, fe.streams_agents)                 # [B, 23]
        emit_tok = SA.inverse_cdf(lg, u, temperature)                          # [B, 23]
        emit_ok = torch.ones(Bn, E, dtype=torch.bool, device=dev)
        emit_pos = pos_now + fe.C_agents[torch.arange(E, device=dev), emit_tok]
        le = hd["event"].masked_fill(~ev_mask[r][cur_phase], float("-inf"))
        if f_ev_h is not None and int(f_ev_h[r]) >= 0:
            ev = torch.full((Bn,), int(f_ev_h[r]), dtype=torch.long, device=dev)
        else:
            ev = SA.inverse_cdf(le, SA.uniforms(seed, sample_id, r, fe.streams_ev)[:, 0], temperature)
        emit_ev, emit_ph = ev, trans[cur_phase, ev]

        S = f_slots.get(r)
        if S is not None:                                                       # forced agents, all at once
            tgt = f_xy[r, S].unsqueeze(0)                                        # [1, S, 2]
            disp = tgt - pos_now[:, S]                                           # [B, S, 2]
            dd = torch.linalg.norm(disp.unsqueeze(-2) - eng.Cp, dim=-1)          # [B, S, V]
            tok = dd.masked_fill(eng.bad_p, float("inf")).argmin(-1)
            emit_tok[:, S] = tok
            emit_pos[:, S] = pos_now[:, S] + eng.Cp[tok]
            f_resid[:, r, S] = torch.linalg.norm(emit_pos[:, S] - tgt, dim=-1)

        erow = {"emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos, "emit_event": emit_ev,
                "emit_phase": emit_ph, "emit_phase_filled": torch.ones(Bn, dtype=torch.bool, device=dev)}
        tl = fe.readout(x_pre, saved, eng.emission(erow, K), Bn)

        a1 = alive.view(Bn, 1)
        pos[:, r + 1] = torch.where(alive.view(Bn, 1, 1), emit_pos, pos_now)
        out_tok[:, r] = torch.where(a1, emit_tok, torch.full_like(emit_tok, -1))
        out_ok[:, r] = a1 & emit_ok
        out_ep[:, r] = torch.softmax(le * inv_t, dim=-1)
        out_ev[:, r] = torch.where(alive, emit_ev, torch.full_like(emit_ev, -1))
        out_ph[:, r + 1] = torch.where(alive, emit_ph, cur_phase)
        out_tp[:, r] = torch.softmax(tl, dim=-1)
        tlm = tl.masked_fill(~term_mask[r][emit_ph], float("-inf"))
        term = SA.inverse_cdf(tlm, SA.uniforms(seed, sample_id, r, fe.streams_term)[:, 0], temperature)
        fired = alive & (term > 0)
        T_hat = torch.where(fired, torch.full_like(T_hat, r + 1), T_hat)
        term_cls = torch.where(fired, term, term_cls)
        alive = alive & ~fired
        prev_tok, prev_ok = emit_tok, emit_ok
        prev_event, cur_phase = emit_ev, torch.where(alive, emit_ph, cur_phase)
        if (r + 1) % sync_every == 0 or r == h_cap - 1:
            if not bool(alive.any()):
                rb = int(T_hat.max()) - 1
                break
    if rb is not None:
        _fixup_after_break(o, rb)

    res = {"pos": pos, "T_hat": T_hat, "term": term_cls, "tokens": out_tok, "ok": out_ok,
           "term_prob": out_tp, "nonterm": alive, "event": out_ev, "phase": out_ph,
           "event_prob": out_ep, "force_resid": f_resid}
    if to_numpy:
        res = {kk: v.float().cpu().numpy() if kk in ("pos", "term_prob", "event_prob") else v.cpu().numpy()
               for kk, v in res.items()}
    res["hist_rows"] = R
    res["shared"] = {"prefix": bool(shared_pre), "history": bool(shared)}
    return res
