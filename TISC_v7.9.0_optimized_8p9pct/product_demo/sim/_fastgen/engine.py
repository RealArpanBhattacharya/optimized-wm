# VENDORED from src/tisc_traj/fastgen/engine.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""THE FAST GENERATOR. Stage 1 = EXACT restructuring of the product loop (`product_demo/sim/generate.py`
= `_vendor/rollout._generate` + forcing / history / row seeds): same inputs, same kernels, same RNG
draws in the same order => BIT-IDENTICAL outputs at the same batch size (gate: `parity.py`).

WHAT STAGE 1 CHANGES (and why each is exact):

  1. READOUT TRIMMING. The vendored loop runs TWO full 16-block passes per row: a sampling pass
     (emission block empty) and a readout pass (emission block complete) that is committed to the KV
     cache and gives the ending logits. The emission block enters ONLY the last space block
     (`model._last_space`; `model.event_marginal` relies on the same fact), and both passes feed the
     trunk the same grid inputs -- so blocks 0 .. ls-1 compute the same function of the same
     tensors in both passes, and their time-block K/V ("pending") are the same. Here the trunk runs
     ONCE; the readout re-runs only block ls (+ any later space blocks) on the saved hidden state.
     Refused if a TIME block follows `_last_space` (then the trunk is NOT shared).
  2. PER-QUERY CONSTANTS hoisted out of the row loop: identity embedding (role + side [+ v7.15
     player]), the context MLP, the emission visibility masks (the vendored `step` rebuilds them from
     numpy and copies host->device on every pass). Same values, computed once.
  3. DEFERRED "ALL ENDED?" CHECK (`sync_every` > 1): the vendored loop host-syncs every row. Rows
     run after every sample has ended change nothing that is kept, and the few outputs they DO
     touch (event / terminal probabilities, force residuals, the phase fill) are restored to what
     the vendored early break leaves -- `_fixup_after_break`.

Everything else -- the sampling order, per-slot `multinomial`, masks, forcing, history replay --
is the vendored code path, copied. Stages 2-3 (bf16, batched sampling, CUDA graphs, dropping ended
samples) build on this file and are validated statistically, not bit-for-bit.

Torch is imported inside functions only (the laptop venv has none).
"""
from __future__ import annotations

import sys

import numpy as np


def row_seed(seed: int, r: int) -> int:
    """= `product_demo/sim/generate.row_seed` (copied: fastgen imports nothing it might change)."""
    return (int(seed) * 1_000_003 + 7_919 * (int(r) + 1)) % (2 ** 62)


class Engine:
    """Wraps a loaded `WorldModel` (vendored or `worldmodel/`; same parameters, no copy)."""

    def __init__(self, model, codebooks):
        import importlib
        import torch
        self.m = model
        pkg = type(model).__module__.rsplit(".", 1)[0]          # sim._vendor | tisc_traj.worldmodel
        self.MO = sys.modules[type(model).__module__]
        self.MK = importlib.import_module(pkg + ".masks")
        self.V = importlib.import_module(pkg + ".vocab")
        self.H = importlib.import_module(pkg + ".heads")
        m, V = model, self.V
        cfg = m.cfg
        if getattr(m, "hold_emb", None) is not None:
            raise ValueError("possession models (v7.10) are not supported")
        if cfg.semantic not in V.SEMANTIC_ARMS or m.ball_slot is None:
            raise ValueError("fastgen needs a with-ball semantic-arm model (v7.x)")
        self.groups = V.generation_groups(cfg.with_ball, cfg.ordering, cfg.semantic)
        if len(self.groups) != 1:
            raise ValueError("forcing by overwrite is exact only with ONE generation group")
        self.ls = m._last_space
        TIME = self.MO.TIME
        if any(m.blocks[b].axis == TIME for b in range(self.ls, len(m.blocks))):
            raise ValueError("a TIME block after the last space block: the trunk is not shared")
        self.dev = next(m.parameters()).device
        self.dtype = next(m.parameters()).dtype
        N = m.n_slot
        G = len(self.groups)
        self.smask = {}
        for g in range(G + 1):                       # g = 0 .. G-1 sampling, G = readout
            vis = torch.from_numpy(self.MK.emission_visible_at(cfg.with_ball, cfg.ordering, g,
                                                               cfg.semantic)).to(self.dev)
            self.smask[g] = torch.cat([m.space_mask[:, :N], m.space_mask[:, N:] & vis.unsqueeze(0)],
                                      dim=1).view(1, 1, N, 2 * N)
        self.Cp = torch.as_tensor(codebooks.player, device=self.dev, dtype=torch.float32)
        self.Cb = torch.as_tensor(codebooks.ball, device=self.dev, dtype=torch.float32)
        self.bad_p = torch.as_tensor(codebooks.mask("player"), device=self.dev)
        self.bad_b = torch.as_tensor(codebooks.mask("ball", bound=getattr(cfg, "ball_decode_bound", None)),
                                     device=self.dev)

    # ------------------------------------------------------------------ per-query constants
    def consts(self, role_id, side_id, ctx, player: dict | None = None) -> dict:
        import torch
        m = self.m
        d = m.cfg.d_model
        Bn = role_id.shape[0]
        if getattr(m, "player_in", None) is not None:
            ident = m._identity(role_id, side_id, player)
        else:
            ident = m._identity(role_id, side_id)
        aux = torch.zeros(Bn, 2, d, dtype=ident.dtype, device=ident.device)
        if m.ctx_mlp is not None:
            c = (ctx - m.ctx_centre) / m.ctx_scale
            aux = torch.cat([aux[:, :1], m.ctx_mlp(c).unsqueeze(1)], dim=1)
        return {"ident": ident, "aux": aux}

    # ------------------------------------------------------------------ the split step
    def trunk(self, row: dict, k: dict, *, row_idx: int, cache) -> tuple:
        """Grid inputs + blocks 0 .. ls-1. -> (x_pre [B, 1, N, D], pair features or None).
        Sets every time block's `pending` K/V (committed later by `commit_row`)."""
        import torch
        m, MO = self.m, self.MO
        d, N = m.cfg.d_model, m.n_slot
        Bn = row["tokens_prev"].shape[0]
        ident = k["ident"]
        prev_ids = m._token_ids(row["tokens_prev"].unsqueeze(1), row["prev_ok"].unsqueeze(1))[:, 0]
        if row_idx == 0 or not m.cfg.prev_token_input:
            prev_ids = torch.full_like(prev_ids, m.BOS)
        emit_grid = m.tok(prev_ids) + m.pos_mlp(MO.normalise_positions(row["pos_now"]))
        if m.rel_ball is not None:
            emit_grid = emit_grid + m._relation_add(row["pos_now"], row["pos_prev"]).to(emit_grid.dtype)
        if m.geo_mlp is not None:
            emit_grid = emit_grid + m._geometry_add(row["pos_now"], row["pos_prev"], row["pos_prev2"],
                                                    row["ctx"]).to(emit_grid.dtype)
        aux = k["aux"].to(emit_grid.dtype)
        grid_parts = [emit_grid]
        if m.phase_slot is not None:
            grid_parts.append(m._phase_input(row["phase_now"].long(), row["event_prev"].long()).unsqueeze(1))
        x = (ident + torch.cat(grid_parts + [aux], dim=1)).unsqueeze(1)          # [B, 1, N, D]
        pf = None
        if m.pair_nets is not None:
            pf = MO.pair_features(row["pos_now"].float(), row["pos_prev"].float())
        for bi in range(self.ls):
            blk, c = m.blocks[bi], cache[bi]
            if blk.axis == MO.TIME:
                h = x.permute(0, 2, 1, 3).reshape(Bn * N, 1, d)
                h = blk(h, attn_mask=None, rope_offset=row_idx, cache=c)
                x = h.view(Bn, N, 1, d).permute(0, 2, 1, 3)
            else:
                h = blk(x.reshape(Bn, N, d), attn_mask=m.grid_mask4, kv_extra=None,
                        attn_bias=m._space_bias(bi, pf, N))
                x = h.view(Bn, 1, N, d)
        return x, pf

    def emission(self, row: dict, k: dict, *, position_embedding=None):
        """The emission block [B, N, D], exactly as the vendored `step` builds it."""
        import torch
        m, MO = self.m, self.MO
        d, N, E = m.cfg.d_model, m.n_slot, m.n_emit
        Bn = row["emit_tokens"].shape[0]
        ident = k["ident"]
        emit_ids = m._token_ids(row["emit_tokens"].unsqueeze(1), row["emit_ok"].unsqueeze(1))[:, 0]
        if position_embedding is None:
            position_embedding = m.pos_mlp(MO.normalise_positions(row["emit_pos"]))
        emis = ident[:, :E] + m.tok(emit_ids) + position_embedding
        filled = row.get("emit_filled", row["emit_ok"])
        emis = emis * filled.to(emis.dtype).unsqueeze(-1)
        e_parts = [emis]
        if m.phase_slot is not None:
            pe = ident[:, E] + m._phase_emission(row["emit_event"].long(), row["emit_phase"].long())
            pe = pe * row["emit_phase_filled"].to(pe.dtype).view(Bn, 1)
            e_parts.append(pe.unsqueeze(1))
        n_used = sum(t.shape[1] for t in e_parts)
        return torch.cat(e_parts + [torch.zeros(Bn, N - n_used, d, dtype=emis.dtype, device=emis.device)],
                         dim=1)

    def tail(self, x_pre, emis, pf, group: int) -> dict:
        """Blocks ls .. end (space only) with the emission block, then the heads."""
        m = self.m
        d, N = m.cfg.d_model, m.n_slot
        Bn = x_pre.shape[0]
        x = x_pre
        for bi in range(self.ls, len(m.blocks)):
            blk = m.blocks[bi]
            last = bi == self.ls
            h = blk(x.reshape(Bn, N, d), attn_mask=self.smask[group] if last else m.grid_mask4,
                    kv_extra=emis if last else None, attn_bias=m._space_bias(bi, pf, 2 * N if last else N))
            x = h.view(Bn, 1, N, d)
        return m.heads(m.norm_out(x), m)

    def step_full(self, row: dict, k: dict, *, row_idx: int, group: int, cache) -> dict:
        """= vendored `model.step` (used for the teacher-forced prefix / replay rows)."""
        x_pre, pf = self.trunk(row, k, row_idx=row_idx, cache=cache)
        return self.tail(x_pre, self.emission(row, k), pf, group)


# ====================================================================== the generation loop
def generate(eng: Engine, batch: dict, *, h_cap: int, temperature: float = 1.0, decode_mask: bool = True,
             seed: int = 0, row_seeds: bool = True, hist: dict | None = None, force: dict | None = None,
             phase_consistent_terminal: bool = True, generator=None, sync_every: int = 1,
             to_numpy: bool = True, legal_terminals=None) -> dict:
    """Same signature and outputs as `product_demo/sim/generate.generate` (+ `sync_every`,
    `to_numpy`, `legal_terminals`). `legal_terminals` = `sim.legality.legal_terminals()` [P, NT]
    bool, needed only when `phase_consistent_terminal` and nothing is forced (imported if None)."""
    import torch
    with torch.no_grad():
        return _generate(eng, batch, h_cap=h_cap, temperature=temperature, decode_mask=decode_mask,
                         seed=seed, row_seeds=row_seeds, hist=hist, force=force,
                         phase_consistent_terminal=phase_consistent_terminal, generator=generator,
                         sync_every=max(1, int(sync_every)), to_numpy=to_numpy,
                         legal_terminals=legal_terminals)


def _fixup_after_break(o: dict, rb: int) -> None:
    """Restore what the vendored loop's early break leaves at rows > rb (it stops computing)."""
    import torch
    o["pos"][:, rb + 2:] = o["pos"][:, rb + 1:rb + 2]
    o["out_ph"][:, rb + 2:] = o["out_ph"][:, rb + 1:rb + 2]
    o["out_ep"][:, rb + 1:] = 0
    o["out_tp"][:, rb + 1:] = 0
    o["f_resid"][:, rb + 1:] = float("nan")
    o["out_tok"][:, rb + 1:] = -1
    o["out_ok"][:, rb + 1:] = False
    o["out_ev"][:, rb + 1:] = -1
    del torch


def _generate(eng, batch, *, h_cap, temperature, decode_mask, seed, row_seeds, hist, force,
              phase_consistent_terminal, generator, sync_every, to_numpy, legal_terminals):
    import torch
    m, V = eng.m, eng.V
    dev = eng.dev
    E = m.n_emit
    Bn = batch["role_id"].shape[0]
    groups = eng.groups
    ps = m.phase_slot
    Cp, Cb, bad_p, bad_b = eng.Cp, eng.Cb, eng.bad_p, eng.bad_b
    apply_decode_mask = eng.H.apply_decode_mask

    if generator is None:
        generator = torch.Generator(device=dev)
        generator.manual_seed(int(seed))

    pos = torch.zeros(Bn, h_cap + 1, E, 2, device=dev)
    pos[:, 0] = batch["pos"][:, 0].to(dev)
    role_id, side_id, ctx = batch["role_id"].to(dev), batch["side_id"].to(dev), batch["ctx"].to(dev)
    player = None
    if getattr(m, "player_in", None) is not None:
        player = {kk: batch[kk].to(dev) for kk in ("player_row", "player_feat", "player_pos") if kk in batch}
    K = eng.consts(role_id, side_id, ctx, player)

    P = int(getattr(m.cfg, "prefix_len", 0) or 0)
    cache = m.new_cache(Bn, h_cap + P, dev, eng.dtype)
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
    assert not bool(m.space_mask[ps, m.n_slot:].any()), "PHASE must see no same-row emission"

    if force is not None:
        ev_mask = torch.as_tensor(force["ev_mask"], device=dev, dtype=torch.bool)
        term_mask = torch.as_tensor(force["term_mask"], device=dev, dtype=torch.bool)
        f_mask = torch.as_tensor(force["f_mask"], device=dev, dtype=torch.bool)
        f_xy = torch.as_tensor(force["f_xy"], device=dev, dtype=torch.float32)
        f_ev = torch.as_tensor(force["f_ev"], device=dev, dtype=torch.long)
        if ev_mask.shape[0] < h_cap or f_mask.shape[0] < h_cap:
            raise ValueError("compiled force arrays are shorter than h_cap")
        if bool(f_mask[:, m.ball_slot].any()):
            raise ValueError("ball forcing is not implemented (stage v2)")
        f_rows = f_mask.any(-1).cpu().numpy()            # host copy once: which rows force agents
        f_slots = {int(r): f_mask[r].nonzero(as_tuple=True)[0].tolist() for r in np.nonzero(f_rows)[0]}
        f_ev_h = f_ev.cpu().numpy()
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
        f_mask = f_xy = None
        f_slots, f_ev_h = {}, None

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
        if force is not None and (any(r < R for r in f_slots) or bool((f_ev[:R] >= 0).any())):
            raise ValueError("forcing inside the replayed history")

    prev_tok = torch.zeros(Bn, E, dtype=torch.long, device=dev)
    prev_ok = torch.zeros(Bn, E, dtype=torch.bool, device=dev)

    if P:
        pt = batch["pre_tokens"].to(dev).long()
        pok = batch["pre_ok"].to(dev).bool()
        ppos = batch["pre_pos"].to(dev).float()
        nxt_pos = torch.cat([ppos[:, 1:], pos[:, :1]], 1)
        none = torch.full((Bn,), V.EVENT_NONE, dtype=torch.long, device=dev)
        start = torch.full((Bn,), V.PHASE_START, dtype=torch.long, device=dev)
        for k in range(P):
            row = {"tokens_prev": pt[:, k - 1] if k else torch.zeros_like(pt[:, 0]),
                   "prev_ok": pok[:, k - 1] if k else torch.zeros_like(pok[:, 0]),
                   "pos_now": ppos[:, k], "pos_prev": ppos[:, max(k - 1, 0)],
                   "pos_prev2": ppos[:, max(k - 2, 0)],
                   "emit_tokens": pt[:, k], "emit_ok": pok[:, k],
                   "emit_filled": torch.ones_like(pok[:, k]), "emit_pos": nxt_pos[:, k],
                   "role_id": role_id, "side_id": side_id, "ctx": ctx,
                   "phase_now": start, "event_prev": none, "emit_event": none,
                   "emit_phase": start, "emit_phase_filled": torch.ones(Bn, dtype=torch.bool, device=dev)}
            # a prefix row is a READOUT pass in the vendored loop: trunk + tail, logits unused
            eng.trunk(row, K, row_idx=k, cache=cache)
            m.commit_row(cache)
        prev_tok, prev_ok = pt[:, P - 1], pok[:, P - 1]

    def _hist(i: int):
        i = max(i, 0)
        return ppos[:, i] if i < P else pos[:, i - P]

    def pick(lg):
        p = torch.softmax(lg.float() / max(temperature, 1e-6), dim=-1)
        return torch.multinomial(p, 1, generator=generator).squeeze(-1)

    def nearest(target_disp, C, bad):
        dd = torch.linalg.norm(target_disp.unsqueeze(-2) - C, dim=-1)
        return dd.masked_fill(bad, float("inf")).argmin(-1)

    player_slots = None
    rb = None
    for r in range(h_cap):
        replay = r < R
        if not replay and row_seeds:
            generator.manual_seed(row_seed(seed, r))
        pos_prev, pos_prev2 = _hist(P + r - 1), _hist(P + r - 2)
        emit_tok = torch.zeros(Bn, E, dtype=torch.long, device=dev)
        emit_ok = torch.zeros(Bn, E, dtype=torch.bool, device=dev)
        emit_pos = pos[:, r].clone()
        if replay:
            emit_tok, emit_ok, emit_pos = h_tok[:, r], h_ok[:, r], h_pos[:, r + 1]
            emit_ev, emit_ph = h_ev[:, r], h_ph[:, r + 1]
            ph_filled = torch.ones(Bn, dtype=torch.bool, device=dev)
        else:
            emit_ev = torch.full_like(prev_event, V.EVENT_NONE)
            emit_ph = cur_phase.clone()
            ph_filled = torch.zeros(Bn, dtype=torch.bool, device=dev)

        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
               "pos_prev2": pos_prev2, "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
               "role_id": role_id, "side_id": side_id, "ctx": ctx,
               "phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
               "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
        # ---- THE TRUNK, ONCE PER ROW (shared by the sampling and the readout pass)
        x_pre, pf = eng.trunk(row, K, row_idx=r + P, cache=cache)

        if not replay:
            logits = eng.tail(x_pre, eng.emission(row, K), pf, 0)
            if player_slots is None:
                player_slots = logits["_player_slots"]
            for s in groups[0]:
                if s == ps:
                    le = logits["event"][:, 0].float().masked_fill(~ev_mask[r][cur_phase], float("-inf"))
                    ev = pick(le)
                    if f_ev_h is not None and int(f_ev_h[r]) >= 0:
                        ev = torch.full_like(ev, int(f_ev_h[r]))
                    emit_ev = ev
                    emit_ph = trans[cur_phase, ev]
                    ph_filled = torch.ones_like(ph_filled)
                    continue
                is_ball = s == m.ball_slot
                lg = logits["ball"][:, 0] if is_ball else logits["player"][:, 0, player_slots.index(s)]
                if decode_mask:
                    lg = apply_decode_mask(lg, bad_b if is_ball else bad_p)
                tok = pick(lg)
                C = Cb if is_ball else Cp
                emit_tok[:, s] = tok
                emit_ok[:, s] = True
                emit_pos[:, s] = pos[:, r, s] + C[tok]

            for s in f_slots.get(r, ()):
                tgt = f_xy[r, s].unsqueeze(0).expand(Bn, 2)
                tok = nearest(tgt - pos[:, r, s], Cp, bad_p)
                emit_tok[:, s] = tok
                emit_ok[:, s] = True
                emit_pos[:, s] = pos[:, r, s] + Cp[tok]
                f_resid[:, r, s] = torch.linalg.norm(emit_pos[:, s] - tgt, dim=-1)

        # ---- THE READOUT: only the tail, on the shared trunk state
        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
               "pos_prev2": pos_prev2, "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
               "role_id": role_id, "side_id": side_id, "ctx": ctx,
               "phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
               "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
        if replay:
            row["emit_filled"] = torch.ones_like(emit_ok)
        logits = eng.tail(x_pre, eng.emission(row, K), pf, len(groups))
        m.commit_row(cache)

        nxt = torch.where(alive.view(Bn, 1, 1), emit_pos, pos[:, r])
        pos[:, r + 1] = nxt
        out_tok[:, r] = torch.where(alive.view(Bn, 1), emit_tok, torch.full_like(emit_tok, -1))
        out_ok[:, r] = alive.view(Bn, 1) & emit_ok
        le = logits["event"][:, 0].float().masked_fill(~ev_mask[r][cur_phase], float("-inf"))
        out_ep[:, r] = torch.softmax(le / max(temperature, 1e-6), dim=-1)
        out_ev[:, r] = torch.where(alive, emit_ev, torch.full_like(emit_ev, -1))
        out_ph[:, r + 1] = torch.where(alive, emit_ph, cur_phase)
        tl = logits["terminal"][:, 0]
        out_tp[:, r] = torch.softmax(tl.float(), dim=-1)

        tlm = tl.float().masked_fill(~term_mask[r][emit_ph], float("-inf"))
        term = pick(tlm)
        fired = alive & (term > 0) & (not replay)
        T_hat = torch.where(fired, torch.full_like(T_hat, r + 1), T_hat)
        term_cls = torch.where(fired, term, term_cls)
        alive = alive & ~fired

        prev_tok, prev_ok = emit_tok, emit_ok
        prev_event, cur_phase = emit_ev, torch.where(alive, emit_ph, cur_phase)
        if (r + 1) % sync_every == 0 or r == h_cap - 1:
            if not bool(alive.any()):
                rb = int(T_hat.max()) - 1                # the row the vendored loop broke at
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
    return res
