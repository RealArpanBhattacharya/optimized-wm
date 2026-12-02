"""THE SIMULATOR'S ROLLOUT LOOP: the vendored `rollout._generate` generalised for interactive forcing.
AGENT.md §3 2026-10-09 (product_demo), plan item 1. Torch (runs on the Modal GPU).

A DUPLICATE OF THE MODEL LINE'S LOOP, ON PURPOSE: product_demo must never touch `src/tisc_traj/`, so
the loop is copied from `_vendor/rollout.py` (same commit as the weights' code) and extended here.
With nothing forced, no history, `phase_consistent_terminal=False` and one generator seeded once
(`row_seeds=False`), it is BIT-IDENTICAL to `_vendor.rollout.generate` -- the GPU test
`tests/gpu_checks.py::check_equivalence` asserts it on real plays.

WHAT IT ADDS (all inference-time control; nothing enters the network that training did not see):

  hist      teacher-forced REPLAY of rows < R (a paused rollout, or the real play): one readout pass
            per row, the KV cache committed from it -- the `anchor` mechanism with the prefix taken
            from an arbitrary rollout. Pause / branch = replay to R, generate from R.
  forced agents  per (row, slot) TARGET positions. After the row's sampling pass the slot's token is
            overwritten with the legal codeword nearest to (target - current position), and its
            position with where that token lands (closed-loop, `paths.closed_loop` is the numpy
            twin). EXACT, not approximate: v7.x with-ball A2 models generate every agent in ONE
            group, so no agent sees another's same-row token and overwriting after the pass equals
            having forced it from the start (`_vendor/rollout.py` "HOLD-ONE-GROUP-OUT"). Asserted.
  forced events  per row; the sampled event is overwritten, the phase follows from `TRANSITION`.
            Exact for the same reason (A2: agents do not read the same-row event).
  masks     event look-ahead [h, P, E] by the current phase, terminal [h, P, NT] by the phase after
            the row (`legality.py`). Sampling only.
  row seeds  every row r >= R draws from a generator re-seeded with (seed, r), so a branch with no
            edits reproduces its parent exactly, an edit at row > r changes nothing at rows <= r,
            and two branches differ ONLY through what was edited (common random numbers).
"""
from __future__ import annotations

import numpy as np

from ._vendor import masks as MK          # noqa: F401  (kept: the vendored loop's import set)
from ._vendor import vocab as V


def row_seed(seed: int, r: int) -> int:
    return (int(seed) * 1_000_003 + 7_919 * (int(r) + 1)) % (2 ** 62)


def generate(model, batch: dict, codebooks, *, h_cap: int, temperature: float = 1.0,
             decode_mask: bool = True, seed: int = 0, row_seeds: bool = True,
             hist: dict | None = None, force: dict | None = None,
             phase_consistent_terminal: bool = True, generator=None) -> dict:
    import torch
    with torch.no_grad():
        return _generate(model, batch, codebooks, h_cap=h_cap, temperature=temperature,
                         decode_mask=decode_mask, seed=seed, row_seeds=row_seeds, hist=hist,
                         force=force, phase_consistent_terminal=phase_consistent_terminal,
                         generator=generator)


def _generate(model, batch, codebooks, *, h_cap, temperature, decode_mask, seed, row_seeds,
              hist, force, phase_consistent_terminal, generator):
    import torch
    from . import legality as LG
    from ._vendor.heads import apply_decode_mask

    cfg = model.cfg
    dev = next(model.parameters()).device
    E, N = model.n_emit, model.n_slot
    Bn = batch["role_id"].shape[0]
    sem = getattr(cfg, "semantic", None)
    if sem not in V.SEMANTIC_ARMS or model.ball_slot is None:
        raise ValueError("the simulator needs a WITH-BALL semantic-arm model (v7.x)")
    groups = V.generation_groups(cfg.with_ball, cfg.ordering, sem)
    if len(groups) != 1:
        raise ValueError(f"forcing by overwrite is exact only with ONE generation group; this model "
                         f"has {len(groups)} ({cfg.ordering})")
    ps = model.phase_slot

    Cp = torch.as_tensor(codebooks.player, device=dev, dtype=torch.float32)
    Cb = torch.as_tensor(codebooks.ball, device=dev, dtype=torch.float32)
    bad_p = torch.as_tensor(codebooks.mask("player"), device=dev)
    bad_b = torch.as_tensor(codebooks.mask("ball", bound=getattr(cfg, "ball_decode_bound", None)),
                            device=dev)

    if generator is None:
        generator = torch.Generator(device=dev)
        generator.manual_seed(int(seed))

    pos = torch.zeros(Bn, h_cap + 1, E, 2, device=dev)
    pos[:, 0] = batch["pos"][:, 0].to(dev)
    role_id, side_id, ctx = batch["role_id"].to(dev), batch["side_id"].to(dev), batch["ctx"].to(dev)

    P = int(getattr(cfg, "prefix_len", 0) or 0)
    cache = model.new_cache(Bn, h_cap + P, dev, next(model.parameters()).dtype)
    alive = torch.ones(Bn, dtype=torch.bool, device=dev)
    T_hat = torch.full((Bn,), h_cap, dtype=torch.long, device=dev)
    term_cls = torch.zeros(Bn, dtype=torch.long, device=dev)
    out_tok = torch.full((Bn, h_cap, E), -1, dtype=torch.long, device=dev)
    out_ok = torch.zeros(Bn, h_cap, E, dtype=torch.bool, device=dev)     # measurable (PAD if not)
    out_tp = torch.zeros(Bn, h_cap, V.N_TERM, device=dev)

    trans = torch.as_tensor(V.TRANSITION, device=dev, dtype=torch.long)
    cur_phase = torch.full((Bn,), V.PHASE_START, dtype=torch.long, device=dev)
    prev_event = torch.full((Bn,), V.EVENT_NONE, dtype=torch.long, device=dev)
    out_ev = torch.full((Bn, h_cap), -1, dtype=torch.long, device=dev)
    out_ph = torch.full((Bn, h_cap + 1), V.PHASE_START, dtype=torch.long, device=dev)
    out_ep = torch.zeros(Bn, h_cap, V.N_EVENT, device=dev)
    assert not bool(model.space_mask[ps, N:].any()), "PHASE must see no same-row emission"

    # ---- masks (sampling only). Defaults reproduce the vendored loop exactly.
    if force is not None:
        ev_mask = torch.as_tensor(force["ev_mask"], device=dev, dtype=torch.bool)       # [h, P, Ev]
        term_mask = torch.as_tensor(force["term_mask"], device=dev, dtype=torch.bool)   # [h, P, NT]
        f_mask = torch.as_tensor(force["f_mask"], device=dev, dtype=torch.bool)         # [h, E]
        f_xy = torch.as_tensor(force["f_xy"], device=dev, dtype=torch.float32)          # [h, E, 2]
        f_ev = torch.as_tensor(force["f_ev"], device=dev, dtype=torch.long)             # [h]
        if ev_mask.shape[0] < h_cap or f_mask.shape[0] < h_cap:
            raise ValueError("compiled force arrays are shorter than h_cap")
        if bool(f_mask[:, model.ball_slot].any()):
            raise ValueError("ball forcing is not implemented (stage v2)")
    else:
        legal = torch.as_tensor(V.legal_events(), device=dev, dtype=torch.bool)
        ev_mask = legal.unsqueeze(0).expand(h_cap, -1, -1)
        tm = LG.legal_terminals() if phase_consistent_terminal else np.ones((V.N_PHASE, V.N_TERM), bool)
        term_mask = torch.as_tensor(tm, device=dev, dtype=torch.bool).unsqueeze(0).expand(h_cap, -1, -1)
        f_mask = f_xy = f_ev = None
    f_resid = torch.full((Bn, h_cap, E), float("nan"), device=dev)

    # ---- the replayed history (rows < R)
    R = 0
    if hist is not None:
        h_tok = hist["tokens"].to(dev).long()             # [B, R, E]
        h_ok = hist["ok"].to(dev).bool()                  # [B, R, E]
        h_pos = hist["pos"].to(dev).float()               # [B, R + 1, E, 2]
        h_ev = hist["event"].to(dev).long()               # [B, R]
        h_ph = hist["phase"].to(dev).long()               # [B, R + 1]
        R = int(h_tok.shape[1])
        if R > h_cap or h_pos.shape[1] != R + 1 or h_ev.shape[1] != R or h_ph.shape[1] != R + 1:
            raise ValueError("inconsistent history shapes")
        if not torch.allclose(h_pos[:, 0], pos[:, 0]):
            raise ValueError("history frame 0 is not this play's snap")
        if force is not None and bool(f_mask[:R].any() | (f_ev[:R] >= 0).any()):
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
            model.step(row, row_idx=k, emission_group=len(groups), cache=cache)
            model.commit_row(cache)
        prev_tok, prev_ok = pt[:, P - 1], pok[:, P - 1]

    def _hist(i: int):
        i = max(i, 0)
        return ppos[:, i] if i < P else pos[:, i - P]

    def pick(lg):
        p = torch.softmax(lg.float() / max(temperature, 1e-6), dim=-1)
        return torch.multinomial(p, 1, generator=generator).squeeze(-1)

    def nearest(target_disp, C, bad):
        d = torch.linalg.norm(target_disp.unsqueeze(-2) - C, dim=-1)        # [n, V]
        return d.masked_fill(bad, float("inf")).argmin(-1)

    for r in range(h_cap):
        # A REPLAYED row takes the paused rollout's own tokens / positions / events, never re-sampled
        # (its terminal is still drawn below, as in the vendored anchor mode, but cannot fire).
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
            gi_slots: list = []
        else:
            emit_ev = torch.full_like(prev_event, V.EVENT_NONE)
            emit_ph = cur_phase.clone()
            ph_filled = torch.zeros(Bn, dtype=torch.bool, device=dev)
            gi_slots = list(enumerate(groups))

        for gi, slots in gi_slots:
            row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
                   "pos_prev2": pos_prev2, "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
                   "role_id": role_id, "side_id": side_id, "ctx": ctx,
                   "phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
                   "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
            logits = model.step(row, row_idx=r + P, emission_group=gi, cache=cache)
            for s in slots:
                if s == ps:
                    le = logits["event"][:, 0].float().masked_fill(~ev_mask[r][cur_phase], float("-inf"))
                    ev = pick(le)
                    if f_ev is not None and int(f_ev[r]) >= 0:
                        ev = torch.full_like(ev, int(f_ev[r]))
                    emit_ev = ev
                    emit_ph = trans[cur_phase, ev]
                    ph_filled = torch.ones_like(ph_filled)
                    continue
                is_ball = s == model.ball_slot
                lg = logits["ball"][:, 0] if is_ball else \
                    logits["player"][:, 0, logits["_player_slots"].index(s)]
                if decode_mask:
                    lg = apply_decode_mask(lg, bad_b if is_ball else bad_p)
                tok = pick(lg)
                C = Cb if is_ball else Cp
                emit_tok[:, s] = tok
                emit_ok[:, s] = True
                emit_pos[:, s] = pos[:, r, s] + C[tok]

        # ---- FORCED AGENTS: overwrite after the (single) sampling pass -- exact, see the docstring.
        if not replay and f_mask is not None and bool(f_mask[r].any()):
            for s in f_mask[r].nonzero(as_tuple=True)[0].tolist():
                tgt = f_xy[r, s].unsqueeze(0).expand(Bn, 2)
                tok = nearest(tgt - pos[:, r, s], Cp, bad_p)
                emit_tok[:, s] = tok
                emit_ok[:, s] = True
                emit_pos[:, s] = pos[:, r, s] + Cp[tok]
                f_resid[:, r, s] = torch.linalg.norm(emit_pos[:, s] - tgt, dim=-1)

        # ---- the readout pass (vendored loop: G + 1 passes, the cache committed from this one)
        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
               "pos_prev2": pos_prev2, "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
               "role_id": role_id, "side_id": side_id, "ctx": ctx,
               "phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
               "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
        if replay:
            row["emit_filled"] = torch.ones_like(emit_ok)
        logits = model.step(row, row_idx=r + P, emission_group=len(groups), cache=cache)
        model.commit_row(cache)

        nxt = torch.where(alive.view(Bn, 1, 1), emit_pos, pos[:, r])
        pos[:, r + 1] = nxt
        out_tok[:, r] = torch.where(alive.view(Bn, 1), emit_tok, torch.full_like(emit_tok, -1))
        out_ok[:, r] = alive.view(Bn, 1) & emit_ok
        le = logits["event"][:, 0].float().masked_fill(~ev_mask[r][cur_phase], float("-inf"))
        out_ep[:, r] = torch.softmax(le / max(temperature, 1e-6), dim=-1)
        out_ev[:, r] = torch.where(alive, emit_ev, torch.full_like(emit_ev, -1))
        out_ph[:, r + 1] = torch.where(alive, emit_ph, cur_phase)
        tl = logits["terminal"][:, 0]
        out_tp[:, r] = torch.softmax(tl.float(), dim=-1)      # the model's own hazard, unmasked

        tlm = tl.float().masked_fill(~term_mask[r][emit_ph], float("-inf"))
        term = pick(tlm)
        fired = alive & (term > 0) & (not replay)
        T_hat = torch.where(fired, torch.full_like(T_hat, r + 1), T_hat)
        term_cls = torch.where(fired, term, term_cls)
        alive = alive & ~fired

        prev_tok, prev_ok = emit_tok, emit_ok
        prev_event, cur_phase = emit_ev, torch.where(alive, emit_ph, cur_phase)
        if not bool(alive.any()):
            pos[:, r + 2:] = pos[:, r + 1:r + 2]
            out_ph[:, r + 2:] = out_ph[:, r + 1:r + 2]
            break

    return {"pos": pos.float().cpu().numpy(), "T_hat": T_hat.cpu().numpy(),
            "term": term_cls.cpu().numpy(), "tokens": out_tok.cpu().numpy(),
            "ok": out_ok.cpu().numpy(),
            "term_prob": out_tp.float().cpu().numpy(), "nonterm": alive.cpu().numpy(),
            "event": out_ev.cpu().numpy(), "phase": out_ph.cpu().numpy(),
            "event_prob": out_ep.float().cpu().numpy(), "force_resid": f_resid.cpu().numpy(),
            "hist_rows": R}
