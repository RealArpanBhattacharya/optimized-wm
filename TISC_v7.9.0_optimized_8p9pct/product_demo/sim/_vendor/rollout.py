# VENDORED from src/tisc_traj/worldmodel/rollout.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""Free-running generation. AGENT.md §3 (2026-09-09) §D.7 and §F.1.

The loop, per timestep `r`:

    for g in generation_groups:              # 1, 3 or N passes -- the ordering axis
        logits = model.step(row, row_idx=r, emission_group=g, cache=cache)
        sample the tokens of group g, decode to displacements, advance those agents' positions
    commit_row(cache)                        # ONCE, after the last group -- see Attention.forward
    read the terminal logits from the EVENT slot (it has now seen the complete step)
    sample CONTINUE vs END_*; a sequence that ends is frozen

TWO INVARIANTS THIS FILE EXISTS TO MAINTAIN, and both fail silently if broken:

  1. THE EMISSION SLOT FOR AN ALREADY-EMITTED AGENT CARRIES `recon[r+1]`, WHILE THE GRID SLOT
     CARRIES `recon[r]`. Feeding the grid's positions to both is the position-freshness bug: agent
     j would see agent i's TOKEN but not that agent i "is now standing on the sideline", which is
     most of what the joint arm was built for. `tests/test_v6_model.py` asserts it.
  2. THE DECODE MASK IS APPLIED HERE AND NOWHERE ELSE. Never during training -- the mask exists to
     stop the model EMITTING a super-human step, and applying it to the objective would instead
     teach it that real-but-rare steps are impossible.

THE SEMANTIC ARMS (`cfg.semantic`, AGENT.md §3 2026-09-30) ADD ONE SAMPLED VARIABLE PER ROW, the
mid-play EVENT, read from the PHASE slot in PHASE's group pass:

    mask the event logits by the current phase (`vocab.legal_events`, SAMPLING ONLY) -> sample
    event[r] -> phase[r+1] = TRANSITION[phase[r], event[r]] -> PHASE's emission key

A1 samples it in its own pass BEFORE the agents (who then attend to it); A2/A3 in the agents'
pass. Both are CARRIED AS INTEGER IDS into row r+1's PHASE input -- the sampled class, never the
probability vector -- and the phase is the integer from the table, never recovered from a vector.
The terminal is never fed back.

FREEZING RATHER THAN TRUNCATING. A sequence whose terminal token fires stops advancing but stays in
the batch, with its positions held at the frame it ended on. That is exactly `termADE`'s freeze
convention (§F.1), so the metric needs no separate bookkeeping, and it keeps the batch rectangular
-- compacting it every step would cost more than the wasted compute on finished sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import masks as MK
from . import vocab as V

# TORCH IS IMPORTED LAZILY. `h_cap_for` and `passes_per_step` are pure integer logic and are read by
# configs and tests that must run without a GPU.

H_CAP_MULT = 2      # H_cap = 2 * T_MAX. NOT T_MAX: at H_cap == T_MAX a runaway rollout is
                    # indistinguishable from one that stopped exactly at the ceiling, so
                    # `nonterm_rate` would be unmeasurable.


@dataclass
class Rollout:
    """One batch of generated plays."""
    pos: np.ndarray            # [B, H+1, n_emit, 2] positions, frozen after each sequence ends
    T_hat: np.ndarray          # [B] int, the step at which the terminal fired (H_cap if never)
    term: np.ndarray           # [B] int, the terminal class (0 = never terminated)
    tokens: np.ndarray         # [B, H, n_emit] int, -1 after a sequence ends
    mid: np.ndarray | None     # [B, H, N_MID] float, sigmoid probabilities (None: semantic arms)
    term_prob: np.ndarray      # [B, H, N_TERM] float, the full hazard, for calibration
    nonterm: np.ndarray        # [B] bool, hit H_cap without terminating
    meta: list = field(default_factory=list)
    # SEMANTIC ARMS ONLY (None otherwise). `event[b, r]` is the event of step r (sampled, or true on
    # a forced row), -1 after the sequence ends; `phase[b, r]` the phase at row r's input, length
    # H+1 like `pos`; `event_prob` the legality-masked distribution the event was drawn from.
    event: np.ndarray | None = None        # [B, H] int
    phase: np.ndarray | None = None        # [B, H+1] int
    event_prob: np.ndarray | None = None   # [B, H, N_EVENT] float
    # `record_logp=True` ONLY (RL post-training, `rl.py`): the log-probability of every SAMPLED
    # action under the exact (masked, temperature-scaled) distribution it was drawn from.
    logp_tok: np.ndarray | None = None     # [B, H, n_emit] float
    logp_event: np.ndarray | None = None   # [B, H] float (semantic arms)
    logp_term: np.ndarray | None = None    # [B, H] float


def generate(model, batch: dict, codebooks, *, h_cap: int, temperature: float = 1.0,
             greedy: bool = False, decode_mask: bool = True,
             generator=None, force_T=None, anchor: int = 0,
             force_agents=None, force_events: bool = False,
             legal_mask: bool = True, ball_snap: bool = False,
             record_logp: bool = False) -> Rollout:
    """Roll the model out from the snap. `batch` supplies frame 0 only.

    `greedy=True` is the `@1` metric: argmax everywhere, deterministic, zero seed variance.
    `greedy=False` at `temperature=1.0` is the `@20` sampler.

    `force_T` IS THE ORACLE MODE. When given, a sequence runs for exactly `force_T[b]` steps and
    the terminal sample is RECORDED BUT NOT ACTED ON. Without it, `oracle_positions` would still
    freeze whenever the terminal fired, so it would silently be `termADE` under a different name --
    and the whole point of `oracleADE` is that it isolates geometry FROM timing.

    `anchor > 0` TEACHER-FORCES THE FIRST `anchor` ROWS, which is what makes a MULTI-STEP DIVERGENCE
    CURVE possible. Rows `r < anchor` take the TRUE token and the TRUE position from `batch` instead
    of sampling, while still running every forward pass so the KV cache is exactly the state
    training would have produced; generation is free-running from row `anchor` on.

    WHY IT IS NEEDED: `anchor=0` conflates one-step error with compounding, so an `ADE` of 5.47 yd
    cannot be attributed. Scoring the SAME model at several anchors separates them -- the error at
    horizon h from a true prefix is the h-step prediction error, and its growth exponent says which
    mechanism dominates (measured alpha ~0.94, i.e. persistent bias rather than accumulated
    independent noise; AGENT.md §4, 2026-09-24). `anchor=0` is bit-identical to the old behaviour,
    so every existing metric is unchanged.

    SEMANTIC ARMS. On a forced (`r < anchor`) row the event and phase are ALSO the truth (O13: an
    anchored rollout must not carry a sampled story under a true prefix). `force_events=True`
    teacher-forces the event on EVERY row the play really has (`r < T_b`) and samples beyond --
    the PHASE-ORACLE rollout behind the oracle-gap metric. `legal_mask=False` disables the
    sampling legality mask (diagnostic only).
    """
    import torch
    with torch.no_grad():
        return _generate(model, batch, codebooks, h_cap=h_cap, temperature=temperature,
                         greedy=greedy, decode_mask=decode_mask, generator=generator,
                         force_T=force_T, anchor=anchor, force_agents=force_agents,
                         force_events=force_events, legal_mask=legal_mask, ball_snap=ball_snap,
                         record_logp=record_logp)


def _generate(model, batch: dict, codebooks, *, h_cap: int, temperature: float,
              greedy: bool, decode_mask: bool, generator, force_T, anchor: int = 0,
              force_agents=None, force_events: bool = False,
              legal_mask: bool = True, ball_snap: bool = False,
              record_logp: bool = False) -> Rollout:
    import torch
    cfg = model.cfg
    dev = next(model.parameters()).device
    E, N = model.n_emit, model.n_slot
    Bn = batch["role_id"].shape[0]
    sem = getattr(cfg, "semantic", None)
    groups = V.generation_groups(cfg.with_ball, cfg.ordering, sem)
    ps = model.phase_slot
    # TWO DIFFERENT QUESTIONS, split for the register control ("R", AGENT.md §3 2026-10-06): does
    # the layout HAVE the extra slot (its row state must still be carried), and does it SAMPLE an
    # event (only the semantic arms -- "R" has no event head and keeps the base mid head).
    has_ph = ps is not None
    sem_ev = sem in V.SEMANTIC_ARMS

    Cp = torch.as_tensor(codebooks.player, device=dev, dtype=torch.float32)
    Cb = (torch.as_tensor(codebooks.ball, device=dev, dtype=torch.float32)
          if codebooks.ball is not None else None)
    bad_p = torch.as_tensor(codebooks.mask("player"), device=dev)
    bad_b = (torch.as_tensor(codebooks.mask("ball", bound=getattr(cfg, "ball_decode_bound", None)),
                             device=dev) if Cb is not None else None)

    # ---- BALL SNAP (DIAGNOSTIC ONLY, AGENT.md §3 2026-10-19): while the sampled phase says the ball
    # is HELD, place it on its carrier at a rigid small offset. Tests whether ball PLACEMENT alone
    # explains the with-ball terminal / arrival excess. Never used by training or a shipped metric.
    if ball_snap:
        if Cb is None or not (has_ph and sem_ev):
            raise ValueError("ball_snap needs a WITH-BALL semantic-arm model")
        _L = V.slot_layout(True)
        _bs, _off, _def = _L["ball"], list(_L["offence"]), list(_L["defence"])
        _held_off = {V.PHASE_CODE[k] for k in ("PRE_RELEASE", "POST_CATCH", "POST_HANDOFF")}
        _held_def = {V.PHASE_CODE["DEF_POSS"]}
        snap_carrier = torch.full((Bn,), -1, dtype=torch.long, device=dev)
        snap_offset = torch.zeros(Bn, 2, device=dev)
        snap_stats = {"captures": 0, "capture_dist_sum": 0.0, "snapped_rows": 0}

    pos = torch.zeros(Bn, h_cap + 1, E, 2, device=dev)
    pos[:, 0] = batch["pos"][:, 0].to(dev)                 # the snap, exact
    role_id = batch["role_id"].to(dev)
    side_id = batch["side_id"].to(dev)
    ctx = batch["ctx"].to(dev)

    # THE PRE-SNAP PREFIX (v7): P teacher-forced rows BEFORE row 0 (= the snap) fill the KV cache
    # first; every post-snap row then runs at trunk row index r + P. Outputs stay post-snap.
    P = int(getattr(cfg, "prefix_len", 0) or 0)
    cache = model.new_cache(Bn, h_cap + P, dev, next(model.parameters()).dtype)
    alive = torch.ones(Bn, dtype=torch.bool, device=dev)
    fT = None if force_T is None else force_T.to(dev).long()
    T_hat = torch.full((Bn,), h_cap, dtype=torch.long, device=dev)
    term_cls = torch.zeros(Bn, dtype=torch.long, device=dev)
    out_tok = torch.full((Bn, h_cap, E), -1, dtype=torch.long, device=dev)
    out_mid = None if sem_ev else torch.zeros(Bn, h_cap, V.N_MID, device=dev)
    out_tp = torch.zeros(Bn, h_cap, V.N_TERM, device=dev)
    if record_logp:
        lp_tok = torch.zeros(Bn, h_cap, E, device=dev)
        lp_ev = torch.zeros(Bn, h_cap, device=dev)
        lp_term = torch.zeros(Bn, h_cap, device=dev)

    if has_ph:
        trans = torch.as_tensor(V.TRANSITION, device=dev, dtype=torch.long)    # [P, E_v]
        legal = torch.as_tensor(V.legal_events(), device=dev, dtype=torch.bool)
        if not legal_mask:
            legal = torch.ones_like(legal)
        cur_phase = torch.full((Bn,), V.PHASE_START, dtype=torch.long, device=dev)
        prev_event = torch.full((Bn,), V.EVENT_NONE, dtype=torch.long, device=dev)
        out_ev = torch.full((Bn, h_cap), -1, dtype=torch.long, device=dev)
        out_ph = torch.full((Bn, h_cap + 1), V.PHASE_START, dtype=torch.long, device=dev)
        out_ep = torch.zeros(Bn, h_cap, V.N_EVENT, device=dev)
        # PHASE's emission row must be EMPTY in every arm (it is in group 0), so its logits are the
        # same in every pass of a row -- which is what lets `out_ep` be read from the readout pass on
        # forced rows. Asserted, not assumed.
        assert not bool(model.space_mask[ps, N:].any()), "PHASE must see no same-row emission"
        if anchor > 0 or force_events:
            for k in ("event", "phase", "row_mask"):
                if k not in batch:
                    raise ValueError(f"anchor/force_events in a semantic arm needs batch['{k}']")
            true_ev = batch["event"].to(dev).long()            # [B, T]
            true_ph = batch["phase"].to(dev).long()            # [B, T+1]
            true_T = batch["row_mask"].to(dev).sum(1)          # [B]

    prev_tok = torch.zeros(Bn, E, dtype=torch.long, device=dev)
    prev_ok = torch.zeros(Bn, E, dtype=torch.bool, device=dev)   # row 0 -> BOS, not a token

    # ---- the teacher-forced prefix, if any. Validated here rather than trusted: forcing a row
    # past a play's own length would feed PADDING in as ground truth and the resulting divergence
    # curve would be measuring the padding, silently.
    if anchor > 0 or force_agents is not None:
        for k in ("tokens", "step_ok", "pos", "row_mask"):
            if k not in batch:
                raise ValueError(f"anchor/force_agents needs batch['{k}'] -- pass a collated batch "
                                 "carrying the ground truth, not a frame-0-only batch")
        if anchor > h_cap:
            raise ValueError(f"anchor={anchor} exceeds h_cap={h_cap}")
        rm = batch["row_mask"].to(dev)
        if anchor > 0 and not bool(rm[:, :anchor].all()):
            raise ValueError(
                f"anchor={anchor} but some play in this batch is shorter than that, so the forced "
                "prefix would include padded rows. Bucket by length and only anchor plays with "
                "T >= anchor before calling.")
        true_tok = batch["tokens"].to(dev).long()          # [B, T, E]
        true_ok = batch["step_ok"].to(dev)                 # [B, T, E]
        true_pos = batch["pos"].to(dev)                    # [B, T+1, E, 2]

    if P:
        for k in ("pre_tokens", "pre_ok", "pre_pos"):
            if k not in batch:
                raise ValueError(f"prefix_len={P} but the batch has no {k!r}")
        pt = batch["pre_tokens"].to(dev).long()
        pok = batch["pre_ok"].to(dev).bool()
        ppos = batch["pre_pos"].to(dev).float()
        nxt_pos = torch.cat([ppos[:, 1:], pos[:, :1]], 1)          # where each prefix step lands
        for k in range(P):
            # A TEACHER-FORCED ROW, exactly like `r < anchor`: one readout pass, every slot
            # emitted (`emit_filled` all True), the cache committed from it.
            row = {"tokens_prev": pt[:, k - 1] if k else torch.zeros_like(pt[:, 0]),
                   "prev_ok": pok[:, k - 1] if k else torch.zeros_like(pok[:, 0]),
                   "pos_now": ppos[:, k], "pos_prev": ppos[:, max(k - 1, 0)],
                   "pos_prev2": ppos[:, max(k - 2, 0)],
                   "emit_tokens": pt[:, k], "emit_ok": pok[:, k],
                   "emit_filled": torch.ones_like(pok[:, k]), "emit_pos": nxt_pos[:, k],
                   "role_id": role_id, "side_id": side_id, "ctx": ctx}
            if has_ph:
                none = torch.full((Bn,), V.EVENT_NONE, dtype=torch.long, device=dev)
                start = torch.full((Bn,), V.PHASE_START, dtype=torch.long, device=dev)
                row |= {"phase_now": start, "event_prev": none, "emit_event": none,
                        "emit_phase": start,
                        "emit_phase_filled": torch.ones(Bn, dtype=torch.bool, device=dev)}
            model.step(row, row_idx=k, emission_group=len(groups), cache=cache)
            model.commit_row(cache)
        prev_tok, prev_ok = pt[:, P - 1], pok[:, P - 1]

    def _hist(i: int) -> torch.Tensor:
        """Frame i of [prefix ++ rows], clamped to its first frame (`ppos` exists iff P)."""
        i = max(i, 0)
        return ppos[:, i] if i < P else pos[:, i - P]

    for r in range(h_cap):
        # frames r - 1 / r - 2 for the relation, geometry and pair-bias inputs, exactly as
        # `model.assemble` builds them over [prefix ++ rows]
        pos_prev, pos_prev2 = _hist(P + r - 1), _hist(P + r - 2)
        emit_tok = torch.zeros(Bn, E, dtype=torch.long, device=dev)
        emit_ok = torch.zeros(Bn, E, dtype=torch.bool, device=dev)
        emit_pos = pos[:, r].clone()          # not yet moved; overwritten per group as agents emit

        if r < anchor:
            # TEACHER-FORCED ROW. The per-group passes exist ONLY to produce logits to sample from,
            # and nothing is being sampled here, so they are skipped -- the readout pass below
            # (`emission_group=len(groups)`) is the one that reproduces training exactly and is the
            # one `commit_row` takes the cache from. So a forced row costs 1 pass, not G+1.
            emit_tok = true_tok[:, r]
            emit_ok = true_ok[:, r]
            emit_pos = true_pos[:, r + 1]
            gi_slots: list = []
        else:
            gi_slots = list(enumerate(groups))

        if has_ph:
            if r < anchor:
                emit_ev, emit_ph = true_ev[:, r], true_ph[:, r + 1]
                ph_filled = torch.ones(Bn, dtype=torch.bool, device=dev)
            else:
                emit_ev = torch.full_like(prev_event, V.EVENT_NONE)
                emit_ph = cur_phase.clone()
                ph_filled = torch.zeros(Bn, dtype=torch.bool, device=dev)

        for gi, slots in gi_slots:
            row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
                   "pos_prev2": pos_prev2,
                   "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
                   "role_id": role_id, "side_id": side_id, "ctx": ctx}
            if has_ph:
                row |= {"phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
                        "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
            logits = model.step(row, row_idx=r + P, emission_group=gi, cache=cache)
            for s in slots:
                if s == ps and not sem_ev:
                    # The register control's slot emits nothing; keep its (constant) row state.
                    ph_filled = torch.ones_like(ph_filled)
                    continue
                if s == ps:
                    # THE SEMANTIC COMMITMENT. Legality-masked by the CURRENT phase (data-derived,
                    # sampling only), sampled, pushed through f. NONE is always legal, so no row
                    # is ever fully masked.
                    le = logits["event"][:, 0].float().masked_fill(~legal[cur_phase], float("-inf"))
                    ev = _pick(le, greedy, temperature, generator)
                    if force_events and r < true_ev.shape[1]:
                        ev = torch.where(r < true_T, true_ev[:, r], ev)
                    if record_logp:
                        lp_ev[:, r] = _logp(le, ev, temperature)
                    emit_ev = ev
                    emit_ph = trans[cur_phase, ev]
                    ph_filled = torch.ones_like(ph_filled)
                    continue
                is_ball = (model.ball_slot is not None and s == model.ball_slot)
                lg = logits["ball"][:, 0] if is_ball else \
                    logits["player"][:, 0, logits["_player_slots"].index(s)]
                if decode_mask:
                    from .heads import apply_decode_mask
                    lg = apply_decode_mask(lg, bad_b if is_ball else bad_p)
                tok = _pick(lg, greedy, temperature, generator)
                if record_logp:
                    lp_tok[:, r, s] = _logp(lg, tok, temperature)
                C = Cb if is_ball else Cp
                emit_tok[:, s] = tok
                emit_ok[:, s] = True
                # THE FRESH POSITION. Written into `emit_pos` so that the NEXT group's forward pass
                # sees where this agent moved TO, not where it was.
                emit_pos[:, s] = pos[:, r, s] + C[tok]

        # ---- HOLD-ONE-GROUP-OUT: agents in `force_agents` take TRUTH at every row, not just in a
        # prefix. This is what makes an intervention-response measurement possible -- a group's real
        # future IS an observed action sequence, so feeding it and scoring the OTHER group against
        # its real future gives a counterfactual number with genuine ground truth (AGENT.md §7
        # 2026-09-28, Dreamer 4's anchored design).
        #
        # APPLIED AFTER THE GROUP LOOP, WHICH IS EXACT FOR `independent` AND APPROXIMATE OTHERWISE.
        # Under `independent` there is one group and no agent sees another's same-frame token, so
        # overwriting here is identical to having forced them from the start. Under grouped/joint a
        # later group would have conditioned on the forced agents' SAMPLED tokens before the
        # overwrite. Refuse rather than silently approximate.
        #
        # GENERALISED 2026-10-01 (O12): what makes the overwrite exact is that NO LATER GROUP reads
        # the forced agents, i.e. every forced agent is in the LAST group. That covers
        # `independent` (one group) and A1 (PHASE, then all agents), and still refuses e.g. forced
        # offence under `grouped`. In A1 the forced agents' truth does NOT force the sampled event
        # they were conditioned on; pass `force_events=True` for that.
        if force_agents is not None and r < true_tok.shape[1]:
            last = set(groups[-1])
            if not all(int(a) in last for a in torch.as_tensor(force_agents).reshape(-1).tolist()):
                raise ValueError(
                    "force_agents is exact only when every forced agent is in the LAST generation "
                    f"group (here {len(groups)} groups). Otherwise a later group conditions on the "
                    "forced agents' sampled tokens before the overwrite, so the measurement would "
                    "be biased.")
            fa = force_agents
            # PER PLAY, ONLY ON ROWS THE PLAY REALLY HAS (2026-10-18). Past a play's true length the
            # batch holds PADDING (`collate` zero-fills `pos`), so forcing there would teleport the
            # forced agent to (0, 0) in any sample that runs longer than the real play. With
            # `force_T` every sample stops at the true length and this mask is all-True -- every
            # forced measurement before this date is unchanged.
            live = (r < batch["T"].to(dev)) if "T" in batch else torch.ones(Bn, dtype=torch.bool, device=dev)
            if bool(live.any()):
                lb = live.nonzero(as_tuple=True)[0]
                fa_t = torch.as_tensor(fa, device=dev).reshape(-1)
                for a_ in fa_t.tolist():
                    emit_tok[lb, a_] = true_tok[lb, r, a_]
                    emit_ok[lb, a_] = true_ok[lb, r, a_]
                    emit_pos[lb, a_] = true_pos[lb, r + 1, a_]

        if ball_snap and r >= anchor:
            _ph = emit_ph                                       # the phase at frame r + 1
            held_o = torch.zeros(Bn, dtype=torch.bool, device=dev)
            held_d = torch.zeros(Bn, dtype=torch.bool, device=dev)
            for c_ in _held_off:
                held_o |= _ph == c_
            for c_ in _held_def:
                held_d |= _ph == c_
            # the QB's ball only after the snap has travelled (frame >= 6, as `ballnoise.held_windows`)
            held_o &= ~((_ph == V.PHASE_CODE["PRE_RELEASE"]) & (r + 1 < 6))
            held = held_o | held_d
            changed = _ph != cur_phase
            need = held & ((snap_carrier < 0) | changed)
            if bool(need.any()):
                bpos = emit_pos[:, _bs]                                          # [B, 2]
                for b_ in need.nonzero(as_tuple=True)[0].tolist():
                    side = _def if bool(held_d[b_]) else _off
                    d_ = torch.linalg.norm(emit_pos[b_, side] - bpos[b_], dim=-1)
                    j_ = int(torch.argmin(d_))
                    snap_carrier[b_] = side[j_]
                    o_ = bpos[b_] - emit_pos[b_, side[j_]]
                    n_ = float(torch.linalg.norm(o_))
                    snap_offset[b_] = o_ * min(1.0, 0.3 / max(n_, 1e-6))       # rigid, <= 0.3 yd
                    snap_stats["captures"] += 1
                    snap_stats["capture_dist_sum"] += n_
            snap_carrier = torch.where(held, snap_carrier, torch.full_like(snap_carrier, -1))
            act = held & (snap_carrier >= 0)
            if bool(act.any()):
                ab = act.nonzero(as_tuple=True)[0]
                newp = emit_pos[ab, snap_carrier[ab]] + snap_offset[ab]
                emit_pos[ab, _bs] = newp
                tgt = newp - pos[ab, r, _bs]                                     # consistent token
                emit_tok[ab, _bs] = torch.cdist(tgt[None], Cb[None])[0].argmin(-1)
                emit_ok[ab, _bs] = True
                snap_stats["snapped_rows"] += int(ab.numel())

        # ---- THE READOUT PASS, AND IT IS NOT OPTIONAL: G+1 PASSES PER STEP, NOT G.
        #
        # The event heads MUST be read from a pass in which the EVENT slot sees the COMPLETE step,
        # because that is what it sees at training. `model.step(emission_group=gi)` intersects the
        # static mask with `grp < gi`, which is correct for the AGENTS of group `gi` (their static
        # row is already `grp < gi`) and WRONG for the EVENT row, whose static row is "all". Reading
        # the terminal head from the last group's pass therefore feeds it `grp < G-1`:
        #
        #     independent  ZERO emission slots at generation, all 23 at training
        #     grouped      ball + offence but NOT defence
        #     joint        every agent but the last defender
        #
        # A systematic train/generate mismatch on the head that GATES the rollout and produces the
        # co-primary metric. Nothing errors: it reads as "the terminal head did not learn timing".
        #
        # `emission_group = len(groups)` makes `emission_visible_at` return every emitting slot, so
        # this pass reproduces training EXACTLY for every row -- agent j gets
        # `grp < grp[j]` (unchanged) and EVENT gets all. That is also why the cache is committed
        # from THIS pass and not an earlier one: this is the row state training would have produced.
        row = {"tokens_prev": prev_tok, "prev_ok": prev_ok, "pos_now": pos[:, r], "pos_prev": pos_prev,
               "pos_prev2": pos_prev2,
               "emit_tokens": emit_tok, "emit_ok": emit_ok, "emit_pos": emit_pos,
               "role_id": role_id, "side_id": side_id, "ctx": ctx}
        if has_ph:
            row |= {"phase_now": cur_phase, "event_prev": prev_event, "emit_event": emit_ev,
                    "emit_phase": emit_ph, "emit_phase_filled": ph_filled}
        if r < anchor:
            # `emit_filled` MUST BE PASSED EXPLICITLY ON A FORCED ROW, and the default is wrong here.
            # `step` falls back to `emit_filled = emit_ok`, which is correct in free generation
            # (there `emit_ok` is set True slot-by-slot as each emits, so it doubles as "has
            # emitted"). On a forced row `emit_ok` is the play's `step_ok`, so a GUARDED step would
            # read as "not emitted" and get ZEROED -- while `forward`/`assemble` keeps it as
            # `ident + tok(PAD) + pos_mlp(...)`. That is precisely the train/generate divergence T6
            # was written for. Every slot of a forced row has emitted; measurability is separate.
            row["emit_filled"] = torch.ones_like(emit_ok)
        logits = model.step(row, row_idx=r + P, emission_group=len(groups), cache=cache)
        model.commit_row(cache)

        # Advance only live sequences; a finished one keeps its final position (the freeze).
        nxt = torch.where(alive.view(Bn, 1, 1), emit_pos, pos[:, r])
        pos[:, r + 1] = nxt
        out_tok[:, r] = torch.where(alive.view(Bn, 1), emit_tok, torch.full_like(emit_tok, -1))
        if out_mid is not None:
            out_mid[:, r] = torch.sigmoid(logits["mid"][:, 0].float())
        else:
            le = logits["event"][:, 0].float().masked_fill(~legal[cur_phase], float("-inf"))
            out_ep[:, r] = torch.softmax(le / max(temperature, 1e-6), dim=-1)
            out_ev[:, r] = torch.where(alive, emit_ev, torch.full_like(emit_ev, -1))
            out_ph[:, r + 1] = torch.where(alive, emit_ph, cur_phase)
        tp = torch.softmax(logits["terminal"][:, 0].float(), dim=-1)
        out_tp[:, r] = tp

        term = _pick(logits["terminal"][:, 0], greedy, temperature, generator)
        if record_logp:
            lp_term[:, r] = _logp(logits["terminal"][:, 0], term, temperature)
        # A TEACHER-FORCED ROW CANNOT END THE PLAY. The prefix is ground truth and `anchor` was
        # validated against `row_mask`, so the play provably did NOT end before this row -- letting
        # a sampled terminal fire here would freeze the sequence mid-prefix and the "true prefix"
        # would stop being true. The sample is still recorded in `out_tp` above, which is what makes
        # hazard calibration over a true prefix measurable.
        fired = alive & (term > 0) & (r >= anchor)
        T_hat = torch.where(fired, torch.full_like(T_hat, r + 1), T_hat)
        term_cls = torch.where(fired, term, term_cls)
        if fT is None:
            alive = alive & ~fired
        else:
            # Oracle mode: the terminal sample is recorded above and IGNORED here. Liveness is
            # dictated by the play's true length alone.
            alive = (r + 1) < fT

        prev_tok, prev_ok = emit_tok, emit_ok
        if has_ph:
            # Frozen sequences keep their phase; the value is never read for them again.
            prev_event, cur_phase = emit_ev, torch.where(alive, emit_ph, cur_phase)
        if not bool(alive.any()):
            # Every sequence has ended. The remaining rows would all be frozen copies, so stop --
            # and `pos` is already filled forward because the freeze writes the held position.
            pos[:, r + 2:] = pos[:, r + 1:r + 2]
            if has_ph:
                out_ph[:, r + 2:] = out_ph[:, r + 1:r + 2]
            break

    ro = Rollout(
        pos=pos.float().cpu().numpy(), T_hat=T_hat.cpu().numpy(),
        term=term_cls.cpu().numpy(), tokens=out_tok.cpu().numpy(),
        mid=None if out_mid is None else out_mid.float().cpu().numpy(),
        term_prob=out_tp.float().cpu().numpy(),
        nonterm=alive.cpu().numpy(), meta=list(batch.get("meta", [])),
        event=None if not sem_ev else out_ev.cpu().numpy(),
        phase=None if not sem_ev else out_ph.cpu().numpy(),
        event_prob=None if not sem_ev else out_ep.float().cpu().numpy())
    if record_logp:
        ro.logp_tok = lp_tok.cpu().numpy()
        ro.logp_event = lp_ev.cpu().numpy() if sem_ev else None
        ro.logp_term = lp_term.cpu().numpy()
    if ball_snap:
        ro.snap_stats = snap_stats                     # diagnostic only (not a dataclass field)
    return ro


def _logp(logits, idx, temperature: float):
    """log p(idx) under the distribution `_pick` samples from (same float32 softmax, same scale)."""
    import torch
    lp = torch.log_softmax(logits.float() / max(temperature, 1e-6), dim=-1)
    return lp.gather(-1, idx.view(-1, 1)).squeeze(-1)


def _pick(logits, greedy: bool, temperature: float, generator):
    import torch
    if greedy:
        return logits.argmax(-1)
    p = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
    # A CPU GENERATOR AGAINST A CUDA TENSOR RAISES. ATen's `check_generator` rejects the mismatch
    # with `RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'`, so EVERY
    # sampled rollout -- i.e. the `termADE@20` PRIMARY metric -- would have died on its first sample.
    # Latent until now only because every in-tree caller used `greedy=True`.
    if generator is not None and generator.device.type != p.device.type:
        generator = None
    return torch.multinomial(p, 1, generator=generator).squeeze(-1)


def oracle_positions(model, batch: dict, codebooks, *, temperature: float = 1.0,
                     greedy: bool = False, decode_mask: bool = True,
                     generator=None) -> np.ndarray:
    """Roll out forced to each play's TRUE length `T`, ignoring the stop decision.

    -> [B, T_max+1, n_emit, 2]. This is `oracleADE`'s trajectory, and it ISOLATES GEOMETRY FROM
    TIMING -- without it a `termADE` regression is unattributable between the two.

    Clean because forcing to `T` is EXACTLY the supervised range: transitions run `0 .. T-1`, so a
    forced rollout never asks the model for a displacement it was not trained to produce. (The
    `T_hat > T` region of `termADE` DOES go out of distribution, which is correct there -- that is
    the behaviour being penalised.)
    """
    T = int(batch["T"].max())
    r = generate(model, batch, codebooks, h_cap=T, temperature=temperature, greedy=greedy,
                 decode_mask=decode_mask, generator=generator, force_T=batch["T"])
    return r.pos


def h_cap_for(t_max: int = None) -> int:
    from .build import T_MAX
    return H_CAP_MULT * (T_MAX if t_max is None else t_max)


def passes_per_step(with_ball: bool, ordering: str, semantic: str | None = None) -> int:
    return MK.n_passes(with_ball, ordering, semantic)
