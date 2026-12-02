"""Publish a decoded row and advance its rolling state in one CUDA launch."""

import triton
import triton.language as tl


@triton.jit
def _write_row(
    GID, ROW, OUT_POS, OUT_TOK, OUT_OK, OUT_EV_PROB, OUT_EV, OUT_PHASE, OUT_TERM_PROB, OUT_RESID,
    POS, TOK, OK, EV_PROB, EV, PHASE, TERM_PROB, RESID, NEXT_TOK, NEXT_OK, NEXT_EVENT, NEXT_PHASE,
    NEXT_ALIVE, TERM_ROW, TERM, POS_NOW, POS_PREV, POS_PREV2, PREV_TOK, PREV_OK, PREV_EVENT,
    CUR_PHASE, ALIVE, T_HAT, ST_TERM, BOS,
    CAP: tl.constexpr, H: tl.constexpr, E: tl.constexpr, N_EVENT: tl.constexpr, N_TERM: tl.constexpr,
    FORCED: tl.constexpr, BLOCK: tl.constexpr,
):
    sample = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    gid = tl.load(GID + sample)
    row = tl.load(ROW)
    # Padding uses a shared scratch ID. Only real futures publish outputs.
    visible = (gid >= 0) & (gid < CAP)
    frame = gid * (H + 1) + row + 1
    step = gid * H + row

    xy = sample * (E * 2) + col
    pos_mask = col < E * 2
    pos = tl.load(POS + xy, pos_mask, 0)
    now = tl.load(POS_NOW + xy, pos_mask, 0)
    prev = tl.load(POS_PREV + xy, pos_mask, 0)
    tl.store(OUT_POS + frame * (E * 2) + col, pos, visible & pos_mask)
    tl.store(POS_PREV2 + xy, prev, pos_mask)
    tl.store(POS_PREV + xy, now, pos_mask)
    tl.store(POS_NOW + xy, pos, pos_mask)

    token = sample * E + col
    slot_mask = col < E
    tl.store(OUT_TOK + step * E + col, tl.load(TOK + token, slot_mask, 0), visible & slot_mask)
    tl.store(OUT_OK + step * E + col, tl.load(OK + token, slot_mask, 0), visible & slot_mask)
    tl.store(PREV_TOK + token, tl.load(NEXT_TOK + token, slot_mask, 0), slot_mask)
    tl.store(PREV_OK + token, tl.load(NEXT_OK + token, slot_mask, 0), slot_mask)
    if FORCED:
        tl.store(OUT_RESID + step * E + col, tl.load(RESID + token, slot_mask, 0), visible & slot_mask)

    event_mask = col < N_EVENT
    end_mask = col < N_TERM
    event_prob = tl.load(EV_PROB + sample * N_EVENT + col, event_mask, 0)
    term_prob = tl.load(TERM_PROB + sample * N_TERM + col, end_mask, 0)
    tl.store(OUT_EV_PROB + step * N_EVENT + col, event_prob, visible & event_mask)
    tl.store(OUT_TERM_PROB + step * N_TERM + col, term_prob, visible & end_mask)
    tl.store(OUT_EV + step, tl.load(EV + sample), visible)
    tl.store(OUT_PHASE + frame, tl.load(PHASE + sample), visible)

    tl.store(PREV_EVENT + sample, tl.load(NEXT_EVENT + sample))
    tl.store(CUR_PHASE + sample, tl.load(NEXT_PHASE + sample))
    tl.store(ALIVE + sample, tl.load(NEXT_ALIVE + sample))
    tl.store(T_HAT + sample, tl.load(TERM_ROW + sample))
    tl.store(ST_TERM + sample, tl.load(TERM + sample))
    tl.store(BOS + sample, 0)


def write_row(out, state, row, result, forced):
    """Return False for uncommon layouts handled by the original PyTorch writes."""
    source = tuple(result[name] for name in (
        "new_pos", "out_tok", "out_ok", "ep", "out_ev", "out_ph", "tp",
    ))
    residual = result["resid"] if forced else result["out_tok"]
    advancing = tuple(result[name] for name in ("tok", "ok", "ev", "cur_next", "alive_next", "T_hat", "term"))
    if not all(tensor.is_contiguous() for tensor in (*source, residual, *advancing)):
        return False
    output = tuple(out[name] for name in ("pos", "tokens", "ok", "event_prob", "event", "phase", "term_prob", "force_resid"))
    rolling = tuple(state[name] for name in (
        "pos_now", "pos_prev", "pos_prev2", "prev_tok", "prev_ok", "prev_event", "cur_phase", "alive", "T_hat", "term", "bos",
    ))
    capacity, horizon, slots = out["tokens"].shape
    events, terminals = out["event_prob"].shape[-1], out["term_prob"].shape[-1]
    _write_row[(state["gid"].numel(),)](
        state["gid"], row, *output, *source, residual, *advancing, *rolling,
        CAP=capacity - 1, H=horizon, E=slots, N_EVENT=events, N_TERM=terminals,
        FORCED=forced, BLOCK=triton.next_power_of_2(max(slots * 2, events, terminals)), num_warps=1,
    )
    return True
