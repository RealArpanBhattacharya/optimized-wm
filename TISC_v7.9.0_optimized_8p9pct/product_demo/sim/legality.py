"""SAMPLING MASKS THAT KEEP A ROLLOUT CONSISTENT WITH WHAT THE USER FORCED -- torch-free.
AGENT.md §3 2026-10-09 (product_demo), decisions 5-6 and plan item 5.

Three masks, all applied to SAMPLING ONLY (never a model input, never the network's state):

1. EVENT LOOK-AHEAD. A free row may sample only events from which every later forced event (and a
   forced terminal's phase) stays reachable. Exact, by backward dynamic programming over phases:
   `A[r]` = the phases allowed at row r's input (phase[r]) such that some legal continuation meets
   every constraint at rows >= r. With nothing forced, `A[r]` = every phase and the mask reduces to
   the model's own `vocab.legal_events` -- asserted in the tests. The phase is DERIVED from the
   event (`vocab.TRANSITION`), so constraining events is the whole of it.
   This removes futures that contradict the forced content; it does NOT shift motion the way a true
   posterior would (conditioning on the future is not something an autoregressive sampler can do).
2. NO STOP BEFORE THE LAST FORCED ROW. A play that ended early would silently drop the forced rest.
   A FORCED event / terminal must land in a phase holding >= FORCE_SHARE (1%) of that class's train
   occurrences -- stricter than the free-sampling rule (>= K plays). Without it a forced catch on a
   run play was reached straight out of PRE_RELEASE (215 train catches, 0.23%, are tagged that way)
   and the model never threw (GPU check `events`, 2026-10-23); with it the look-ahead makes a throw
   happen first. The same COMMON-TRANSITION table (`FORCE_EV`) is used for reachability and for the
   mask on every row where the look-ahead BINDS (some phase is excluded at the next row): there,
   reaching a forced catch after a handoff via a rare "pass_arrived" tag (59 train steps from
   POST_HANDOFF) was the model's only way out (GPU check, seed 0), now excluded, so the look-ahead
   steers toward the common story instead (a throw). Unconstrained rows keep the model's legality.
3. PHASE-CONSISTENT TERMINALS. A terminal class may fire only in a phase where it ends >= K train
   plays (`phase_terminal_counts.json`, `tools/phase_terminal_counts.py`), e.g. no END_INCOMPLETE
   while the ball is caught. Data-derived, like `legal_events`. CONTINUE is always allowed.

Row convention (the rollout's): the event of row r moves phase[r] -> phase[r + 1]; the terminal of
row r is read with phase[r + 1] and, if it fires, the play has T = r + 1 steps.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._vendor import vocab as V

K_TERM = 10
FORCE_SHARE = 0.01
COUNTS_PATH = Path(__file__).resolve().parent / "phase_terminal_counts.json"
TRANS = np.asarray(V.TRANSITION, np.int64)              # [N_PHASE, N_EVENT] -> next phase
LEGAL_EV = np.asarray(V.legal_events(), bool)           # [N_PHASE, N_EVENT]
_EVC = np.asarray(V.PHASE_EVENT_COUNTS, np.float64)
FORCE_EV = LEGAL_EV & (_EVC >= FORCE_SHARE * _EVC.sum(0, keepdims=True))   # target phases of a forced event


@lru_cache(maxsize=1)
def _term_counts() -> np.ndarray:
    d = json.loads(COUNTS_PATH.read_text())
    if d["phases"] != list(V.PHASE_LABELS) or d["terminals"] != list(V.TERMINAL_TOKENS):
        raise ValueError(f"{COUNTS_PATH}: label order differs from the vocab")
    return np.asarray(d["counts"], np.int64)


def force_terminals() -> np.ndarray:
    """[N_PHASE, N_TERM] -- phases a FORCED terminal may land in (>= FORCE_SHARE of its plays)."""
    c = _term_counts().astype(np.float64)
    return legal_terminals() & (c >= FORCE_SHARE * np.maximum(c.sum(0, keepdims=True), 1))


@lru_cache(maxsize=1)
def legal_terminals(k: int = K_TERM) -> np.ndarray:
    """[N_PHASE, N_TERM] bool -- True where the class may end a play in that phase. CONTINUE True."""
    out = _term_counts() >= k
    out[:, V.CONTINUE] = True
    return out


class Infeasible(ValueError):
    """The forced content cannot all happen (e.g. a forced catch with no throw reachable before it)."""


def allowed_phases(h_cap: int, events: dict[int, int], terminal: tuple[int, int] | None,
                   start_row: int = 0) -> np.ndarray:
    """[h_cap + 1, N_PHASE] bool, A[r] for rows start_row .. h_cap (rows below start_row: all True).

    events {row: event id} forced; terminal (T, class) = the play ends after row T - 1 with `class`.
    """
    P = V.N_PHASE
    A = np.ones((h_cap + 1, P), bool)
    if terminal is not None:
        T, c = terminal
        if not (start_row < T <= h_cap):
            raise Infeasible(f"forced terminal at T={T} is outside rows {start_row + 1}..{h_cap}")
        A[T] = force_terminals()[:, c]
        if not A[T].any():
            raise Infeasible(f"terminal {V.TERMINAL_TOKENS[c]} ends no train play in any phase")
    for r in range(h_cap - 1, start_row - 1, -1):
        nxt = A[r + 1]
        if r in events:
            e = int(events[r])
            ok = FORCE_EV[:, e] & nxt[TRANS[:, e]]
        else:
            ok = (FORCE_EV & nxt[TRANS]).any(axis=1) if not nxt.all() else np.ones(P, bool)
        A[r] = A[r] & ok if (terminal is not None and r == terminal[0]) else ok
    return A


def check_feasible(A: np.ndarray, start_row: int, start_phase: int) -> None:
    if not A[start_row, start_phase]:
        raise Infeasible(f"the forced events / terminal cannot all be reached from phase "
                         f"{V.PHASE_LABELS[start_phase]} at row {start_row}")


def event_mask(A: np.ndarray, events: dict[int, int]) -> np.ndarray:
    """[h_cap, N_PHASE, N_EVENT] bool -- what row r may emit given phase[r]. A forced row allows
    only its forced event (the generator overwrites the sample there anyway)."""
    h_cap = A.shape[0] - 1
    binding = ~A[1:].all(axis=1)                  # [h]: the next row excludes some phase
    base = np.where(binding[:, None, None], FORCE_EV[None], LEGAL_EV[None])
    m = base & A[1:][:, TRANS]                    # m[r, p, e] = base[p, e] & A[r + 1, TRANS[p, e]]
    for r, e in events.items():
        if r < h_cap:
            keep = m[r, :, e].copy()
            m[r] = False
            m[r, :, e] = keep
    # A phase that cannot occur at row r keeps the plain legality (never sampled from in practice;
    # it keeps every row of the mask non-empty, since NONE is always legal).
    dead = ~m.any(axis=2)
    m[dead] = LEGAL_EV[np.nonzero(dead)[1]]
    return m


def terminal_mask(h_cap: int, no_stop_before: int, terminal: tuple[int, int] | None,
                  phase_consistent: bool = True) -> np.ndarray:
    """[h_cap, N_PHASE, N_TERM] bool -- what row r's terminal may be, given phase[r + 1].
    Rows r < no_stop_before allow CONTINUE only; after a forced terminal the play has ended."""
    base = legal_terminals() if phase_consistent else np.ones((V.N_PHASE, V.N_TERM), bool)
    m = np.broadcast_to(base, (h_cap, V.N_PHASE, V.N_TERM)).copy()
    stop = no_stop_before if terminal is None else max(no_stop_before, terminal[0] - 1)
    if stop > 0:
        m[:min(stop, h_cap), :, 1:] = False
    if terminal is not None:
        T, c = terminal
        m[T - 1] = False
        m[T - 1, :, c] = True
    return m


def forceable_events(h_cap: int, row: int, events: dict[int, int], terminal, start_row: int,
                     start_phase: int) -> list[int]:
    """Event ids the user may force at `row` given everything else already forced (non-NONE)."""
    out = []
    for e in range(1, V.N_EVENT):
        ev = dict(events)
        ev[row] = e
        try:
            A = allowed_phases(h_cap, ev, terminal, start_row)
        except Infeasible:
            continue
        if A[start_row, start_phase]:
            out.append(e)
    return out


def forceable_terminals(h_cap: int, T: int, events: dict[int, int], start_row: int,
                        start_phase: int) -> list[int]:
    out = []
    for c in range(1, V.N_TERM):
        try:
            A = allowed_phases(h_cap, events, (T, c), start_row)
        except Infeasible:
            continue
        if A[start_row, start_phase]:
            out.append(c)
    return out
