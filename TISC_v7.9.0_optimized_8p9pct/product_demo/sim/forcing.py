"""WHAT THE USER FORCES, VALIDATED AND COMPILED FOR THE GENERATOR -- torch-free.
AGENT.md §3 2026-10-09 (product_demo), decisions 1-6 and plan item 2.

A `ForceSpec` holds three kinds of forcing, each at rows >= the branch row (rows below it are the
replayed history and cannot be forced):

  agents    per player slot, a run of rows with TARGET positions (a drawn route or a hold). The
            target of row r is the position at frame r + 1.
  events    {row: event id} -- the mid-play event of that row; the phase is derived from it.
  terminal  (T, class) -- the play ends after row T - 1, i.e. it has T steps, with that ending.

Slot identity is the SLOT INDEX (decision 1): ball 0, offence 1-11, defence 12-22 for v7.x with-ball
models (`vocab.slot_layout`). Forcing the BALL is stage v2 (held / flight segments with snapping,
`ball.py`); v1 refuses it.

`compile_spec` produces the arrays `generate.py` consumes: forced targets + masks, forced events,
and the look-ahead / terminal masks from `legality.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import legality as LG
from ._vendor import vocab as V


@dataclass
class AgentForce:
    slot: int
    row0: int                                  # first forced row
    xy: np.ndarray                             # [m, 2] targets for frames row0 + 1 .. row0 + m
    kind: str = "route"                        # "route" | "hold"
    info: dict = field(default_factory=dict)   # speed used, warnings (display only)

    @property
    def rows(self) -> range:
        return range(self.row0, self.row0 + len(self.xy))

    def to_dict(self) -> dict:
        return {"slot": int(self.slot), "row0": int(self.row0), "kind": self.kind,
                "xy": np.asarray(self.xy, np.float64).round(4).tolist(), "info": self.info}

    @staticmethod
    def from_dict(d: dict) -> "AgentForce":
        return AgentForce(int(d["slot"]), int(d["row0"]), np.asarray(d["xy"], np.float64).reshape(-1, 2),
                          d.get("kind", "route"), dict(d.get("info", {})))


@dataclass
class ForceSpec:
    agents: list[AgentForce] = field(default_factory=list)
    events: dict[int, int] = field(default_factory=dict)
    terminal: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        return {"agents": [a.to_dict() for a in self.agents],
                "events": {str(int(r)): int(e) for r, e in self.events.items()},
                "terminal": None if self.terminal is None else [int(self.terminal[0]), int(self.terminal[1])]}

    @staticmethod
    def from_dict(d: dict | None) -> "ForceSpec":
        d = d or {}
        t = d.get("terminal")
        return ForceSpec([AgentForce.from_dict(a) for a in d.get("agents", [])],
                         {int(r): int(e) for r, e in (d.get("events") or {}).items()},
                         None if t is None else (int(t[0]), int(t[1])))

    def last_forced_row(self) -> int:
        """The last row carrying forced content (-1 if none)."""
        rows = [a.row0 + len(a.xy) - 1 for a in self.agents if len(a.xy)] + list(self.events)
        return max(rows) if rows else -1

    def from_row(self, r0: int) -> "ForceSpec":
        """The part of this spec at rows >= r0 (what a branch at r0 inherits)."""
        ag = []
        for a in self.agents:
            k = max(0, r0 - a.row0)
            if k < len(a.xy):
                ag.append(AgentForce(a.slot, a.row0 + k, a.xy[k:], a.kind, a.info))
        ev = {r: e for r, e in self.events.items() if r >= r0}
        term = self.terminal if (self.terminal is not None and self.terminal[0] > r0) else None
        return ForceSpec(ag, ev, term)

    def with_agent(self, f: AgentForce) -> "ForceSpec":
        """Add a forcing for `f.slot`, truncating that slot's existing forcing at `f.row0` (a new
        edit replaces the old one from where it starts)."""
        ag = []
        for a in self.agents:
            if a.slot != f.slot:
                ag.append(a)
            elif a.row0 < f.row0:
                ag.append(AgentForce(a.slot, a.row0, a.xy[:f.row0 - a.row0], a.kind, a.info))
        return ForceSpec(ag + [f], dict(self.events), self.terminal)


class SpecError(ValueError):
    pass


def validate(spec: ForceSpec, *, h_cap: int, start_row: int, start_phase: int,
             with_ball: bool = True) -> np.ndarray:
    """Raise SpecError / legality.Infeasible on a bad spec; return the allowed-phase table A."""
    L = V.slot_layout(with_ball, "A2")
    n_emit = L["n_emit"]
    seen: dict[int, set] = {}
    for a in spec.agents:
        if not 0 <= a.slot < n_emit:
            raise SpecError(f"slot {a.slot} is not an agent slot (0..{n_emit - 1})")
        if with_ball and a.slot == L["ball"]:
            raise SpecError("forcing the ball is stage v2 (held / flight segments); not available yet")
        if a.row0 < start_row:
            raise SpecError(f"slot {a.slot}: forcing starts at row {a.row0}, before the branch row "
                            f"{start_row} (history cannot be forced)")
        if a.row0 + len(a.xy) > h_cap:
            raise SpecError(f"slot {a.slot}: forcing runs past the horizon {h_cap}")
        rows = set(a.rows)
        if rows & seen.get(a.slot, set()):
            raise SpecError(f"slot {a.slot}: overlapping forced rows")
        seen.setdefault(a.slot, set()).update(rows)
        if not np.isfinite(a.xy).all():
            raise SpecError(f"slot {a.slot}: non-finite target")
    for r, e in spec.events.items():
        if not start_row <= r < h_cap:
            raise SpecError(f"event at row {r} is outside rows {start_row}..{h_cap - 1}")
        if not 0 < e < V.N_EVENT:
            raise SpecError(f"event id {e} is not a forceable event")
    if spec.terminal is not None:
        T, c = spec.terminal
        if not 0 < c < V.N_TERM:
            raise SpecError(f"terminal class {c} is not an ending")
        if spec.last_forced_row() > T - 1:
            raise SpecError(f"the play is forced to end after row {T - 1}, but forced content runs to "
                            f"row {spec.last_forced_row()}")
    A = LG.allowed_phases(h_cap, spec.events, spec.terminal, start_row)
    LG.check_feasible(A, start_row, start_phase)
    return A


def compile_spec(spec: ForceSpec, *, h_cap: int, start_row: int, start_phase: int,
                 with_ball: bool = True, phase_consistent_terminal: bool = True) -> dict:
    """-> numpy arrays for `generate.py`:
        f_mask [h_cap, n_emit] bool, f_xy [h_cap, n_emit, 2] float32  (forced targets)
        f_ev [h_cap] int64 (-1 = free)
        ev_mask [h_cap, N_PHASE, N_EVENT] bool, term_mask [h_cap, N_PHASE, N_TERM] bool
        no_stop_before int."""
    A = validate(spec, h_cap=h_cap, start_row=start_row, start_phase=start_phase, with_ball=with_ball)
    n_emit = V.slot_layout(with_ball, "A2")["n_emit"]
    f_mask = np.zeros((h_cap, n_emit), bool)
    f_xy = np.zeros((h_cap, n_emit, 2), np.float32)
    for a in spec.agents:
        rr = np.arange(a.row0, a.row0 + len(a.xy))
        f_mask[rr, a.slot] = True
        f_xy[rr, a.slot] = a.xy
    f_ev = np.full(h_cap, -1, np.int64)
    for r, e in spec.events.items():
        f_ev[r] = e
    nsb = spec.last_forced_row()
    return {"f_mask": f_mask, "f_xy": f_xy, "f_ev": f_ev,
            "ev_mask": LG.event_mask(A, spec.events),
            "term_mask": LG.terminal_mask(h_cap, nsb, spec.terminal, phase_consistent_terminal),
            "no_stop_before": int(nsb)}
