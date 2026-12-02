"""THE INTERACTIVE SESSION -- torch-free, runs in the LOCAL server. AGENT.md §3 2026-10-09 plan item 6.

State lives here, not on the GPU: the Modal container is stateless (it may scale to zero between
calls), so every rollout request carries everything it needs (play, seed, history, ForceSpec).

    Session(play)
      branches {id: Branch}   a tree. Branch 0 is THE REAL PLAY (its "result" is the recorded play);
                              every other branch is a model rollout.
      draft                   edits being composed at one row of the current branch

A ROLLOUT BRANCH = (parent, row R, spec for rows >= R, seed) + its result. Rolling out "from here"
at row R REPLAYS the parent's first R rows exactly (teacher-forced: the model sees them as history,
never re-samples them) and generates from R with the parent's spec at rows >= R plus the draft.
Off the real play at R = 0 that is a rollout from the snap; at R > 0 it is "the real play up to here,
then the model". A child KEEPS ITS PARENT'S SEED by default: per-row seeding
(`generate.row_seed`) makes both use the same random numbers, so what differs between them is caused
by the edit, not by sampling noise. "Re-roll" draws a new seed.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field

import numpy as np

from . import forcing as FO
from . import legality as LG
from . import paths as PA
from ._vendor import vocab as V
from ._vendor.build import T_MAX

H_CAP = 240
REAL = 0


@dataclass
class Branch:
    id: int
    parent: int | None
    row: int                      # R: rows < R replayed from the parent
    spec: FO.ForceSpec
    seed: int
    result: dict | None = None
    label: str = ""

    def summary(self) -> dict:
        r = self.result or {}
        return {"id": self.id, "parent": self.parent, "row": self.row, "seed": self.seed,
                "label": self.label, "T": r.get("T"), "term": r.get("term"), "error": r.get("error"),
                "wall_s": r.get("wall_s"),
                "n_forced": len(self.spec.agents) + len(self.spec.events) + (self.spec.terminal is not None)}


@dataclass
class Draft:
    """Edits not yet rolled out. `row` = the EDIT ROW, where new routes / holds start (from the
    players' positions there). `branch` = where the rollout will branch: the earliest edit row used
    since the last rollout, so moving the edit row never discards edits made at another row."""
    row: int = 0
    spec: FO.ForceSpec = field(default_factory=FO.ForceSpec)
    warnings: list = field(default_factory=list)
    branch: int | None = None

    @property
    def R(self) -> int:
        return self.row if self.branch is None else self.branch

    def empty(self) -> bool:
        return not (self.spec.agents or self.spec.events or self.spec.terminal is not None)


class Session:
    def __init__(self, sim, split: str, i: int):
        self.sim, self.split, self.i = sim, split, int(i)
        p = self.play = sim.play(split, i)
        real = {"T": p["T"], "term": p["term"], "pos": p["pos"], "tokens": p["tokens"], "ok": p["ok"],
                "event": p["event"], "phase": p["phase"], "p_end": None, "seed": None}
        self.branches: dict[int, Branch] = {REAL: Branch(REAL, None, 0, FO.ForceSpec(),
                                                         random.randrange(2 ** 31), real, "real play")}
        self._ids = itertools.count(1)
        self.current = REAL
        self.draft = Draft()

    def cur(self) -> Branch:
        return self.branches[self.current]

    # ------------------------------------------------------------------ state
    def state_at(self, row: int) -> dict:
        """The current branch's state at `row`: positions, velocities (yd/s), phase."""
        r = self.cur().result
        pos = np.asarray(r["pos"], np.float32)
        row = int(np.clip(row, 0, len(pos) - 1))
        # at the snap the previous frame is the prefix's last (its ball column = the snap spot)
        prev = pos[row - 1] if row > 0 else np.asarray(self.play["pre_pos"], np.float32)[-1]
        ph = r["phase"]
        return {"row": row, "pos": pos[row], "vel": (pos[row] - prev) / PA.DT,
                "phase": int(ph[min(row, len(ph) - 1)])}

    def combined(self) -> FO.ForceSpec:
        """What the next branch forces: the current branch's spec at rows >= the branch row, with
        the draft's edits on top (a new route for a slot replaces its old one from there)."""
        spec = self.cur().spec.from_row(self.draft.R)
        for a in self.draft.spec.agents:
            spec = spec.with_agent(a)
        d = self.draft.spec
        return FO.ForceSpec(spec.agents, {**spec.events, **d.events},
                            d.terminal if d.terminal is not None else spec.terminal)

    # ------------------------------------------------------------------ rollouts
    def roll_from(self, *, reroll: bool = False) -> Branch:
        """Roll out from the branch row of the current branch, the draft applied."""
        par = self.cur()
        R = self.draft.R
        if not 0 <= R <= par.result["T"]:
            raise FO.SpecError(f"this play has {par.result['T']} steps; cannot branch at row {R}")
        hist = None
        if R > 0:
            p = par.result
            hist = {"tokens": np.asarray(p["tokens"])[:R].tolist(), "ok": np.asarray(p["ok"])[:R].tolist(),
                    "pos": np.asarray(p["pos"], np.float32)[:R + 1].tolist(),
                    "event": np.asarray(p["event"])[:R].tolist(),
                    "phase": np.asarray(p["phase"])[:R + 1].tolist()}
        seed = random.randrange(2 ** 31) if reroll else par.seed
        src = "real play" if par.id == REAL else f"#{par.id}"
        what = "rollout from the snap" if R == 0 else f"{src} up to frame {R}, then the model"
        n_edit = len(self.draft.spec.agents) + len(self.draft.spec.events) + (self.draft.spec.terminal is not None)
        b = Branch(next(self._ids), par.id, R, self.combined(), seed,
                   label=what + (f" · {n_edit} new edit{'s' * (n_edit != 1)}" if n_edit else "")
                         + (" · new seed" if reroll else " · same seed"))
        b.result = self.sim.rollout(self.split, self.i, seed, b.spec.to_dict(), hist, 0)
        self.branches[b.id] = b
        if not b.result.get("error"):
            self.current = b.id
            self.draft = Draft(row=R)
        return b

    def futures(self, k: int = 1000, *, reroll: bool = False, mode: str = "regular", ret: str = "full",
                n_sample: int = 40) -> dict:
        """K futures of what `roll_from` would roll ONE of: the current branch's first R rows replayed,
        the combined spec (current branch from R + the draft) applied. Nothing is added to the branch
        tree; the result (numpy arrays, `sim/futures.py`) is kept as `last_futures`."""
        par = self.cur()
        R = self.draft.R
        if not 0 <= R <= par.result["T"]:
            raise FO.SpecError(f"this play has {par.result['T']} steps; cannot branch at row {R}")
        hist = None
        if R > 0:
            p = par.result
            hist = {"tokens": np.asarray(p["tokens"])[:R].tolist(), "ok": np.asarray(p["ok"])[:R].tolist(),
                    "pos": np.asarray(p["pos"], np.float32)[:R + 1].tolist(),
                    "event": np.asarray(p["event"])[:R].tolist(),
                    "phase": np.asarray(p["phase"])[:R + 1].tolist()}
        seed = random.randrange(2 ** 31) if reroll else par.seed
        out = self.sim.futures(self.split, self.i, int(k), seed, self.combined().to_dict(), hist, 0, mode=mode,
                               ret=ret, n_sample=n_sample)
        self.last_futures = out
        return out

    def pin_story(self) -> int:
        """Force the current branch's own events (rows >= the branch row) and its ending, so an edit
        changes the motion but keeps the story. Existing draft events / ending take precedence.
        -> the number of items pinned."""
        r = self.cur().result
        R = self.draft.R
        ev = {t: int(e) for t, e in enumerate(r["event"]) if t >= R and int(e) > 0}
        ev.update(self.draft.spec.events)
        term = self.draft.spec.terminal
        if term is None and int(r["term"]) > 0 and int(r["T"]) > R:
            term = (int(r["T"]), int(r["term"]))
        n = len(ev) - len(self.draft.spec.events) + (term is not None and self.draft.spec.terminal is None)
        self.draft.spec = FO.ForceSpec(self.draft.spec.agents, ev, term)
        return n

    def delete(self, bid: int) -> list[int]:
        """Delete a branch AND everything branched from it (a child replays its parent, so it
        cannot outlive it). The real play cannot be deleted. -> the ids removed."""
        bid = int(bid)
        if bid == REAL or bid not in self.branches:
            raise KeyError(bid)
        gone, todo = [], [bid]
        while todo:
            x = todo.pop()
            gone.append(x)
            todo.extend(b.id for b in self.branches.values() if b.parent == x)
        if self.current in gone:
            self.current = self.branches[bid].parent if self.branches[bid].parent is not None else REAL
            self.draft = Draft(row=min(self.draft.row, self.cur().result["T"]))
        for x in gone:
            del self.branches[x]
        return gone

    def select(self, bid: int) -> None:
        b = self.branches.get(int(bid))
        if b is None or (b.result or {}).get("error"):
            raise KeyError(bid)
        self.current = b.id
        self.draft = Draft(row=min(self.draft.row, b.result["T"]))

    # ------------------------------------------------------------------ the draft
    def set_row(self, row: int) -> None:
        """Move the edit row (where new routes / holds start). Edits already made are KEPT; the
        rollout then branches at the earliest edit row used."""
        row = int(np.clip(int(row), 0, self.cur().result["T"]))
        d = self.draft
        d.branch = row if d.empty() else min(d.R, row)
        d.row = row

    def draft_check(self) -> str | None:
        """None if everything forced is feasible from the draft row, else the reason."""
        try:
            FO.validate(self.combined(), h_cap=H_CAP, start_row=self.draft.R,
                        start_phase=self.state_at(self.draft.R)["phase"])
            return None
        except (FO.SpecError, LG.Infeasible) as e:
            return str(e)

    def add_route(self, slot: int, polyline, speed) -> list[str]:
        """`speed`: one value, or one per segment. A route is capped at the longest play the model
        trained on (T_MAX = 120 frames = 12 s from the snap): forced content also keeps the play
        alive, so a longer route would force the play past anything in the data."""
        r = self._route(slot, polyline, speed)
        if len(r["xy"]):
            f = FO.AgentForce(int(slot), self.draft.row, r["xy"], "route",
                              {"speeds": r["speeds"], "warnings": r["warnings"]})
            self.draft.spec = self.draft.spec.with_agent(f)
        w = list(r["warnings"])
        if self.draft.row > self.draft.R:
            w.append(f"this route starts at frame {self.draft.row} but the rollout branches at frame "
                     f"{self.draft.R}: if earlier edits move him, he converges onto the route (max miss shown)")
        self.draft.warnings = [f"slot {slot}: {x}" for x in w]
        return w

    def _route(self, slot: int, polyline, speed) -> dict:
        st = self.state_at(self.draft.row)
        return PA.route_targets(polyline, st["pos"][slot], st["vel"][slot], speed,
                                max(T_MAX - self.draft.row, 1))

    def preview_route(self, slot: int, polyline, speed) -> dict:
        """The timing of a route being drawn, WITHOUT adding it: the same computation as
        `add_route`. -> row0, per-frame targets, and the absolute frame each vertex is reached."""
        r = self._route(slot, polyline, speed)
        R0 = self.draft.row
        return {"row0": R0, "xy": np.asarray(r["xy"]).round(3).tolist(), "warnings": r["warnings"],
                "vertex_frames": [None if n is None else R0 + n for n in r.get("vertex_frames", [])],
                "vertex_index": r.get("vertex_index", [])}

    def add_hold(self, slot: int, n_rows: int) -> None:
        st = self.state_at(self.draft.row)
        n = int(min(max(int(n_rows), 1), max(T_MAX - self.draft.row, 1)))
        f = FO.AgentForce(int(slot), self.draft.row, PA.hold_targets(st["pos"][slot], n), "hold", {})
        self.draft.spec = self.draft.spec.with_agent(f)

    def set_event(self, row: int, event: int | None) -> None:
        ev = dict(self.draft.spec.events)
        if event is None:
            ev.pop(int(row), None)
        else:
            if int(row) < self.draft.R:
                raise FO.SpecError(f"events can be forced only at or after the branch row (frame "
                                   f"{self.draft.R}); click 'Edit from this row' earlier first")
            ev[int(row)] = int(event)
        self.draft.spec = FO.ForceSpec(self.draft.spec.agents, ev, self.draft.spec.terminal)

    def set_terminal(self, T: int | None, cls: int | None) -> None:
        t = None if (T is None or cls is None) else (int(T), int(cls))
        self.draft.spec = FO.ForceSpec(self.draft.spec.agents, self.draft.spec.events, t)

    def clear_slot(self, slot: int) -> None:
        self.draft.spec = FO.ForceSpec([a for a in self.draft.spec.agents if a.slot != int(slot)],
                                       self.draft.spec.events, self.draft.spec.terminal)

    def clear_draft(self) -> None:
        self.draft = Draft(row=self.draft.row)

    def forceable(self, row: int) -> dict:
        """Events forceable at `row` and endings forceable right after it, given everything forced."""
        c = self.combined()
        R = self.draft.R
        sp = self.state_at(R)["phase"]
        row = int(row)
        ev = LG.forceable_events(H_CAP, row, c.events, c.terminal, R, sp) if row >= R else []
        te = LG.forceable_terminals(H_CAP, row + 1, c.events, R, sp) \
            if row >= max(R, c.last_forced_row()) else []
        return {"row": row, "events": ev, "terminals": te}

    # ------------------------------------------------------------------ export
    def export(self) -> dict:
        p = self.play
        b = self.cur()
        return {"play": {k: p[k] for k in ("split", "i", "meta", "T", "term", "pre_pos", "role_id",
                                           "side_id", "ctx")},
                "branches": [x.summary() for x in self.branches.values()],
                "current": b.id, "result": b.result, "spec": b.spec.to_dict(),
                # for the faint comparison layers: the recorded play and this branch's parent
                "real_result": {k: self.branches[REAL].result[k] for k in ("T", "pos")},
                "parent_result": None if b.parent is None else
                {k: self.branches[b.parent].result[k] for k in ("T", "pos")},
                "draft": {"row": self.draft.row, "branch": self.draft.R, "spec": self.draft.spec.to_dict(),
                          "combined": self.combined().to_dict(),
                          "warnings": self.draft.warnings, "error": self.draft_check()}}


def vocab() -> dict:
    return {"roles": list(V.ROLE_NAMES), "sides": list(V.SIDE_NAMES), "events": list(V.EVENT_LABELS),
            "phases": list(V.PHASE_LABELS), "terminals": list(V.TERMINAL_TOKENS),
            "slots": V.slot_layout(True, "A2"), "h_cap": H_CAP, "dt": PA.DT, "v_max": PA.V_MAX,
            "field": {"x": V.FIELD_X, "y": V.FIELD_Y}}
