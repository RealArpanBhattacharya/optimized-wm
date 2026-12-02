# VENDORED from src/tisc_traj/worldmodel/labels.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""TRAINING-ONLY PLAY LABELS FROM `playStats` -- torch-free. AGENT.md §3 2026-10-21 (wave v7.8);
statId meanings §1.15. Never model INPUTS (§1.13 leak list): targets for the auxiliary heads.

Per play, from the playlist's `playStats` rows `{gsisId, statId, yards}` and the shard's per-slot
`gsisId` (offence slots 0..10, defence 11..21 in player order):

  target   int   0..10 the targeted receiver's offence slot (115), 11 = none; -1 = unknown
  carrier  int   0..21 the ball carrier at the end (25 interceptor > 21 receiver > 10 rusher >
                 20 sacked passer), 22 = none (an incompletion); -1 on laterals / fumbles / unknown
  tackle   [12]  weights over the 11 defence slots + none (79 / 80 / 82, split evenly); none = 1 when
                 no tackle stat; all -1 (masked) on turnovers or a tackler not on the defence
  yards    int   bin of net yards (YARD_EDGES); -1 on turnovers / no yardage stat
  first    int   1 = first down by rush / pass (3 / 4), 0 = not; -1 when only a penalty first down (5)
  air      int   bin of air yards (111 / 112, AIR_EDGES); -1 when absent
"""
from __future__ import annotations

import numpy as np

N_OFF = N_DEF = 11
YARD_EDGES = (-5, 0, 1, 3, 5, 7, 10, 15, 20, 30)      # 11 bins: < -5, [-5, 0), [0, 1), ..., >= 30
AIR_EDGES = (0, 5, 10, 15, 20, 30)                    # 7 bins: < 0, [0, 5), ..., >= 30
N_YARDS, N_AIR = len(YARD_EDGES) + 1, len(AIR_EDGES) + 1
HEADS = ("target", "carrier", "tackle", "yards", "first", "air")
N_CLASSES = {"target": N_OFF + 1, "carrier": N_OFF + N_DEF + 1, "tackle": N_DEF + 1,
             "yards": N_YARDS, "first": 2, "air": N_AIR}

S_TARGET, S_RUSH, S_RUSH_TD, S_COMP, S_COMP_TD, S_INC, S_REC, S_REC_TD = 115, 10, 11, 15, 16, 14, 21, 22
S_SACKED, S_INT_THROWN, S_INT_RET, S_INT_RET_TD = 20, 19, 25, 26
S_TACKLES = (79, 80, 82)
S_FIRST, S_FIRST_PEN = (3, 4), 5
S_AIR = (111, 112)
S_LATERAL = (12, 23, 27, 47)
S_FUMBLE = (52, 53, 54, 55, 56, 57, 59, 60)


def bin_of(v: float, edges) -> int:
    return int(np.searchsorted(np.asarray(edges, np.float64), v, side="right"))


def play_labels(stats: list[dict], slot_gsis: list[str]) -> dict:
    """stats = the play's `playStats`; slot_gsis = 22 ids in player-slot order (offence first).
    -> {head: label} as described in the module docstring."""
    where = {g: i for i, g in enumerate(slot_gsis) if g}
    ids = [int(s.get("statId", -1)) for s in stats]
    by = {}
    for s, i in zip(stats, ids):
        by.setdefault(i, []).append(s)
    has = lambda *k: any(i in by for i in k)               # noqa: E731
    turnover = has(S_INT_THROWN, S_INT_RET, S_INT_RET_TD) or has(59, 60)
    out = {}
    # target
    if S_TARGET in by:
        j = where.get(by[S_TARGET][0].get("gsisId"), -1)
        out["target"] = j if 0 <= j < N_OFF else -1
    else:
        out["target"] = N_OFF
    # carrier
    if has(*S_LATERAL) or has(*S_FUMBLE):
        out["carrier"] = -1
    else:
        g = None
        for k in (S_INT_RET, S_REC, S_RUSH, S_SACKED):
            if k in by:
                g = by[k][0].get("gsisId")
                break
        if g is None:
            out["carrier"] = N_OFF + N_DEF if S_INC in by else -1
        else:
            out["carrier"] = where.get(g, -1)
    # tackle
    t = np.zeros(N_DEF + 1, np.float32)
    names = sorted({s.get("gsisId") for k in S_TACKLES for s in by.get(k, [])})
    if turnover:
        t[:] = -1
    elif not names:
        t[N_DEF] = 1.0
    else:
        js = [where.get(g, -1) for g in names]
        if all(N_OFF <= j < N_OFF + N_DEF for j in js):
            for j in js:
                t[j - N_OFF] += 1.0 / len(js)
        else:
            t[:] = -1
    out["tackle"] = t
    # yards
    yd = None
    for k in (S_RUSH, S_RUSH_TD, S_COMP, S_COMP_TD, S_SACKED):
        if k in by:
            yd = float(by[k][0].get("yards", 0) or 0)
            break
    if yd is None and S_INC in by:
        yd = 0.0
    out["yards"] = -1 if (turnover or yd is None) else bin_of(yd, YARD_EDGES)
    # first down
    out["first"] = 1 if has(*S_FIRST) else (-1 if S_FIRST_PEN in by else 0)
    # air yards
    air = next((float(by[k][0].get("yards", 0) or 0) for k in S_AIR if k in by), None)
    out["air"] = -1 if air is None else bin_of(air, AIR_EDGES)
    return out


def entropy(labels: np.ndarray, n: int) -> float:
    """Marginal entropy (nats) of integer labels in [0, n), ignoring -1."""
    v = labels[labels >= 0]
    if not len(v):
        return float("nan")
    p = np.bincount(v, minlength=n) / len(v)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())
