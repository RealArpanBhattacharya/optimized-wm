"""A DRAWN ROUTE -> PER-ROW TARGET POSITIONS, with physical checks -- torch-free.
AGENT.md §3 2026-10-09 (product_demo), decision 8 and plan item 3 (+ the 2026-10-15 requirement
that velocity / acceleration be continuous where the drawn route takes over).

The UI hands a polyline in field coordinates (yd, direction-normalised: offence attacks +x). The
route always STARTS AT THE AGENT'S CURRENT POSITION (continuity by construction): the polyline's
first vertex is replaced by it. Timing is a speed profile along arc length, frame by frame
(0.1 s), that ramps from the agent's current speed toward the requested speed at a bounded
acceleration, so a route never asks for an instantaneous change of speed.

The per-row TARGETS are turned into the model's displacement tokens at rollout time, closed-loop
from wherever the agent actually is (`generate.py`; numpy twin `closed_loop` below): token =
the PHYSICALLY LEGAL codeword nearest to (target - current position). So the forced agent tracks
the route to within the codebook's quantisation, and if the route starts somewhere the agent is not
(an upstream edit moved him), he converges at the speed bound instead of teleporting -- the
residual is reported per row, never hidden.

WARNINGS, NOT SILENT FIXES: requested speed above the bound is clipped and flagged; an abrupt
change of direction at the hand-over (implied acceleration above `A_WARN`) is flagged.
"""
from __future__ import annotations

import numpy as np

from ._vendor import codebook as CB

DT = 0.1                                    # s per frame
V_MAX = CB.PHYS_BOUND["player"] / DT        # 11.36 yd/s -- the decode bound, in yd/s
V_MIN = 0.5                                 # yd/s; slower = use a hold
A_RAMP = 8.0                                # yd/s^2, speed-change rate of the timing profile
A_WARN = 10.0                               # yd/s^2, flag above this at the hand-over
# A_RAMP / A_WARN ARE PROVISIONAL engineering constants (elite sprint starts reach ~7-9 m/s^2);
# not yet measured on this dataset.


def route_targets(polyline, start_xy, start_vel, speed, max_rows: int) -> dict:
    """polyline [n, 2] (n >= 2; vertex 0 is replaced by `start_xy`), start_vel [2] yd/s (the agent's
    current velocity), speed yd/s -- ONE number for the whole route, or one PER SEGMENT (n - 1
    values; segment k runs from vertex k to k + 1) -> {"xy" [m, 2] targets for frames r0+1 ..
    r0+m, "warnings" [str], "speeds" (the per-segment speeds used)}. `max_rows` caps m.

    Timing: frame by frame along arc length, the speed moves toward the CURRENT segment's speed at
    <= A_RAMP yd/s^2 (from the agent's own speed at the start), so a speed change happens over a few
    frames after the vertex where it was set. Vertex spacing does not matter -- only the speeds do."""
    pts = np.asarray(polyline, np.float64).reshape(-1, 2).copy()
    start = np.asarray(start_xy, np.float64)
    v0 = np.asarray(start_vel, np.float64)
    warnings: list[str] = []
    n_seg = len(pts) - 1
    sp = np.full(max(n_seg, 0), float(speed)) if np.ndim(speed) == 0 else np.asarray(speed, np.float64)
    if n_seg < 1 or len(sp) != n_seg:
        return {"xy": np.zeros((0, 2)), "warnings": ["a route needs >= 1 segment and one speed per segment"],
                "speeds": []}
    pts[0] = start
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = seg > 1e-6                                   # drop zero-length segments with their speeds
    if not keep.any():
        return {"xy": np.zeros((0, 2)), "warnings": ["route has zero length"], "speeds": []}
    pts = np.vstack([pts[:1], pts[1:][keep]])
    sp, seg = sp[keep], seg[keep]
    if (sp > V_MAX).any():
        warnings.append(f"requested speed {sp.max():.1f} yd/s exceeds the physical bound {V_MAX:.1f} yd/s; clipped")
    sp = np.clip(sp, V_MIN, V_MAX)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    L = float(cum[-1])
    s, v = 0.0, float(min(np.linalg.norm(v0), V_MAX))
    arc = []
    while s < L - 1e-9 and len(arc) < max_rows:
        k = min(int(np.searchsorted(cum, s, side="right")) - 1, len(sp) - 1)
        tgt = sp[k]
        v = min(tgt, v + A_RAMP * DT) if v < tgt else max(tgt, v - A_RAMP * DT)
        s = min(L, s + v * DT)
        arc.append(s)
    if len(arc) == max_rows and s < L - 1e-9:
        warnings.append(f"route cut at {max_rows} frames ({max_rows * DT:.1f} s): only {s:.1f} of its "
                        f"{L:.1f} yd fit at these speeds")
    arc = np.asarray(arc)
    xy = np.stack([np.interp(arc, cum, pts[:, 0]), np.interp(arc, cum, pts[:, 1])], axis=1)
    if len(xy):
        v1 = (xy[0] - start) / DT
        acc = float(np.linalg.norm(v1 - v0) / DT)
        if acc > A_WARN:
            warnings.append(f"sharp change from the player's current motion at the start "
                            f"({acc:.0f} yd/s^2 implied; flagged above {A_WARN:.0f})")
    # frames (counted from the route's first row) at which each drawn vertex is reached; None =
    # beyond the cut. `vertex_index` maps them back to the polyline's vertices.
    arrive = [int(np.searchsorted(arc, c - 1e-9)) + 1 for c in cum[1:]]
    vframes = [n if n <= len(arc) else None for n in arrive]
    vidx = (np.flatnonzero(keep) + 1).tolist()
    return {"xy": xy, "warnings": warnings, "speeds": sp.tolist(), "vertex_frames": vframes,
            "vertex_index": vidx}


def hold_targets(start_xy, n_rows: int) -> np.ndarray:
    """Stand still for `n_rows` rows (a 'hold' edit)."""
    return np.repeat(np.asarray(start_xy, np.float64)[None], int(n_rows), axis=0)


def closed_loop(start_xy, targets, C, bad=None) -> tuple[np.ndarray, np.ndarray]:
    """The numpy twin of the generator's online forcing: from `start_xy`, per row the legal codeword
    nearest to (target - current). -> (tokens [m], positions [m, 2]). `bad` [V] bool = the decode
    mask (codewords that may not be emitted)."""
    C = np.asarray(C, np.float64)
    ok = np.ones(len(C), bool) if bad is None else ~np.asarray(bad, bool)
    idx = np.flatnonzero(ok)
    cur = np.asarray(start_xy, np.float64).copy()
    toks, out = [], []
    for tgt in np.asarray(targets, np.float64):
        d = np.linalg.norm(C[idx] - (tgt - cur), axis=1)
        k = int(idx[np.argmin(d)])
        cur = cur + C[k]
        toks.append(k)
        out.append(cur.copy())
    return np.asarray(toks, np.int64), np.asarray(out).reshape(-1, 2)
