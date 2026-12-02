# VENDORED from src/tisc_traj/worldmodel/geometry.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""PER-AGENT GEOMETRY INPUTS -- the torch-free REFERENCE definition. AGENT.md §3 2026-10-20 (wave
plan), `v7.3.0`. `model.geometry_features` is the torch implementation and must agree with this one
(self-test T27 compares them).

Per row and per emitting agent (ball included), from the row's INPUT positions `pos` (frame r), the
two frames before it (`prev` = r-1, `prev2` = r-2; clamped to the first frame, so the first rows
read zero movement) and the play's raw context `ctx` (`vocab.CTX_FIELDS`, unnormalised), 8 numbers:

  0  (x - line_to_gain) / GEO_SCALE      signed; > 0 = past the line to gain. line_to_gain =
                                         LOS + yards_to_go, the attacked goal line when goal-to-go
                                         (and never beyond it)
  1  (GOAL_LINE_ATTACK - x) / GEO_SCALE  to the attacked end zone (< 0 inside it)
  2  y / GEO_SCALE                       to the y = 0 sideline
  3  (FIELD_Y - y) / GEO_SCALE           to the y = FIELD_Y sideline
  4,5  pos - prev                        velocity, yd/frame
  6,7  ACC_SCALE * (pos - 2 prev + prev2) acceleration, yd/frame^2 x ACC_SCALE

The frame is direction-normalised (offence advances toward +x; `vocab.GOAL_LINE_ATTACK` 110) and
`abs_yardline` is flipped with the scene (`build.context_features`); `frame_check` asserts both on
real data before a geometry model trains.
"""
from __future__ import annotations

import numpy as np

from . import vocab as V

GEO_SCALE = 10.0            # yards -> ~unit scale, as relations.REL_SCALE
ACC_SCALE = 10.0            # yd/frame^2 is ~0.01-0.1; x10 puts it on the velocity's scale
N_GEO = 8
GEO_HIDDEN = 320
I_YTG, I_LOS, I_GTG = (V.CTX_FIELDS.index(k) for k in ("yards_to_go", "abs_yardline", "is_goal_to_go"))


def line_to_gain_np(ctx: np.ndarray) -> np.ndarray:
    """[..., N_CTX] raw -> [...] field x of the line to gain."""
    ltg = np.minimum(ctx[..., I_LOS] + ctx[..., I_YTG], V.GOAL_LINE_ATTACK)
    return np.where(ctx[..., I_GTG] > 0.5, V.GOAL_LINE_ATTACK, ltg)


def prev_frames(pos: np.ndarray, lag: int) -> np.ndarray:
    """[R, E, 2] frames -> frame r - lag per row, clamped to frame 0."""
    idx = np.maximum(np.arange(len(pos)) - lag, 0)
    return pos[idx]


def features_np(pos: np.ndarray, prev: np.ndarray, prev2: np.ndarray,
                ctx: np.ndarray) -> np.ndarray:
    """pos, prev, prev2 [..., E, 2]; ctx [..., N_CTX] (broadcast over E) -> [..., E, 8]."""
    pos, prev, prev2 = (np.asarray(a, np.float64) for a in (pos, prev, prev2))
    ctx = np.asarray(ctx, np.float64)
    x, y = pos[..., 0], pos[..., 1]
    ltg = line_to_gain_np(ctx)[..., None]
    S = GEO_SCALE
    f = np.stack([(x - ltg) / S, (V.GOAL_LINE_ATTACK - x) / S, y / S, (V.FIELD_Y - y) / S], axis=-1)
    return np.concatenate([f, pos - prev, ACC_SCALE * (pos - 2 * prev + prev2)], axis=-1)


def frame_check(pos0: np.ndarray, ctx: np.ndarray, offence: list[int], ball: int | None,
                tol_ball: float = 1.0, min_behind: float = 0.9) -> dict:
    """THE FRAME-ALIGNMENT ASSERT (AGENT.md §3 2026-10-20 (wave plan)). pos0 [n, E, 2] the snap
    frame, ctx [n, N_CTX] raw. In the direction-normalised frame the offence lines up BEHIND the LOS
    (mean offensive x < abs_yardline) and the ball sits ON it; a frame or flip error puts either the
    wrong way round. Raises on failure, returns the measurements."""
    los = ctx[:, I_LOS]
    behind = float(np.mean(pos0[:, offence, 0].mean(1) < los))
    out = {"n": int(len(los)), "offence_behind_los": behind,
           "ltg_ahead_of_los": float(np.mean(line_to_gain_np(ctx) >= los))}
    if ball is not None:
        out["ball_los_err_median"] = float(np.median(np.abs(pos0[:, ball, 0] - los)))
    ok = behind >= min_behind and out["ltg_ahead_of_los"] == 1.0 and \
        (ball is None or out["ball_los_err_median"] <= tol_ball)
    if not ok:
        raise AssertionError(f"geometry frame check FAILED: {out}")
    return out
