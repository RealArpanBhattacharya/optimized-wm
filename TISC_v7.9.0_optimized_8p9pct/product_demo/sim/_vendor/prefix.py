# VENDORED from src/tisc_traj/worldmodel/prefix.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""THE PRE-SNAP PREFIX -- torch-free. AGENT.md §3 2026-10-14 (wave v6.10 / v7.0).

Option A (user, 2026-10-14): the snap is KNOWN, and the model reads a FIXED window of the last
`PREFIX_LEN` = 5 frames before it (0.5 s; the window ladder, §4 2026-10-14 (later), saturates
there and ONE frame carries ~95% of the 1 s value). Positions only -- the deployable input.

A play's prefix is the 5 frames snap-5 .. snap-1 and the 5 displacement tokens between
snap-5 -> ... -> snap, tokenised CLOSED-LOOP with the dataset's own codebook from an exact seed at
snap-5 (`codebook.tokenise`, the same function that built the post-snap tokens). The post-snap
arrays are NOT touched: `recon_xy[0]` stays the exact snap position, so the last prefix token can
miss it by the codebook residual (`chain_gap`, reported per build).

Stored per shard (`scripts/build_prefix_v6.py`): `prefix_tokens [n_plays, 5, 22] int16` (-1 =
not a valid step -> PAD at load), `prefix_xy [n_plays, 5, 22, 2] float32`, `prefix.json`.
"""
from __future__ import annotations

import numpy as np

from . import codebook as CB

PREFIX_LEN = 5
MATCH_TOL_YD = 0.05


def prefix_from_frames(frames: np.ndarray, snap: int, flip: bool, snap_pos: np.ndarray,
                       C: np.ndarray, P: int = PREFIX_LEN, tree=None) -> dict:
    """One play.

    `frames` [n_frames, 22, >=2] RAW per-player (x, y, ...) in DOCUMENT order; `snap` the snap
    frame (`build_v2._idx_at_or_before` on the `ball_snap` event -- the build's own rule); `flip`
    the direction normalisation; `snap_pos` [22, 2] the shard's slot positions at the snap
    (`recon_xy[0]`, exact); `C` the player codebook [V, 2].

    -> {"tokens" [P, 22] int16 (-1 invalid), "xy" [P, 22, 2] float32 (frames snap-P .. snap-1,
        normalised frame), "status" in {"ok", "padded", "bad_match"}, "match_err", "chain_gap"
        [22] (|reconstructed snap - true snap|, yd; NaN where the last step is invalid),
        "n_pad" (frames before the first tracked frame)}.

    PADDING (snap < P): missing frames repeat the earliest tracked frame and are not live, so
    their steps are invalid (-1 -> PAD) and the chain re-seeds at the first real frame.
    BAD MATCH (raw slots do not land on the shard's snap positions): an all-invalid prefix at the
    snap position, i.e. exactly what the model sees with no history.
    """
    from .infoprice import match_slots
    xy = np.asarray(frames[..., :2], np.float64).copy()
    if flip:
        xy[..., 0] = 120.0 - xy[..., 0]
        xy[..., 1] = 53.3 - xy[..., 1]
    A = snap_pos.shape[0]
    perm, err = match_slots(xy[snap], snap_pos)
    if not np.isfinite(err) or err > MATCH_TOL_YD:
        return {"tokens": np.full((P, A), -1, np.int16),
                "xy": np.repeat(snap_pos[None].astype(np.float32), P, 0),
                "status": "bad_match", "match_err": float(err),
                "chain_gap": np.full(A, np.nan), "n_pad": P}
    xy = xy[:, perm]
    n_pad = max(0, P - snap)
    idx = np.clip(np.arange(snap - P, snap + 1), 0, None)          # P + 1 frames, snap last
    win = xy[idx]
    live = np.isfinite(win).all(-1)
    live[:n_pad] = False
    win = np.where(np.isfinite(win), win, 0.0)
    step = np.linalg.norm(np.diff(win, axis=0), axis=-1)
    sok = step <= CB.PHYS_BOUND["player"]
    codes, recon, ok = CB.tokenise(win, live, sok, C, tree)
    gap = np.where(ok[-1], np.linalg.norm(recon[-1] - snap_pos, axis=-1), np.nan)
    return {"tokens": np.where(ok, codes, -1).astype(np.int16),
            "xy": recon[:P].astype(np.float32),
            "status": "padded" if n_pad else "ok", "match_err": float(err),
            "chain_gap": gap, "n_pad": n_pad}


def to_inputs(tokens: np.ndarray, xy: np.ndarray, n_emit: int, with_ball: bool,
              ball_xy: np.ndarray | None = None) -> tuple:
    """Stored prefix [P, 22] / [P, 22, 2] -> model inputs (pre_tokens [P, n_emit] >= 0,
    pre_ok [P, n_emit] bool, pre_pos [P, n_emit, 2]). The prefix stores PLAYERS only. With the ball
    (v7.1.0, AGENT.md §3 2026-10-16) the ball column's steps are INVALID (PAD) and its position is
    `ball_xy` -- the ball's SNAP position, since the ball is stationary before the snap (median
    speed 0.00 yd/s at frames -6 .. -1, §4 2026-10-15 caveat 6). `ball_xy` None leaves it at 0
    (the pre-2026-10-16 behaviour; no model was trained on it)."""
    P = tokens.shape[0]
    off = 1 if with_ball else 0
    t = np.zeros((P, n_emit), np.int64)
    ok = np.zeros((P, n_emit), bool)
    pos = np.zeros((P, n_emit, 2), np.float32)
    t[:, off:] = np.where(tokens >= 0, tokens, 0)
    ok[:, off:] = tokens >= 0
    pos[:, off:] = xy
    if with_ball and ball_xy is not None:
        pos[:, 0] = np.asarray(ball_xy, np.float32)
    return t, ok, pos
