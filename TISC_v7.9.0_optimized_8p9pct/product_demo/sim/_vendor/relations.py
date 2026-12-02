# VENDORED from src/tisc_traj/worldmodel/relations.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""BALL–PLAYER RELATION INPUTS -- the torch-free REFERENCE definition. AGENT.md §3 2026-10-19 (later),
`v7.2.0`. `model.relation_features` is the torch implementation and must agree with this one
(self-test T26 compares them).

Per row, from the row's INPUT positions `pos` (frame r) and the previous frame `prev` (frame r-1;
the row itself at the first row, i.e. zero movement):

  BALL   for each of the 22 players: offset ball -> player (dx, dy) / REL_SCALE, distance /
         REL_SCALE, RELATIVE MOVEMENT (player's last-frame displacement minus the ball's, yd/frame);
         offence then defence, EACH SIDE SORTED NEAREST FIRST (stable sort) -> [..., 22 * 5 = 110].
         Entry k of a side always means "the k-th closest on that side", whoever it is.
  PLAYER for each player: offset player -> ball (dx, dy) / REL_SCALE, distance / REL_SCALE,
         relative movement (the ball's displacement minus the player's) -> [..., 22, 5].
         Slot order = `vocab.slot_layout(True)` offence then defence (identity kept).
"""
from __future__ import annotations

import numpy as np

from . import vocab as V

REL_SCALE = 10.0            # yards -> ~unit scale (a 40 yd gap reads 4.0)
N_PER = 5                   # dx, dy, dist, dvx, dvy
N_BALL_FEAT = 22 * N_PER    # 110
REL_HIDDEN_BALL = 640
REL_HIDDEN_PLAYER = 320
# PAIRWISE ATTENTION BIAS (`v7.4.0`, `model.Config.pair_bias`): per agent pair (query i, key j) the
# offset p_j - p_i, its length (both / REL_SCALE) and the relative movement v_j - v_i (yd/frame).
N_PAIR = 5
PAIR_HIDDEN = 64


def layout() -> tuple[int, list[int], list[int]]:
    L = V.slot_layout(True)
    return L["ball"], list(L["offence"]), list(L["defence"])


def prev_frames(pos: np.ndarray) -> np.ndarray:
    """[R, E, 2] frames -> the previous frame per row (row 0 -> itself)."""
    return np.concatenate([pos[:1], pos[:-1]], axis=0)


def features_np(pos: np.ndarray, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pos, prev [..., 23, 2] (with-ball slot layout) -> (ball [..., 110], player [..., 22, 5])."""
    ball, off, dfn = layout()
    pos = np.asarray(pos, np.float64)
    prev = np.asarray(prev, np.float64)
    b = pos[..., ball, :]
    vb = b - prev[..., ball, :]
    parts = []
    for side in (off, dfn):
        p = pos[..., side, :]
        v = p - prev[..., side, :]
        dxy = p - b[..., None, :]
        dist = np.linalg.norm(dxy, axis=-1, keepdims=True)
        f = np.concatenate([dxy / REL_SCALE, dist / REL_SCALE, v - vb[..., None, :]], axis=-1)
        order = np.argsort(dist[..., 0], axis=-1, kind="stable")
        parts.append(np.take_along_axis(f, order[..., None], axis=-2))
    ball_feat = np.concatenate(parts, axis=-2).reshape(pos.shape[:-2] + (N_BALL_FEAT,))
    pl = off + dfn
    p = pos[..., pl, :]
    v = p - prev[..., pl, :]
    dxy = b[..., None, :] - p
    dist = np.linalg.norm(dxy, axis=-1, keepdims=True)
    player_feat = np.concatenate([dxy / REL_SCALE, dist / REL_SCALE, vb[..., None, :] - v], axis=-1)
    return ball_feat, player_feat


def pair_features_np(pos: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """pos, prev [..., E, 2] (every emitting slot, layout order) -> [..., E (i), E (j), 5]."""
    pos = np.asarray(pos, np.float64)
    v = pos - np.asarray(prev, np.float64)
    dxy = pos[..., None, :, :] - pos[..., :, None, :]
    dist = np.linalg.norm(dxy, axis=-1, keepdims=True)
    return np.concatenate([dxy / REL_SCALE, dist / REL_SCALE,
                           v[..., None, :, :] - v[..., :, None, :]], axis=-1)
