# VENDORED from src/tisc_traj/data/build_v2.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""Build the v2 dataset: snap-anchored, fixed-horizon, whole-scene, no future information.

Task definition and the reasoning behind every rule: AGENT.md §3 (2026-08-02).
This docstring is the build spec; it is the authority for the layout below.

WHAT CHANGED FROM v1 (`build_tensors.py`), and why
--------------------------------------------------
v1 reproduced the Kaggle BDB-2026 task. v2 abandons it for the production task: a
defensive-perspective forecast using only what a defence has at prediction time.

  * no landing-spot slot, no `Targeted Receiver` role -- both are future information
  * anchor is the SNAP + 1.0 s, not ball release; horizon is a FIXED 40 frames, not the
    ball flight time (which leaks how deep the throw was)
  * the whole scene: 22 players + ball, fixed 11-per-side, instead of ~12 roled players
  * roles are position groups only -- knowable at the snap, unlike route/coverage labels
  * run plays and sacks included; special teams excluded
  * play direction normalised, which v1 never did

LAYOUT
------
    slots  0-10   offence  (possessionTeamId side)
    slots 11-21   defence
    slot     22   ball

Within a side, slots are filled by ``(position_group_rank, y_at_anchor, x_at_anchor)`` and
packed densely. The ordering is leak-free: the anchor frame is observed. Slot identity
matters because the prediction head is a flatten-concat over agents.

Time axis is ``OBS_FRAMES`` observed frames ending AT the anchor, then ``OUT_FRAMES``
predicted frames. The observed block is right-aligned so it always ends at index
``OBS_FRAMES-1``; short windows are left-padded by repeating the earliest frame and those
steps are cleared in ``time_mask``. Plays ending before the full horizon have the tail
masked, never dropped.

ANCHOR
------
``anchor = idx[ball_snap] + SNAP_OFFSET`` where ``idx[e]`` is the last tracking frame at or
before event ``e``. `ball_snap` is the snap event (measured: 99.95% of 2023 pass plays,
100% of sampled rush/sack plays with tracking) and is `type: "video_ge"`, i.e. video-tagged,
so it lands BETWEEN 10 Hz frames -- work in frame-index space, never seconds. That is the
same trap that made every earlier seconds-based rule approximate (AGENT.md §4).

SNAP_OFFSET = 10 rather than 0 because at the snap ~20 of 22 players are stationary, so the
velocity channels the model derives from position carry almost nothing and it degenerates to
a position-only model. Ten frames later everyone is moving.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- geometry / layout

FIELD_X, FIELD_Y = 120.0, 53.3
OBS_FRAMES = 30
OUT_FRAMES = 40                 # 4.0 s at 10 Hz
SNAP_OFFSET = 10                # anchor = snap + 1.0 s
T = OBS_FRAMES + OUT_FRAMES     # 70
MIN_OUT_FRAMES = 10             # plays contributing fewer supervised steps are overhead

# Physical bound on ball displacement, yd/frame. MEASURED on 2023 w01 (123,892 live ball
# steps): p99 = 2.514, p99.9 = 4.702, max 28.4. A 28.4 yd/frame ball is ~580 mph, so the
# far tail is a tracking artifact, not a throw. The bound sits at 6.0 (~123 mph) so it
# removes ONLY unphysical values: 4.5% of ball steps exceed 2.0 and 0.63% exceed 3.0, all
# of which are real passes. An earlier draft proposed clamping at 3.0 -- that would have
# corrupted 37.5% of plays. This is a DATA-QUALITY rule; the separate question of whether
# the ball's genuine 3x velocity scale needs its own `diff_std` is AGENT.md §6.10, and the
# decision there is accept-and-watch.
MAX_BALL_STEP_YD = 6.0

N_OFF, N_DEF = 11, 11
BALL_SLOT = N_OFF + N_DEF       # 22
N_SLOTS = BALL_SLOT + 1         # 23

ROLE_PAD = 0
ROLE_IDS = {"QB": 1, "RB": 2, "WR": 3, "TE": 4, "OL": 5,
            "DL": 6, "LB": 7, "DB": 8, "BALL": 9}
N_ROLE_IDS = 10

# Slot ordering within a side. Role is carried by role_id, so this only needs to be
# deterministic -- but keeping QB at slot 0 gives the flatten-concat head a stable mapping.
OFF_RANK = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "OL": 4}
DEF_RANK = {"DL": 0, "LB": 1, "DB": 2}

# MEASURED, not assumed: 17 distinct `position` values in 2023, 27 across a 2016-2023
# sample. Older seasons use coarser or different labels (SAF/S for FS/SS, OT/OG for T/G,
# bare LB/DB/DL). A map fitted on 2023 alone hard-fails across most of the training range.
# There is deliberately NO default branch -- a silent fallthrough would corrupt the only
# per-agent identity signal the model has.
POSITION_GROUP = {
    "QB": "QB",
    "RB": "RB", "FB": "RB", "HB": "RB",
    "WR": "WR",
    "TE": "TE",
    "T": "OL", "G": "OL", "C": "OL", "OT": "OL", "OG": "OL", "OL": "OL", "LS": "OL",
    "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL",
    "OLB": "LB", "ILB": "LB", "MLB": "LB", "LB": "LB",
    "CB": "DB", "FS": "DB", "SS": "DB", "S": "DB", "SAF": "DB", "DB": "DB", "NB": "DB",
}
# Kickers/punters appear only on ST and `unknown` rows; a scene containing one is rejected.
POSITION_REJECT = {"K", "P"}

QUALIFYING_PLAY_TYPES = {"play_type_pass", "play_type_rush", "play_type_sack",
                         "play_type_two_point_conversion"}
# Integer codes so the play type survives DataLoader collation -- strings do not collate,
# and stratified pass/run/sack metrics are required by the v2 decision (AGENT.md §3).
PLAY_TYPE_CODE = {"play_type_pass": 0, "play_type_rush": 1, "play_type_sack": 2,
                  "play_type_two_point_conversion": 3}
PLAY_TYPE_NAME = {0: "pass", 1: "rush", 2: "sack", 3: "twopt"}
SNAP_EVENT = "ball_snap"

# MEASURED 2026-08-02: tracking continues a MEAN OF 47 FRAMES (4.7 s) past the last
# terminal event -- median 33, p90 89, p99 300. Taking play_end from the tracking-array
# length therefore fills the horizon with players walking back to the huddle, and makes
# 98.6% of plays appear to "reach" a 4 s horizon when the football ended long before.
# Play end must come from the event stream.
TERMINAL_EVENTS = {
    "tackle", "out_of_bounds", "touchdown", "safety", "touchback",
    "pass_outcome_incomplete", "pass_outcome_interception", "pass_outcome_touchdown",
    "qb_sack", "qb_slide", "qb_kneel", "fumble_defense_recovered",
}


class RejectedPlay(Exception):
    """Play cannot be built; carries a short machine-readable reason."""


# ---------------------------------------------------------------- helpers

def _parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00").split("+")[0])


def _idx_at_or_before(times: list[datetime], t: datetime) -> int:
    return bisect.bisect_right(times, t) - 1


def _event_time(tracking: dict, name: str) -> datetime | None:
    """First occurrence of `name`. Events are {"name", "time", "type"}."""
    for e in tracking.get("events") or []:
        if isinstance(e, dict) and e.get("name") == name:
            try:
                return _parse_time(e["time"])
            except Exception:
                return None
    return None


def _last_terminal_idx(tracking: dict, times: list[datetime]) -> int:
    """Frame index of the last terminal event, or -1 if the play has none."""
    best = -1
    for e in tracking.get("events") or []:
        if not isinstance(e, dict) or e.get("name") not in TERMINAL_EVENTS:
            continue
        try:
            i = _idx_at_or_before(times, _parse_time(e["time"]))
        except Exception:
            continue
        if 0 <= i < len(times):
            best = max(best, i)
    return best


def _sides(tracking: dict) -> tuple[list[dict], list[dict]]:
    """(offence, defence) player lists, chosen by possessionTeamId."""
    sched, play = tracking.get("schedule") or {}, tracking.get("play") or {}
    poss = str(play.get("possessionTeamId"))
    home = tracking.get("homeTrackingData") or []
    away = tracking.get("awayTrackingData") or []
    return (home, away) if str(sched.get("homeTeamId")) == poss else (away, home)


@dataclass
class Agent:
    role: str                  # position group, or "BALL"
    rank: int                  # slot-ordering rank within its side
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)


@dataclass
class SceneV2:
    game_id: int
    play_id: int
    season: int
    week: int
    play_type: str
    flipped: bool
    n_obs: int                 # real observed frames (<= OBS_FRAMES)
    n_out: int                 # real future frames  (<= OUT_FRAMES)
    offense: list[Agent]
    defense: list[Agent]
    ball: Agent


# ---------------------------------------------------------------- extraction

def extract_scene(tracking: dict, meta: dict) -> SceneV2:
    """Build one SceneV2 from a raw tracking doc, or raise RejectedPlay(reason)."""
    play_type = meta.get("play_type")
    if meta.get("is_st"):
        raise RejectedPlay("special_teams")
    if play_type not in QUALIFYING_PLAY_TYPES:
        raise RejectedPlay("play_type_not_qualifying")

    offense, defense = _sides(tracking)
    if len(offense) != N_OFF or len(defense) != N_DEF:
        raise RejectedPlay("bad_roster_size")

    tracks = [p.get("playerTrackingData") or [] for p in offense + defense]
    if any(len(t) == 0 for t in tracks):
        raise RejectedPlay("empty_tracking")

    # Bound every player by the SHORTEST track, and reject plays whose players *start* at
    # different instants -- those need timestamp alignment, not truncation (AGENT.md §5).
    starts = {t[0].get("time") for t in tracks}
    if len(starts) != 1:
        raise RejectedPlay("ragged_tracking_start")
    n_frames = min(len(t) for t in tracks)

    times = [_parse_time(f["time"]) for f in tracks[0][:n_frames]]
    snap_t = _event_time(tracking, SNAP_EVENT)
    if snap_t is None:
        raise RejectedPlay("no_ball_snap")
    snap_idx = _idx_at_or_before(times, snap_t)
    if snap_idx < 0:
        raise RejectedPlay("snap_before_tracking")

    anchor = snap_idx + SNAP_OFFSET
    if anchor >= n_frames:
        raise RejectedPlay("anchor_past_end")

    # Play end comes from the event stream, NOT the tracking-array length (see
    # TERMINAL_EVENTS). Using the array length silently fills the horizon with post-whistle
    # milling about.
    play_end = _last_terminal_idx(tracking, times)
    if play_end < 0:
        raise RejectedPlay("no_terminal_event")
    if play_end <= anchor:
        raise RejectedPlay("play_ended_before_anchor")

    n_obs = min(OBS_FRAMES, anchor + 1)
    n_out = min(OUT_FRAMES, play_end - anchor)
    if n_out < MIN_OUT_FRAMES:
        raise RejectedPlay("too_few_future_frames")

    # The ball carries its own timestamps and its array is NOT reliably the same length as
    # the player arrays (differs on ~2% of plays, by as much as 223 frames). Align it by
    # TIME, never by index.
    ball_track = tracking.get("ballTrackingData") or []
    if not ball_track:
        raise RejectedPlay("no_ball_tracking")
    try:
        ball_times = [_parse_time(f["time"]) for f in ball_track]
    except Exception:
        raise RejectedPlay("ball_time_unparseable") from None

    # Direction normalisation: 180 deg ROTATION about the field centre, not an x-only
    # reflection. A reflection would mirror left/right relative to the offence and conflate
    # left- and right-handed formations; the rotation preserves chirality.
    flip = str((tracking.get("play") or {}).get("playDirection", "")).lower() == "left"

    def xy(frame: dict) -> tuple[float, float]:
        x, y = float(frame["x"]), float(frame["y"])
        return (FIELD_X - x, FIELD_Y - y) if flip else (x, y)

    lo, hi = anchor - n_obs + 1, anchor + n_out + 1

    def build(players: list[dict], rank_map: dict[str, int]) -> list[Agent]:
        out = []
        for p, track in zip(players, (t[:n_frames] for t in
                                      (q.get("playerTrackingData") for q in players))):
            raw = p.get("position")
            if raw in POSITION_REJECT:
                raise RejectedPlay("special_teams_position")
            group = POSITION_GROUP.get(raw)
            if group is None:
                raise RejectedPlay(f"unmapped_position:{raw}")
            # KNOWN LIMITATION, accepted 2026-08-03 (AGENT.md §3): these two rejections cost
            # ~0.71% of plays (232 of 32,596 on 2019) and the loss is BIASED toward unusual
            # formations -- a DL as a goal-line fullback, an OL declared eligible, a trick
            # play. All legitimate football. They are rejected only because OFF_RANK /
            # DEF_RANK hold solely their own side's groups, so sorting a cross-side player
            # would KeyError. The fix is to rank such players last within their side and keep
            # the roster role id -- representable with no schema change, since side is already
            # implied by slot index while role_id carries the roster position. Deferred
            # because it needs a full rebuild.
            if rank_map is DEF_RANK and group in OFF_RANK:
                raise RejectedPlay("offensive_position_on_defense")
            if rank_map is OFF_RANK and group not in OFF_RANK:
                raise RejectedPlay("defensive_position_on_offense")
            a = Agent(role=group, rank=rank_map[group])
            for f in track[lo:hi]:
                x, y = xy(f)
                a.x.append(x)
                a.y.append(y)
            out.append(a)
        return out

    off = build(offense, OFF_RANK)
    dfn = build(defense, DEF_RANK)

    ball = Agent(role="BALL", rank=0)
    for t in times[lo:hi]:
        j = _idx_at_or_before(ball_times, t)
        if j < 0:
            raise RejectedPlay("ball_starts_after_window")
        x, y = xy(ball_track[j])         # z deliberately dropped -- d_traj stays 4
        ball.x.append(x)
        ball.y.append(y)

    for a in off + dfn + [ball]:
        if len(a.x) != n_obs + n_out:
            raise RejectedPlay("short_window")

    bx, by = np.asarray(ball.x), np.asarray(ball.y)
    if bx.size > 1:
        bstep = np.hypot(np.diff(bx), np.diff(by))
        if float(bstep.max()) > MAX_BALL_STEP_YD:
            raise RejectedPlay("unphysical_ball_step")

    # deterministic, leak-free slot order: group rank, then y at the anchor, tie-break x
    key = lambda a: (a.rank, a.y[n_obs - 1], a.x[n_obs - 1])  # noqa: E731
    off.sort(key=key)
    dfn.sort(key=key)

    return SceneV2(
        game_id=int(meta["game_id"]), play_id=int(meta["play_id"]),
        season=int(meta["season"]), week=int(meta["week"]),
        play_type=play_type, flipped=flip, n_obs=n_obs, n_out=n_out,
        offense=off, defense=dfn, ball=ball,
    )


# ---------------------------------------------------------------- packing

class PackedV2:
    """Growable column store; `finish()` returns the npz payload."""

    def __init__(self) -> None:
        self.cols: dict[str, list] = collections.defaultdict(list)
        self.rejects = collections.Counter()

    def add(self, s: SceneV2) -> None:
        pos = np.zeros((T, N_SLOTS, 2), dtype=np.float32)
        role_id = np.zeros(N_SLOTS, dtype=np.int8)
        agent_mask = np.ones(N_SLOTS, dtype=bool)      # v2 scenes are always full
        scored = np.zeros(N_SLOTS, dtype=bool)
        time_mask = np.zeros(T, dtype=bool)

        # observed block is RIGHT-aligned: it always ends at OBS_FRAMES-1 (the anchor)
        pad = OBS_FRAMES - s.n_obs
        time_mask[pad:OBS_FRAMES + s.n_out] = True

        agents = s.offense + s.defense + [s.ball]
        for slot, a in enumerate(agents):
            role_id[slot] = ROLE_IDS[a.role]
            xs = np.asarray(a.x, dtype=np.float32)
            ys = np.asarray(a.y, dtype=np.float32)
            pos[pad:OBS_FRAMES + s.n_out, slot, 0] = xs
            pos[pad:OBS_FRAMES + s.n_out, slot, 1] = ys
            if pad:                                     # repeat earliest frame backwards
                pos[:pad, slot, 0] = xs[0]
                pos[:pad, slot, 1] = ys[0]
            if s.n_out < OUT_FRAMES:                    # freeze the masked tail
                pos[OBS_FRAMES + s.n_out:, slot, 0] = xs[-1]
                pos[OBS_FRAMES + s.n_out:, slot, 1] = ys[-1]

        scored[:N_OFF] = True                           # metrics over the offence only

        c = self.cols
        c["pos"].append(pos)
        c["role_id"].append(role_id)
        c["agent_mask"].append(agent_mask)
        c["scored_mask"].append(scored)
        c["time_mask"].append(time_mask)
        c["n_obs"].append(s.n_obs)
        c["n_out"].append(s.n_out)
        c["game_id"].append(s.game_id)
        c["play_id"].append(s.play_id)
        c["season"].append(s.season)
        c["week"].append(s.week)
        c["flipped"].append(s.flipped)
        c["play_type"].append(s.play_type)
        c["play_type_id"].append(PLAY_TYPE_CODE[s.play_type])

    def finish(self) -> dict[str, np.ndarray]:
        if not self.cols["pos"]:
            raise ValueError("nothing packed")
        out = {}
        for k, v in self.cols.items():
            out[k] = np.array(v) if not isinstance(v[0], np.ndarray) else np.stack(v)
        return out


# ---------------------------------------------------------------- invariants

def check_invariants(p: dict[str, np.ndarray], *,
                     speed_yd_per_frame: float = 1.2,
                     max_violation_rate: float = 5e-4) -> list[str]:
    """Structural and physical checks. A packing bug produces plausible-looking arrays,
    so shape checks alone do not catch it.

    The speed check is a RATE, not a max: measured player steps are mean 0.347, p99 0.86,
    p99.99 1.056 yd/frame (AGENT.md §2). Isolated super-human steps are raw NGS noise;
    CONCENTRATION AT ONE TIME INDEX is a frame-misalignment bug. The ball is excluded --
    a pass in flight legitimately moves ~1.5-2.0 yd/frame.
    """
    errs: list[str] = []
    pos, tm = p["pos"], p["time_mask"]
    n, t, a, _ = pos.shape

    if (t, a) != (T, N_SLOTS):
        errs.append(f"shape {(t, a)} != {(T, N_SLOTS)}")
    if not np.isfinite(pos).all():
        errs.append("pos contains non-finite values")
    if not p["agent_mask"].all():
        errs.append("v2 scenes must be full -- agent_mask has False entries")
    if not (p["role_id"] > 0).all():
        errs.append("pad role_id in a full scene")
    if not (p["role_id"][:, BALL_SLOT] == ROLE_IDS["BALL"]).all():
        errs.append("ball slot does not carry BALL role")
    if not (p["scored_mask"][:, :N_OFF].all() and not p["scored_mask"][:, N_OFF:].any()):
        errs.append("scored_mask is not exactly the offence")

    # time_mask is one contiguous run ending at OBS_FRAMES + n_out
    expect = p["n_obs"].astype(int) + p["n_out"].astype(int)
    if not (tm.sum(1) == expect).all():
        errs.append("time_mask length != n_obs + n_out")
    ends = np.array([np.flatnonzero(r)[-1] + 1 if r.any() else 0 for r in tm])
    if not (ends == OBS_FRAMES + p["n_out"].astype(int)).all():
        errs.append("time_mask does not end at OBS_FRAMES + n_out")

    # player step speed, live steps only, ball excluded
    step = np.linalg.norm(np.diff(pos[:, :, :N_OFF + N_DEF], axis=1), axis=-1)
    live = (tm[:, :-1] & tm[:, 1:])[:, :, None]
    vals = step[np.broadcast_to(live, step.shape)]
    if vals.size:
        rate = float((vals > speed_yd_per_frame).mean())
        if rate > max_violation_rate:
            errs.append(f"player step > {speed_yd_per_frame} yd/frame at rate {rate:.2e}")

    # ball step speed: a hard physical bound, unlike the players' rate check. Real passes
    # reach ~4 yd/frame, so anything past MAX_BALL_STEP_YD is a tracking artifact and
    # extract_scene should already have rejected the play.
    bstep = np.linalg.norm(np.diff(pos[:, :, BALL_SLOT], axis=1), axis=-1)
    blive = tm[:, :-1] & tm[:, 1:]
    if bstep[blive].size and float(bstep[blive].max()) > MAX_BALL_STEP_YD:
        errs.append(f"ball step {bstep[blive].max():.1f} > {MAX_BALL_STEP_YD} yd/frame")

    # direction normalisation: the offence must, on average, advance in +x
    off = pos[:, :, :N_OFF, 0]
    adv = float(np.mean(off[:, OBS_FRAMES:, :].mean(axis=(1, 2))
                        - off[:, :OBS_FRAMES, :].mean(axis=(1, 2))))
    if adv <= 0:
        errs.append(f"offence net x-advance is {adv:.3f}; direction normalisation suspect")
    return errs


# ---------------------------------------------------------------- diagnostics

def diagnostics(p: dict[str, np.ndarray], rejects: collections.Counter) -> str:
    """The §9 required diagnostics. Distributional, not just means -- aggregate agreement
    has already hidden total row-level disagreement once on this project (AGENT.md §5)."""
    lines = []
    pos, tm = p["pos"], p["time_mask"]
    live = (tm[:, :-1] & tm[:, 1:])[:, :, None]

    step = np.linalg.norm(np.diff(pos, axis=1), axis=-1)          # [N, T-1, A]
    pl = step[:, :, :N_OFF + N_DEF][np.broadcast_to(live, step[:, :, :N_OFF + N_DEF].shape)]
    bl = step[:, :, BALL_SLOT][live[:, :, 0]]

    lines.append(f"plays packed: {len(pos):,}   rejected: {sum(rejects.values()):,}")
    lines.append("\nrejections:")
    for k, v in rejects.most_common():
        lines.append(f"    {k:<34}{v:>7,}")

    lines.append("\nstep speed, yd/frame (ball is expected ~2x the player tail):")
    for name, v in (("players", pl), ("ball", bl)):
        if v.size:
            q = np.percentile(v, [50, 99, 99.9, 99.99])
            lines.append(f"    {name:<9} n={v.size:>9,}  mean={v.mean():.3f}  "
                         f"p50={q[0]:.3f}  p99={q[1]:.3f}  p99.9={q[2]:.3f}  "
                         f"p99.99={q[3]:.3f}  max={v.max():.3f}")

    n_out = p["n_out"].astype(int)
    lines.append(f"\nvalid future frames (horizon is {OUT_FRAMES}): "
                 f"mean={n_out.mean():.2f}  median={np.median(n_out):.0f}")
    lines.append(f"    reaching full {OUT_FRAMES}: {100.0 * (n_out >= OUT_FRAMES).mean():.1f}%"
                 "   <- if low, the '4 s model' claim is weak and deep-horizon")
    lines.append("       metrics are computed on the biased subset of plays that lasted")
    hist, edges = np.histogram(n_out, bins=[10, 15, 20, 25, 30, 35, 40, 41])
    for c, a, b in zip(hist, edges[:-1], edges[1:]):
        lines.append(f"    [{a:>2},{b:>3}) {c:>7,}  {100.0*c/len(n_out):>5.1f}%")

    n_obs = p["n_obs"].astype(int)
    lines.append(f"\nobserved frames: mean={n_obs.mean():.2f}  "
                 f"full {OBS_FRAMES}: {100.0*(n_obs >= OBS_FRAMES).mean():.1f}%")

    lines.append(f"\nplays flipped for direction: {100.0*p['flipped'].mean():.1f}%")
    lines.append("play types:")
    for k, v in collections.Counter(p["play_type"].tolist()).most_common():
        lines.append(f"    {k:<34}{v:>7,}  {100.0*v/len(pos):>5.1f}%")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def _iter_week(season: int, week: int, root: Path):
    """Yield (tracking_path, meta) for qualifying plays of one week, from local caches."""
    pl_dir = root / "playlist" / str(season)
    for gp in sorted(pl_dir.glob("*.json.gz")):
        import gzip
        try:
            doc = json.load(gzip.open(gp, "rt"))
        except Exception:
            continue
        for play in doc.get("plays") or []:
            if play.get("week") != week or str(play.get("seasonType", "")).upper() != "REG":
                continue
            game_id, play_id = str(play.get("gameId")), str(play.get("playId"))
            tp = (root / "tracking" / str(season) / game_id /
                  f"{play_id}_tracking_game_play_withBall.json.gz")
            yield tp, {"game_id": game_id, "play_id": play_id, "season": season,
                       "week": week, "play_type": play.get("playType"),
                       "is_st": bool(play.get("isSTPlay"))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build one v2 week and run the diagnostics.")
    ap.add_argument("--season", type=int, default=2023)
    ap.add_argument("--week", type=int, default=1)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import gzip

    packed, rejects = PackedV2(), collections.Counter()
    n_seen = 0
    for tp, meta in _iter_week(args.season, args.week, args.root):
        if args.limit and n_seen >= args.limit:
            break
        if meta["is_st"] or meta["play_type"] not in QUALIFYING_PLAY_TYPES:
            continue
        n_seen += 1
        if not tp.exists():
            rejects["tracking_file_absent"] += 1
            continue
        try:
            doc = json.load(gzip.open(tp, "rt"))
        except Exception:
            rejects["unreadable"] += 1
            continue
        try:
            packed.add(extract_scene(doc, meta))
        except RejectedPlay as e:
            rejects[str(e)] += 1

    if not packed.cols["pos"]:
        print(f"no plays packed ({n_seen} candidates)")
        print("rejections:", dict(rejects))
        return

    p = packed.finish()
    print(diagnostics(p, rejects))
    errs = check_invariants(p)
    print("\ninvariants: " + ("PASS" if not errs else "FAIL"))
    for e in errs:
        print(f"    !! {e}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **p)
        print(f"\nwrote {args.out}  ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
