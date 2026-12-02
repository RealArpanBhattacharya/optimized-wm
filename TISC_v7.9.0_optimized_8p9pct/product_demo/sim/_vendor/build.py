# VENDORED from src/tisc_traj/worldmodel/build.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""Build the `v6` dataset: raw NGS -> tokenised, labelled, variable-length shards.

THE DESIGN IS AGENT.md §3 (2026-09-09) §B. Read it before changing a predicate here.

--------------------------------------------------------------------------------------------
THE GEOMETRY IS NOT REIMPLEMENTED. THE LABELS ARE.
--------------------------------------------------------------------------------------------
`delta_codebook.extract` produces the in-play `Play` -- direction-normalised positions, `live`,
`role`, and the `dis`/`s` step guards -- and this module calls it unchanged. That is deliberate:
the codebook is fitted on those deltas, so if `v6`'s geometry diverged from the census's by even
a frame, the reconstruction floor quoted at GATE D would not be the floor the tokens achieve.

What `extract` does NOT return is anything `v6` needs for its LABELS: which terminal event won,
its `type`, the snap's `type`, whether a huddle falls inside the span, where the mid-play events
land, and the game state. Those are parsed here from the SAME `doc`, using the SAME helpers
(`_event_time`, `_idx_at_or_before`, `_parse_time`) and -- critically -- the SAME TIE-BREAK.

AND THE RECOMPUTED SPAN IS ASSERTED AGAINST `Play.pos.shape[0]`. Two passes over one document
that must agree about `(snap, end)` is exactly the shape of a silent off-by-one, so
`_span_or_raise` makes divergence loud. AGENT.md §4 (2026-09-05 pt 8) records what the quiet
version of this cost once: resolving the snap from the per-frame `event` key instead of the event
stream opened the window 5.1 s early on 47 plays in 2,006 and fed pre-snap huddle drift into an
"in-play only" census, and a 400-play single-track probe showed 398/398 agreement.

THE TIE-BREAK IS `if i > best_term`, STRICT, IN `events[]` ARRAY ORDER. That is
`census_duration.py:236`'s convention, and every terminal-distribution figure in AGENT.md §3
(2026-09-09) §E.2 was measured under it. `>=` would silently reassign ties and shift the class
counts.

--------------------------------------------------------------------------------------------
THE FOUR `v6`-SPECIFIC FILTERS, and all four are decisions with measured costs
--------------------------------------------------------------------------------------------
1. 2016 EXCLUDED ENTIRELY (not a filter here -- it is absent from `--seasons`). Its 2,126 built
   plays are a NON-RANDOM 6.5% subsample: the 93-95% with missing `ballTrackingData` are gone.
2. BOTH BOUNDARIES `video_ge`, and NO HUDDLE IN SPAN. Costs 2.24% (~6,458 plays). `GE`
   timestamps have been observed 33 s off the geometry, and on the 384 plays carrying both a
   `GE` and a `video_ge` terminal the permissive `T` exceeds the strict one by median 8 frames /
   mean 20.8 / max 402. In `v2`-`v5` that was a horizon nuisance; in `v6` `T` IS A PREDICTION
   TARGET, so it is a direct label error on the quantity `dT` measures.
3. `T <= T_MAX = 120`. DROPS 0.364% (1,025 plays) rather than right-censoring them, which
   removes the whole censoring code path. WHAT IS DROPPED IS A POPULATION, NOT A SAMPLE:
   AGENT.md §4 (2026-08-18 pt 4) established the extreme tail is ENTIRELY end-of-half
   multi-lateral turnover chains. `v6` cannot model those, by construction.
4. `ctx_ok` -- every one of the seven context scalars present. Expected rate ~0%; the build
   census is what turns that expectation into a measurement.

--------------------------------------------------------------------------------------------
WHAT THIS MODULE MEASURES AS A SIDE EFFECT, BECAUSE IT IS FREE HERE AND EXPENSIVE ANYWHERE ELSE
--------------------------------------------------------------------------------------------
It reads every one of ~291k tracking files, so four things that currently rest on thin evidence
become exhaustive at the cost of a counter:

  * PER-SEASON FIELD PRESENCE for every `play{}` key. AGENT.md §1.13's boundaries for timeouts
    (2018+) and `playClockAtSnap` (2019+) rest on 14-PLAY-PER-SEASON GCS samples, because the
    local tracking cache is 2023-2025 only.
  * THE MID-LABEL CO-OCCURRENCE RATE, which is UNMEASURED -- the census stores vocabulary counts,
    not per-frame event indices. It is the empirical justification for sigmoids over a softmax.
  * THE 2PT TERMINAL GAP: whether `two_point_conversion` (573 occurrences, 98.4% `video_ge`)
    lands at the END of the span on the 47.2% of two-point conversions that currently have no
    terminal event. The flag stays OFF until this says yes.
  * `absoluteYardlineNumber` VALIDATED AGAINST THE BALL AT THE SNAP. The field's semantics are
    documented but never checked, and it is fed to the model as the line of scrimmage.

Run IN-REGION -- `skypilot/build_v6.yaml`. READ-ONLY on the NGS prefixes.

NOTE FOR ANY DRIVER SCRIPT: `delta_codebook.load_plays` uses a `ProcessPoolExecutor` and the
default start method is `spawn`, so a driver MUST guard its entry point under
`if __name__ == "__main__":` or the child re-imports and re-executes it.
"""

from __future__ import annotations

import collections
import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .build_v2 import (SNAP_EVENT, TERMINAL_EVENTS, _event_time,
                                     _idx_at_or_before, _last_terminal_idx, _parse_time)
from . import codebook as CB
from . import vocab as V

# `census_duration.py`'s codes, replicated so a shard column means the same thing as a census
# column. 2 = the third class, which is real: a `type` key that is absent entirely.
TYPE_GE, TYPE_VIDEO_GE, TYPE_ABSENT = 0, 1, 2
TYPE_NAME = {TYPE_GE: "GE", TYPE_VIDEO_GE: "video_ge", TYPE_ABSENT: "absent_or_other"}

# `census_duration.HUDDLE_EVENTS`. A huddle strictly inside (snap, terminal) means the file covers
# a NULLIFIED attempt AND the real play -- 40 plays in 288,138, so rare and worth excluding rather
# than reasoning about.
HUDDLE_EVENTS = {"huddle_start_offense", "huddle_break_offense"}

T_MAX = 120          # transitions. Drops 0.364%; p99 = 103, p99.9 = 144, max 438
T_MIN = 1            # one transition is a valid (if degenerate) play -- kneel-downs are ~10

# The line of scrimmage from the tracking file, cross-checked against the ball at the snap. Two
# yards of tolerance: the ball is spotted at the LOS but the tracker's ball position at the snap
# frame is mid-exchange, and `ball_snap`'s timestamp carries ~+-0.5 frame of inherent jitter
# (AGENT.md §2 measured the sub-frame offset as uniform, mean 0.493 / std 0.286).
LOS_TOL_YD = 2.0

MPH_PER_YDFR = 20.4545


def _type_code(e: dict) -> int:
    return {"GE": TYPE_GE, "video_ge": TYPE_VIDEO_GE}.get(str(e.get("type")), TYPE_ABSENT)


# ============================================================================ event features

@dataclass
class EventFeatures:
    """Everything `v6` needs from `events[]`, resolved onto the token-step axis."""
    term_code: int              # V.TERM_CODE value of the winning terminal event
    term_name: str
    term_type: int              # TYPE_* of the winning terminal event
    snap_type: int              # TYPE_* of the FIRST ball_snap event (census convention)
    huddle_between: bool
    n_snaps: int
    mid: np.ndarray             # [T, N_MID] uint8 multi-hot, T = transitions
    mid_at_snap: int            # events clamped from step -1 to step 0 -- counted, not hidden
    collisions: collections.Counter = field(default_factory=collections.Counter)
    max_labels_on_a_step: int = 0   # a MAX, so deliberately not inside `collisions`


def event_features(doc: dict, times: list, snap: int, end: int, season: int) -> EventFeatures:
    """Parse `events[]` onto the token-step axis. `T = end - snap` transitions.

    THE STEP ALIGNMENT, and it is the same convention for both heads:

        token[t]      is the transition  frame (snap+t)  ->  frame (snap+t+1)
        term_code[t]  answers            "is frame (snap+t+1) the terminal frame?"
        mid[t, k]     answers            "does event k occur at frame (snap+t+1)?"

    So an event at absolute frame `f` lands on step `f - snap - 1`, and the terminal at `end`
    lands on the LAST step `T - 1`. Consistent by construction, which is what makes a single
    `EVENT` slot able to serve both heads.

    AN EVENT AT THE SNAP FRAME ITSELF has step -1, which does not exist. `snap_direct` is the
    real case (0.22% of plays, 100% `video_ge`). It is CLAMPED to step 0 and counted in
    `mid_at_snap` -- clamped rather than dropped because dropping would silently delete the whole
    label, and counted because a clamp is a small lie and it should be visible in the funnel.

    PER-LABEL SEASON VALIDITY IS NOT APPLIED HERE. `mid` is the ground truth as the feed has it;
    `mid_valid` (a per-label mask on the shard) is what stops the loss from penalising a label
    that does not exist yet in a given season. Applying it here would make a 2017 shard
    indistinguishable from a 2018 shard where `play_action` genuinely did not occur.
    """
    T = end - snap
    mid = np.zeros((T, V.N_MID), np.uint8)
    best_i, best_name, best_type = -1, "", -1
    snap_types: list[int] = []
    n_snaps = 0
    huddles: list[int] = []
    at_snap = 0

    for e in doc.get("events") or []:
        if not isinstance(e, dict):
            continue
        name, tc = str(e.get("name")), _type_code(e)
        try:
            i = _idx_at_or_before(times, _parse_time(e["time"]))
        except Exception:
            continue
        if not (0 <= i < len(times)):
            continue
        if name == SNAP_EVENT:
            n_snaps += 1
            snap_types.append(tc)
        if name in HUDDLE_EVENTS:
            huddles.append(i)
        # STRICT `>`, in array order -- census_duration.py:236's tie-break. `>=` would reassign
        # ties and shift every terminal-class count away from the measured distribution.
        if name in TERMINAL_EVENTS and i > best_i:
            best_i, best_name, best_type = i, name, tc
        k = V.MID_CODE.get(name)
        if k is not None and snap <= i <= end:
            step = i - snap - 1
            if step < 0:
                step, at_snap = 0, at_snap + 1
            mid[step, k] = 1

    coll = collections.Counter()
    per_step = mid.sum(1)
    coll["steps_with_any"] = int((per_step > 0).sum())
    coll["steps_with_multi"] = int((per_step > 1).sum())
    coll["steps_total"] = int(T)
    # NOT in `coll`: a Counter is merged with `.update()`, which ADDS. Putting a MAX in a Counter
    # sums it across plays and reports nonsense -- it read 498 on a 484-play sample where the true
    # maximum cannot exceed 16. Maxima go in their own field, tracked with `max()`.
    for a, b in V.MID_IMPOSSIBLE_PAIRS:
        ia, ib = V.MID_CODE[a], V.MID_CODE[b]
        coll[f"impossible:{a}+{b}"] += int(((mid[:, ia] > 0) & (mid[:, ib] > 0)).sum())

    return EventFeatures(
        term_code=V.EVENT_TO_TERM.get(best_name, -1), term_name=best_name,
        term_type=best_type, snap_type=snap_types[0] if snap_types else -1,
        huddle_between=bool(snap >= 0 and best_i > snap
                            and any(snap < h < best_i for h in huddles)),
        n_snaps=n_snaps, mid=mid, mid_at_snap=at_snap, collisions=coll,
        max_labels_on_a_step=int(per_step.max()) if T else 0)


def _span_or_raise(doc: dict, times: list, n_frames_expected: int) -> tuple[int, int]:
    """Recompute `(snap, end)` and ASSERT the span matches what `extract` produced.

    Two independent passes over one document that must agree about the window is precisely the
    shape of a silent off-by-one, and AGENT.md §4 (2026-09-05 pt 8) records the quiet version
    costing a whole run. This is a hard failure rather than a funnel increment: if it fires, the
    two passes disagree and EVERY label on EVERY play is suspect, not just this one.
    """
    snap_t = _event_time(doc, SNAP_EVENT)
    if snap_t is None:
        raise AssertionError("no ball_snap, but extract() returned a Play")
    snap = _idx_at_or_before(times, snap_t)
    end = _last_terminal_idx(doc, times)
    if end - snap + 1 != n_frames_expected:
        raise AssertionError(
            f"span disagreement: recomputed {end - snap + 1} frames (snap={snap}, end={end}) "
            f"but extract() produced {n_frames_expected}. The two passes over this document do "
            f"not agree about the window; every label in the build is suspect.")
    return snap, end


# ============================================================================ game state

def _clock_secs(s) -> float | None:
    try:
        m, sec = str(s).split(":")
        return float(int(m) * 60 + int(sec))
    except Exception:
        return None


def context_features(play: dict, sched: dict, flip: bool) -> tuple[np.ndarray | None, str]:
    """The seven `v6` context scalars, or `(None, reason)`.

    -> array in `V.CTX_FIELDS` order, UNNORMALISED. Normalisation lives in `model.py` so a shard
    is not tied to a scaling choice.

    THREE THINGS HERE ARE EASY TO GET WRONG AND ALL THREE ARE MEASURED:

    `abs_yardline` MUST BE FLIPPED WITH THE SCENE. Direction normalisation is a 180-degree
    ROTATION about the field centre (`build_v2.py:266-273`), so a play with
    `playDirection == "left"` has every position mapped `(x, y) -> (120 - x, 53.3 - y)`. The
    line of scrimmage is a position, so it maps too. Feeding the raw field would put the LOS on
    the wrong half of the field for the 50.10% of plays that are flipped -- and it would train
    without error, because a wrong-but-plausible yardline is indistinguishable from a right one
    at the loss.

    THE CLOCK IS `gameClock`, NOT `startGameClock`. Measured exhaustively over all 337,840
    qualifying plays: `startGameClock` is 0.0% present on 2016 / 2017 / 2018 and 97.8-99.3%
    after, while `play.gameClock` is 100% in EVERY season (AGENT.md §1.12's correction). Using
    `startGameClock` would silently drop every 2017-2018 play.

    THE SCORE IS `preSnapHomeScore`/`preSnapVisitorScore` FROM THE TRACKING FILE, not the
    playlist's `homeScore`/`visitorScore`, which are POST-PLAY and on AGENT.md §1.13's LEAK LIST.
    Verified genuinely pre-play: they differ from the post-play pair on 109/109 scoring plays in
    the 2023 cache. `build_game_state.py` had to reconstruct pre-play score from the previous
    play in `sequence` order BECAUSE THE PLAYLIST LACKS IT; that workaround is unnecessary here.
    """
    down = play.get("down")
    ytg = play.get("yardsToGo")
    ayl = play.get("absoluteYardlineNumber")
    g2g = play.get("isGoalToGo")
    qtr = play.get("quarter")
    clk = _clock_secs(play.get("gameClock"))
    hs, vs = play.get("preSnapHomeScore"), play.get("preSnapVisitorScore")
    poss = play.get("possessionTeamId")
    home = (sched or {}).get("homeTeamId")

    for name, val in (("down", down), ("yardsToGo", ytg), ("absoluteYardlineNumber", ayl),
                      ("isGoalToGo", g2g), ("quarter", qtr), ("gameClock", clk),
                      ("preSnapHomeScore", hs), ("preSnapVisitorScore", vs),
                      ("possessionTeamId", poss), ("schedule.homeTeamId", home)):
        if val is None:
            return None, f"ctx_missing:{name}"

    q = int(qtr)
    # Seconds left in the HALF, not the quarter: a 2-minute drill spans a quarter boundary, and
    # the quantity that governs play-calling is time to the half's end. Q1/Q3 add a full quarter.
    # OT (q >= 5) is its own period, so it adds nothing.
    secs_left = float(clk) + (900.0 if q in (1, 3) else 0.0)
    diff = float(hs) - float(vs)
    if str(poss) != str(home):
        diff = -diff
    x_los = float(ayl)
    if flip:
        x_los = V.FIELD_X - x_los
    out = np.array([float(down), float(ytg), x_los, 1.0 if g2g else 0.0,
                    float(q), secs_left, diff], np.float32)
    if not np.isfinite(out).all():
        return None, "ctx_nonfinite"
    return out, ""


# ============================================================================ per-play build

@dataclass
class Built:
    game_id: int
    play_id: int
    season: int
    week: int
    season_type: str
    play_type: int              # PLAY_TYPE_CODE
    T: int                      # transitions
    tokens_player: np.ndarray   # [T, 22] int16
    tokens_ball: np.ndarray | None
    recon_xy: np.ndarray        # [T+1, n_emit, 2] float32
    role_id: np.ndarray         # [n_emit] int8, V.ROLE_* codes
    side_id: np.ndarray         # [n_emit] int8
    term_code: np.ndarray       # [T] int8
    mid_labels: np.ndarray      # [T, 16] uint8
    ctx: np.ndarray             # [7] float32
    los_err: float              # |ball_x_at_snap - abs_yardline|, the LOS cross-check


def _roles_sides(play_obj, dcb_mod, with_ball: bool,
                 doc: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translate `delta_codebook.Play.role` into `v6` role/side codes, in slot order.

    `Play.role` is `delta_codebook.ROLE_VOCAB` for players and `BALL_ROLE = -1` for the ball --
    and -1 CANNOT INDEX AN EMBEDDING TABLE, which is the whole reason `vocab.ROLE_BALL` exists.
    The 11 real indices are identical between the two vocabularies, so a per-role figure means
    the same thing in `v6` as in the census.

    SIDE COMES FROM `_sides`' POSSESSION LOGIC, not from home/away. `extract` builds `players` as
    home-then-away, so the offence is whichever list matches `possessionTeamId`.
    """
    r = play_obj.role
    ball_sel = r == dcb_mod.BALL_ROLE
    n_home = len(doc.get("homeTrackingData") or [])
    sched, pl = doc.get("schedule") or {}, doc.get("play") or {}
    home_has_ball = str(sched.get("homeTeamId")) == str(pl.get("possessionTeamId"))

    player_roles = r[~ball_sel].astype(np.int8)
    sides = np.empty(player_roles.shape, np.int8)
    # `extract` iterates `homeTrackingData + awayTrackingData`, so the first `n_home` player
    # slots are the home team regardless of who has the ball.
    sides[:n_home] = V.SIDE_OFFENCE if home_has_ball else V.SIDE_DEFENCE
    sides[n_home:] = V.SIDE_DEFENCE if home_has_ball else V.SIDE_OFFENCE

    order = np.argsort(np.where(sides == V.SIDE_OFFENCE, 0, 1), kind="stable")
    player_roles, sides = player_roles[order], sides[order]
    if with_ball:
        player_roles = np.concatenate([[V.ROLE_BALL], player_roles]).astype(np.int8)
        sides = np.concatenate([[V.SIDE_BALL], sides]).astype(np.int8)
    # THE SHARD CARRIES `n_slot` ENTRIES, NOT `n_emit`, AND THIS WAS A HARD CRASH.
    #
    # `model._identity` needs `[B, n_slot]` (25 with the ball) because EVENT and CONTEXT are real
    # slots with real learned identities -- §D.2: "the EVENT slot's input is LITERALLY
    # `role_emb[EVENT] + side_emb[none]`". The build was returning `n_emit` (23), so every
    # `forward` and every `step` would have raised `RuntimeError: size 23 vs 25 at dim 2` on the
    # first real batch. Padding with zeros instead would be worse than crashing: EVENT's input
    # would become exactly `role_emb[QB] + side_emb[OFFENCE]` and EVENT would be indistinguishable
    # from CONTEXT.
    #
    # It survived every local test because `selftest_v6.fake_batch` builds these at `n_slot` width
    # itself, and the only test that uses the real loader skips when no shards are present.
    player_roles = np.concatenate([player_roles, [V.ROLE_EVENT, V.ROLE_CONTEXT]]).astype(np.int8)
    sides = np.concatenate([sides, [V.SIDE_NONE, V.SIDE_NONE]]).astype(np.int8)
    return player_roles, sides, order


def build_play(doc: dict, meta: dict, play_obj, cb: CB.Codebooks, *, with_ball: bool,
               funnel: collections.Counter, census: dict, trees=None) -> Built | None:
    """One `Built`, or None with `funnel` incremented. `play_obj` comes from `extract`."""
    D = CB.dcb()
    pl = doc.get("play") or {}
    sched = doc.get("schedule") or {}
    n_frames = play_obj.pos.shape[0]

    # ---- 11-PER-SIDE, AND THIS IS A `v6` REJECTION THAT `extract` DOES NOT MAKE.
    #
    # `delta_codebook.extract` accepts any roster (it reports `players_per_play_mean: 21.998`
    # across ten seasons and never rejects), because a delta is a delta whatever the roster size.
    # `v6` cannot: the slot layout is FIXED at 22 player slots, so a 21-player play would silently
    # shift every downstream slot index -- which is how `np.concatenate` caught it here as a shape
    # error rather than as wrong football.
    #
    # AGENT.md §6 q12 settled the cost at 0.11%, from three independent sources: 1 of 870 pooled
    # snap-qualified plays, 1 of 2,025 in the 2023 cache, and 28 of ~36k `bad_roster_size` in
    # `kaggle26_v1`. The decision recorded there is to reject rather than build `agent_mask`
    # padding machinery to recover ~200 plays on a 190k-play split.
    n_players = int((play_obj.role != D.BALL_ROLE).sum())
    n_home = len(doc.get("homeTrackingData") or [])
    n_away = len(doc.get("awayTrackingData") or [])
    # 11 PER SIDE, NOT 22 IN TOTAL. A 12/10 roster passes a total check and then `_roles_sides`
    # writes 12 SIDE_OFFENCE and 10 SIDE_DEFENCE -- while `vocab.slot_layout` hard-codes 11-tuples,
    # so `slot_layout()["offence"]` would silently contain a defender and `generation_groups` would
    # order the wrong agent into the wrong group. Nothing raises: `side_id` is just an embedding
    # index. AGENT.md §6 q12's 0.11% figure is a TOTAL-count rejection rate, so the per-side rate is
    # unmeasured and the census records it separately.
    if n_players != V.N_PLAYER or n_home != 11 or n_away != 11:
        funnel[f"bad_roster:{n_home}v{n_away}"] += 1
        census["bad_roster"] += 1
        return None

    # Per-season field-presence census -- free here, and it retires AGENT.md §1.13's 14-play
    # samples for 2017-2022.
    season = int(meta["season"])
    pc = census["play_fields"].setdefault(season, collections.Counter())
    pc["_plays"] += 1
    for k, val in pl.items():
        if val is not None:
            pc[k] += 1

    tracks = [p.get("playerTrackingData") or []
              for p in (doc.get("homeTrackingData") or []) + (doc.get("awayTrackingData") or [])]
    ball = doc.get("ballTrackingData") or []
    n = min(min(len(t) for t in tracks), len(ball))
    times = [_parse_time(f["time"]) for f in tracks[0][:n]]
    snap, end = _span_or_raise(doc, times, n_frames)
    T = end - snap

    if T < T_MIN:
        funnel["too_short"] += 1
        return None
    if T > T_MAX:
        funnel["over_t_max"] += 1
        census["over_t_max_T"].append(T)
        return None

    ev = event_features(doc, times, snap, end, season)
    census["mid_collisions"].update(ev.collisions)
    census["mid_max_labels"] = max(census["mid_max_labels"], ev.max_labels_on_a_step)
    census["mid_at_snap"] += ev.mid_at_snap
    census["term_name"][ev.term_name] += 1
    census["term_type"][TYPE_NAME.get(ev.term_type, "none")] += 1
    census["snap_type"][TYPE_NAME.get(ev.snap_type, "none")] += 1

    if ev.term_code < 0:
        # Cannot happen: `extract` already required a terminal event, and `_assert_covers_
        # terminal_events` guarantees every name in `TERMINAL_EVENTS` maps. A hard failure
        # rather than a funnel row, because it would mean the two disagree.
        raise AssertionError(f"terminal {ev.term_name!r} has no v6 mapping")

    # ---- the video_ge / huddle filter. 2.24%, and the reason it is worth it is that in `v6`
    # `T` is a prediction TARGET rather than a truncation point.
    if ev.snap_type != TYPE_VIDEO_GE:
        funnel["snap_not_video_ge"] += 1
        return None
    if ev.term_type != TYPE_VIDEO_GE:
        funnel["term_not_video_ge"] += 1
        return None
    if ev.huddle_between:
        funnel["huddle_in_span"] += 1
        return None

    ctx, why = context_features(pl, sched, play_obj.flipped)
    if ctx is None:
        funnel[why] += 1
        return None

    role_id, side_id, order = _roles_sides(play_obj, D, with_ball, doc)
    if int((role_id == V.ROLE_OTHER).sum()) or int(np.isin(role_id, (V.ROLE_K, V.ROLE_P)).sum()):
        census["odd_roles"] += 1        # recorded, NOT rejected -- see vocab.ROLE_OTHER

    tk = CB.tokenise_play(play_obj, cb, with_ball=with_ball, trees=trees)
    # `tokenise_play` emits players in `Play.pos` order; reorder to offence-then-defence so the
    # slot axis matches `role_id`/`side_id` and `vocab.slot_layout`.
    off = 1 if with_ball else 0
    tp = tk["tokens_player"][:, order]
    rx = tk["recon_xy"].copy()
    rx[:, off:] = tk["recon_xy"][:, off:][:, order]

    term = np.full(T, V.CONTINUE, np.int8)
    term[T - 1] = ev.term_code

    # ---- LOS cross-check. `absoluteYardlineNumber` is fed to the model as the line of
    # scrimmage and its semantics have never been verified against the geometry. The ball at the
    # snap frame IS the line of scrimmage, so this is free and exact up to spot tolerance.
    los_err = float("nan")
    if with_ball:
        los_err = abs(float(rx[0, 0, 0]) - float(ctx[V.CTX_FIELDS.index("abs_yardline")]))
        census["los_err"].append(los_err)
        if los_err > LOS_TOL_YD:
            census["los_over_tol"] += 1

    funnel["v6_built"] += 1
    return Built(
        game_id=int(meta["game_id"]), play_id=int(meta["play_id"]), season=season,
        week=int(meta["week"] or 0), season_type=str(meta.get("season_type", "")),
        play_type=_play_type_code(meta.get("play_type")),
        T=T, tokens_player=tp.astype(np.int16),
        tokens_ball=tk["tokens_ball"].astype(np.int16) if with_ball else None,
        recon_xy=rx.astype(np.float32), role_id=role_id, side_id=side_id,
        term_code=term, mid_labels=ev.mid, ctx=ctx, los_err=los_err)


def _play_type_code(name) -> int:
    from .build_v2 import PLAY_TYPE_CODE
    return int(PLAY_TYPE_CODE.get(name, -1))


def new_census() -> dict:
    """The build's own measurements, all of them free because the files are being read anyway."""
    return {
        "play_fields": {},                              # per-season key presence
        "mid_collisions": collections.Counter(),        # sigmoid-vs-softmax evidence
        "mid_max_labels": 0,                            # a MAX -- see event_features
        "mid_at_snap": 0,
        "bad_roster": 0,
        "term_name": collections.Counter(),             # raw NGS name, before the 10-token map
        "term_type": collections.Counter(),
        "snap_type": collections.Counter(),
        "odd_roles": 0,
        "los_err": [],
        "los_over_tol": 0,
        "over_t_max_T": [],
        "twopt": collections.Counter(),                 # the TWOPT_TERMINAL_CANDIDATE check
    }


def twopt_probe(doc: dict, times: list, snap: int, end: int, census: dict) -> None:
    """Does `two_point_conversion` land at the END of the span?

    THE GATE ON `vocab.TWOPT_TERMINAL_CANDIDATE`. 563 of 1,192 REG two-point conversions (47.2%)
    have no terminal event, because `TERMINAL_EVENTS` is offence-only. `two_point_conversion` is
    573 occurrences at 98.4% `video_ge`, so it is frame-usable -- what is unverified is WHERE it
    sits. If it lands at or near the last frame it is a terminal event; if it sits at the snap it
    is a play TAG and adding it to `TERMINAL_EVENTS` would truncate the play to nothing.

    Called on plays that FAIL the terminal predicate too, which is the point -- the 47.2% with no
    terminal are exactly the population this is about, and they never reach `build_play`.
    """
    for e in doc.get("events") or []:
        if not isinstance(e, dict) or str(e.get("name")) != V.TWOPT_TERMINAL_CANDIDATE:
            continue
        census["twopt"]["occurrences"] += 1
        census["twopt"][f"type:{TYPE_NAME.get(_type_code(e), 'none')}"] += 1
        try:
            i = _idx_at_or_before(times, _parse_time(e["time"]))
        except Exception:
            census["twopt"]["unresolvable"] += 1
            continue
        if snap is None or snap < 0:
            continue
        # Bucketed relative to the span so the answer is legible: at the snap, inside, or at/after
        # the last tracked frame.
        if i <= snap:
            census["twopt"]["at_or_before_snap"] += 1
        elif end >= 0 and i >= end:
            census["twopt"]["at_or_after_terminal"] += 1
        else:
            census["twopt"]["strictly_inside"] += 1
        if end >= 0:
            census["twopt"][f"offset_from_end:{min(max(i - end, -20), 20)}"] += 1


# ============================================================================ shard I/O

# RAGGED, NOT PADDED. Mean `T` is 49.79 against `T_MAX` 120, so padding every play to `T_MAX`
# would store 2.4x the bytes and -- more importantly -- would invite a training loop that also
# pads to `T_MAX`, wasting 58.5% of compute. A CSR-style offsets array keeps the shard honest
# about what it holds and lets `data.py` choose its own bucketing.
SHARD_VERSION = 2

# A SHARD IS A DIRECTORY OF `.npy` FILES, NOT A SINGLE `.npz`, AND THIS IS NOT A STYLE CHOICE.
#
# TWO MEASURED FACTS ABOUT `.npz` KILLED THE ORIGINAL DESIGN:
#
# 1. `np.load(..., mmap_mode="r")` IS SILENTLY IGNORED FOR `.npz`. NumPy passes `mmap_mode` only
#    down the `.npy` branch; the zip branch drops it. Verified: `type(z["recon_xy"])` is `ndarray`,
#    not `memmap`. And because the file was `savez_compressed`, every member access DEFLATE-inflates
#    the WHOLE array and then slices one play out of it -- ~20 MB of inflate per play, measured at
#    31 ms/row, which is ~2.45 h of pure decode per epoch at 284k rows. The "memory-mapped, startup
#    instant" claim in the original docstring was false in both halves.
#
# 2. AN `NpzFile` HANDLE CANNOT CROSS A DATALOADER WORKER BOUNDARY. Under `spawn` it fails to
#    pickle (`TypeError: cannot pickle 'BufferedReader'`); under `fork` the children inherit one fd
#    whose OFFSET IS SHARED, so concurrent reads corrupt each other -- reproduced at 119 failures in
#    120 reads (`zlib.error: invalid block type`, `BadZipFile: Bad magic number`). So
#    `num_workers > 0` was unusable, and nothing in the tests exercised it.
#
# One uncompressed `.npy` per array fixes both: `mmap_mode="r"` returns a real `memmap`, a `memmap`
# PICKLES, and a slice touches only the pages it needs. The cost is disk -- uncompressed and ~2.5x
# larger -- which is the right trade against 2.45 h/epoch.
SHARD_ARRAYS = ("offsets", "offsets_frame", "T", "tokens_player", "tokens_ball", "recon_xy",
                "role_id", "side_id", "term_code", "mid_labels", "ctx", "game_id", "play_id",
                "season", "week", "play_type", "season_type", "los_err")


def write_shard(path: Path, plays: list[Built], *, with_ball: bool) -> dict:
    """One DIRECTORY per (season, week): flat concatenated `.npy` arrays + `shard.json`."""
    if not plays:
        raise ValueError("refusing to write an empty shard")
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    Ts = np.array([p.T for p in plays], np.int32)
    off = np.concatenate([[0], np.cumsum(Ts)]).astype(np.int64)          # steps
    offf = np.concatenate([[0], np.cumsum(Ts + 1)]).astype(np.int64)     # frames (T+1 each)
    n_emit = plays[0].recon_xy.shape[1]
    arrays = {
        "offsets": off, "offsets_frame": offf, "T": Ts,
        "tokens_player": np.concatenate([p.tokens_player for p in plays]).astype(np.int16),
        "recon_xy": np.concatenate([p.recon_xy for p in plays]).astype(np.float32),
        "role_id": np.stack([p.role_id for p in plays]).astype(np.int8),
        "side_id": np.stack([p.side_id for p in plays]).astype(np.int8),
        "term_code": np.concatenate([p.term_code for p in plays]).astype(np.int8),
        "mid_labels": np.concatenate([p.mid_labels for p in plays]).astype(np.uint8),
        "ctx": np.stack([p.ctx for p in plays]).astype(np.float32),
        "game_id": np.array([p.game_id for p in plays], np.int64),
        "play_id": np.array([p.play_id for p in plays], np.int32),
        "season": np.array([p.season for p in plays], np.int32),
        "week": np.array([p.week for p in plays], np.int32),
        "play_type": np.array([p.play_type for p in plays], np.int8),
        "season_type": np.array([0 if p.season_type == "REG" else 1 for p in plays], np.int8),
        "los_err": np.array([p.los_err for p in plays], np.float32),
    }
    if with_ball:
        arrays["tokens_ball"] = np.concatenate([p.tokens_ball for p in plays]).astype(np.int16)
    for k, v in arrays.items():
        np.save(d / f"{k}.npy", v)
    meta = {"version": SHARD_VERSION, "with_ball": bool(with_ball), "n_emit": int(n_emit),
            "n_plays": len(plays), "n_steps": int(Ts.sum()),
            "T_mean": float(Ts.mean()), "T_max": int(Ts.max())}
    (d / "shard.json").write_text(json.dumps(meta, indent=2))
    return meta | {"path": str(d)}


def mid_valid_mask(season: int) -> np.ndarray:
    """[N_MID] uint8 -- 1 where the label EXISTS in the feed for `season`.

    Derived, never stored per play, because it is a function of the season alone. `play_action`
    is the only entry: 100% `video_ge` and 12.22% of plays from 2018, exactly 0.0% on 2017. A
    per-PLAY mask would be 16 bytes on every row to encode one per-season fact.
    """
    m = np.ones(V.N_MID, np.uint8)
    for name, first in V.MID_VALID_FROM.items():
        if season < first:
            m[V.MID_CODE[name]] = 0
    return m


# ============================================================================ splits

# CHRONOLOGICAL AND WEEK-ALIGNED, NOT PLAY-COUNT-ALIGNED. AGENT.md §3 (2026-09-09) §B.4.
#
# Note the week numbering: REG runs to wk 18 from 2021 (wk 17 before), and POST is 19/20/21/23
# from 2021 and 18/19/20/22 before. So `TEST_WEEKS` deliberately spans 17-23, which for 2025 is
# REG wk 17-18 plus every playoff round.
SEASONS: tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)
SPLIT_SEASON = 2025
VAL_WEEKS = (15, 16)
TEST_WEEKS = (17, 18, 19, 20, 21, 22, 23)

# TWO DISTORTIONS IN `test`, BOTH MEASURED RATHER THAN ASSUMED, AND NEITHER IS FIXED BY RESIZING.
#
# (a) test is 31.9% PLAYOFF plays against a 4.43% corpus share -- 7.2x over-represented (1,301 of
#     4,080 qualifying). Structural: every season's playoffs sit at its end, so ANY chronological
#     tail is playoff-dense. At 2% it is 4.1x, at 5% 1.9x. THE MITIGATION IS TO REPORT test
#     METRICS POOLED AND SPLIT REG/POST, which turns a hidden distortion into a measured one at
#     zero cost -- hence `season_type` on every shard row.
# (b) val and test are both late-2025, the PARTIAL season (27,245 built against 2023's 35,581) --
#     cold-weather, seeding-distorted football.
#
# AND `test` IS OPENED EXACTLY ONCE, AT THE END, ON ONE MODEL. No checkpoint selection, no
# hyperparameter choice, no early stopping, and NO CELL COMPARISON -- the six v6.0.x cells are
# compared on `val`. That is why `val_iid` exists at all (below): the val/train gap needs an
# iid hold-out, and taking it from the test era would make it unavailable during training.
VAL_IID_FRAC = 0.01
VAL_IID_SEED = 6006


def split_of(season: int, week: int, game_id: int, val_iid_games: frozenset[int]) -> str:
    """-> "train" | "val_iid" | "val" | "test"."""
    if season == SPLIT_SEASON and week in TEST_WEEKS:
        return "test"
    if season == SPLIT_SEASON and week in VAL_WEEKS:
        return "val"
    return "val_iid" if game_id in val_iid_games else "train"


def choose_val_iid(index: dict, frac: float = VAL_IID_FRAC,
                   seed: int = VAL_IID_SEED) -> frozenset[int]:
    """A game-stratified random `frac` of TRAIN-ERA games. -> frozenset of game_id.

    STRATIFIED BY (season, seasonType) AND SAMPLED AT GAME LEVEL, and both halves matter.

    Game level, because holding out individual PLAYS would leak: plays from the same game share
    personnel, script, weather and score state, so a play-level iid hold-out measures
    within-game memorisation rather than generalisation.

    Stratified, because an unstratified 1% of ~2,400 games is ~24 games and its season and
    REG/POST mix would swing enough to make `val_iid -> val` (the temporal-drift contrast)
    partly a composition contrast instead.
    """
    rng = np.random.default_rng(seed)
    by_stratum: dict[tuple, list[int]] = collections.defaultdict(list)
    for game_id, plays_meta in index.items():
        m = next(iter(plays_meta.values()))
        season, week = int(m["season"]), int(m["week"] or 0)
        if season == SPLIT_SEASON and week in (VAL_WEEKS + TEST_WEEKS):
            continue                            # test-era games are never candidates
        by_stratum[(season, str(m.get("season_type", "")).upper())].append(int(game_id))
    out: list[int] = []
    for key in sorted(by_stratum):
        games = sorted(by_stratum[key])
        # ceil, so a stratum with few games (POST: ~11-13/season) still contributes one rather
        # than rounding to zero and silently dropping playoff football from the iid hold-out.
        k = int(np.ceil(len(games) * frac))
        if k:
            out.extend(int(g) for g in rng.choice(games, size=min(k, len(games)), replace=False))
    return frozenset(out)


# ============================================================================ parallel build

# One codebook per worker process, cached. Under `spawn` a worker is a fresh interpreter, so this
# is populated once per worker on its first task rather than once per play -- rebuilding a cKDTree
# over 1,024 points for each of ~120 plays per game would be pure waste.
_WORKER: dict = {}


def _worker_codebook(cb_path: str, cb_hash: str):
    key = (cb_path, cb_hash)
    got = _WORKER.get("key")
    if got != key:
        from scipy.spatial import cKDTree
        cb = CB.load(Path(cb_path), expect_hash=cb_hash)
        trees = (cKDTree(cb.player), cKDTree(cb.ball) if cb.ball is not None else None)
        _WORKER.clear()
        _WORKER.update({"key": key, "cb": cb, "trees": trees})
    return _WORKER["cb"], _WORKER["trees"]


def _build_game(task: tuple) -> tuple:
    """One game: read every qualifying play, extract, label, tokenise. Mirrors
    `delta_codebook._process_game`'s read/scratch/delete shape so peak disk stays at one game and
    nothing crosses the WAN when this runs in-region.

    ONE PASS OVER THE DOCUMENT. `load_plays` discards the `doc` inside its worker, so reusing it
    would mean reading all ~291k tracking files TWICE -- once for geometry and once for labels.
    """
    (season, game_id, plays_meta, root_s, use_gcs, cb_path, cb_hash, with_ball) = task
    D = CB.dcb()
    cb, trees = _worker_codebook(cb_path, cb_hash)
    funnel: collections.Counter = collections.Counter()
    val: collections.Counter = collections.Counter()
    valacc = {"dis_hist": np.zeros(D.DIS_BINS, np.int64), "dis_max": 0.0,
              "spd_hist": np.zeros(D.SPD_BINS, np.int64), "spd_max": 0.0,
              "ball_spd_hist": np.zeros(D.SPD_BINS, np.int64), "ball_spd_max": 0.0}
    census = new_census()
    out: list[Built] = []

    if use_gcs:
        import shutil
        from tisc_traj.data import gcs
        work = Path(root_s) / "work" / str(season) / str(game_id)
        src = work
    else:
        src, work = Path(root_s) / str(season) / str(game_id), None
    try:
        if use_gcs:
            gcs.download([D.TRACKING_TPL.format(bucket=gcs.BUCKET, season=season, game=game_id,
                                                play=p) for p in plays_meta], work)
        for pid, meta in sorted(plays_meta.items(), key=lambda kv: int(kv[0])):
            fp = src / f"{pid}_tracking_game_play_withBall.json.gz"
            if not fp.exists():
                funnel["tracking_file_absent"] += 1
                continue
            funnel["tracking_file_present"] += 1
            try:
                doc = json.load(gzip.open(fp, "rt"))
            except Exception:
                funnel["tracking_unreadable"] += 1
                continue

            # The 2pt probe runs on EVERY play, including those `extract` will reject -- the
            # 47.2% of two-point conversions with no terminal event are exactly the population
            # the probe is about, and they never reach `build_play`.
            if str(meta.get("play_type")) == "play_type_two_point_conversion":
                try:
                    tr = [p.get("playerTrackingData") or []
                          for p in (doc.get("homeTrackingData") or [])
                          + (doc.get("awayTrackingData") or [])]
                    bl = doc.get("ballTrackingData") or []
                    if tr and all(tr) and bl:
                        n = min(min(len(t) for t in tr), len(bl))
                        tms = [_parse_time(f["time"]) for f in tr[0][:n]]
                        st = _event_time(doc, SNAP_EVENT)
                        s_i = _idx_at_or_before(tms, st) if st is not None else -1
                        twopt_probe(doc, tms, s_i, _last_terminal_idx(doc, tms), census)
                except Exception:
                    census["twopt"]["probe_failed"] += 1

            try:
                p = D.extract(doc, meta, funnel, val, valacc)
            except Exception as exc:              # one bad play must not kill the game
                funnel[f"unexpected_extract:{type(exc).__name__}"] += 1
                continue
            if p is None:
                continue
            try:
                b = build_play(doc, meta, p, cb, with_ball=with_ball, funnel=funnel,
                               census=census, trees=trees)
            except AssertionError:
                # `_span_or_raise` and the terminal-mapping check are HARD failures by design:
                # they mean the two passes disagree, so every label in the build is suspect.
                raise
            except Exception as exc:
                funnel[f"unexpected_build:{type(exc).__name__}"] += 1
                continue
            if b is not None:
                out.append(b)
    finally:
        if work is not None:
            import shutil
            shutil.rmtree(work, ignore_errors=True)
    return game_id, out, dict(funnel), dict(val), census


def merge_census(dst: dict, src: dict) -> None:
    """Accumulate a worker's census into the driver's."""
    for season, c in src["play_fields"].items():
        dst["play_fields"].setdefault(season, collections.Counter()).update(c)
    dst["mid_collisions"].update(src["mid_collisions"])
    dst["term_name"].update(src["term_name"])
    dst["term_type"].update(src["term_type"])
    dst["snap_type"].update(src["snap_type"])
    dst["twopt"].update(src["twopt"])
    dst["mid_at_snap"] += src["mid_at_snap"]
    dst["mid_max_labels"] = max(dst["mid_max_labels"], src["mid_max_labels"])
    dst["bad_roster"] += src["bad_roster"]
    dst["odd_roles"] += src["odd_roles"]
    dst["los_over_tol"] += src["los_over_tol"]
    dst["los_err"].extend(src["los_err"])
    dst["over_t_max_T"].extend(src["over_t_max_T"])


def census_summary(census: dict) -> dict:
    """The build census, reduced to the numbers a reader needs. Lists become percentiles."""
    mc = dict(census["mid_collisions"])
    if mc.get("steps_with_any"):
        # The number the sigmoid-vs-softmax decision rests on, stated as a rate rather than
        # leaving the reader to divide two counters.
        mc["multi_frac_of_event_steps"] = mc["steps_with_multi"] / mc["steps_with_any"]
    out: dict = {
        "mid_collisions": mc,
        "mid_max_labels_on_a_step": census["mid_max_labels"],
        "plays_rejected_bad_roster": census["bad_roster"],
        "mid_events_clamped_to_step0": census["mid_at_snap"],
        "terminal_names": dict(census["term_name"]),
        "terminal_types": dict(census["term_type"]),
        "snap_types": dict(census["snap_type"]),
        "plays_with_K_P_or_OTHER_role": census["odd_roles"],
        "twopt_probe": dict(census["twopt"]),
        "over_t_max": {"n": len(census["over_t_max_T"])},
    }
    if census["over_t_max_T"]:
        a = np.array(census["over_t_max_T"])
        out["over_t_max"] |= {"T_min": int(a.min()), "T_median": float(np.median(a)),
                              "T_max": int(a.max())}
    le = np.array([x for x in census["los_err"] if np.isfinite(x)])
    if le.size:
        out["los_check"] = {
            "n": int(le.size), "mean": float(le.mean()), "median": float(np.median(le)),
            "p99": float(np.percentile(le, 99)), "max": float(le.max()),
            "over_tol": census["los_over_tol"], "tol_yd": LOS_TOL_YD,
            # `absoluteYardlineNumber` is fed to the model as the LOS and its semantics have
            # never been verified. A median well under a yard says the field means what the
            # docs say; a median of ~60 would say it is measured from the other end zone, and a
            # bimodal distribution would say the direction flip is being applied the wrong way.
            "note": "|ball_x at snap - abs_yardline| after direction normalisation",
        }
    pf: dict = {}
    for season, c in sorted(census["play_fields"].items()):
        n = c.get("_plays", 0)
        if not n:
            continue
        pf[str(season)] = {"_plays": n} | {
            k: round(100.0 * v / n, 3) for k, v in sorted(c.items()) if k != "_plays"}
    out["play_field_presence_pct"] = pf
    return out
