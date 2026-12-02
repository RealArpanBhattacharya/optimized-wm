# VENDORED from src/tisc_traj/worldmodel/vocab.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""The `v6` label vocabularies, the slot tables, and the per-season validity rules.

THIS MODULE IS THE SINGLE SOURCE OF TRUTH FOR EVERY INTEGER CODE IN THE `v6` LINE. Every
vocabulary here is FIXED and ORDERED, never built by encounter order, for the reason
`delta_codebook.py`'s ROLE_VOCAB comment records: a dict populated as plays are read gives a
different mapping per worker under multiprocessing AND a different mapping per build, so a code
would not mean the same thing twice. A shard and a checkpoint must agree forever.

--------------------------------------------------------------------------------------------
THE TERMINAL VOCABULARY -- 10 TOKENS, AND `END_CATCH` IS DELIBERATELY NOT ONE OF THEM
--------------------------------------------------------------------------------------------
The single most common misreading of this data is that the last `TERMINAL_EVENTS` entry says
WHAT HAPPENED. It does not; it says WHERE THE PLAY STOPS MOVING (AGENT.md §1.14B). The proof is
the interception row: `pass_outcome_interception` OCCURS on 4,044 plays (1.25%) and is the LAST
terminal event on 36 (0.01%) -- a 112x gap, because the interception is followed by a `tackle`
or `out_of_bounds` on the return.

So `pass_outcome_caught` -- 33.65% of plays -- is NOT in `TERMINAL_EVENTS` at all, and a
completed pass terminates as `tackle` / `out_of_bounds` / `touchdown` after the run-after-catch.
An `END_CATCH` token cannot exist in a vocabulary whose job is to decide when the rollout stops.
The catch is a MID-PLAY event and lives in the other head.

WHY FOUR OF `TERMINAL_EVENTS`' TWELVE NAMES COLLAPSE INTO `END_OTHER`, and why the reasoning is
different for two pairs of them (measured over all 322,889 REG census rows):

    name                        occurs      terminal    ratio
    pass_outcome_interception    4,044          36       112x   <- rare only AS A TERMINAL
    fumble_defense_recovered     2,477         223        11x   <- rare only AS A TERMINAL
    touchback                      381         352      1.08x   <- genuinely rare
    safety                         101          81      1.25x   <- genuinely rare

The first two are PLENTIFUL and belong in the mid-play head, where they get 112x and 11x more
instances; only their terminal-position occurrences land in `END_OTHER`. The last two are rare
in both senses and there is nothing to be done about them.

AND THE UNMEASURABILITY IS A CORPUS LIMIT, NOT A SPLIT-DESIGN ONE. At a 1% test split (~2,980
plays) the expected instance counts are touchback 3.3, fumble-def-rec 2.1, safety 0.8,
interception 0.3. `pass_outcome_interception` is the last terminal event on 36 plays IN THE
WHOLE CORPUS -- put all 36 in test and zero remain in train, so the model is guaranteed 0%
recall and you have measured your own split. The class is unmeasurable JOINTLY WITH BEING
LEARNABLE. Do not resize the split to chase it.

--------------------------------------------------------------------------------------------
THE MID-PLAY VOCABULARY -- 16 LABELS, SELECTED ON TIMESTAMP PRECISION, NOT FREQUENCY
--------------------------------------------------------------------------------------------
NGS event `type` is a PRECISION CONTRACT (AGENT.md §5, §1.14D/G): `video_ge` is video-tagged and
frame-accurate to ~+-0.5 frame; `GE` comes off the stat feed and has been observed 33 s away
from the geometry it claims to describe; a third class carries no `type` at all. So a label can
only be a PER-FRAME TARGET if it is overwhelmingly `video_ge`, and this filter -- not
frequency -- is what selected the 16 below.

Four names that look attractive on count and are excluded anyway:

    run                      5.79% of plays   78.5% video_ge / 21.5% GE  <- MIXED. 1 frame in 5
                                                                           is untrustworthy,
                                                                           which is worse than
                                                                           uniformly bad because
                                                                           it looks usable.
    dropped_pass             2.70%            36.6% / 24.5% / 38.8% NONE <- 3,387 occurrences
                                                                           carry no `type`.
                                                                           Play flag only.
    autoevent_passinterrupted 5.04%            0.0% video_ge              <- and 2021+ only
    two_point_play           0.31%             0.8% video_ge              <- use
                                                                           `two_point_conversion`
                                                                           (98.4%) instead

And one painful exclusion that is GATED rather than dropped: `play_action` is 12.22% of plays at
100% `video_ge` -- tactically the most interesting label in the feed -- and it is 2018+, ABSENT
ON ALL OF 2017. That is why validity is PER LABEL rather than per play (`MID_VALID_FROM`).

--------------------------------------------------------------------------------------------
SPARSITY, AND WHY IT DECIDES THE LOSS RATHER THAN THE VOCABULARY
--------------------------------------------------------------------------------------------
Census `n_events` measures 8.65 events per play across the WHOLE file. Netting out the pre-snap
set (`line_set` 1.0 + `play_submit` 1.0 + huddles 1.54 + `man_in_motion` 0.49 + `shift` 0.03 =
4.06), `ball_snap` (1.0) and the terminal (1.0) leaves ~2.6 mid-play events per play over ~50
in-play frames -- ABOUT 5% OF FRAMES CARRY ONE. Per-frame positive rates therefore span
`first_contact` at 0.0114 down to `snap_direct` at 4.4e-5, a 260x spread with 99.996% negatives
at the bottom. See `loss.py` for what that forces (`pos_weight` capped at 100; `1/pi` uncapped
is 22,700 for `snap_direct` and would let one 0.22%-of-plays label dominate the head).

MULTI-LABEL, NOT A SOFTMAX, and the reason is that events CO-OCCUR on a frame: a receiver hit as
he catches gives `pass_outcome_caught` + `first_contact`; a strip gives `fumble` +
`qb_strip_sack`. A softmax cannot represent a 3-hot target -- you would have to discard two
labels or spread mass 0.33/0.33/0.33, which asserts something false ("one of these three,
unsure which"). CAVEAT: the co-occurrence RATE is UNMEASURED, because the census stores
vocabulary counts and not per-frame event indices. Multi-label is the safe choice at identical
cost, and `build.py` counts the collisions so the rate stops being unmeasured.
"""

from __future__ import annotations

# ============================================================================== terminal head

CONTINUE = 0

# ORDERED BY CORPUS FREQUENCY, descending, so a confusion matrix reads top-left to bottom-right
# and `END_OTHER` is last. The integers are the contract; renaming is free, reordering is not.
TERMINAL_TOKENS: tuple[str, ...] = (
    "CONTINUE",              # 0  -- 97.99% of frames; the play is still live
    "END_TACKLE",            # 1  -- 61.67% of plays
    "END_INCOMPLETE",        # 2  -- 17.95%
    "END_OUT_OF_BOUNDS",     # 3  -- 10.71%
    "END_SACK",              # 4  --  3.26%
    "END_TOUCHDOWN",         # 5  --  2.76%  (rush TD, or catch-then-run into the end zone)
    "END_PASS_TOUCHDOWN",    # 6  --  1.26%  (caught IN the end zone -- a real distinction)
    "END_KNEEL",             # 7  --  1.22%
    "END_SLIDE",             # 8  --  0.59%
    "END_OTHER",             # 9  --  0.22%  touchback + safety + terminal-position INT/fumble
)
TERM_CODE: dict[str, int] = {n: i for i, n in enumerate(TERMINAL_TOKENS)}
N_TERM = len(TERMINAL_TOKENS)

# The 8 classes a metric may report per-class numbers for. `END_OTHER` is a grab-bag of four
# distinct endings at 0.22% pooled; its per-class figure is not meant to be read, so it is
# excluded from the macro average and reported separately (see metrics.py).
TERM_MACRO_CLASSES: tuple[int, ...] = tuple(range(1, N_TERM - 1))

# NGS event name -> terminal token. Keys are exactly `build_v2.TERMINAL_EVENTS`, and
# `_assert_covers_terminal_events()` below enforces that at import so a future addition to that
# set cannot silently fall through to `END_OTHER`.
EVENT_TO_TERM: dict[str, int] = {
    "tackle": TERM_CODE["END_TACKLE"],
    "pass_outcome_incomplete": TERM_CODE["END_INCOMPLETE"],
    "out_of_bounds": TERM_CODE["END_OUT_OF_BOUNDS"],
    "qb_sack": TERM_CODE["END_SACK"],
    "touchdown": TERM_CODE["END_TOUCHDOWN"],
    "pass_outcome_touchdown": TERM_CODE["END_PASS_TOUCHDOWN"],
    "qb_kneel": TERM_CODE["END_KNEEL"],
    "qb_slide": TERM_CODE["END_SLIDE"],
    # --- fold into END_OTHER -------------------------------------------------------------
    "touchback": TERM_CODE["END_OTHER"],                  # 352 terminal / 381 occurrences
    "safety": TERM_CODE["END_OTHER"],                     #  81 / 101
    "pass_outcome_interception": TERM_CODE["END_OTHER"],   #  36 / 4,044 -- see module docstring
    "fumble_defense_recovered": TERM_CODE["END_OTHER"],    # 223 / 2,477
}

# CANDIDATE ADDITION TO `TERMINAL_EVENTS`, NOT YET ENABLED -- gated on a build-time check.
#
# 563 of 1,192 REG two-point conversions (47.2%) have NO terminal event under the 12-name set,
# because it is offence-only and carries no 2pt name. Confirmed independently from the other
# artifact: the delta-codebook built 598 of ~1,240 REG+POST 2pt plays (48.2%), rejecting the
# rest as `no_terminal_event`.
#
# `two_point_conversion` (573 occurrences, 98.4% video_ge) is the fix. `two_point_play` (997
# occurrences, 99.2% GE) is NOT and must never be used -- a GE timestamp cannot position a
# frame. What is unverified is whether it lands at the END of the span; `build.py` measures that
# and the flag is turned on only if it does. Stakes are small (2pt is 0.37% of the universe,
# so ~0.17% of data) but the gap is 47% WITHIN an in-scope play type.
TWOPT_TERMINAL_CANDIDATE = "two_point_conversion"
TWOPT_TERMINAL_TOKEN = TERM_CODE["END_OTHER"]


def _assert_covers_terminal_events() -> None:
    """`EVENT_TO_TERM` must cover `build_v2.TERMINAL_EVENTS` EXACTLY -- no more, no fewer.

    Both directions matter. A MISSING name would silently become `CONTINUE` at the frame the
    play actually ends, which is a labelling error no metric would attribute correctly. An EXTRA
    name would mean this module and `build_v2` disagree about what ends a play, so `T` would
    differ between `v6` and every census figure it is validated against.
    """
    from .build_v2 import TERMINAL_EVENTS
    ours, theirs = set(EVENT_TO_TERM), set(TERMINAL_EVENTS)
    if ours != theirs:
        raise AssertionError(
            f"EVENT_TO_TERM disagrees with build_v2.TERMINAL_EVENTS: "
            f"missing {sorted(theirs - ours)}, extra {sorted(ours - theirs)}")


# ============================================================================== mid-play head

# ORDERED BY CORPUS FREQUENCY, descending. The first five are the CORE -- 33-57% of plays, 98-100%
# `video_ge`, stable across 2017-2025, and they are the moments when the ball's state or
# possession changes, i.e. what the other 22 agents are REACTING to. Those five are the ones we
# expect to carry signal; the remaining eleven are kept at ~1% rates because AGENT.md §4
# (2026-08-18 pt 4) found the long-play tail is ENTIRELY multi-lateral turnover chains, so a
# model that cannot emit those tokens cannot generate a realistically long play.
MID_LABELS: tuple[str, ...] = (
    "first_contact",              #  0  56.91% of plays  100.0% video_ge
    "pass_forward",               #  1  54.20%            98.0%
    "pass_arrived",               #  2  39.44%           100.0%
    "handoff",                    #  3  35.84%            98.5%
    "pass_outcome_caught",        #  4  33.65%            98.5%   <- the "END_CATCH" that isn't
    "play_action",                #  5  12.22%           100.0%   <- GATED, 2018+
    "pass_tipped",                #  6   1.30%            87.4%
    "pass_outcome_interception",  #  7   1.25%            98.7%
    "fumble",                     #  8   1.16%            93.9%
    "fumble_defense_recovered",   #  9   0.77%            95.2%
    "fumble_offense_recovered",   # 10   0.72%            92.3%
    "qb_strip_sack",              # 11   0.45%            99.2%
    "lateral",                    # 12   0.43%            96.5%
    "pass_shovel",                # 13   0.29%            94.8%
    "snap_direct",                # 14   0.22%           100.0%
    "qb_spike",                   # 15   0.18%            91.1%
)
MID_CODE: dict[str, int] = {n: i for i, n in enumerate(MID_LABELS)}
N_MID = len(MID_LABELS)

# The five we expect to learn, reported as their own aggregate so a pooled mid-play F1 cannot
# hide that the eleven rare labels dragged it down (or up).
MID_CORE: tuple[int, ...] = tuple(MID_CODE[n] for n in (
    "first_contact", "pass_forward", "pass_arrived", "handoff", "pass_outcome_caught"))

# PER-LABEL, PER-SEASON VALIDITY. First season on which the label EXISTS in the feed; a label is
# masked out of the BCE on any earlier season. Per-label rather than per-play, because dropping
# 2017 entirely to accommodate `play_action` would cost 33,958 plays -- 11.2% of the corpus.
#
# `play_action` is exactly 0.0% on 2016-2017 and ~11-16% from 2018 (AGENT.md §1.14C). Every
# other label in `MID_LABELS` spans 2017-2025; names with later boundaries (`qb_sneak` 2023+,
# `run_attempt` 2024+) were excluded from the vocabulary rather than gated, because gating a
# label present on 2 of 9 seasons buys nothing.
MID_VALID_FROM: dict[str, int] = {"play_action": 2018}

# Physically impossible co-occurrences on a SINGLE frame. Sigmoid independence lets the model
# emit these, which is the acknowledged cost of multi-label over softmax -- acceptable because
# the head is inert at generation, and free to MEASURE, which is the point of this table.
# `metrics.py` reports the rate; a rate near zero means the head learned the structure anyway.
#
# EVERY PAIR HERE WAS CHECKED AGAINST THE DATA, and one candidate was REMOVED because the data
# said it happens. `("pass_arrived", "pass_forward")` looks obviously impossible -- a ball cannot
# be released and arrive in the same instant -- and it FIRES ON 2 OF 484 PLAYS (2023 wk 1, 4
# games). At 10 Hz a shovel pass or a one-yard dump can genuinely release and arrive inside one
# 0.1 s frame, and `pass_forward`'s timestamp carries ~+-0.5 frame of jitter besides. Leaving it
# in would have made the "impossible co-occurrence rate" diagnostic report a real football event
# as a model defect -- i.e. it would have measured our own assumption.
MID_IMPOSSIBLE_PAIRS: tuple[tuple[str, str], ...] = (
    ("pass_forward", "handoff"),          # the ball leaves the QB exactly one way per snap
    ("pass_forward", "snap_direct"),
    ("pass_forward", "pass_shovel"),
    ("handoff", "pass_shovel"),
    ("pass_outcome_caught", "pass_outcome_interception"),
)

# MEASURED CO-OCCURRENCE, and it is the empirical case for sigmoids over a softmax rather than
# the argued one. On 2023 wk 1 (4 games, 484 built plays): 1,214 steps carry at least one
# mid-play label and 16 of them carry TWO OR MORE -- 1.3% of event-bearing steps. A softmax
# would have to discard one label on every one of those, or spread mass across them and assert
# something false ("one of these two, unsure which"). The build recomputes this at full scale.
MID_COOCCURRENCE_NOTE = "1.3% of event-bearing steps carry >=2 labels (2023 wk1, n=484 plays)"


# ============================================================================== slot tables

# EXTENDED FROM `delta_codebook.ROLE_VOCAB`'s 11 REAL GROUPS BY TWO NON-AGENT SLOTS, rather than
# giving EVENT and CONTEXT loose learned vectors. One table, two extra rows, no branch in the
# embedding lookup, and the 11 real indices are IDENTICAL to the census's so a per-role figure
# means the same thing in both.
#
# K and P should never appear on a non-ST qualifying play; they are kept because they DID (4 each
# on 2023) and OTHER is the catch-all that makes an unexpected group visible in the output
# instead of crashing -- 74 players carried `positionGroup: SPEC` across the ten-season census.
ROLE_QB, ROLE_RB, ROLE_WR, ROLE_TE, ROLE_OL = 0, 1, 2, 3, 4
ROLE_DL, ROLE_LB, ROLE_DB, ROLE_K, ROLE_P, ROLE_OTHER = 5, 6, 7, 8, 9, 10
ROLE_BALL, ROLE_EVENT, ROLE_CONTEXT = 11, 12, 13
ROLE_PHASE = 14                  # semantic arms only (v6.2.x / v6.3.x), AGENT.md §3 2026-09-30

ROLE_NAMES: tuple[str, ...] = ("QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "K", "P",
                              "OTHER", "BALL", "EVENT", "CONTEXT", "PHASE")
N_ROLE = len(ROLE_NAMES)
# THE BASE ARMS' ROLE TABLE IS 14 ROWS, and it must stay 14: every v6.0.x / v6.1.x checkpoint has
# a `role.weight` of shape [14, d], so `model.py` sizes the table by arm (`n_role(semantic)`)
# rather than by `N_ROLE`. Appending PHASE at the END is what makes that possible -- indices 0-13
# mean the same thing in both tables.
N_ROLE_BASE = 14


def n_role(semantic: str | None) -> int:
    return N_ROLE if semantic else N_ROLE_BASE

# `delta_codebook.py` uses BALL_ROLE = -1, which cannot index an embedding table. This is the
# translation, applied once in build.py.
DCB_BALL_ROLE = -1

SIDE_OFFENCE, SIDE_DEFENCE, SIDE_BALL, SIDE_NONE = 0, 1, 2, 3
SIDE_NAMES: tuple[str, ...] = ("OFFENCE", "DEFENCE", "BALL", "NONE")
N_SIDE = len(SIDE_NAMES)

# Roles that are OFFENSIVE skill positions plus the two defensive coverage groups. The
# `skill-only` ADE slice, which exists because 9-10 of 22 player slots are LINEMEN and they move
# least -- census per-group mean |delta| is OL 0.2030 against WR 0.3977, a 1.96x spread. AGENT.md
# §2 measured the analogous dilution on v4's 11 offensive slots at +23.4% (+0.4253 yd, 95% CI
# [+0.3979, +0.4512]); with both lines in, it is larger. Report pooled AND skill-only, always.
SKILL_ROLES: tuple[int, ...] = (ROLE_QB, ROLE_RB, ROLE_WR, ROLE_TE, ROLE_LB, ROLE_DB)
LINE_ROLES: tuple[int, ...] = (ROLE_OL, ROLE_DL)


# ============================================================================== agent layout

N_PLAYER = 22          # 11 offence + 11 defence, fixed (rejecting non-11-per-side costs 0.11%)
N_EMIT_BALL = 23       # + ball. The slots that emit a displacement token in the ball arm
N_EMIT_NOBALL = 22
N_AUX = 2              # EVENT + CONTEXT -- attention slots that emit no token


def slot_layout(with_ball: bool, semantic: str | None = None) -> dict[str, int | tuple[int, ...]]:
    """The canonical slot order, and it is the GENERATION ORDER in the joint/grouped arms.

        ball -> offence (OFF_RANK) -> defence (DEF_RANK) -> EVENT      | CONTEXT outside

    BALL FIRST IS LOAD-BEARING AND IS PART OF THE JOINT ARM'S DEFINITION. The mechanism for
    within-timestep dependence is NOT causal -- human reaction time is ~200 ms = 2 frames, so a
    defender at t+1 cannot be reacting to an offensive player's simultaneous displacement. It is
    SHARED-LATENT REVELATION: at a release frame the ball's direction and every player's next
    motion are both driven by *which receiver the pass is going to*, so conditioning on the
    ball's token reveals the latent and collapses the players' uncertainty. That is why the ball
    is special, and why the ball x ordering interaction is the interesting cell of the 2x3.

    EVENT LAST, so `h_event(t)` is computed having seen every step-t displacement token -- i.e.
    the terminal decision for frame t+1 is made knowing the frame-t+1 positions, which is how
    you would actually decide a play ended. What the agents lose (reading `h_event(t)`) they do
    not want: they read `h_event(t-1)`, which is the persistent scratchpad the slot exists for.

    CONTEXT IS OUTSIDE THE ORDER ENTIRELY -- it emits nothing, so it has no position in the
    autoregressive sequence. It is a key/value-only slot, present at every t with identical
    content.

    THE SEMANTIC ARMS (`semantic` in SEMANTIC_ARMS) ADD ONE PHASE SLOT AT INDEX `n_emit`, i.e.
    `[ball?, off x11, def x11, PHASE, EVENT, CONTEXT]` -- 26 slots with the ball, 25 without.
    AT `n_emit`, NOT AT 0 (the AGENT.md §3 2026-09-30 draft said 0): the token / position /
    step_ok arrays are indexed by slot over `[0, n_emit)` (`model.assemble`, `loss.compute`), so
    a PHASE at 0 would shift every agent index; at `n_emit` every agent index is unchanged AND
    EVENT = N-2, CONTEXT = N-1 still hold. `n_emit` STAYS THE AGENT COUNT: PHASE emits an event
    id, not a displacement token, and it is not in the token arrays.
    """
    idx = 0
    ball = None
    if with_ball:
        ball, idx = idx, idx + 1
    offence = tuple(range(idx, idx + 11)); idx += 11
    defence = tuple(range(idx, idx + 11)); idx += 11
    phase = None
    if semantic is not None:
        _check_arm(semantic)
        phase, idx = idx, idx + 1
    event, idx = idx, idx + 1
    context, idx = idx, idx + 1
    return {"ball": ball, "offence": offence, "defence": defence, "phase": phase,
            "event": event, "context": context, "n_slot": idx,
            "n_emit": (23 if with_ball else 22)}


def generation_groups(with_ball: bool, ordering: str,
                      semantic: str | None = None) -> tuple[tuple[int, ...], ...]:
    """Emitting slots partitioned into ORDERED groups; independent WITHIN a group.

    Returns one tuple per group, in generation order. `len(...)` is the number of sequential
    forward passes per timestep, which is the whole cost story:

        independent  1 group     1 pass/frame   <- all slots conditionally independent given <t
        grouped      3 groups    3 passes       <- ball -> offence -> defence
        joint        N groups    23 passes      <- full raster autoregression

    WHY `G = 3` RATHER THAN 2 OR 4. `G=2` (ball / everyone) is the cleanest science because it
    isolates the single dependency with a mechanism behind it -- but it COLLAPSES A CELL: with no
    ball there is nothing to condition on, so no-ball x G=2 is byte-identical to no-ball x
    independent, and two of the six runs would be duplicates. `G=4` (splitting the line from
    skill players) has no stated mechanism -- linemen are not revealing a latent the skill
    players share. `G=3` keeps all six cells distinct: no-ball x G=3 is still offence/defence.

    THE RESIDUAL AMBIGUITY IS NAMED, NOT HIDDEN: G=3 bundles ball-revelation with
    offence->defence revelation, so if grouped lands close to joint we will not know which. The
    disambiguator is `G=2` on the BALL cells only, one extra run -- deliberately not in the first
    wave for the degeneracy reason above.

    EVENT and CONTEXT are absent from every group. EVENT is computed in the FINAL pass of each
    timestep (it is last in the slot order and sees the complete step); CONTEXT never emits.

    THE SEMANTIC ARMS (AGENT.md §3 2026-09-30) put the PHASE slot -- which emits the sampled
    mid-play event -- into a group:

        A1  event-first   ((PHASE,), agents)        2 groups, 3 passes: agents SEE the event
        A2  feedback-only (agents + (PHASE,),)      1 group,  2 passes: same pass, agents blind
        A3  control       (agents + (PHASE,),)      1 group,  2 passes: identical MASKS to A2;
                                                    A3 differs only in that PHASE's grid INPUT
                                                    carries no phase/event (model.py)

    In A2/A3 PHASE's emission is visible to EVENT only (it is in group 0 and nothing reads group
    0 within the frame), so the terminal readout sees the sampled event in all three arms and the
    A3 -> A2 contrast is the feedback alone. Semantic arms are defined for `independent` only:
    the six cells are all independent, and an A1 x grouped arm would need a decision (does the
    ball group see the event?) that nobody has made.
    """
    if semantic is not None:
        _check_arm(semantic)
        L = slot_layout(with_ball, semantic)
        if ordering == "ball_last":
            # THE ONE-WAY BALL (`v7.6.x`, AGENT.md §3 2026-10-21): players + PHASE first (A2: the
            # agents stay blind to the same-row event), then the BALL, which reads the players'
            # same-row moves AND the sampled event. A1 / ball-less arms have no such cell.
            if semantic == "A1" or L["ball"] is None:
                raise ValueError("ordering='ball_last' needs a with-ball A2/A3 arm")
            return (tuple(L["offence"]) + tuple(L["defence"]) + (int(L["phase"]),), (int(L["ball"]),))
        if ordering != "independent":
            raise ValueError(f"semantic arm {semantic!r} is defined for ordering='independent' "
                             f"(or 'ball_last') only, got {ordering!r}")
        agents = (generation_groups(with_ball, "independent")[0])
        if semantic == "A1":
            return ((int(L["phase"]),), agents)
        return (agents + (int(L["phase"]),),)
    L = slot_layout(with_ball)
    ball = () if L["ball"] is None else (L["ball"],)
    off, dfn = L["offence"], L["defence"]
    if ordering == "independent":
        return (ball + off + dfn,)
    if ordering == "grouped":
        # An empty ball group in the no-ball arm would be a degenerate forward pass over nothing;
        # dropping it is what makes no-ball x grouped a genuine 2-group arm rather than a 3-group
        # arm with a no-op.
        groups = [g for g in (ball, off, dfn) if g]
        return tuple(groups)
    if ordering == "joint":
        return tuple((s,) for s in ball + off + dfn)
    if ordering == "ball_first":     # G=2, the disambiguator; ball / everyone else
        rest = off + dfn
        return (ball, rest) if ball else (rest,)
    if ordering == "ball_last":      # G=2; everyone else / ball
        if not ball:
            raise ValueError("ordering='ball_last' needs a with-ball arm")
        return (off + dfn, ball)
    raise ValueError(f"unknown ordering {ordering!r}; "
                     f"expected independent|grouped|joint|ball_first|ball_last")


# ============================================================================== semantic generation

# AGENT.md §3 2026-09-30 is the design contract; §4 2026-09-30 the label census behind it. A sampled
# MID-PLAY EVENT (softmax on the PHASE slot) drives a deterministic PHASE; BOTH are fed back as the
# PHASE slot's next-row input, as an agent feeds back (last token, current position).
SEMANTIC_ARMS: tuple[str, ...] = ("A1", "A2", "A3")
# THE REGISTER CONTROL (AGENT.md §3 2026-10-06, `v6.5.2`): the A3 slot layout, masks and generation
# group, but the extra slot carries NOTHING -- no grid input (as A3), no emission content, no event
# head (the base arm's 16-sigmoid mid head stays on EVENT). It is v6.1.0 plus one input-free
# attention slot, which attributes bucket 2's sharpening to supervision vs the slot itself.
REGISTER_ARMS: tuple[str, ...] = ("R",)
SLOT_ARMS: tuple[str, ...] = SEMANTIC_ARMS + REGISTER_ARMS


def _check_arm(semantic: str) -> None:
    if semantic not in SLOT_ARMS:
        raise ValueError(f"unknown semantic arm {semantic!r}; expected one of {SLOT_ARMS}")


# THE EVENT VOCABULARY -- 15, a SOFTMAX. `MID_LABELS` minus `snap_direct` (4 train steps) and
# `qb_spike` (1), plus NONE. Those two are ~100x / ~330x below their per-play rates above; the cause
# is unexplained (§4 2026-09-30 ¶1) and they are dropped rather than given a class nobody can learn.
# A softmax, NOT the 16 sigmoids: independent Bernoullis SAMPLE impossible combinations, and the
# 0.054% of steps carrying >=2 labels collapse EXACTLY in phase space (`collapse_mid`).
EVENT_LABELS: tuple[str, ...] = (
    "NONE",                       #  0  ~95% of steps
    "first_contact",              #  1
    "pass_forward",               #  2
    "pass_shovel",                #  3
    "pass_arrived",               #  4
    "pass_tipped",                #  5
    "pass_outcome_caught",        #  6
    "pass_outcome_interception",  #  7
    "handoff",                    #  8
    "lateral",                    #  9
    "fumble",                     # 10
    "fumble_offense_recovered",   # 11
    "fumble_defense_recovered",   # 12
    "qb_strip_sack",              # 13
    "play_action",                # 14  <- 2018+, see `event_valid_mask`
)
EVENT_CODE: dict[str, int] = {n: i for i, n in enumerate(EVENT_LABELS)}
N_EVENT = len(EVENT_LABELS)
EVENT_NONE = 0

# THE PHASE VOCABULARY -- 8. Who has the ball, in what state. `POST_HANDOFF` is really "offensive
# carrier who is not the catcher" (also entered by a lateral after a catch). Kept apart from
# POST_CATCH because the next-event distributions differ (§4 2026-09-30 ¶3: forward passes 1,049,
# reverses 286, play-action only after a handoff). ARRIVING kept: dwell is mostly 1-5 frames and
# 27,072 plays END in it (incompletions).
PHASE_LABELS: tuple[str, ...] = (
    "PRE_RELEASE",     # 0  snap receiver still has it -- includes scrambles, sacks, QB runs
    "IN_FLIGHT",       # 1
    "ARRIVING",        # 2
    "TIPPED",          # 3
    "POST_CATCH",      # 4
    "POST_HANDOFF",    # 5
    "LOOSE",           # 6
    "DEF_POSS",        # 7
)
PHASE_CODE: dict[str, int] = {n: i for i, n in enumerate(PHASE_LABELS)}
N_PHASE = len(PHASE_LABELS)
PHASE_START = 0        # phase[0] = PRE_RELEASE; event[-1] = NONE -- so neither needs a BOS

# THE TRANSITION RULE f IS AN EVENT-ONLY DESTINATION TABLE. `None` = phase unchanged. The one
# dependence on the previous phase is `lateral` while DEF_POSS (a return lateral), which stays
# DEF_POSS. SUPERSEDES a hand-written per-phase legal-transition graph whose replay called 0.44% of
# real event-steps illegal -- all wrong rules, missing feed tags, or contradictory tags (§4
# 2026-09-30 ¶3); this table covers every train play by construction.
PHASE_DEST: dict[str, str | None] = {
    "NONE": None, "first_contact": None, "play_action": None,
    "pass_forward": "IN_FLIGHT", "pass_shovel": "IN_FLIGHT",
    "pass_arrived": "ARRIVING",
    "pass_tipped": "TIPPED",
    "pass_outcome_caught": "POST_CATCH",
    "handoff": "POST_HANDOFF", "lateral": "POST_HANDOFF", "fumble_offense_recovered": "POST_HANDOFF",
    "fumble": "LOOSE", "qb_strip_sack": "LOOSE",
    "pass_outcome_interception": "DEF_POSS", "fumble_defense_recovered": "DEF_POSS",
}
assert set(PHASE_DEST) == set(EVENT_LABELS)


def _transition_table() -> tuple[tuple[int, ...], ...]:
    rows = []
    for p in range(N_PHASE):
        row = []
        for e in EVENT_LABELS:
            d = PHASE_DEST[e]
            if d is None or (e == "lateral" and p == PHASE_CODE["DEF_POSS"]):
                row.append(p)
            else:
                row.append(PHASE_CODE[d])
        rows.append(tuple(row))
    return tuple(rows)


# [N_PHASE][N_EVENT] -> next phase. A table (not a function) so `rollout.py` can apply f to a
# batch with one gather.
TRANSITION: tuple[tuple[int, ...], ...] = _transition_table()


def phase_after(phase: int, event: int) -> int:
    return TRANSITION[phase][event]


# THE FIXED WITHIN-FRAME ORDER for applying a multi-label frame -- the order in which the events
# happen physically when they share a 0.1 s frame. `snap_direct` / `qb_spike` are absent (dropped).
EVENT_APPLY_ORDER: tuple[str, ...] = (
    "play_action", "handoff", "lateral", "pass_forward", "pass_shovel", "pass_tipped",
    "pass_arrived", "pass_outcome_caught", "pass_outcome_interception", "qb_strip_sack", "fumble",
    "fumble_offense_recovered", "fumble_defense_recovered", "first_contact")
assert set(EVENT_APPLY_ORDER) == set(EVENT_LABELS) - {"NONE"}


def _mid_rank() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Per MID label: (collapse rank, event id). Rank -1 = dropped label.

    MULTI-EVENT FRAMES (7,450 train steps, 0.054%) collapse to ONE target: the LATEST
    PHASE-CHANGING event in `EVENT_APPLY_ORDER`, else the latest no-op event. Because f is
    event-only, the phase from the kept event equals the phase from applying the whole set --
    EXCEPT through the DEF_POSS-lateral rule: handoff + lateral on one frame while DEF_POSS replays
    to POST_HANDOFF, but lateral alone keeps DEF_POSS. `collapse_mid` repairs that case (it keeps
    the handoff), so the identity holds BY CONSTRUCTION, not only on the data (0 such frames in
    train, `scripts/phase_replay_v6.py` part 3a; the property test in `tests/test_v6.py` found the
    gap on random frames). "Latest in order" ALONE would be wrong: caught + first_contact would
    keep first_contact and the phase would never reach POST_CATCH.
    """
    n = len(EVENT_APPLY_ORDER)
    rank, ev = [], []
    for name in MID_LABELS:
        if name not in EVENT_CODE:
            rank.append(-1); ev.append(EVENT_NONE); continue
        r = EVENT_APPLY_ORDER.index(name)
        rank.append(r + (n if PHASE_DEST[name] is not None else 0))
        ev.append(EVENT_CODE[name])
    return tuple(rank), tuple(ev)


MID_COLLAPSE_RANK, MID_TO_EVENT = _mid_rank()


def collapse_mid(mid):
    """mid [T, N_MID] (0/1, any dtype) -> (event [T] int64, phase [T+1] int64). NumPy, torch-free.

    `event[t]` is the collapsed label of step t (the event at frame snap+t+1, `build.event_features`
    alignment -- the same interval as `token[t]`). `phase[t]` is the phase in force at row t's
    INPUT, i.e. after events 0..t-1: `phase[0] = PRE_RELEASE`, `phase[t+1] = f(phase[t], event[t])`.
    Length T+1 like `pos`, so the A1 emission key at row t can read `phase[t+1]`.
    """
    import numpy as np
    mid = np.asarray(mid)
    T = mid.shape[0]
    rank = np.asarray(MID_COLLAPSE_RANK, np.int64)
    score = np.where(mid > 0, rank[None, :], -1)
    best = score.argmax(axis=1) if T else np.zeros(0, np.int64)
    has = score.max(axis=1) >= 0 if T else np.zeros(0, bool)
    event = np.where(has, np.asarray(MID_TO_EVENT, np.int64)[best], EVENT_NONE).astype(np.int64)
    phase = np.empty(T + 1, np.int64)
    phase[0] = PHASE_START
    p = PHASE_START
    last = 0
    order = [MID_CODE[n] for n in EVENT_APPLY_ORDER]       # MID columns in apply order
    for t in np.flatnonzero(event != EVENT_NONE):
        phase[last + 1:t + 1] = p
        q = TRANSITION[p][int(event[t])]
        on = [c for c in order if mid[t, c] > 0]
        if len(on) > 1:
            # THE FULL-SET REPLAY IS THE DEFINITION; the rank rule is its fast path. Where they
            # disagree (only via the DEF_POSS-lateral exception), keep the latest event in the frame
            # whose single transition reproduces the replay -- one always exists (the handoff).
            full = p
            for c in on:
                full = TRANSITION[full][MID_TO_EVENT[c]]
            if q != full:
                event[t] = next(MID_TO_EVENT[c] for c in reversed(on)
                                if TRANSITION[p][MID_TO_EVENT[c]] == full)
                q = full
        p = q
        last = t
        phase[t + 1] = p
    phase[last + 1:] = p
    return event, phase


# THE SAMPLING LEGALITY MASK -- DATA-DERIVED, NOT FOOTBALL RULES. Train counts of (phase[t],
# event[t]) on the collapsed stream, 277,463 plays / 13,722,353 steps, emitted by
# `scripts/phase_replay_v6.py` part 3 from gs://tisc-ngs-stage/results/traj_pred/v6/dataset/train
# (never val/test). At SAMPLING ONLY, an event whose pair has < K_LEGAL train occurrences gets
# logit -inf; NONE is always allowed. NEVER in training or in teacher-forced CE (same reason as the
# codeword decode mask, `heads.py`): a likelihood that assigns 0 to a real rare play is infinite.
# At k=10: 59 of 112 non-NONE pairs legal; the masked pairs carry 117 train steps in total.
# Columns are EVENT_LABELS order, rows PHASE_LABELS order.
K_LEGAL = 10
PHASE_EVENT_COUNTS: tuple[tuple[int, ...], ...] = (
    (6344136, 9640, 148426, 777, 107, 249, 215, 5, 99700, 515, 938, 12, 3, 1156, 37667),  # PRE_RELEASE
    (1402617, 154, 8, 0, 118159, 3043, 3770, 695, 153, 137, 43, 105, 119, 48, 6),       # IN_FLIGHT
    (374045, 1291, 8, 0, 34, 221, 89292, 2187, 18, 6, 12, 0, 2, 0, 0),                  # ARRIVING
    (33639, 4, 9, 0, 485, 3, 45, 158, 0, 0, 0, 0, 0, 0, 1),                             # TIPPED
    (1624492, 66448, 15, 0, 23, 1, 24, 1, 24, 87, 860, 3, 5, 0, 0),                     # POST_CATCH
    (3093588, 93348, 953, 27, 59, 2, 151, 0, 286, 299, 883, 8, 15, 13, 76),             # POST_HANDOFF
    (58955, 13, 244, 0, 1, 2, 4, 4, 5, 4, 57, 1717, 1714, 1, 0),                        # LOOSE
    (101977, 1819, 1, 0, 0, 1, 0, 5, 0, 8, 47, 14, 6, 0, 0),                            # DEF_POSS
)
assert len(PHASE_EVENT_COUNTS) == N_PHASE and all(len(r) == N_EVENT for r in PHASE_EVENT_COUNTS)


def legal_events(k: int = K_LEGAL) -> tuple[tuple[bool, ...], ...]:
    """[N_PHASE][N_EVENT] bool -- True where `event` may be SAMPLED in `phase`. NONE always True."""
    return tuple(tuple(e == EVENT_NONE or c >= k for e, c in enumerate(row))
                 for row in PHASE_EVENT_COUNTS)


def event_valid_mask(season: int):
    """[N_EVENT] bool -- False where the class does not exist in the feed for `season`.

    `play_action` before 2018 (`MID_VALID_FROM`): the model cannot see the season, so a real
    pre-2018 play-action labelled NONE would teach "NONE, with play_action available". The class
    is MASKED OUT OF THE TRAINING SOFTMAX on those plays (CE over 14), never at sampling.
    """
    import numpy as np
    m = np.ones(N_EVENT, bool)
    for name, first in MID_VALID_FROM.items():
        if season < first and name in EVENT_CODE:
            m[EVENT_CODE[name]] = False
    return m


# ============================================================================== game state

# The seven context scalars, in order. `ctx` in the shard is exactly this, unnormalised; the
# normalisation lives in model.py so a shard is not tied to a scaling choice.
#
# WHAT IS EXCLUDED AND WHY -- all four exclusions are decisions, not omissions:
#
#   playDirection   ALREADY FULLY CONSUMED by the 180-degree direction normalisation
#                   (`build_v2.py:266-273`, `flipped_frac` 0.5010). Feeding it reveals WHICH
#                   PLAYS WERE FLIPPED -- a fact about the feed, not about football -- and it is
#                   a direct shortcut into the y-mirroring asymmetry (AGENT.md §6 q11).
#
#   timeOfDayUTC    ENCODES ABSOLUTE TIME, and under a chronological split any absolute-time
#                   field is perfectly separable train<->test. It monotonically encodes the
#                   season index. Within-game time (down/quarter/clock) is fine; wall-clock and
#                   gameDate are not. Same argument excludes `season` and `week`.
#
#   timeouts        ABSENT ON ALL OF 2017 (33,958 plays, 11.2%), so it is the ONLY field that
#                   would need a per-field validity mask; its information is largely subsumed by
#                   quarter + gameClock; and its marginal contribution is UNMEASURED, because
#                   timeouts are tracking-file-only and the local cache is 2023-2025. Excluding
#                   it removes `ctx_valid` from the shard entirely.
#
#   home/visitorScore  POST-PLAY, on AGENT.md §1.13's LEAK LIST. The pre-play values are
#                   `preSnapHomeScore`/`preSnapVisitorScore` in the TRACKING file, verified
#                   genuinely pre-play (they differ from the post-play pair on 109/109 scoring
#                   plays in the 2023 cache). `build_game_state.py` reconstructed pre-play score
#                   from the previous play in `sequence` order BECAUSE THE PLAYLIST LACKS IT;
#                   that workaround is unnecessary if you read the tracking file.
#
# AND THE CLOCK MUST BE `play.gameClock`, NOT `startGameClock`: measured exhaustively over all
# 337,840 qualifying plays, `startGameClock` is 0.0% on 2016/2017/2018 and 97.8-99.3% after,
# while `play.gameClock` in the tracking file is 100% in EVERY season (AGENT.md §1.12 correction).
CTX_FIELDS: tuple[str, ...] = (
    "down",                  # 1-4
    "yards_to_go",           # yards
    "abs_yardline",          # 0-120, absolute field x of the line of scrimmage
    "is_goal_to_go",         # 0/1
    "quarter",               # 1-5 (5 = OT)
    "secs_left_in_half",     # derived from play.gameClock + quarter
    "score_diff",            # signed to the POSSESSION team, pre-play
)
N_CTX = len(CTX_FIELDS)

# `actualYardlineForFirstDown` is 99.8% present but AGENT.md §1.13 flags its semantics as
# UNVERIFIED ("do not use without checking what 'actual' means against yardsToGo"), so the line
# to gain is DERIVED from two fields whose semantics are known rather than read from it.
# Recorded here because "there is a field for this" is the tempting wrong move.
LINE_TO_GAIN_IS_DERIVED = True


# ============================================================================== field geometry

# Re-exported from build_v2 rather than restated, so a single edit moves both. The position
# encoder normalises by HALF of each (i.e. the geometric field centre), never by an empirical
# mean/std: 60 and 26.65 are properties of a football field, so there is nothing to fit, nothing
# to store in a config, and nothing to drift when the season mix changes.
from .build_v2 import FIELD_X, FIELD_Y  # noqa: E402  (60.0*2, 26.65*2)

FIELD_CX, FIELD_CY = FIELD_X / 2.0, FIELD_Y / 2.0
END_ZONE_YD = 10.0
GOAL_LINE_ATTACK = FIELD_X - END_ZONE_YD      # 110.0 -- offence advances toward +x after
GOAL_LINE_DEFEND = END_ZONE_YD                # 10.0     direction normalisation

_assert_covers_terminal_events()
