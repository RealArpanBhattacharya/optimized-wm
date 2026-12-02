# VENDORED from src/tisc_traj/worldmodel/masks.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""The three orderings, as masks. This module is the entire difference between the arms.

AGENT.md §3 (2026-09-09) §D.7. Read it first; what follows is the part the design entry states as
a table and this module has to make exact.

--------------------------------------------------------------------------------------------
THE LAYOUT, AND WHY IT NEEDS NO BOS ROW OR SPECIAL CASE
--------------------------------------------------------------------------------------------
A play is a grid of `T` rows (the token steps) by `N` slots. Row `r` predicts step `r`, and the
alignment that makes every head consistent is:

    row r INPUT    Embed(token[r-1])  +  role  +  side  +  PosMLP(recon_xy[r])
                   ^ BOS embedding at r = 0        ^ where the agent IS at frame r
    row r OUTPUT   token[r], term_code[r], mid_labels[r]

So row `r` knows every token up to `r-1` and every position up to frame `r`, and predicts the
step `r -> r+1`. Exactly `T` rows: `recon_xy[T]` (the terminal position) is never an input, and
`token[T-1]` (the last target) is never fed. Both are correct -- they are outcomes, not context.

--------------------------------------------------------------------------------------------
WHY THE CURRENT STEP NEEDS ITS OWN KEY BLOCK, AND WHY NAIVE CAUSAL-IN-BOTH-AXES IS WRONG
--------------------------------------------------------------------------------------------
The joint arm needs target `(r, j)` to see `x_r^{j' < j}` -- tokens from the CURRENT step. Those
are not in row `r`, which carries `x_{r-1}`. The obvious fix is to make the space attention
causal in the agent index, and IT IS WRONG in a way that is easy to miss:

    factorized attention composes. With space causal-in-j and time causal-in-r, slot (r, j) can
    reach (r' <= r, j'' <= j) and NEVER (r' < r, j'' > j). Agent 3 could not see agent 20's
    history AT ALL, at any depth, because it is a property of the mask rather than of capacity.

That is a catastrophic loss and it would have trained without error, scoring slightly worse and
reading as "jointness does not help".

THE FIX: THE SPACE ATTENTION AT ROW `r` HAS `N` QUERIES AND `2N` KEYS.

    keys 0 .. N-1     the GRID slots      token x_{r-1}, position recon_xy[r]
    keys N .. 2N-1    the EMISSION slots  token x_r,     position recon_xy[r+1]

Grid keys are ALWAYS fully visible -- every one of them is strictly in the past, so nothing is
leaked and no agent is hidden. The EMISSION block is where causality lives, and the mask over it
is the whole ordering axis:

    independent   emission block fully masked                     1 forward pass  / row
    grouped G=3   groups < g visible (ball -> offence -> defence)  3 passes        / row
    joint         agents j' < j visible                            N passes        / row

`h_event` IS THE ONE EXCEPTION AND IT IS DELIBERATE: the EVENT slot sees the ENTIRE emission
block in every arm. Legitimate because its readout is never fed back and agents read only
`h_event` at strictly earlier rows, so no path exists by which agent j at step r learns about
agent i != j at step r. This is what makes the six-cell comparison measure jointness in the
MOTION factorization only, rather than partly measuring the terminal head's access.

--------------------------------------------------------------------------------------------
COST
--------------------------------------------------------------------------------------------
Space goes from `T*N^2` to `T*2N^2`; time is untouched at `N*T^2`. At T=120, N=25 that is
150,000 + 360,000 = 510,000 pairs against 435,000, i.e. +17% on an axis measured at under 1% of
total FLOPs. The emission keys are built from the embedding tables directly and are NOT
transformer slots, so they add no parameters and no depth.

CONVENTION: every mask returned here is BOOL with True == "may attend", matching
`torch.nn.functional.scaled_dot_product_attention`'s `attn_mask`.

THIS MODULE IS DELIBERATELY TORCH-FREE. The masks ARE the difference between the three arms, so
they are the one part of the model that must be testable without a GPU -- and this project's
convention is that heavy work runs on SkyPilot, so a laptop has no torch. `model.py` converts
these with `torch.from_numpy` at construction; nothing here needs a tensor.
"""

from __future__ import annotations

import numpy as np

from . import vocab as V

ORDERINGS = ("independent", "grouped", "joint", "ball_first", "ball_last")


def group_of_slot(with_ball: bool, ordering: str, n_slot: int,
                  semantic: str | None = None) -> np.ndarray:
    """[n_slot] int64 -- which generation group each slot belongs to.

    EVENT and CONTEXT get group `-1`, meaning "not an emitting slot". EVENT's visibility is set
    separately in `space_mask` (it sees everything); CONTEXT is never in the emission block at
    all, because it emits nothing. The semantic arms' PHASE slot IS emitting (its emission is
    the sampled event, `vocab.generation_groups`).
    """
    g = np.full(n_slot, -1, np.int64)
    for gi, slots in enumerate(V.generation_groups(with_ball, ordering, semantic)):
        for s in slots:
            g[s] = gi
    return g


INTERACTIONS = ("full", "none", "ball_out", "ball_no_scene")


def grid_mask(with_ball: bool, ordering: str, semantic: str | None = None,
              interaction: str = "full") -> np.ndarray | None:
    """[N, N] bool over the GRID keys of a space block, or None = all visible (every shipped arm).

    `interaction="none"` IS THE NO-AGENT-INTERACTION ABLATION (`v6.9.0`, AGENT.md §3 2026-10-12):
    every agent reads only ITSELF and CONTEXT, so its prediction is a function of its own history,
    its identity and the game situation alone -- a per-agent model with shared weights.

    IT MUST BE STRICT, AND THAT IS WHY PHASE, EVENT AND CONTEXT ARE CONSTRAINED TOO. Time attention
    is per slot, so the only cross-agent path is a space block -- but a grid slot that READS the
    agents carries their history in its hidden state, and its own time stream then hands it to
    every later row. So an agent may read only slots that read no agent: CONTEXT is restricted to
    itself (its content is the static situation), while PHASE and EVENT keep reading everyone
    (the event and terminal heads need the scene) and are therefore hidden FROM the agents. The
    cost is named, not hidden: agents also lose the sampled event story (A2's feedback), which A3
    measured as worth little on motion (§4 2026-10-02 (later)).

    Requires `independent` and not A1: under any other ordering, or with A1's in-frame event,
    agents read same-row EMISSION keys of other slots, which this mask does not cover.
    """
    if interaction not in INTERACTIONS:
        raise ValueError(f"interaction={interaction!r} not in {INTERACTIONS}")
    if interaction == "full":
        return None
    if interaction in ("ball_out", "ball_no_scene"):
        # THE BALL-VISIBILITY ARMS (AGENT.md §3 2026-10-21). `ball_out` (`v7.6.x`): NO slot but the
        # ball itself may read the ball's grid key -- CONTEXT and PHASE included, since a slot that
        # reads the ball would carry it to the agents through its own hidden state; the ball reads
        # everything. Players, events and the terminal then see exactly what a no-ball model sees.
        # `ball_no_scene` (`v7.7.x`): only the decision slots (PHASE, EVENT) are barred from the
        # ball's key; players still read it (and so carry it to the decision indirectly, by design).
        L = V.slot_layout(with_ball, semantic)
        if L["ball"] is None:
            raise ValueError(f"interaction={interaction!r} needs a with-ball arm")
        N, b = int(L["n_slot"]), int(L["ball"])
        m = np.ones((N, N), bool)
        if interaction == "ball_out":
            m[:, b] = False
            m[b, b] = True
        else:
            # CONTEXT too: every slot reads it, so letting it read the ball would hand the ball to
            # PHASE / EVENT one hop later.
            for q in (L["phase"], L["event"], L["context"]):
                if q is not None:
                    m[int(q), b] = False
        return m
    if ordering != "independent" or semantic == "A1":
        raise ValueError("interaction='none' needs ordering='independent' and not A1 -- other "
                         "orderings let agents read each other's same-row emission")
    L = V.slot_layout(with_ball, semantic)
    N = int(L["n_slot"])
    ctx = int(L["context"])
    scene = {int(L["event"])} | ({int(L["phase"])} if L["phase"] is not None else set())
    m = np.zeros((N, N), bool)
    for q in range(N):
        if q in scene:
            m[q] = True                   # PHASE / EVENT read the whole scene
        else:
            m[q, q] = True                # an agent (and CONTEXT) reads itself ...
            m[q, ctx] = True              # ... and the static game situation
    return m


def space_mask(with_ball: bool, ordering: str, semantic: str | None = None,
               interaction: str = "full") -> np.ndarray:
    """[N, 2N] bool -- queries are the N grid slots, keys are grid ++ emission. True = allowed.

    Static per (arm, roster), so it is built once and reused for every row of every play in the
    batch. That is the payoff of putting causality in a mask rather than in a loop.

    SEMANTIC ARMS NEED NO SPECIAL CASE HERE: PHASE is an ordinary emitting slot in its group, so
    A1 agents (group 1) see PHASE (group 0), A2/A3 agents (same group) do not, and EVENT sees it
    in all three.

    The grid half is all-True except under `interaction="none"` (`grid_mask`).
    """
    L = V.slot_layout(with_ball, semantic)
    N = int(L["n_slot"])
    ev, ctx = int(L["event"]), int(L["context"])
    grp = group_of_slot(with_ball, ordering, N, semantic)

    m = np.zeros((N, 2 * N), bool)
    gm = grid_mask(with_ball, ordering, semantic, interaction)
    m[:, :N] = True if gm is None else gm   # every grid slot is strictly in the past

    # THE EMISSION BLOCK. `-1` groups (EVENT, CONTEXT) are not emitting slots and are never keys
    # here; CONTEXT emits nothing and EVENT's output is a readout, not a token.
    emit = grp >= 0
    for q in range(N):
        if q == ctx:
            continue                      # CONTEXT is key/value-only; it makes no queries
        if q == ev:
            # THE EVENT SLOT SEES THE COMPLETE CURRENT STEP, IN EVERY ARM. See the module
            # docstring: this is what keeps the terminal head's information identical across the
            # six cells, so the ordering axis measures the motion factorization alone.
            m[q, N:] = emit
            continue
        if grp[q] < 0:
            continue
        vis = emit & (grp < grp[q])       # strictly earlier groups only
        m[q, N:] = vis
    if interaction in ("ball_out", "ball_no_scene"):
        # ... AND THE BALL'S EMISSION KEY, by the same rule as its grid key (`grid_mask`).
        b = int(L["ball"])
        bar = [q for q in range(N) if q != b] if interaction == "ball_out" else \
            [int(q) for q in (L["phase"], L["event"]) if q is not None]
        m[bar, N + b] = False
    return m


def time_mask(T: int, window: int | None = None) -> np.ndarray:
    """[T, T] bool causal mask over rows. True = allowed. Row `r` may attend to rows <= r.

    Row `r` carries `token[r-1]`, so including the diagonal is correct and not a leak: a row's
    own token is the previous step's, which row `r` is entitled to.

    `window` = w keeps only rows r-w+1 .. r (the SHORT-MEMORY ablation, `v6.9.1`). It is PER TIME
    BLOCK, so the model's memory is `receptive_field(w, n_time_blocks)`, not w.
    """
    m = np.tril(np.ones((T, T), bool))
    if window is not None:
        m &= ~np.tril(np.ones((T, T), bool), k=-int(window))
    return m


def receptive_field(window: int | None, n_time_blocks: int) -> int | None:
    """Rows of history a stack of `n_time_blocks` windowed time blocks can reach, current included:
    each block extends the reach by w-1, so n(w-1)+1. None = unbounded. A 10-row window over 8
    time blocks reaches 73 rows (7.3 s), which is why `v6.9.1`'s ~1 s memory is w = 2 (9 rows)."""
    return None if window is None else n_time_blocks * (int(window) - 1) + 1


def readout_row(T: int) -> np.ndarray:
    """Which grid row produces the prediction for each target step. Identity, by construction.

    Kept as a function rather than left implicit because the alignment is the single easiest
    thing to get wrong here, and because an arm that changed it would have to change this and
    nothing else.
    """
    return np.arange(T)


def n_groups(with_ball: bool, ordering: str, semantic: str | None = None) -> int:
    """Number of ORDERED emission groups: 1 / 3 / N (A1: 2)."""
    return len(V.generation_groups(with_ball, ordering, semantic))


def n_passes(with_ball: bool, ordering: str, semantic: str | None = None) -> int:
    """Sequential forward passes per timestep at generation: **G + 1**, not G.

    THE +1 IS THE READOUT PASS AND IT IS MANDATORY -- see `rollout.generate`. The event heads must
    be read from a pass in which the EVENT slot sees the complete step, which cannot happen until
    every agent has emitted, so one extra pass is the irreducible minimum. The design entry's cost
    table (1 / 3 / 23) understates this: the real counts are **2 / 4 / 24**, and the joint-vs-
    independent latency ratio is therefore **12x, not 23x**.

    THE COST STORY IS LATENCY, NOT THROUGHPUT, and conflating them overstates the joint arm's
    price by an order of magnitude. All three arms process the same total tokens, so batched
    `@20` validation differs by ~2-3x (lost parallelism and per-step overhead), not 23x. What
    differs is SEQUENTIAL DEPTH for ONE play, and at G+1 the ratio is 24/2 = 12x, not 23x: ~1.2 s
    against ~0.1 s. Still the binding constraint on
    `demo/bundles/counterfactual_sweep.py`'s interactive surface, but half of what the design entry
    priced. Semantic arms: A1 3, A2/A3 2.
    """
    return len(V.generation_groups(with_ball, ordering, semantic)) + 1


def emission_visible_at(with_ball: bool, ordering: str, group: int,
                        semantic: str | None = None) -> np.ndarray:
    """[N] bool -- which emission slots are filled when generating `group`.

    Used only by `rollout.py`. At generation the emission block is built incrementally, and this
    is the invariant it must satisfy: when emitting group `g`, exactly the slots of groups `< g`
    hold a sampled token, and every other emission key is masked.

    The two-sided causality test asserts this behaviourally rather than trusting it -- perturb an
    emission slot and check that earlier-group logits are BIT-IDENTICAL while later-group logits
    CHANGE. AGENT.md §3 (2026-09-09) §J: asserting information DOES flow where it should is the
    half this project has never tested, and it is the half that catches a stale-position bug.
    """
    L = V.slot_layout(with_ball, semantic)
    grp = group_of_slot(with_ball, ordering, int(L["n_slot"]), semantic)
    return (grp >= 0) & (grp < group)
