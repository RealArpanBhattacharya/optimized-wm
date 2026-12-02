# VENDORED from src/tisc_traj/worldmodel/codebook.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""The `v6` tokeniser: refit, persist, tokenise, and the impossible-codeword decode mask.

THIS MODULE DELIBERATELY DOES NOT REIMPLEMENT THE CODEBOOK. It imports `fit_codebook`,
`rim_codewords`, `codebook_geometry`, `gather_deltas` and `reconstruct` from
`scripts/delta_codebook.py`, because AGENT.md §5 records the rule directly: "A SHARED METRIC
BELONGS IN ONE PLACE WHEN TWO ANALYSES MUST BE COMPARABLE." The GATE-D decision rule is that the
`v6` refit reproduces `all_seasons_v2` within ~1-2% at every V -- a comparison that is
meaningless if the two runs fit codebooks with different code.

`scripts/` is not a package, so the import goes through `importlib`. `delta_codebook.py` has a
`__main__` guard and no import-time side effects, so this is safe.

--------------------------------------------------------------------------------------------
WHY REFIT AT ALL, WHEN `all_seasons_v2` IS PUBLISHED
--------------------------------------------------------------------------------------------
Its codebooks were fitted on ODD `game_id`, which straddles `v6`'s val and test. The leaked
information is small -- 1,024 two-dimensional centroids estimated from 140M points -- but the
refit costs 22-114 s per V and removes the objection entirely rather than arguing about it.

`v6` fits on the TRAIN SPLIT ONLY (2017 -> 2025 wk 14, after every filter), which is 2.2x larger
than `all_seasons_v2`'s 127,723 odd-`game_id` fit plays. So the codebook should come out at least
as good, and a divergence beyond a few percent is A BUG, NOT A FINDING.

ONE THING WILL LEGITIMATELY DIFFER: the held-out set is `val` (~2,990 plays from 2025 wk 15-16)
rather than 172,916 even-`game_id` plays, so the floor is noisier and drawn from a narrower
population. `report()` therefore measures it on BOTH `val` and `val_iid`, and the gap between
them is the stability check.

--------------------------------------------------------------------------------------------
PROVENANCE PINNING, WHICH IS NEW IN `v6` AND IS NOT OPTIONAL
--------------------------------------------------------------------------------------------
A CHECKPOINT IS MEANINGLESS WITHOUT THE EXACT CODEBOOK THAT PRODUCED ITS TOKENS. Decode with a
different one and you get plausible-looking garbage WITH NO ERROR -- every token id is valid, so
nothing raises, and the trajectories are simply wrong. `codebook_hash()` is written into
`meta.json` at train time and asserted by every evaluation before decoding.

--------------------------------------------------------------------------------------------
THE THREE NON-NEGOTIABLE PIECES, all measured in AGENT.md §4 (2026-09-05)
--------------------------------------------------------------------------------------------
1. `s` AND `dis` GUARDS. `s` is the only NGS channel that can detect a position artifact,
   because `dis` is DERIVED from the positions and sums to the position change exactly across a
   glitch. Applied at STEP level, never play level: §4 pt 6d measured play-level exclusion at
   -18.8% of plays for under 3% on the mean and a WORSE worst case, plus a compositional
   distortion (53.2% of pass plays against 0.8% of runs).
2. THE RESERVED RIM, spent out of the budget V. Without it the closed loop has an unbounded
   divergence mode that is INVISIBLE IN ADE -- 128 rim codewords took max residual 5.626 -> 0.173
   yd (32x) and unreachable steps to exactly 0.0000% at every V, at +4.9% ADE.
3. `R_max` FROM THE FULL FIT SPLIT, NEVER A SUBSAMPLE. This exact omission shipped in stage 3:
   with a 139.75M pool subsampled to 1M the rim sat at 1.402 against a real guarded max of
   2.9013, leaving 76 unreachable player steps and a max residual FLAT IN V. `fit()` below
   passes the full delta array and leaves `data_max=None`, which is what makes
   `fit_codebook` derive it correctly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import vocab

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DCB_PATH = _REPO_ROOT / "scripts" / "delta_codebook.py"


def dcb():
    """`scripts/delta_codebook.py` as a module, loaded once and cached in `sys.modules`.

    Imported rather than copied so the fit is bit-identical to the census's -- see the module
    docstring.

    IT IS LOADED UNDER ITS REAL NAME (`delta_codebook`) WITH `scripts/` APPENDED TO `sys.path`,
    NOT via `spec_from_file_location` under a private name, AND THAT IS A CORRECTNESS
    REQUIREMENT RATHER THAN A STYLE CHOICE.

    `delta_codebook.load_plays` uses a `ProcessPoolExecutor`, and on macOS and in Python 3.14 the
    default start method is `spawn`. Under `spawn` the child re-imports the module that defines
    the pickled callable and its dataclasses -- so `Play` and `_process_game` must live in a
    module the CHILD can import by name. Loaded under a synthetic name like
    `_tisc_delta_codebook`, the child raises `ModuleNotFoundError` and the pool dies with
    `BrokenProcessPool`. That failure is invisible at `workers=1` and fatal at the 32 workers the
    build job actually runs with, i.e. it would have broken the in-region build and nothing else.

    `sys.path` is part of `spawn`'s preparation data, so appending here propagates to the child.
    APPENDED rather than prepended so `scripts/` cannot shadow a real package.
    """
    mod = sys.modules.get("delta_codebook")
    if mod is not None:
        return mod
    if not _DCB_PATH.exists():
        raise FileNotFoundError(
            f"{_DCB_PATH} not found. codebook.py imports the census's own fitting code so the "
            f"two are guaranteed comparable; it deliberately does not reimplement it.")
    scripts_dir = str(_DCB_PATH.parent)
    if scripts_dir not in sys.path:
        sys.path.append(scripts_dir)
    return importlib.import_module("delta_codebook")


# ============================================================================ physical bounds

# THE DECODE MASK'S BOUNDS. Static properties of the codebook, applied at SAMPLING time only --
# never to the training data, and never to tokenisation.
#
# player 1.136 yd/frame = 23.2 mph = THE FASTEST SPEED EVER RECORDED IN THE NFL. Measured share
# of guarded steps above it: 477 of 328,873,142 = 1.45e-6, i.e. 1 in 689,462 (AGENT.md §4
# 2026-09-05 pt 6a-ter).
#
# ball 2.93 yd/frame = 60 mph = a hard NFL throw. 609 of 14,471,632 = 4.21e-5.
#
# WHY THIS IS WORTH DOING AT ALL: a rare per-step event becomes common per SCENE. At `v6`'s ~1,096
# player tokens per generated scene (22 agents x ~49.8 frames), P(>=1 super-human step) = 0.159%
# -- 1 scene in 630. The mask takes that to exactly zero, at zero cost, with no change to the
# training data.
#
# AND IT NECESSARILY MASKS MOST OF THE RIM, WHICH IS CORRECT AND WORTH STATING because it looks
# like a contradiction. The rim sits at `fit_split_max * 1.02` (~2.23 for players), far above
# 1.136. The two mechanisms act at DIFFERENT TIMES: the rim guarantees the TOKENISER's closed
# loop can reach any real target (there is a target to chase, and an unreachable one diverges);
# the mask guarantees the MODEL cannot emit an impossible one (there is no target, so
# reachability is irrelevant). They compose because they never apply simultaneously.
#
# FOR THE BALL THIS IMPLEMENTS §4 pt 6b's OPTION (a) EXACTLY -- "cap the ball codebook at ~2.9
# yd/frame and let the artifact appear as bounded residual" -- at generation time, without
# touching the training data. Everything the ball codebook holds between ~2.9 and 6.4 yd is
# timing artifact, so a model that can emit it is modelling the tracker.
PHYS_BOUND = {"player": 1.136, "ball": 2.93}
MPH_PER_YDFR = 20.4545


# ============================================================================ fit / persist

@dataclass
class Codebooks:
    """A fitted pair, plus everything needed to reproduce and to audit them."""
    player: np.ndarray                 # [V, 2] float64
    ball: np.ndarray | None            # [V, 2] float64, or None in the no-ball arm
    info: dict                         # fit provenance, per channel
    vocab_size: int

    @property
    def hash(self) -> str:
        return codebook_hash(self.player, self.ball)

    def mask(self, kind: str, bound: float | None = None) -> np.ndarray:
        """[V] bool -- True where the codeword is PHYSICALLY IMPOSSIBLE and must not be sampled.
        `bound` overrides `PHYS_BOUND[kind]` (yd/frame); None = the default. The ballfix models
        (AGENT.md §3 2026-10-16) TRAIN on the feed's event-locked catch-up jumps (up to the ball
        codebook's reach, 7.13), so their ball bound is raised to match."""
        C = self.player if kind == "player" else self.ball
        if C is None:
            raise ValueError("no ball codebook in this pair")
        return np.linalg.norm(C, axis=1) > (PHYS_BOUND[kind] if bound is None else float(bound))


def codebook_hash(player: np.ndarray, ball: np.ndarray | None) -> str:
    """A 16-hex-char content hash of the codebook pair.

    Rounded to 1e-9 before hashing so a float64 round-trip through `.npz` cannot change it --
    otherwise the hash would be a test of the serialiser rather than of the codebook, and would
    fail spuriously on the very check it exists to support.
    """
    h = hashlib.sha256()
    for C in (player, ball):
        if C is None:
            h.update(b"none")
            continue
        h.update(np.ascontiguousarray(np.round(C.astype(np.float64), 9)).tobytes())
        h.update(str(C.shape).encode())
    return h.hexdigest()[:16]


def fit(plays, vocab_size: int = 1024, *, with_ball: bool = True, fit_cap: int = 1_000_000,
        n_init: int = 1, seed: int = 0, rim_r: int = 4, rim_t: int = 32) -> Codebooks:
    """Fit the player (and ball) codebooks on `plays`, which MUST be the train split only.

    `n_init=1` is pinned by measurement, not preference: V=1024 held-out ADE is identical to four
    significant figures across `n_init` 1 / 3 / 10 (0.01365, spread +-0.011%) at 14.0 s / 44.4 s /
    146.8 s. The reason is structural -- the data is 2-D, where k-means++ init makes bad local
    optima rare, which is why sklearn's own default resolves to 1 for k-means++.

    THE FULL DELTA ARRAY IS PASSED TO `fit_codebook` AND `data_max` IS LEFT AT None. That is what
    makes the rim's outer radius come from the whole fit split rather than the <=`fit_cap`
    subsample. Getting this wrong is not hypothetical: it shipped in stage 3 and produced a max
    residual that was flat in V.
    """
    D = dcb()
    out: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    for kind, is_ball in (("player", False), ("ball", True)):
        if is_ball and not with_ball:
            continue
        d, _ = D.gather_deltas(plays, ball=is_ball)
        if d.shape[0] < vocab_size:
            raise ValueError(f"{kind}: {d.shape[0]} deltas for V={vocab_size}; too few to fit")
        C, inf = D.fit_codebook(d, vocab_size, fit_cap, n_init, seed,
                                rim_r=rim_r, rim_t=rim_t, data_max=None)
        geo = D.codebook_geometry(C, d)
        n_masked = int((np.linalg.norm(C, axis=1) > PHYS_BOUND[kind]).sum())
        inf |= {"geometry": geo, "n_deltas": int(d.shape[0]),
                "decode_masked_codewords": n_masked,
                "decode_bound_yd": PHYS_BOUND[kind],
                "decode_bound_mph": PHYS_BOUND[kind] * MPH_PER_YDFR}
        out[kind], info[kind] = C, inf
    return Codebooks(player=out["player"], ball=out.get("ball"), info=info,
                     vocab_size=vocab_size)


def save(path: Path, cb: Codebooks) -> str:
    """Write the pair to `.npz` and return the hash. Returns the hash so the caller cannot
    forget to record it -- see the module docstring on provenance pinning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"player": cb.player, "vocab_size": np.array(cb.vocab_size)}
    if cb.ball is not None:
        arrays["ball"] = cb.ball
    np.savez_compressed(path, **arrays)
    return cb.hash


def load(path: Path, expect_hash: str | None = None) -> Codebooks:
    """Load a pair, optionally asserting its hash.

    `expect_hash` is not a courtesy. Loading the wrong codebook produces valid token ids and
    wrong trajectories with nothing raising anywhere, so the assertion is the only thing that
    catches it.
    """
    z = np.load(Path(path))
    cb = Codebooks(player=z["player"], ball=z["ball"] if "ball" in z.files else None,
                   info={}, vocab_size=int(z["vocab_size"]))
    if expect_hash is not None and cb.hash != expect_hash:
        raise AssertionError(
            f"codebook hash mismatch: file {cb.hash} != expected {expect_hash}. "
            f"A checkpoint decoded against the wrong codebook yields plausible garbage with no "
            f"error, so this is a hard failure by design.")
    return cb


# ============================================================================ tokenise

def tokenise(pos: np.ndarray, live: np.ndarray, sok: np.ndarray, C: np.ndarray,
             tree: cKDTree | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CLOSED-LOOP tokenisation of one play's slice. -> (codes [T, A], recon [T+1, A, 2], ok [T, A])

        recon[0] = pos[0]
        target_t = pos[t] - recon[t-1]                       <- from the RECONSTRUCTED position
        recon[t] = recon[t-1] + C[argmin_j ||target_t - C_j||]

    `T` here is the number of TRANSITIONS, i.e. `pos.shape[0] - 1`. `codes[t]` is the token for
    the step `t -> t+1`; `recon` carries `T+1` frames because it includes the exact seed frame.

    THE CLOSED LOOP IS WHAT STOPS ERROR ACCUMULATING, and it is provable rather than empirical:
    undershoot by eps and the next target is eps LARGER, so the codebook simply corrects it. By
    induction, if `residual[t-1] <= eps` and reach >= `max_disp + eps` then `residual[t] <= eps`
    forever. Divergence therefore requires a HARD CEILING (an unreachable target), not
    imprecision -- which is why the rim exists and why raising V does not fix it.

    Float64 throughout: the chain accumulates, and float32 at field magnitudes (~120 yd) carries
    ~1e-5 yd of representation error that would sit inside the residuals being reported.

    `live` GAPS AND GUARDED STEPS ARE NOT QUANTISED ACROSS. If either endpoint is dead, or the
    step is gated by `sok` (a `dis`/`s` guard failure), the chain RESETS TO TRUTH at that frame
    and `ok` is False. Quantising across a tracking dropout would attribute a 60-yard teleport to
    the codebook, and it is exactly what made `max_step_residual` meaningless before the guards
    existed.

    THIS FUNCTION MUST STAY BEHAVIOURALLY IDENTICAL TO `delta_codebook.reconstruct`'s inner loop.
    `tests/test_v6_codebook.py` asserts the ADE it implies equals `reconstruct`'s to 1e-9 on the
    same plays; if that test fails, the reconstruction floor quoted in the metrics is not the
    floor the tokens actually achieve.
    """
    if tree is None:
        tree = cKDTree(C)
    nfr, A = pos.shape[0], pos.shape[1]
    T = nfr - 1
    p = pos.astype(np.float64)
    recon = np.zeros_like(p)
    recon[0] = p[0]
    codes = np.full((T, A), -1, np.int32)
    ok = np.zeros((T, A), bool)
    for t in range(1, nfr):
        tgt = p[t] - recon[t - 1]
        _, k = tree.query(tgt, workers=-1)
        good = live[t] & live[t - 1] & sok[t - 1]
        cand = recon[t - 1] + C[k]
        recon[t] = np.where(good[:, None], cand, p[t])
        codes[t - 1] = np.where(good, k, -1)
        ok[t - 1] = good
    return codes, recon, ok


def tokenise_play(play, cb: Codebooks, *, with_ball: bool,
                  trees: tuple[cKDTree, cKDTree | None] | None = None):
    """Tokenise a `delta_codebook.Play` into the `v6` shard arrays.

    -> dict with `tokens_player [T,22] int16`, `tokens_ball [T] int16` (absent without the ball),
       `recon_xy [T+1, n_emit, 2] float32`, `step_ok [T, n_emit] bool`.

    SLOT ORDER IS `vocab.slot_layout`'s: ball first, then offence, then defence. `Play.pos` from
    `delta_codebook.extract` is players-then-ball, so the ball column is MOVED TO THE FRONT here.
    That reordering is the only place the two conventions meet, and getting it wrong would put the
    ball's tokens in a player embedding table -- which trains without error.

    `recon_xy` IS STORED, NOT DERIVED AT TRAIN TIME, and that is load-bearing. Under closed-loop
    tokenisation the reconstructed path is FULLY DETERMINED by the true path and the codebook, so
    computing it once here makes the absolute-position channel bit-identical between teacher
    forcing and free-running rollout. Deriving it at train time from the TRUE positions instead
    would introduce a train/test mismatch in the one channel that is supposed to be exact.
    """
    D = dcb()
    ball_sel = play.role == D.BALL_ROLE
    play_sel = ~ball_sel
    nfr = play.pos.shape[0]
    T = nfr - 1
    if T < 1:
        raise ValueError("play has fewer than 2 in-play frames")

    tp, rp, okp = tokenise(play.pos[:, play_sel], play.live[:, play_sel],
                           play.step_ok[:, play_sel], cb.player,
                           None if trees is None else trees[0])
    out: dict[str, np.ndarray] = {"tokens_player": tp.astype(np.int16)}
    recon = [rp]
    ok = [okp]
    if with_ball:
        if cb.ball is None:
            raise ValueError("with_ball=True but the pair has no ball codebook")
        tb, rb, okb = tokenise(play.pos[:, ball_sel], play.live[:, ball_sel],
                               play.step_ok[:, ball_sel], cb.ball,
                               None if trees is None else trees[1])
        out["tokens_ball"] = tb[:, 0].astype(np.int16)
        recon = [rb, rp]          # ball FIRST -- vocab.slot_layout's order
        ok = [okb, okp]
    out["recon_xy"] = np.concatenate(recon, axis=1).astype(np.float32)
    out["step_ok"] = np.concatenate(ok, axis=1)
    return out


# ============================================================================ GATE-D report

# `all_seasons_v2` HELD-OUT REFERENCE VALUES, for the GATE-D regression check. AGENT.md §4
# (2026-09-05 pt 6a-bis) is the source. The `v6` refit fits on 2.2x more plays, so it should be
# at least this good; a divergence beyond a few percent is a bug.
REFERENCE_ADE = {
    "player": {128: 0.04402, 256: 0.03004, 512: 0.02042, 1024: 0.01441},
    "ball":   {128: 0.07979, 256: 0.05229, 512: 0.03538, 1024: 0.02483},
}
REFERENCE_FDE = {
    "player": {128: 0.04467, 256: 0.03017, 512: 0.02017, 1024: 0.01419},
    "ball":   {128: 0.07414, 256: 0.05018, 512: 0.03480, 1024: 0.02467},
}
REFERENCE_SLOPE = {"player": -0.5391, "ball": -0.5616}
GATE_TOLERANCE = 0.05     # 5% -- looser than the ~1-2% expectation, so the gate flags a BUG
                          # rather than sampling noise on a ~2,990-play held-out set


def report(fit_plays, eval_sets: dict[str, list], *, with_ball: bool = True,
           vocabs: tuple[int, ...] = (128, 256, 512, 1024), fit_cap: int = 1_000_000,
           n_init: int = 1, seed: int = 0, codebooks: dict[int, Codebooks] | None = None,
           fit_distribution: dict | None = None) -> dict:
    """The GATE-D table: fit at every V, score on every eval set, compare to the reference.

    PASS `codebooks={V: Codebooks}` TO SCORE ARTIFACTS THAT ALREADY EXIST INSTEAD OF REFITTING, AND
    THAT IS THE MODE GATE D USES. Two reasons, and the first is the one that matters:

      * **OTHERWISE THE GATE CERTIFIES A DIFFERENT CODEBOOK THAN PHASE 2 SHIPS.** `build_v6.py
        codebook` fits from a STREAMED reservoir over ~329M deltas; a refit here would fit from
        `fit_codebook`'s own subsample of an in-memory array. Same seed, same exact max, DIFFERENT
        sample -- so different centroids and a different hash. The ADE would agree to well inside
        tolerance, so nothing would look wrong; the gate would simply not be measuring the artifact
        whose hash every one of the six cells pins. The module docstring calls provenance pinning
        "not optional" and this was the one place it was optional.
      * Refitting needs the whole TRAIN split in memory (`fit()` gathers ~329M x 2 float32 = 2.6 GB
        per call, once per V per channel) and a second full ~73 GB in-region read. `_stream_deltas`
        exists precisely because the train split does not fit; this path was the only caller that
        assumed it did.

    With `codebooks` supplied, `fit_plays` may be empty and the fit-set `distribution` block is
    taken from `fit_distribution` -- which phase 1 already computes from its stream -- rather than
    re-gathered. Everything else is unchanged: the eval sets are still extracted from raw NGS, so
    the measurement stays independent of the shard writer.

    `eval_sets` is `{"val": [...], "val_iid": [...]}`. BOTH are scored because the `v6` held-out
    set is ~2,990 plays from a two-week window, against `all_seasons_v2`'s 172,916 -- so the val
    figure could move for population reasons rather than codebook reasons, and `val_iid` (larger,
    train-era, iid) is what says whether it is stable.

    Per channel per V this emits ADE, FDE, residual percentiles and max, `reach_min`, anisotropy,
    `n_unreachable`, codewords used, perplexity, excursions at four ABSOLUTE thresholds with
    lengths and recovery fractions -- i.e. `delta_codebook.reconstruct`'s full metric set, because
    that is the set AGENT.md §4 (2026-09-05 pt 8) established as complete. It also emits log-log
    slopes vs V for ADE, FDE, p99.9 AND max SEPARATELY: they scale differently (mean ~V^-0.54,
    tail ~V^-1.08), and reporting only the ADE slope hid for two stages that the tail is governed
    by REACH rather than resolution.

    `decode_masked_token_frac` IS THE ONE GENUINELY NEW DIAGNOSTIC HERE, and it exists because
    the decode mask creates a train/generate asymmetry that nothing else would surface: the model
    is trained on tokens it will never be allowed to emit. Expected to be ~1e-6 (the measured
    super-human step rate); if it comes back at 1e-3 the mask is distorting the softmax and the
    bound needs revisiting.
    """
    D = dcb()
    # An empty `eval_sets` would otherwise fail with a KeyError deep inside the per-V loop, several
    # minutes of k-means later. It happens for a mundane reason: on a partial local cache the `val`
    # split (2025 wk 15-16) simply has no games, so the caller silently passes {}.
    if not eval_sets or not any(eval_sets.values()):
        raise ValueError(
            "report() needs at least one non-empty eval set. On a partial tracking cache the "
            "chronological `val` split (2025 wk 15-16) may contain no games -- pass an explicit "
            "in-sample set to exercise the code path, and label it as in-sample.")
    if not len(fit_plays) and codebooks is None:
        raise ValueError(
            "report() with no `codebooks` must refit, which needs a non-empty `fit_plays`. Pass "
            "`codebooks={V: Codebooks}` to score saved artifacts instead -- that is GATE D's mode.")
    res: dict = {"vocabs": list(vocabs), "with_ball": with_ball,
                 "reference": {"ade": REFERENCE_ADE, "fde": REFERENCE_FDE,
                               "slope": REFERENCE_SLOPE, "tolerance": GATE_TOLERANCE},
                 "fit_plays": len(fit_plays),
                 "eval_plays": {k: len(v) for k, v in eval_sets.items()},
                 "by_vocab": {}, "distribution": {}, "gate": {"pass": True, "flags": []}}

    if fit_distribution is not None:
        res["distribution"] = fit_distribution
    elif len(fit_plays):
        for kind, is_ball in (("player", False), ("ball", True)):
            if is_ball and not with_ball:
                continue
            d_g, _ = D.gather_deltas(fit_plays, ball=is_ball)
            d_r, _ = D.gather_deltas(fit_plays, ball=is_ball, raw=True)
            res["distribution"][kind] = {
                "guarded": D.mag_percentiles(np.linalg.norm(d_g.astype(np.float64), axis=1)),
                "raw": D.mag_percentiles(np.linalg.norm(d_r.astype(np.float64), axis=1)),
            }

    for v in vocabs:
        if codebooks is not None:
            if v not in codebooks:
                raise ValueError(f"no codebook supplied for V={v}; have {sorted(codebooks)}")
            cb = codebooks[v]
            if cb.vocab_size != v:
                raise ValueError(f"codebook for V={v} declares vocab_size={cb.vocab_size}")
        else:
            cb = fit(fit_plays, v, with_ball=with_ball, fit_cap=fit_cap, n_init=n_init, seed=seed)
        blk: dict = {"hash": cb.hash, "fit": cb.info, "refit": codebooks is None}
        for kind, is_ball in (("player", False), ("ball", True)):
            if is_ball and not with_ball:
                continue
            C = cb.player if kind == "player" else cb.ball
            masked = np.linalg.norm(C, axis=1) > PHYS_BOUND[kind]
            for name, plays in eval_sets.items():
                m = D.reconstruct(plays, C, ball=is_ball)
                blk.setdefault(kind, {})[name] = m
                # Fraction of held-out tokens whose codeword the decode mask forbids.
                tree = cKDTree(C)
                dd, _ = D.gather_deltas(plays, ball=is_ball)
                if dd.shape[0]:
                    _, k = tree.query(dd.astype(np.float64), workers=-1)
                    frac = float(masked[k].mean())
                else:
                    frac = float("nan")
                blk[kind][name]["decode_masked_token_frac"] = frac
                blk[kind][name]["decode_masked_codewords"] = int(masked.sum())
            ref = REFERENCE_ADE[kind].get(v)
            # `ade_play_mean` is `reconstruct`'s key, and it is the PLAY-mean reduction --
            # mean over frames, then agents, then plays -- matching `eval.metrics.point_ade`.
            # `ade_step_pooled` is also emitted and is a DIFFERENT number; the reference values
            # in REFERENCE_ADE are play-mean, so comparing against the pooled one would flag a
            # gate failure that is purely a reduction mismatch.
            got = blk[kind][next(iter(eval_sets))]["ade_play_mean"]
            if ref is not None and got is not None and abs(got - ref) / ref > GATE_TOLERANCE:
                res["gate"]["pass"] = False
                res["gate"]["flags"].append(
                    f"{kind} V={v}: ADE {got:.5f} vs reference {ref:.5f} "
                    f"({100 * (got - ref) / ref:+.1f}%, tolerance {100 * GATE_TOLERANCE:.0f}%)")
        res["by_vocab"][str(v)] = blk

    # Log-log slopes vs V, per channel, per metric -- separately, for the reason in the docstring.
    #
    # A SLOPE NEEDS AT LEAST TWO POINTS, AND WITHOUT THIS GUARD A SINGLE-V RUN REPORTED A BOGUS
    # GATE FAILURE. `np.polyfit` on one point at degree 1 is underdetermined: it returns a
    # least-squares answer rather than raising, so a `--vocabs 128` smoke produced player slope
    # -0.3238 / ball -0.2776 out of nothing and both tripped the 0.10 check. Measured on an 8-game
    # local build before the real launch. The gate must say "not checked", not "failed" -- a
    # guardrail that fails for a reason unrelated to the thing it guards trains the reader to
    # ignore it (AGENT.md 2026-09-10).
    if len(vocabs) < 2:
        res["gate"]["slopes_checked"] = False
        res["gate"]["notes"] = res["gate"].get("notes", []) + [
            f"slopes NOT checked: {len(vocabs)} vocab size(s), a log-log slope needs >=2"]
        return res
    res["gate"]["slopes_checked"] = True
    lv = np.log(np.array(vocabs, float))
    for kind in ("player", "ball"):
        if kind == "ball" and not with_ball:
            continue
        first = next(iter(eval_sets))
        sl = {}
        for metric in ("ade_play_mean", "fde_play_mean", "residual_p99.9", "max_step_residual"):
            ys = [res["by_vocab"][str(v)][kind][first].get(metric) for v in vocabs]
            if any(y is None or not np.isfinite(y) or y <= 0 for y in ys):
                continue
            sl[metric] = float(np.polyfit(lv, np.log(np.array(ys, float)), 1)[0])
        res.setdefault("slopes", {})[kind] = sl
        ref = REFERENCE_SLOPE[kind]
        if "ade_play_mean" in sl and abs(sl["ade_play_mean"] - ref) > 0.10:
            res["gate"]["pass"] = False
            res["gate"]["flags"].append(
                f"{kind} ADE slope {sl['ade_play_mean']:+.4f} vs reference {ref:+.4f} "
                f"(2-D VQ theory is -0.50; a flat or much steeper slope is the signature of a "
                f"REACH problem rather than a resolution one)")
    return res
