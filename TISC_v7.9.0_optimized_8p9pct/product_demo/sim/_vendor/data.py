# VENDORED from src/tisc_traj/worldmodel/data.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""Shard loading, length bucketing, and token-budget batching. AGENT.md §3 (2026-09-09) §G.

--------------------------------------------------------------------------------------------
BATCHES ARE SIZED IN TOKENS, NOT PLAYS, AND BUCKETED BY LENGTH
--------------------------------------------------------------------------------------------
`T` runs 1 to 120 with a mean of 49.8, so a fixed play count makes the token count -- and
therefore the gradient noise scale -- vary step to step. `effective_batch` is a TOKEN budget.

And padding every play to `T_MAX` would waste 58.5% of compute (mean 49.79 / 120). Length
bucketing takes utilisation above 90%, so it is a >2x throughput win independent of memory.

--------------------------------------------------------------------------------------------
BUDGET ON `sum(T)`, WHICH IS ONLY CORRECT WITH MEMORY-EFFICIENT ATTENTION
--------------------------------------------------------------------------------------------
With a materialised `T x T` attention matrix, constant TOKENS is not constant MEMORY: one play at
T=438 is 10,074 tokens but `23 * 438^2 = 4.4M` attention pairs, while twenty plays at T=50 are
23,000 tokens and only 1.15M pairs -- 3.8x less memory at 2.3x the tokens. So the correct invariant
would be `sum(T^2)`.

`v6` uses flash / SDPA memory-efficient attention, which never materialises that matrix and takes
attention memory from O(T^2) to O(T). That makes `sum(T)` the right budget again. IF THE KERNEL
EVER FALLS BACK to the math backend, switch `budget_metric` to "t2" -- the flag exists because the
failure mode is an OOM at the longest bucket, hours in, not at startup.

--------------------------------------------------------------------------------------------
RESUME IS A FIRST-CLASS REQUIREMENT, NOT AN AFTERTHOUGHT
--------------------------------------------------------------------------------------------
Spot preemption is the normal case (CLAUDE.md §4), so the sampler's position must be exactly
restorable. With bucketing that is more than an index: it is the epoch, the shuffle seed, and the
position within the shuffled batch list. `BucketSampler.state_dict`/`load_state_dict` carry all
three, and `train.py` puts them in the checkpoint. Reconstructing the order from a seed alone would
be correct only if the bucket contents never changed -- and they change if a shard is added.
"""

from __future__ import annotations

import collections
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import build as B
from . import vocab as V

# TORCH IS IMPORTED LAZILY, INSIDE `collate` AND `loader` ONLY. `PlayDataset` and `BucketSampler`
# are where the off-by-one bugs live -- shard offsets, ball-slot ordering, bucket boundaries,
# resume position -- and this project's convention is that heavy work runs on SkyPilot, so a laptop
# has no torch. Making the import lazy keeps every index computation testable without a GPU.


LABEL_ARRAYS = ("lab_target", "lab_carrier", "lab_tackle", "lab_yards", "lab_first", "lab_air")


@dataclass
class Play:
    """One decoded shard row. `T` is transitions; `pos` carries `T+1` frames."""
    tokens: np.ndarray      # [T, n_emit] int16
    pos: np.ndarray         # [T+1, n_emit, 2] float32
    step_ok: np.ndarray     # [T, n_emit] bool -- derived, see `PlayDataset.__getitem__`
    term: np.ndarray        # [T] int8
    mid: np.ndarray         # [T, N_MID] uint8
    mid_valid: np.ndarray   # [N_MID] uint8
    ctx: np.ndarray         # [N_CTX] float32
    # `n_slot`, NOT `n_emit`: 25 with the ball, 24 without. The model embeds EVENT and CONTEXT as
    # slots too, so the shard carries their ids. `pos`/`tokens` cover only the 23 EMITTING slots, so
    # these two arrays are LONGER than the agent axis of every metric -- which is exactly what made
    # `metrics._by_role` raise for the first caller that passed one un-sliced (2026-09-13). The
    # comment said `[n_emit]` until then.
    role_id: np.ndarray     # [n_slot] int8
    side_id: np.ndarray     # [n_slot] int8
    T: int
    meta: dict
    # THE PRE-SNAP PREFIX (v7, AGENT.md §3 2026-10-14; `prefix.py`): the last PREFIX_LEN frames
    # before the snap, present only on a prefix dataset. Model inputs, never targets.
    pre_tokens: np.ndarray | None = None    # [P, n_emit] int64, >= 0
    pre_ok: np.ndarray | None = None        # [P, n_emit] bool -- False = PAD (no valid step)
    pre_pos: np.ndarray | None = None       # [P, n_emit, 2] float32, frames snap-P .. snap-1
    # TRAINING-ONLY PLAY LABELS (wave v7.8, AGENT.md §3 2026-10-21; `labels.py`): {head: int or [12]},
    # present only on a labelled dataset (`lab_*.npy`). Targets for the auxiliary heads, never inputs.
    labels: dict | None = None


class PlayDataset:
    """Every play in one split, memory-mapped across shards.

    `np.load(mmap_mode="r")` rather than eager reads: the train split is ~284k plays and its
    `recon_xy` alone is ~2.6 GB, which would be paid per worker process. Memory-mapping makes the
    page cache shared and startup instant.
    """

    def __init__(self, root: Path, split: str, *, with_ball: bool = True):
        self.root, self.split, self.with_ball = Path(root), split, with_ball
        self.n_emit = 23 if with_ball else 22
        self.shards: list[dict] = []
        self.index: list[tuple[int, int]] = []          # (shard, row)
        for d in sorted((self.root / split).iterdir() if (self.root / split).is_dir() else []):
            if not (d / "shard.json").exists():
                continue
            meta = json.loads((d / "shard.json").read_text())
            if bool(meta["with_ball"]) != with_ball:
                raise ValueError(f"{d} has with_ball={meta['with_ball']}, expected {with_ball}")
            # A REAL MEMMAP PER ARRAY. `.npz` silently ignores `mmap_mode` and, being compressed,
            # inflates the whole member on every access (~31 ms/row = ~2.45 h/epoch at 284k rows);
            # and an `NpzFile` handle cannot cross a DataLoader worker boundary at all -- it fails
            # to pickle under `spawn` and corrupts via a shared fd under `fork`. A `memmap` does
            # both correctly. See `build.SHARD_ARRAYS`' comment for the measurements.
            a = {k: np.load(d / f"{k}.npy", mmap_mode="r")
                 for k in B.SHARD_ARRAYS + ("prefix_tokens", "prefix_xy") + LABEL_ARRAYS
                 if (d / f"{k}.npy").exists()}
            self.shards.append({"a": a, "path": d, "meta": meta,
                                "mid_valid": {int(sv): B.mid_valid_mask(int(sv))
                                              for sv in np.unique(np.asarray(a["season"]))}})
            self.index.extend((len(self.shards) - 1, r) for r in range(int(meta["n_plays"])))
        if not self.shards:
            raise FileNotFoundError(f"no shards under {self.root / split}")
        # A PREFIX DATASET IS ALL-OR-NOTHING: a split with prefixes on some shards only would hand
        # the model a prefix on some plays and none on others, silently.
        has = {"prefix_tokens" in sh["a"] for sh in self.shards}
        if len(has) != 1:
            raise ValueError(f"{self.root / split}: prefix arrays on some shards only")
        self.has_prefix = has.pop()
        hl = {"lab_target" in sh["a"] for sh in self.shards}
        if len(hl) != 1:
            raise ValueError(f"{self.root / split}: label arrays on some shards only")
        self.has_labels = hl.pop()
        # Built from the per-shard `T` arrays directly rather than by constructing every `Play`.
        self.T = np.concatenate([np.asarray(sh["a"]["T"]) for sh in self.shards]).astype(np.int32)
        self._play_type = np.concatenate(
            [np.asarray(sh["a"]["play_type"]) for sh in self.shards]).astype(np.int8)
        self._game_id = np.concatenate(
            [np.asarray(sh["a"]["game_id"]) for sh in self.shards]).astype(np.int64)

    def __len__(self) -> int:
        return len(self.index)

    @property
    def play_type(self) -> np.ndarray:
        """Per-row play type WITHOUT constructing a `Play`. `subset_indices` needs only this, and
        materialising 284k `Play` objects to read one int each is what made it minutes-slow."""
        return self._play_type

    @property
    def game_id(self) -> np.ndarray:
        """Per-row game id, without constructing a `Play` (`game_subset` needs only this)."""
        return self._game_id

    def __getitem__(self, i: int) -> Play:
        s, r = self.index[i]
        sh = self.shards[s]
        a = sh["a"]
        o0, o1 = int(a["offsets"][r]), int(a["offsets"][r + 1])
        f0, f1 = int(a["offsets_frame"][r]), int(a["offsets_frame"][r + 1])
        T = o1 - o0
        tp = np.asarray(a["tokens_player"][o0:o1])
        if self.with_ball:
            tb = np.asarray(a["tokens_ball"][o0:o1])[:, None]
            tokens = np.concatenate([tb, tp], axis=1)      # ball FIRST -- vocab.slot_layout
        else:
            tokens = tp
        season = int(a["season"][r])
        # `step_ok` IS DERIVED FROM THE TOKEN, NOT STORED. The build writes -1 for any step the
        # `dis`/`s` guards rejected, so the sentinel already carries the information and a separate
        # boolean array would be 23 bytes per step of pure redundancy -- and a second place for the
        # two to disagree.
        step_ok = tokens >= 0
        pre = {}
        if self.has_prefix:
            from .prefix import to_inputs
            t_, ok_, pos_ = to_inputs(np.asarray(a["prefix_tokens"][r]), np.asarray(a["prefix_xy"][r]),
                                      self.n_emit, self.with_ball,
                                      ball_xy=np.asarray(a["recon_xy"][f0, 0]) if self.with_ball else None)
            pre = {"pre_tokens": t_, "pre_ok": ok_, "pre_pos": pos_}
        if self.has_labels:
            pre["labels"] = {k[4:]: np.asarray(a[k][r]) for k in LABEL_ARRAYS}
        return Play(
            tokens=np.where(step_ok, tokens, 0).astype(np.int16),
            pos=np.asarray(a["recon_xy"][f0:f1]),
            step_ok=step_ok,
            term=np.asarray(a["term_code"][o0:o1]),
            mid=np.asarray(a["mid_labels"][o0:o1]),
            mid_valid=sh["mid_valid"][season],
            ctx=np.asarray(a["ctx"][r]),
            role_id=np.asarray(a["role_id"][r]),
            side_id=np.asarray(a["side_id"][r]),
            T=T,
            meta={"game_id": int(a["game_id"][r]), "play_id": int(a["play_id"][r]),
                  "season": season, "week": int(a["week"][r]),
                  "play_type": int(a["play_type"][r]),
                  "season_type": "REG" if int(a["season_type"][r]) == 0 else "POST"},
            **pre,
        )


class SubsetDataset:
    """A row subset of a `PlayDataset`, exposing everything the training loop and `subset_indices`
    read (`T`, `play_type`, `game_id`, `n_emit`, `with_ball`, `split`, `len`, indexing). Row i here
    is row `indices[i]` of the base. The data ablation (`v6.9.5`) wraps the train split in one."""

    def __init__(self, base, indices):
        self.base = base
        self.indices = np.asarray(indices, np.int64)
        if len(self.indices) == 0:
            raise ValueError("empty subset")
        self.T = base.T[self.indices]
        self._play_type = base.play_type[self.indices]
        self._game_id = base.game_id[self.indices]
        self.n_emit, self.with_ball, self.split = base.n_emit, base.with_ball, base.split

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def play_type(self) -> np.ndarray:
        return self._play_type

    @property
    def game_id(self) -> np.ndarray:
        return self._game_id

    def __getitem__(self, i: int) -> Play:
        return self.base[int(self.indices[i])]


def game_subset(ds, fraction: float, seed: int = 0) -> np.ndarray:
    """Sorted row indices of a seeded `fraction` of `ds`'s GAMES (rounded to whole games, at least
    one). By game rather than by play: plays of one game share teams, weather and game state, so a
    play-level half would keep near-duplicates of what it drops and understate the data cut."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction={fraction} must be in (0, 1]")
    games = np.unique(ds.game_id)
    k = max(1, int(round(fraction * len(games))))
    keep = np.random.default_rng(seed).choice(games, size=k, replace=False)
    return np.flatnonzero(np.isin(ds.game_id, keep))


def collate(plays: list[Play], *, n_emit: int, noise=None, epoch: int = 0) -> dict:
    """Pad to the batch's own max `T` -- never to `T_MAX`. -> the dict `model.forward` expects.

    `noise` (a `noise.Noiser`) IS PASSED BY THE TRAINING LOOP ONLY (AGENT.md §3 2026-10-02). With it
    the batch carries the noised INPUT stream separately from the targets: `tokens_in` is what the
    model reads as the previous token, `pos` the noised input positions, `tokens` the TARGETS, and
    `pos_emit` where each target leads (the emission block's position). Without it, `tokens_in` /
    `pos_emit` are absent and `model.assemble` falls back to `tokens` / `pos[:, 1:]` -- every eval
    path stays bit-identical.
    """
    import torch
    B_ = len(plays)
    T = max(p.T for p in plays)
    tok = np.zeros((B_, T, n_emit), np.int64)
    tok_in = np.zeros((B_, T, n_emit), np.int64) if noise is not None else None
    pos_emit = np.zeros((B_, T, n_emit, 2), np.float32) if noise is not None else None
    pos = np.zeros((B_, T + 1, n_emit, 2), np.float32)
    ok = np.zeros((B_, T, n_emit), bool)
    term = np.zeros((B_, T), np.int64)
    mid = np.zeros((B_, T, V.N_MID), np.float32)
    # THE SEMANTIC ARMS' TARGETS, DERIVED HERE FROM `mid_labels` -- no dataset rebuild (AGENT.md §3
    # 2026-09-30). `event[t]` is the collapsed step-t label (`vocab.collapse_mid`); `phase` is
    # [T+1] like `pos`, `phase[t]` = the phase in force at row t's input. Built for EVERY batch
    # (the base arms ignore them) so one collate serves all arms; padded entries are NONE /
    # PRE_RELEASE and masked by `row_mask`.
    event = np.zeros((B_, T), np.int64)
    phase = np.zeros((B_, T + 1), np.int64)
    row = np.zeros((B_, T), bool)
    if noise is not None:
        # One call per micro-batch: `Noiser.apply_batch` vectorises the per-timestep work across
        # plays (the `pull` mode's codeword search was +50% per step when done play by play).
        noised = noise.apply_batch([(p.tokens, p.step_ok, p.pos,
                                     noise.rng(epoch, p.meta["game_id"], p.meta["play_id"]))
                                    for p in plays])
    for b, p in enumerate(plays):
        t = p.T
        if noise is not None:
            nz = noised[b]
            p_tok, p_pos = nz["tokens"], nz["pos"]
            tok_in[b, :t] = nz["tokens_in"]
            pos_emit[b, :t] = nz["pos_emit"]
            pos_emit[b, t:] = nz["pos"][-1]
        else:
            p_tok, p_pos = p.tokens, p.pos
        tok[b, :t] = p_tok
        pos[b, :t + 1] = p_pos
        ok[b, :t] = p.step_ok
        term[b, :t] = p.term
        mid[b, :t] = p.mid
        # A label in a column INVALID for the season (`mid_valid` 0) is dropped before collapsing:
        # the loss masks that class out of the softmax, so keeping it as a target would be an
        # infinite CE. Measured 0 such steps in train (2017 play_action); this is the guard.
        ev, ph = V.collapse_mid(p.mid * (np.asarray(p.mid_valid) > 0))
        event[b, :t] = ev
        phase[b, :t + 1] = ph
        phase[b, t + 1:] = ph[-1]
        row[b, :t] = True
        # Padded frames repeat the play's LAST real position rather than sitting at (0, 0). The
        # position encoder is evaluated on every frame regardless of the mask, and (0, 0) is the
        # back corner of an end zone -- a real, meaningful place -- so a zero would feed a live
        # signal into padded rows. Repeating the last frame is inert.
        if t + 1 <= T:
            pos[b, t + 1:] = p_pos[-1]
    out = {
        "tokens": torch.from_numpy(tok),
        "pos": torch.from_numpy(pos),
        "step_ok": torch.from_numpy(ok),
        "term": torch.from_numpy(term),
        "mid": torch.from_numpy(mid),
        "mid_valid": torch.from_numpy(np.stack([p.mid_valid for p in plays]).astype(np.float32)),
        "event": torch.from_numpy(event),
        "phase": torch.from_numpy(phase),
        "event_valid": torch.from_numpy(np.stack([V.event_valid_mask(int(p.meta["season"]))
                                                  for p in plays])),
        "ctx": torch.from_numpy(np.stack([p.ctx for p in plays]).astype(np.float32)),
        "role_id": torch.from_numpy(np.stack([p.role_id for p in plays]).astype(np.int64)),
        "side_id": torch.from_numpy(np.stack([p.side_id for p in plays]).astype(np.int64)),
        "row_mask": torch.from_numpy(row),
        "T": torch.tensor([p.T for p in plays]),
        "meta": [p.meta for p in plays],
    }
    if noise is not None:
        out["tokens_in"] = torch.from_numpy(tok_in)
        out["pos_emit"] = torch.from_numpy(pos_emit)
    if plays[0].pre_tokens is not None:
        if any(p.pre_tokens is None for p in plays):
            raise ValueError("a batch mixes plays with and without a pre-snap prefix")
        out["pre_tokens"] = torch.from_numpy(np.stack([p.pre_tokens for p in plays]).astype(np.int64))
        out["pre_ok"] = torch.from_numpy(np.stack([p.pre_ok for p in plays]))
        out["pre_pos"] = torch.from_numpy(np.stack([p.pre_pos for p in plays]).astype(np.float32))
    if plays[0].labels is not None:
        if any(p.labels is None for p in plays):
            raise ValueError("a batch mixes plays with and without labels")
        for k in plays[0].labels:
            v = np.stack([np.asarray(p.labels[k]) for p in plays])
            out[f"lab_{k}"] = torch.from_numpy(v.astype(np.float32 if k == "tackle" else np.int64))
    return out


class BucketSampler:
    """Length-bucketed, token-budgeted batches, with exactly restorable state.

    Plays are sorted by `T` into buckets; a batch is drawn from ONE bucket until the budget is hit,
    so padding within a batch is bounded by the bucket's width rather than by `T_MAX`. Batch ORDER
    is shuffled globally, so a step still sees a random length -- only the plays WITHIN a step are
    length-similar.
    """

    def __init__(self, T: np.ndarray, *, token_budget: int, n_emit: int, n_bucket: int = 8,
                 shuffle: bool = True, seed: int = 0, drop_last: bool = False,
                 budget_metric: str = "t"):
        self.T, self.n_emit, self.shuffle, self.seed = T, n_emit, shuffle, seed
        self.token_budget, self.drop_last, self.budget_metric = token_budget, drop_last, budget_metric
        order = np.argsort(T, kind="stable")
        self.buckets = [b for b in np.array_split(order, n_bucket) if b.size]
        self.epoch = 0
        self.pos = 0
        self._batches: list[list[int]] | None = None

    def _cost(self, t: int) -> int:
        return int(t) * self.n_emit if self.budget_metric == "t" else int(t) * int(t) * self.n_emit

    def _build(self) -> list[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        out: list[list[int]] = []
        for bk in self.buckets:
            idx = bk.copy()
            if self.shuffle:
                rng.shuffle(idx)
            cur: list[int] = []
            cost = 0
            for i in idx:
                c = self._cost(self.T[i])
                if cur and cost + c > self.token_budget:
                    out.append(cur)
                    cur, cost = [], 0
                cur.append(int(i))
                cost += c
            if cur and not (self.drop_last and cost < self.token_budget // 2):
                out.append(cur)
        if self.shuffle:
            rng.shuffle(out)
        return out

    def batches(self) -> list[list[int]]:
        if self._batches is None:
            self._batches = self._build()
        return self._batches

    def __iter__(self):
        bs = self.batches()
        while self.pos < len(bs):
            yield bs[self.pos]
            self.pos += 1
        self.epoch += 1
        self.pos = 0
        self._batches = None

    def __len__(self) -> int:
        return len(self.batches())

    def state_dict(self) -> dict:
        """Epoch AND position AND seed. All three, for the reason in the module docstring.

        `pos + 1`, NOT `pos`. `__iter__` increments AFTER the `yield` returns, so while the training
        loop is processing batch `j` the sampler still reads `pos == j`. Recording `pos` would
        re-serve batch `j` on resume -- one micro-batch retrained per preemption, and every
        accumulation-group boundary for the rest of the epoch shifted by one.

        CAVEAT NOT YET FIXED: under a `DataLoader` with `num_workers > 0` the prefetcher pulls
        `prefetch_factor * num_workers` indices ahead of the training loop, so `pos` runs ahead by
        that many batches and a resume would SKIP them. The training loop currently indexes the
        dataset directly (no DataLoader), so this is latent -- but `loader()` must not be wired in
        until the sampler tracks consumed-vs-issued separately.
        """
        return {"epoch": self.epoch, "pos": self.pos + 1, "seed": self.seed}

    def load_state_dict(self, s: dict) -> None:
        self.epoch, self.pos, self.seed = int(s["epoch"]), int(s["pos"]), int(s["seed"])
        self._batches = None


def loader(ds: PlayDataset, sampler: BucketSampler, num_workers: int = 4):
    from torch.utils.data import DataLoader
    return DataLoader(
        ds, batch_sampler=_SamplerAdapter(sampler), num_workers=num_workers,
        collate_fn=lambda ps: collate(ps, n_emit=ds.n_emit),
        pin_memory=True, persistent_workers=num_workers > 0)


class _SamplerAdapter:
    """`DataLoader` wants a fresh iterator per epoch; `BucketSampler` owns its own position."""

    def __init__(self, s: BucketSampler):
        self.s = s

    def __iter__(self):
        return iter(self.s)

    def __len__(self) -> int:
        return len(self.s) - self.s.pos


def split_stats(root: Path, split: str) -> dict:
    """Play/step/token counts and the `T` distribution, from `summary.json` where possible."""
    sm = Path(root) / "summary.json"
    out: dict = {}
    if sm.exists():
        d = json.loads(sm.read_text())
        out = {"plays": d["plays_by_split"].get(split), "steps": d["steps_by_split"].get(split),
               "motion_tokens": d["motion_tokens_by_split"].get(split),
               "codebook_hash": d["codebook"]["hash"], "with_ball": d["with_ball"]}
    ds = PlayDataset(root, split, with_ball=out.get("with_ball", True))
    T = ds.T
    out |= {"T_mean": float(T.mean()), "T_median": float(np.median(T)),
            "T_p90": float(np.percentile(T, 90)), "T_max": int(T.max()), "n_rows": len(T)}
    return out


def subset_indices(ds: PlayDataset, n: int, seed: int = 0) -> list[int]:
    """A fixed subset for the cheap per-500-step rollout metric, STRATIFIED BY play_type x T-quartile.

    Not a random `n`. The val split is only ~2,990 plays, so a random 500 will drift in pass/rush
    mix and in length -- and AGENT.md §4 (2026-08-18 pt 10) is the cautionary case for what a
    shifted subpopulation does to a metric (the plays reaching frame 80 are 75.4% pass against a
    53.9% universe share).

    READS `ds.play_type` RATHER THAN CONSTRUCTING EVERY `Play`. The original materialised all ~284k
    rows to read one int each, inside the validation block, on every val pass.

    AND THE TRUNCATION IS PROPORTIONAL, NOT A TAIL CHOP. `sorted(out)[:n]` on an accumulation built
    in stratum order discards the LAST strata entirely -- highest `play_type` (twopt) x highest
    `T` quartile -- which defeats the stratification at exactly the long-play end it exists for.
    """
    T = ds.T
    q = np.searchsorted(np.percentile(T, [25, 50, 75]), T, side="right")
    pt = ds.play_type
    strata: dict = collections.defaultdict(list)
    for i in range(len(ds)):
        strata[(int(pt[i]), int(q[i]))].append(i)
    rng = np.random.default_rng(seed)
    total, keys = len(ds), sorted(strata)
    quota = {k: max(1, int(round(n * len(strata[k]) / total))) for k in keys}
    # Scale the quotas down to fit `n` instead of chopping the tail.
    over = sum(quota.values())
    if over > n:
        for k in keys:
            quota[k] = max(1, int(quota[k] * n / over))
    out: list[int] = []
    for k in keys:
        out.extend(int(x) for x in rng.choice(strata[k], size=min(quota[k], len(strata[k])),
                                              replace=False))
    return sorted(out)
