# VENDORED from src/tisc_traj/worldmodel/model.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""The `v6` trunk: factorized space/time decoder over the slot grid.

AGENT.md §3 (2026-09-09) §D. `masks.py` holds the grid layout and the ordering masks and is the
prerequisite for reading this.

--------------------------------------------------------------------------------------------
SHAPES
--------------------------------------------------------------------------------------------
    grid       [B, T, N, D]      N = 25 (ball + 22 players + EVENT + CONTEXT); 24 without ball;
                                 +1 PHASE (at index n_emit) in the semantic arms
    emission   [B, T, N, D]      the CURRENT step's tokens, key/value only, masked per arm
    time attn  (B*N, T, D)       causal over rows, RoPE
    space attn (B*T, N, D)       N queries, 2N keys (grid ++ emission), no RoPE

--------------------------------------------------------------------------------------------
ROPE IS APPLIED IN THE TIME BLOCKS ONLY, AND OMITTING IT IN SPACE IS EXACT, NOT AN APPROXIMATION
--------------------------------------------------------------------------------------------
Every token in a space block shares the same row `r`, so RoPE would apply an IDENTICAL rotation
to every query and key -- and an identical rotation cancels exactly in the dot product:

    (R q) . (R k) = q^T R^T R k = q^T k        because R is orthogonal

So "RoPE on the time axis only" and "RoPE everywhere, keyed by row" are the same function, and
omitting it in space blocks is free. That is also why there is no risk of injecting a spurious
agent-axis geometry: the agent index never enters a rotation.

BASE 500, NOT 10,000, AND THIS IS REASONED RATHER THAN MEASURED. The default spreads wavelengths
from 2*pi to ~62,832 positions -- tuned for thousand-token contexts. On a T <= 120 axis the
low-frequency dimensions are near-constant across the whole range and contribute only a bias.
Base 500 puts the spectrum at 2*pi ... ~3,142, i.e. the longest wavelength ~26x the sequence.

--------------------------------------------------------------------------------------------
THE EMISSION KEYS ARE RAW EMBEDDINGS, SO THEY GET THEIR OWN PRE-NORM
--------------------------------------------------------------------------------------------
Grid keys at block L are deep hidden states; emission keys are embeddings of a token plus an
identity plus a position. Feeding both through one `W_K` without matching their scale would make
the emission block either inaudible or overwhelming, depending on init.

Under pre-norm the grid's keys already come from `norm(x)`, so giving the emission features their
OWN `RMSNorm` before the SAME `W_K`/`W_V` is not a special case -- it is the same treatment the
grid gets. Costs `D` parameters per space block (2,560 total at D=320) and no new projection.

--------------------------------------------------------------------------------------------
ONE TOKEN TABLE, THREE ID RANGES
--------------------------------------------------------------------------------------------
    [0, V)        player displacement codewords
    [V, 2V)       ball displacement codewords
    2V            BOS -- row 0 has no previous token
    2V + 1        PAD / guarded -- a step the `dis`/`s` guards rejected, or a padded row

A single table rather than two, because the lookup then has no per-slot branch; the OUTPUT heads
are still separate (a player head over V and a ball head over V), which they must be since the
two codebooks are different fits.

PAD IS A REAL EMBEDDING RATHER THAN A ZERO, and that matters for guarded steps specifically. A
step the guards rejected has no valid token, but the play continues and the NEXT row must still be
conditioned on something. Embedding "this step was unmeasurable" is honest; feeding a zero vector
would be indistinguishable from a codeword that happens to embed near zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import masks as MK
from . import vocab as V


@dataclass
class Config:
    """Every shape and switch. Sizes are AGENT.md §3 (2026-09-09) §G; nothing here is tuned."""
    vocab: int = 1024
    d_model: int = 320
    n_head: int = 5              # head_dim 64 -- what flash kernels are tuned for
    d_ff: int = 864              # SwiGLU at ~(8/3)d, parameter-matched to GELU-at-4d
    n_block: int = 16            # 8 time + 8 space, TIME FIRST
    dropout: float = 0.0         # attention-probability dropout (inside SDPA)
    # RESIDUAL DROPOUT on each sub-layer's output before its residual add (the GPT-2 placement;
    # `v6.7.0`, AGENT.md §3 2026-10-08). 0 = nn.Identity, so every earlier config is unchanged.
    resid_dropout: float = 0.0
    rope_base: float = 500.0
    with_ball: bool = True
    ordering: str = "independent"
    use_context: bool = True
    pos_hidden: int = 320        # PosMLP / CtxMLP hidden width; TWO hidden layers
    tie_pattern: str = "alternate_time_first"
    # None = the base arms (v6.0.x / v6.1.x), byte-identical behaviour and checkpoint shapes.
    # "A1" | "A2" | "A3" = the semantic-generation arms, AGENT.md §3 2026-09-30.
    semantic: str | None = None
    # MULTI-HORIZON AUXILIARY HEADS (AGENT.md §3 2026-10-06): {"horizons": [5, 10, 20],
    # "codebook": <npz with H5/H10/... [V_H, 2] arrays; repo-relative or absolute>}. None = off.
    mh: dict | None = None
    # THE v6.9 ABLATIONS (AGENT.md §3 2026-10-12). Every default reproduces the shipped arms
    # byte-for-byte (same masks, same inputs, same parameters).
    #   interaction       "full" | "none": "none" = no agent-agent attention (`masks.grid_mask`);
    #                     "ball_out" / "ball_no_scene" = the BALL-VISIBILITY arms (`v7.6.x` / `v7.7.x`,
    #                     AGENT.md §3 2026-10-21): no slot but the ball / no decision slot reads it
    #   time_window       None | w: each TIME block sees rows r-w+1..r; memory = n_time*(w-1)+1
    #   player_roles      False: every player slot gets ONE role embedding (side kept)
    #   prev_token_input  False: the grid's previous-token input is BOS at every row, so an agent
    #                     reads positions only and must infer velocity across rows
    interaction: str = "full"
    time_window: int | None = None
    player_roles: bool = True
    prev_token_input: bool = True
    # THE PRE-SNAP PREFIX (v7, AGENT.md §3 2026-10-14): P teacher-forced rows BEFORE the snap
    # (`batch["pre_tokens" / "pre_ok" / "pre_pos"]`), read as history and NEVER scored -- every
    # output is sliced back to the post-snap rows, so losses and metrics are unchanged. 0 = off.
    prefix_len: int = 0
    # THE BALLFIX MODELS (AGENT.md §3 2026-10-16): the ball's DECODE bound (yd/frame) at sampling.
    # None = `codebook.PHYS_BOUND["ball"]` (2.93), every model before v6.11.0. Raised for models
    # trained on `dataset_ballfix*`, whose ball targets include the catch-up jumps above 2.93.
    ball_decode_bound: float | None = None
    # BALL-PLAYER RELATION INPUTS (`v7.2.0`, AGENT.md §3 2026-10-19 (later); definition in
    # `relations.py`): the ball slot's grid input gets an encoding of its offset / distance /
    # relative movement to all 22 players (each side sorted nearest first), and every player slot
    # an encoding of its own relation to the ball. Zero-init encoders: an exact no-op at init.
    relation_inputs: bool = False
    # PER-AGENT GEOMETRY INPUTS (`v7.3.0`, AGENT.md §3 2026-10-20 (wave plan); definition in
    # `geometry.py`): every emitting slot's grid input gets an encoding of its distance to the line
    # to gain, the attacked end zone and each sideline, plus its velocity and acceleration. Needs
    # the frame before last (`pos_prev2`) in `step`. Zero-init encoder: an exact no-op at init.
    geometry_inputs: bool = False
    # PAIRWISE ATTENTION BIAS (`v7.4.0`, AGENT.md §3 2026-10-20 (wave plan); features in
    # `relations.pair_features_np`): in every SPACE block a small net per block maps each agent pair's
    # offset / distance / relative movement to one additive score per head. Agent-to-agent grid pairs
    # only; PHASE / EVENT / CONTEXT and the emission keys get zero bias. Zero-init: an exact no-op.
    pair_bias: bool = False
    # TRAINING-ONLY LABEL HEADS (wave v7.8, AGENT.md §3 2026-10-21; `heads.AuxHeads`, `labels.py`):
    # who is targeted / carries / tackles, yards, first down, air yards -- read off the final hidden
    # state at every row; generation never calls them.
    aux_labels: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def n_slot(self) -> int:
        return int(V.slot_layout(self.with_ball, self.semantic)["n_slot"])

    @property
    def n_emit(self) -> int:
        return int(V.slot_layout(self.with_ball)["n_emit"])


TIME, SPACE = "time", "space"


def build_pattern(n_block: int, pattern: str = "alternate_time_first") -> list[str]:
    """-> one axis name per block.

    TIME FIRST, which differs from `spacetime_block.build_pattern`'s space-first `alternate`. A
    token's first act should be to integrate its own history, then share across agents. The two
    orders are untested against each other and that is on AGENT.md §3's noted-for-later list.
    """
    if pattern == "alternate_time_first":
        return [TIME if i % 2 == 0 else SPACE for i in range(n_block)]
    if pattern == "alternate_space_first":
        return [SPACE if i % 2 == 0 else TIME for i in range(n_block)]
    if pattern in (TIME, SPACE):
        return [pattern] * n_block
    raise ValueError(f"unknown pattern {pattern!r}")


# ============================================================================ primitives

class RMSNorm(nn.Module):
    """Scale-only, no bias, no mean subtraction. LLaMA-style."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # float32 for the reduction: bf16 accumulation over 320 terms loses real precision, and
        # every block reads through this.
        dt = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x32 * self.weight.float()).to(dt)


class SwiGLU(nn.Module):
    """`W_down(silu(W_gate x) * W_up x)`. Three matrices, so `d_ff ~ (8/3)d` matches GELU-at-4d."""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate = nn.Linear(d, d_ff, bias=False)
        self.up = nn.Linear(d, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class RoPE(nn.Module):
    """Rotary position embedding over the ROW axis. Cached per (T, device, dtype)."""

    def __init__(self, head_dim: int, base: float = 500.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"head_dim {head_dim} must be even for RoPE")
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._cache: tuple | None = None

    def _cos_sin(self, T: int, device, dtype):
        key = (T, device, dtype)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1], self._cache[2]
        t = torch.arange(T, device=device, dtype=torch.float32)
        f = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
        cos, sin = f.cos().to(dtype), f.sin().to(dtype)
        self._cache = (key, cos, sin)
        return cos, sin

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """x: [..., T, head_dim]. `offset` shifts the row index, for KV-cached generation."""
        T = x.shape[-2]
        cos, sin = self._cos_sin(T + offset, x.device, x.dtype)
        cos, sin = cos[offset:offset + T], sin[offset:offset + T]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out


class Attention(nn.Module):
    """Multi-head attention with QK-norm, optional RoPE, and optional separate key source.

    QK-NORM IS THE CHEAPEST INSURANCE AVAILABLE HERE. `v2.2.0` diverged at high LR TWELVE HOURS
    into a run (AGENT.md §4, 2026-08-04), and the standard mechanism is an attention-logit blowup
    that RMSNorm on Q and K structurally prevents. Costs `2 * head_dim` per block.

    `kv_extra` IS THE EMISSION BLOCK. When present the keys and values are
    `[grid ++ kv_extra]`, so a space block has N queries and 2N keys. It is normed by its own
    `RMSNorm` before the SHARED `W_K`/`W_V` -- see the module docstring.
    """

    def __init__(self, cfg: Config, *, rope: RoPE | None, has_kv_extra: bool,
                 window: int | None = None):
        super().__init__()
        d, h = cfg.d_model, cfg.n_head
        # KV-cache window for a TIME block (`Config.time_window`); `forward`'s banded mask is the
        # teacher-forced twin and T21 asserts the two agree.
        self.window = window
        self.h, self.dh = h, cfg.head_dim
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim)
        self.k_norm = RMSNorm(cfg.head_dim)
        self.rope = rope
        self.extra_norm = RMSNorm(d) if has_kv_extra else None
        self.dropout = cfg.dropout

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)      # [B, h, L, dh]

    def forward(self, x: torch.Tensor, *, attn_mask: torch.Tensor | None,
                kv_extra: torch.Tensor | None = None,
                rope_offset: int = 0,
                cache: dict | None = None,
                attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """`cache` is the TIME-axis KV cache and is used only during generation.

        THE CURRENT ROW'S K/V ARE **NOT** COMMITTED HERE, and that is the load-bearing detail.
        Within one timestep the emission block grows group by group, and a space block feeds the
        next time block -- so row `r`'s hidden state (and therefore its K/V) is DIFFERENT on each
        group pass and is only final after the last group. Committing here would cache the state
        computed with a PARTIAL emission block and then reuse it for every later row, which is a
        silent corruption that grows with depth.

        So: rows `< r` come from the cache and are reused; row `r` is recomputed on every group
        pass; `rollout.commit_row` writes it once the row is complete. That is exactly the
        `G` passes/step the design prices, with no redundant work on the history.
        """
        if attn_mask is not None and attn_mask.dim() >= 2:
            n_keys = x.shape[1] + (0 if kv_extra is None else kv_extra.shape[1])
            if attn_mask.shape[-1] != n_keys:
                raise AssertionError(
                    f"attn_mask has {attn_mask.shape[-1]} key columns but this block has "
                    f"{n_keys} keys (queries {x.shape[1]}, kv_extra "
                    f"{0 if kv_extra is None else kv_extra.shape[1]}). Masking a key column to "
                    f"False is not the same as removing it: a mask built for the emission block "
                    f"cannot be reused where `kv_extra` is None.")
        q = self._split(self.q(x))
        src = x if kv_extra is None else torch.cat([x, self.extra_norm(kv_extra)], dim=1)
        k = self._split(self.k(src))
        v = self._split(self.v(src))
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            # Only reached in TIME blocks, where the sequence axis IS the row axis. `kv_extra` is
            # never used there, so q and k share a length and the rotation is well defined.
            q, k = self.rope(q, rope_offset), self.rope(k, rope_offset)
        if cache is not None:
            n = cache["len"]
            lo = 0 if self.window is None else max(0, n - (self.window - 1))
            if n > lo:
                k = torch.cat([cache["k"][:, :, lo:n], k], dim=2)
                v = torch.cat([cache["v"][:, :, lo:n], v], dim=2)
            cache["pending"] = (k[:, :, -1:], v[:, :, -1:])
        if attn_bias is not None:
            # ADDITIVE SCORE BIAS (`Config.pair_bias`) [M, h, L, n_keys]; a bool mask becomes -inf
            # where it is False, so the bias never re-opens a masked key.
            ab = attn_bias.to(q.dtype)
            attn_mask = ab if attn_mask is None else ab.masked_fill(~attn_mask, float("-inf"))
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        B, _, L, _ = o.shape
        return self.o(o.transpose(1, 2).reshape(B, L, self.h * self.dh))


class Block(nn.Module):
    """Pre-norm attention + pre-norm SwiGLU, one axis."""

    def __init__(self, cfg: Config, axis: str, rope: RoPE | None):
        super().__init__()
        self.axis = axis
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg, rope=rope if axis == TIME else None,
                              has_kv_extra=(axis == SPACE),
                              window=cfg.time_window if axis == TIME else None)
        self.n2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.resid_dropout) if cfg.resid_dropout else nn.Identity()

    def forward(self, x, *, attn_mask, kv_extra=None, rope_offset=0, cache=None, attn_bias=None):
        x = x + self.drop(self.attn(self.n1(x), attn_mask=attn_mask, kv_extra=kv_extra,
                                    rope_offset=rope_offset, cache=cache, attn_bias=attn_bias))
        return x + self.drop(self.ff(self.n2(x)))


class ScalarMLP(nn.Module):
    """Two hidden layers, GELU, ZERO-INIT output. The position and context encoders.

    DEPTH OVER WIDTH, BECAUSE THE INPUT IS LOW-DIMENSIONAL. A one-hidden-layer ReLU net with H
    units cuts the plane into O(H^2) regions; two hidden layers give O(H^4)-ish (Montufar 2014,
    where the bound scales as (H/d_in)^(d_in(L-1)) and d_in = 2 is the best case for depth). So
    two hidden layers at H=320 partitions the field far more finely than one at H=640, at equal
    parameters.

    FOURIER FEATURES WERE CONSIDERED AND REJECTED. Spectral bias bites when the target has MANY
    oscillations across the domain; the functions needed here are a HANDFUL OF SHARP THRESHOLDS IN
    LINEAR COORDINATES (`y < 1`, `x > 110`, `min(y, 53.3-y)` = two ReLUs), which a piecewise-linear
    MLP represents natively. And Fourier features ALIAS OFF-FIELD, where 297,861 positions live
    across 300,639 plays (legitimate pursuit reaches ~7 yd out).

    ZERO-INIT OUTPUT so the channel starts as an exact no-op and cannot destabilise the token
    embeddings; gradient still flows, since d(loss)/dW is nonzero at W = 0 whenever the input
    activation is.
    """

    def __init__(self, n_in: int, hidden: int, d_out: int):
        super().__init__()
        self.l1 = nn.Linear(n_in, hidden, bias=False)
        self.l2 = nn.Linear(hidden, hidden, bias=False)
        self.l3 = nn.Linear(hidden, d_out, bias=False)
        nn.init.zeros_(self.l3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l3(F.gelu(self.l2(F.gelu(self.l1(x)))))


def normalise_positions(xy: torch.Tensor) -> torch.Tensor:
    """[..., 2] field yards -> [..., 3] (x_hat, y_hat, d_side).

    GEOMETRIC FIELD CONSTANTS, NOT AN EMPIRICAL MEAN/STD. 60 and 26.65 are properties of a
    football field, derived from `build_v2.FIELD_X`/`FIELD_Y` -- nothing to fit, nothing to store
    in a config, nothing to drift when the season mix changes. `configs/traj_v2/base.yaml`'s
    `data_std: [30.0, 13.25]` is a measured statistic that someone has to keep in sync; a field
    dimension is not.

    `d_side` is the sideline FOLD, and it is the one genuine non-linearity: every other useful
    boundary quantity (`y`, `53.3-y`, `x-10`, `110-x`) is LINEAR and already spanned by the first
    layer. It also goes NEGATIVE off-field, which disambiguates the 297,861 off-field positions
    that legitimate out-of-bounds pursuit produces.
    """
    x, y = xy[..., 0], xy[..., 1]
    return torch.stack([
        (x - V.FIELD_CX) / V.FIELD_CX,
        (y - V.FIELD_CY) / V.FIELD_CY,
        torch.minimum(y, V.FIELD_Y - y) / V.FIELD_CY,
    ], dim=-1)


def relation_features(pos: torch.Tensor, prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch twin of `relations.features_np` (the reference; self-test T26 compares them).
    pos, prev [..., 23, 2] -> (ball [..., 110], player [..., 22, 5])."""
    from . import relations as RL
    ball, off, dfn = RL.layout()
    S = RL.REL_SCALE
    b = pos[..., ball, :]
    vb = b - prev[..., ball, :]
    parts = []
    for side in (off, dfn):
        p = pos[..., side, :]
        v = p - prev[..., side, :]
        dxy = p - b.unsqueeze(-2)
        dist = torch.linalg.norm(dxy, dim=-1, keepdim=True)
        f = torch.cat([dxy / S, dist / S, v - vb.unsqueeze(-2)], dim=-1)
        order = torch.argsort(dist[..., 0], dim=-1, stable=True)
        parts.append(torch.gather(f, -2, order.unsqueeze(-1).expand_as(f)))
    fb = torch.cat(parts, dim=-2).flatten(-2)
    pl = off + dfn
    p = pos[..., pl, :]
    v = p - prev[..., pl, :]
    dxy = b.unsqueeze(-2) - p
    dist = torch.linalg.norm(dxy, dim=-1, keepdim=True)
    fp = torch.cat([dxy / S, dist / S, vb.unsqueeze(-2) - v], dim=-1)
    return fb, fp


def pair_features(pos: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """Torch twin of `relations.pair_features_np` (the reference; self-test T28 compares them).
    pos, prev [..., E, 2] -> [..., E (query i), E (key j), 5]."""
    from . import relations as RL
    S = RL.REL_SCALE
    v = pos - prev
    dxy = pos.unsqueeze(-3) - pos.unsqueeze(-2)                  # [..., i, j, 2] = p_j - p_i
    dist = torch.linalg.norm(dxy, dim=-1, keepdim=True)
    return torch.cat([dxy / S, dist / S, v.unsqueeze(-3) - v.unsqueeze(-2)], dim=-1)


def geometry_features(pos: torch.Tensor, prev: torch.Tensor, prev2: torch.Tensor,
                      ctx: torch.Tensor) -> torch.Tensor:
    """Torch twin of `geometry.features_np` (the reference; self-test T27 compares them).
    pos, prev, prev2 [..., E, 2]; ctx [..., N_CTX] raw -> [..., E, 8]."""
    from . import geometry as GE
    los, ytg, gtg = ctx[..., GE.I_LOS], ctx[..., GE.I_YTG], ctx[..., GE.I_GTG]
    ltg = torch.clamp(los + ytg, max=V.GOAL_LINE_ATTACK)
    ltg = torch.where(gtg > 0.5, torch.full_like(ltg, V.GOAL_LINE_ATTACK), ltg).unsqueeze(-1)
    x, y = pos[..., 0], pos[..., 1]
    S = GE.GEO_SCALE
    f = torch.stack([(x - ltg) / S, (V.GOAL_LINE_ATTACK - x) / S, y / S, (V.FIELD_Y - y) / S], dim=-1)
    return torch.cat([f, pos - prev, GE.ACC_SCALE * (pos - 2 * prev + prev2)], dim=-1)


# Context normalisation: fixed divisors chosen from the quantity's own natural range, for the
# same reason as the field constants -- a rule, not a fitted statistic.
CTX_SCALE = np.array([4.0,        # down 1-4
                      10.0,       # yards_to_go, typical
                      120.0,      # abs_yardline -> [0, 1]
                      1.0,        # is_goal_to_go
                      4.0,        # quarter
                      1800.0,     # secs_left_in_half -> [0, 1]
                      14.0],      # score_diff, ~2 touchdowns
                     np.float32)
CTX_CENTRE = np.array([2.5, 0.0, 60.0, 0.0, 2.5, 900.0, 0.0], np.float32)


# ============================================================================ the model

class WorldModel(nn.Module):
    """The `v6` decoder. `forward` is teacher-forced; `rollout.py` drives generation."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, Vs = cfg.d_model, cfg.vocab
        L = V.slot_layout(cfg.with_ball, cfg.semantic)
        self.slot = L
        self.n_slot, self.n_emit = int(L["n_slot"]), int(L["n_emit"])
        self.ball_slot = L["ball"]
        self.phase_slot = L["phase"]                 # None in the base arms
        self.event_slot, self.context_slot = int(L["event"]), int(L["context"])
        # A1/A2 FEED (phase[r], event[r-1]) INTO PHASE'S GRID ROW; A3 (the control) feeds nothing,
        # so its PHASE input is role + side only. All three build the same EMISSION key
        # (event[r], phase[r+1]) -- visible to EVENT in all three, to the agents in A1 only.
        self.phase_feeds = cfg.semantic in ("A1", "A2")
        # The register control ("R") builds NO emission content: its slot is an empty scratchpad.
        self.phase_emits = cfg.semantic in V.SEMANTIC_ARMS

        # One table, three id ranges -- see the module docstring.
        self.BOS = 2 * Vs
        self.PAD = 2 * Vs + 1
        self.tok = nn.Embedding(2 * Vs + 2, d)
        self.role = nn.Embedding(V.n_role(cfg.semantic), d)
        self.side = nn.Embedding(V.N_SIDE, d)
        # PHASE-SLOT TABLES. Two lookups SUMMED, not a joint (phase x event) table: a sum is
        # concat(one-hots) -> one linear map, and most of the 8 x 15 pairs never occur, so a joint
        # table would carry untrained rows (AGENT.md §3 2026-09-30 "Why sum").
        self.phase_emb = nn.Embedding(V.N_PHASE, d) if cfg.semantic else None
        self.event_emb = nn.Embedding(V.N_EVENT, d) if cfg.semantic else None
        self.pos_mlp = ScalarMLP(3, cfg.pos_hidden, d)
        self.ctx_mlp = ScalarMLP(V.N_CTX, cfg.pos_hidden, d) if cfg.use_context else None
        if cfg.relation_inputs:
            if not cfg.with_ball:
                raise ValueError("relation_inputs needs a WITH-BALL model")
            from . import relations as RL
            self.rel_ball = ScalarMLP(RL.N_BALL_FEAT, RL.REL_HIDDEN_BALL, d)
            # Under `interaction="ball_out"` no player may read the ball, and a player's relation to
            # the ball IS the ball -- so only the ball's own encoder exists (AGENT.md §3 2026-10-21).
            self.rel_player = (None if cfg.interaction == "ball_out"
                               else ScalarMLP(RL.N_PER, RL.REL_HIDDEN_PLAYER, d))
            _b, _o, _d = RL.layout()
            # the grid's agent axis is [ball, offence..., defence...]; the cat in `_relation_add`
            # relies on it
            assert _b == 0 and _o + _d == list(range(1, 23)), "slot_layout changed"
        else:
            self.rel_ball = self.rel_player = None
        if cfg.geometry_inputs:
            from . import geometry as GE
            self.geo_mlp = ScalarMLP(GE.N_GEO, GE.GEO_HIDDEN, d)
        else:
            self.geo_mlp = None

        rope = RoPE(cfg.head_dim, cfg.rope_base)
        MK_pattern = build_pattern(cfg.n_block, cfg.tie_pattern)
        self.blocks = nn.ModuleList([Block(cfg, axis, rope) for axis in MK_pattern])
        self.norm_out = RMSNorm(d)

        if cfg.time_window is not None and int(cfg.time_window) < 1:
            raise ValueError(f"time_window={cfg.time_window} must be >= 1")
        sm = MK.space_mask(cfg.with_ball, cfg.ordering, cfg.semantic, cfg.interaction)
        self.register_buffer("space_mask", torch.from_numpy(sm), persistent=False)
        # The GRID-ONLY mask for the non-last space blocks: None (no mask) in every shipped arm --
        # see the "NO GRID-ONLY MASK BUFFER" note below -- and [1, 1, N, N] under
        # `interaction="none"`, where the grid half is NOT all-True and dropping it would be a leak.
        gm = MK.grid_mask(cfg.with_ball, cfg.ordering, cfg.semantic, cfg.interaction)
        self.register_buffer("grid_mask4", None if gm is None else
                             torch.from_numpy(gm).view(1, 1, gm.shape[0], gm.shape[1]),
                             persistent=False)
        # INFERENCE-ONLY PERTURBATION (Tier 0 "event channel blanked", AGENT.md §3 2026-10-12): the
        # PHASE slot's grid input becomes (START, NONE) at every row -- what row 0 always carries --
        # so the agents are told nothing has happened yet. Sampling, legality and the recorded
        # events are untouched. Never set in training.
        self.phase_input_blank = False
        # ONLY THE FINAL SPACE BLOCK CONSUMES THE EMISSION BLOCK, AND THIS IS A CORRECTNESS
        # REQUIREMENT, NOT A CAPACITY CHOICE.
        #
        # THE LEAK IT PREVENTS. Grid keys are fully visible to every query (`m[:, :N] = True`),
        # which is sound only while grid slots hold strictly-past content. A space block that
        # consumes emission DESTROYS that property: after it, grid slot k holds `x_r^i` for the
        # slots k was allowed to see -- and `h_event` holds ALL of them, since its mask row is
        # "all". A LATER space block then lets agent j read grid column `event` (or any grid column
        # k with g_k > g_j) and thereby read `x_r^j`, ITS OWN CE TARGET. Composed over
        # T,S,T,S,... the leak opens at the second space block and affects ALL THREE ARMS, so the
        # ordering axis would measure nothing.
        #
        # It is the worst possible failure shape: player/ball CE collapses toward 0 in training
        # while the path DOES NOT EXIST at generation (the emission block is filled group by group,
        # and un-emitted features are zeroed), so the rollout is garbage and the training curve
        # looks superb.
        #
        # Confining emission to the LAST space block removes it by construction -- nothing reads
        # the grid afterwards, and within a block the keys come from the block's INPUT, which is
        # still uncontaminated. The autoregressive factorization stays EXACT (agent j is still
        # conditioned on x_r^{i<j}); what it costs is conditioning DEPTH, one block instead of
        # eight. Restricting grid visibility instead was considered and rejected: `grp[k] <= grp[q]`
        # is the agent-causal grid, under which agent 3 could never reach agent 20's HISTORY at any
        # depth, because time attention is per-slot.
        #
        # The EVENT slot still sees the complete step (at that final block), and agents still get a
        # scene-summary scratchpad from `h_event` at EARLIER space blocks -- where it carries only
        # strictly-past content, which is what a scratchpad should be.
        spaces = [i for i, ax in enumerate(MK_pattern) if ax == SPACE]
        if not spaces:
            raise ValueError("the pattern has no space block; the emission block would be unused")
        self._last_space = spaces[-1]
        if cfg.pair_bias:
            from . import relations as RL
            self.pair_nets = nn.ModuleList([ScalarMLP(RL.N_PAIR, RL.PAIR_HIDDEN, cfg.n_head)
                                            for _ in spaces])
            self._pair_net_of = {bi: k for k, bi in enumerate(spaces)}
        else:
            self.pair_nets, self._pair_net_of = None, {}
        # NO GRID-ONLY MASK BUFFER. A non-last space block passes `kv_extra=None`, so it has N keys,
        # not 2N -- an [N, 2N] mask against N keys is a hard broadcast error, which is exactly how
        # the self-test gate caught it (`Target sizes: [18, 2, 25, 25], Tensor sizes: [1, 1, 25, 50]`).
        # MASKING A COLUMN TO False IS NOT THE SAME AS REMOVING IT WHEN THERE IS NO MATCHING K/V.
        #
        # And the right fix is to drop the mask entirely rather than reshape it: `space_mask` sets
        # `m[:, :N] = True` UNCONDITIONALLY, so the grid half is all-True for every query and a
        # grid-only mask is a NO-OP. `attn_mask=None` is semantically identical and cheaper.
        #
        # This is safe here in a way it would NOT be in `spacetime_block.py`, which needs
        # `agent_mask` to hide padded slots as keys: `v6` has a FIXED roster -- non-11-per-side is
        # rejected at build time -- so the agent axis has no padding to mask.
        self.register_buffer("ctx_scale", torch.from_numpy(CTX_SCALE), persistent=False)
        self.register_buffer("ctx_centre", torch.from_numpy(CTX_CENTRE), persistent=False)
        # Slot -> generation group, for `rollout.py` and for the emission mask at inference.
        self.register_buffer(
            "slot_group",
            torch.from_numpy(MK.group_of_slot(cfg.with_ball, cfg.ordering, self.n_slot,
                                              cfg.semantic)),
            persistent=False)

        # MULTI-HORIZON TARGET CODEBOOKS, as NON-persistent buffers built from the npz the config names
        # (the npz is committed to the repo, so a checkpoint plus its config reproduces the targets).
        self.mh_horizons: tuple[int, ...] = ()
        if cfg.mh:
            path = Path(cfg.mh["codebook"])
            if not path.is_absolute():
                path = Path(__file__).resolve().parents[3] / path
            z = np.load(path)
            self.mh_horizons = tuple(int(h) for h in cfg.mh["horizons"])
            for H in self.mh_horizons:
                self.register_buffer(f"mh_cb_{H}", torch.from_numpy(np.asarray(z[f"H{H}"],
                                                                         np.float32)),
                                     persistent=False)

        from .heads import AuxHeads, Heads
        self.heads = Heads(cfg, mh_vocab={H: int(getattr(self, f"mh_cb_{H}").shape[0])
                                          for H in self.mh_horizons})
        self.aux = AuxHeads(d) if cfg.aux_labels else None
        self._init_weights()

    # ---------------------------------------------------------------- init

    def _init_weights(self) -> None:
        """Normal(0, 0.02), with output projections scaled by 1/sqrt(2L) to bound the residual.

        Every block writes twice into the residual stream (attention and FFN), so the variance
        grows as 2L without this. GPT-2's scaling, and it matters more at L=16 than at L=4.
        """
        std = 0.02
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, 0.0, std)
        scale = std / math.sqrt(2 * len(self.blocks))
        for b in self.blocks:
            nn.init.normal_(b.attn.o.weight, 0.0, scale)
            nn.init.normal_(b.ff.down.weight, 0.0, scale)
        # ScalarMLP output layers are zero-init and must STAY zero after the sweep above.
        nn.init.zeros_(self.pos_mlp.l3.weight)
        if self.ctx_mlp is not None:
            nn.init.zeros_(self.ctx_mlp.l3.weight)
        if self.rel_ball is not None:
            nn.init.zeros_(self.rel_ball.l3.weight)
            if self.rel_player is not None:
                nn.init.zeros_(self.rel_player.l3.weight)
        if self.geo_mlp is not None:
            nn.init.zeros_(self.geo_mlp.l3.weight)
        if self.aux is not None:
            self.aux.reset_parameters()
        if self.pair_nets is not None:
            for net in self.pair_nets:
                nn.init.zeros_(net.l3.weight)
        self.heads.reset_parameters()

    # ---------------------------------------------------------------- input assembly

    def _relation_add(self, pos_now: torch.Tensor, pos_prev: torch.Tensor) -> torch.Tensor:
        """[..., 23, 2] x2 -> [..., 23, D]: the relation-input vectors for the agent slots (ball,
        then the 22 players), to ADD to the grid's agent embeddings. `relations.features_np` is the
        reference definition."""
        fb, fp = relation_features(pos_now.float(), pos_prev.float())
        hb = self.rel_ball(fb).unsqueeze(-2)
        hp = self.rel_player(fp) if self.rel_player is not None else \
            hb.new_zeros(fp.shape[:-1] + (self.cfg.d_model,))
        return torch.cat([hb, hp], dim=-2)

    def _geometry_add(self, pos_now: torch.Tensor, pos_prev: torch.Tensor, pos_prev2: torch.Tensor,
                      ctx: torch.Tensor) -> torch.Tensor:
        """[..., E, 2] x3, ctx [..., N_CTX] raw -> [..., E, D]: the geometry-input vectors for the
        emitting slots, to ADD to the grid's agent embeddings. `geometry.features_np` is the
        reference definition."""
        return self.geo_mlp(geometry_features(pos_now.float(), pos_prev.float(), pos_prev2.float(),
                                              ctx.float()))

    def _space_bias(self, bi: int, feats: torch.Tensor | None, n_keys: int) -> torch.Tensor | None:
        """Pair-bias features [M, E, E, 5] -> the additive score bias [M, h, N, n_keys] for space
        block `bi`: agent-query x agent-key grid pairs from this block's net, ZERO for every other
        query (PHASE / EVENT / CONTEXT), every other grid key and every emission key. None when
        `pair_bias` is off. Activation-checkpointed in training (the [M, E, E, hidden] activations
        are the memory cost, not the parameters)."""
        if feats is None:
            return None
        net = self.pair_nets[self._pair_net_of[bi]]
        if self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            b = checkpoint(net, feats, use_reentrant=False)
        else:
            b = net(feats)
        E = self.n_emit
        b = b.permute(0, 3, 1, 2)                                    # [M, h, E, E]
        return F.pad(b, (0, n_keys - E, 0, self.n_slot - E))

    def _token_ids(self, tokens: torch.Tensor, step_ok: torch.Tensor) -> torch.Tensor:
        """[B, T, n_emit] codebook ids -> table ids, with the ball offset and PAD for bad steps."""
        ids = tokens.long().clone()
        if self.ball_slot is not None:
            ids[:, :, self.ball_slot] = ids[:, :, self.ball_slot] + self.cfg.vocab
        return torch.where(step_ok, ids, torch.full_like(ids, self.PAD))

    def _identity(self, role_id: torch.Tensor, side_id: torch.Tensor) -> torch.Tensor:
        """[B, N, D] role + side, for every slot including EVENT and CONTEXT.

        SHARDS CARRY THE BASE LAYOUT'S `role_id`/`side_id` (25 / 24 wide), and the semantic arms
        are trained on those shards unrebuilt, so the PHASE column (ROLE_PHASE, SIDE_NONE) is
        inserted HERE at `phase_slot` when the ids arrive one short. Already-wide ids pass through.
        """
        role_id, side_id = role_id.long(), side_id.long()
        if self.phase_slot is not None and role_id.shape[-1] == self.n_slot - 1:
            p = self.phase_slot
            rp = torch.full_like(role_id[..., :1], V.ROLE_PHASE)
            sp = torch.full_like(side_id[..., :1], V.SIDE_NONE)
            role_id = torch.cat([role_id[..., :p], rp, role_id[..., p:]], dim=-1)
            side_id = torch.cat([side_id[..., :p], sp, side_id[..., p:]], dim=-1)
        assert role_id.shape[-1] == self.n_slot, (role_id.shape, self.n_slot)
        if not self.cfg.player_roles:
            # Player roles are ids 0..ROLE_OTHER; the ball and the scene slots keep theirs.
            role_id = torch.where(role_id < V.ROLE_BALL, torch.full_like(role_id, V.ROLE_OTHER),
                                  role_id)
        return self.role(role_id) + self.side(side_id)

    def _phase_input(self, phase_now: torch.Tensor, event_prev: torch.Tensor) -> torch.Tensor:
        """PHASE's grid content: Embed_phase[phase[r]] + Embed_event[event[r-1]] (A1/A2), zero
        (A3). Mirrors an agent's `tok(token[r-1]) + PosMLP(recon_xy[r])`: what just happened +
        where things stand."""
        if self.phase_input_blank:
            phase_now = torch.full_like(phase_now, V.PHASE_START)
            event_prev = torch.full_like(event_prev, V.EVENT_NONE)
        h = self.phase_emb(phase_now) + self.event_emb(event_prev)
        return h if self.phase_feeds else torch.zeros_like(h)

    def _phase_emission(self, event_now: torch.Tensor, phase_next: torch.Tensor) -> torch.Tensor:
        """PHASE's emission key: Embed_event[event[r]] + Embed_phase[phase[r+1]] -- the CURRENT
        step's event and the phase it moves TO, the analogue of `tok(x_r) + PosMLP(recon_xy[r+1])`.
        Built in all three arms; the mask decides who reads it. ZERO in the register control."""
        h = self.event_emb(event_now) + self.phase_emb(phase_next)
        return h if self.phase_emits else torch.zeros_like(h)

    def assemble(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (grid [B, T, N, D], emission [B, T, N, D]).

        THE GRID ROW `r` CARRIES `token[r-1]` AND `POSITION recon_xy[r]`; THE EMISSION SLOT AT ROW
        `r` CARRIES `token[r]` AND `POSITION recon_xy[r+1]`. That asymmetry is the whole point --
        the emission block is the CURRENT step, so its position is where the agent has just moved
        TO, which is exactly the fresh position the joint arm needs and exactly what a naive
        implementation gets wrong by reusing the grid's position tensor.

        `tests/test_v6_model.py::test_position_freshness` asserts it directly, because getting it
        wrong fails silently: the run finishes, CE comes in slightly worse, and the write-up says
        "jointness does not help" -- a plumbing bug reported as a modelling non-result.
        """
        tokens, pos = batch["tokens"], batch["pos"]
        step_ok, role_id, side_id = batch["step_ok"], batch["role_id"], batch["side_id"]
        B, T, E = tokens.shape
        N, d = self.n_slot, self.cfg.d_model
        ids = self._token_ids(tokens, step_ok)

        # BUILT BY CONCATENATION, NOT BY IN-PLACE WRITES INTO AN EXPANDED TENSOR. `expand` returns
        # a stride-0 view, and index-assigning into a clone of one works but makes the autograd
        # graph depend on write order -- a class of bug that is silent and miserable to find. The
        # aux block is exactly two slots wide (EVENT then CONTEXT, always the last two by
        # `vocab.slot_layout`), so a `cat` is both clearer and cheaper.
        ident = self._identity(role_id, side_id)                      # [B, N, D]
        assert self.event_slot == N - 2 and self.context_slot == N - 1, \
            "slot_layout must keep EVENT then CONTEXT as the final two slots"

        # NOISE INJECTION (AGENT.md §3 2026-10-02) SPLITS INPUT FROM TARGET: the previous-token input
        # reads the NOISED stream `tokens_in`, the emission block below the TARGETS `tokens`. Clean
        # batches carry no `tokens_in`, so this is the same tensor as before.
        ids_in = self._token_ids(batch["tokens_in"], step_ok) if "tokens_in" in batch else ids
        prev = torch.full((B, T, E), self.BOS, dtype=torch.long, device=ids.device)
        if self.cfg.prev_token_input:
            prev[:, 1:] = ids_in[:, :-1]
        emit_grid = self.tok(prev) + self.pos_mlp(normalise_positions(pos[:, :T]))
        pn = pos[:, :T]
        pp = torch.cat([pn[:, :1], pn[:, :-1]], dim=1)              # previous frame; row 0 -> itself
        if self.rel_ball is not None:
            emit_grid = emit_grid + self._relation_add(pn, pp).to(emit_grid.dtype)
        if self.geo_mlp is not None:
            pp2 = torch.cat([pp[:, :1], pp[:, :-1]], dim=1)         # frame r-2, clamped to row 0
            cx = batch["ctx"].view(B, 1, -1).expand(B, T, -1)
            emit_grid = emit_grid + self._geometry_add(pn, pp, pp2, cx).to(emit_grid.dtype)

        aux = torch.zeros(B, T, 2, d, dtype=emit_grid.dtype, device=emit_grid.device)
        if self.ctx_mlp is not None:
            c = (batch["ctx"] - self.ctx_centre) / self.ctx_scale
            aux = torch.cat([aux[:, :, :1],
                             self.ctx_mlp(c).unsqueeze(1).unsqueeze(2).expand(B, T, 1, d)], dim=2)
        # PHASE SITS BETWEEN THE AGENTS AND THE AUX PAIR (`vocab.slot_layout`), so the grid is
        # [agents | PHASE | EVENT, CONTEXT] -- three concatenated pieces in the semantic arms.
        # Teacher-forced on the TRUE (phase, event): the exact MLE of p(e_r|h) p(x_r|e_r, h).
        if self.phase_slot is not None:
            assert self.phase_slot == E
            ev, ph = batch["event"][:, :T].long(), batch["phase"][:, :T + 1].long()
            ev_prev = torch.cat([torch.full_like(ev[:, :1], V.EVENT_NONE), ev[:, :-1]], dim=1)
            ph_grid = self._phase_input(ph[:, :T], ev_prev).unsqueeze(2)       # [B, T, 1, D]
            grid = ident.unsqueeze(1) + torch.cat([emit_grid, ph_grid, aux], dim=2)
        else:
            grid = ident.unsqueeze(1) + torch.cat([emit_grid, aux], dim=2)

        # THE EMISSION BLOCK CARRIES `token[r]` AND `recon_xy[r+1]` -- the CURRENT step and the
        # position the agent has just moved TO. Reusing the grid's `pos[:, :T]` here is the
        # position-freshness bug the design entry's §J test exists for.
        # Under noise the position the TARGET leads to is `pos_emit`, NOT `pos[:, 1:]` -- the latter is
        # where the noised INPUT token led.
        pos_next = batch["pos_emit"][:, :T] if "pos_emit" in batch else pos[:, 1:T + 1]
        emis_emit = ident[:, :E].unsqueeze(1) + self.tok(ids) + \
            self.pos_mlp(normalise_positions(pos_next))
        parts = [emis_emit]
        if self.phase_slot is not None:
            parts.append((ident[:, E].unsqueeze(1) +
                          self._phase_emission(ev, ph[:, 1:T + 1])).unsqueeze(2))
        n_used = sum(t.shape[2] for t in parts)
        emis = torch.cat(
            parts + [torch.zeros(B, T, N - n_used, d, dtype=emis_emit.dtype,
                                 device=emis_emit.device)], dim=2)
        return grid, emis

    # ---------------------------------------------------------------- forward

    def _with_prefix(self, batch: dict) -> dict:
        """-> `batch` with the P prefix rows PREPENDED to every per-row input the trunk reads
        (tokens, step_ok, pos, event, phase, row_mask), so `assemble` runs unchanged on P+T rows.
        Prefix rows carry event NONE / phase START (nothing has happened before the snap) and are
        always real rows. The snap row's previous token becomes the last prefix token -- the
        point of the exercise. Losses and metrics never see this dict."""
        P = int(self.cfg.prefix_len)
        if not P:
            return batch
        for k in ("pre_tokens", "pre_ok", "pre_pos"):
            if k not in batch:
                raise ValueError(f"prefix_len={P} but the batch has no {k!r}: a v7 model needs a "
                                 "prefix dataset")
        if batch["pre_tokens"].shape[1] != P:
            raise ValueError(f"batch prefix is {batch['pre_tokens'].shape[1]} rows, model wants {P}")
        if ("tokens_in" in batch) != ("pos_emit" in batch):
            raise ValueError("a noised batch carries BOTH `tokens_in` and `pos_emit`")
        B = batch["tokens"].shape[0]
        dev = batch["tokens"].device
        out = dict(batch)
        out["tokens"] = torch.cat([batch["pre_tokens"].to(batch["tokens"].dtype), batch["tokens"]], 1)
        out["step_ok"] = torch.cat([batch["pre_ok"].bool(), batch["step_ok"].bool()], 1)
        out["pos"] = torch.cat([batch["pre_pos"].to(batch["pos"].dtype), batch["pos"]], 1)
        out["row_mask"] = torch.cat([torch.ones(B, P, dtype=torch.bool, device=dev),
                                     batch["row_mask"].bool()], 1)
        if "tokens_in" in batch:
            # NOISE INJECTION IS POST-SNAP ONLY (`noise.ball_ar1`): the prefix rows are clean, their
            # input stream IS their targets, and each prefix step leads to the next prefix frame,
            # the last one to the (never-noised) snap frame -- as `assemble` builds the clean case.
            out["tokens_in"] = torch.cat([batch["pre_tokens"].to(batch["tokens_in"].dtype),
                                          batch["tokens_in"]], 1)
            pp = batch["pre_pos"].to(batch["pos_emit"].dtype)
            out["pos_emit"] = torch.cat([pp[:, 1:], batch["pos"][:, :1].to(pp.dtype),
                                         batch["pos_emit"]], 1)
        if "event" in batch:
            out["event"] = torch.cat([torch.full((B, P), V.EVENT_NONE, dtype=batch["event"].dtype,
                                                 device=dev), batch["event"]], 1)
            out["phase"] = torch.cat([torch.full((B, P), V.PHASE_START, dtype=batch["phase"].dtype,
                                                 device=dev), batch["phase"]], 1)
        return out

    def _time_mask(self, row_mask: torch.Tensor, T: int, N: int, device) -> torch.Tensor:
        """[B*N, 1, T, T]. TIME mask: causal over rows, AND padded rows blocked as keys. Both are
        needed -- causal alone would let a real row attend to a padded one and read an embedding of
        nothing. Banded to `time_window` rows when set (`masks.time_mask`)."""
        B = row_mask.shape[0]
        tm = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))
        if self.cfg.time_window is not None:
            tm = tm & ~torch.tril(torch.ones(T, T, dtype=torch.bool, device=device),
                                  diagonal=-int(self.cfg.time_window))
        tmask = tm.view(1, 1, T, T) & row_mask.view(B, 1, 1, T)
        # A fully-masked query row makes SDPA emit NaN. Padded rows are dropped by the loss, but a
        # NaN propagates through the residual stream into REAL rows, so let each padded row attend
        # to itself. AGENT.md §5: `gradient_clip_val` does NOT protect against NaN.
        eye = torch.eye(T, dtype=torch.bool, device=device).view(1, 1, T, T)
        tmask = tmask | (~row_mask.view(B, 1, T, 1) & eye)
        return tmask.repeat_interleave(N, dim=0)

    def forward(self, batch: dict, *, emission_group: int | None = None,
                aux_heads: bool = True) -> dict:
        """Teacher-forced forward. -> logits dict from `heads.py`.

        `aux_heads=False` skips the training-only heads (multi-horizon, label heads): the RL
        post-training pass over SAMPLED rollouts (`rl.py`) scores only the four sampled heads.

        `emission_group` is for GENERATION ONLY. `None` means "use the arm's static mask", which
        is what training wants: teacher forcing has every emission slot available, and the mask is
        what enforces the arm's causality. At generation `rollout.py` passes the group being
        emitted so that only strictly-earlier groups are visible, because the later ones do not
        exist yet.
        """
        P = int(self.cfg.prefix_len)
        ext = self._with_prefix(batch)
        grid, emis = self.assemble(ext)
        B, T, N, d = grid.shape
        row_mask = ext["row_mask"]                                    # [B, P+T] bool

        # TIME mask: causal over rows, AND padded rows blocked as keys. Both are needed -- causal
        # alone would let a real row attend to a padded one and read an embedding of nothing.
        tmask = self._time_mask(row_mask, T, N, grid.device)          # [B*N, 1, T, T]

        smask = self.space_mask.clone()
        if emission_group is not None:
            vis = torch.from_numpy(
                MK.emission_visible_at(self.cfg.with_ball, self.cfg.ordering, emission_group,
                                       self.cfg.semantic)
            ).to(grid.device)
            keep = smask[:, N:] & vis.unsqueeze(0)
            # The EVENT slot's full-current-step access is itself sequential at generation: it can
            # only see what has actually been emitted so far.
            smask = torch.cat([smask[:, :N], keep], dim=1)
        smask4 = smask.view(1, 1, N, 2 * N)

        pf = None
        if self.pair_nets is not None:
            pn = ext["pos"][:, :T].float()
            pp = torch.cat([pn[:, :1], pn[:, :-1]], dim=1)          # as `assemble`
            pf = pair_features(pn, pp).reshape(B * T, self.n_emit, self.n_emit, -1)

        x = grid
        for bi, blk in enumerate(self.blocks):
            if blk.axis == TIME:
                # [B, T, N, D] -> [(B N), T, D]
                h = x.permute(0, 2, 1, 3).reshape(B * N, T, d)
                h = blk(h, attn_mask=tmask)
                x = h.view(B, N, T, d).permute(0, 2, 1, 3)
            else:
                h = x.reshape(B * T, N, d)
                last = bi == self._last_space
                h = blk(h, attn_mask=smask4 if last else self.grid_mask4,
                        kv_extra=emis.reshape(B * T, N, d) if last else None,
                        attn_bias=self._space_bias(bi, pf, 2 * N if last else N))
                x = h.view(B, T, N, d)
        x = self.norm_out(x)
        if P:
            x = x[:, P:]                       # the prefix is history, never a prediction
        out = self.heads(x, self, mh=bool(self.mh_horizons) and aux_heads)
        if self.aux is not None and aux_heads:
            out["aux"] = self.aux(x, self)
        if self.mh_horizons and aux_heads:
            out["_mh_target"] = self.mh_targets(batch)
            if (self.cfg.mh or {}).get("target", "frozen") == "live":
                out["_mh_live"] = self.mh_live(batch)
        return out

    @torch.no_grad()
    def mh_live(self, batch: dict) -> dict[int, torch.Tensor]:
        """[B, T] per H: True where the H-step future is still INSIDE the play (r + H <= T). The
        `live` target mode (`v6.5.4`, AGENT.md §4 2026-10-06 (latest) option (a)) scores only these
        rows, dropping the frozen end-of-play targets suspected of distorting the stop hazard."""
        Tb = batch["T"].to(batch["pos"].device).long()
        Tm = batch["pos"].shape[1] - 1
        r = torch.arange(Tm, device=Tb.device).view(1, -1)
        return {H: (r + H) <= Tb.view(-1, 1) for H in self.mh_horizons}

    @torch.no_grad()
    def mh_targets(self, batch: dict) -> dict[int, torch.Tensor]:
        """Per-horizon target ids [B, T, 22]: the nearest H-codeword to each player's FROZEN H-step
        displacement `pos[min(r+H, T)] - pos[r]` (AGENT.md §3 2026-10-06). Frozen, not masked: past
        the play's end the target is the final position, so every live row has one and the target
        is not conditioned on the play lasting (the selection issue of §4 2026-10-05)."""
        pl = list(self.slot["offence"]) + list(self.slot["defence"])
        pos = batch["pos"][:, :, pl].float()                           # [B, T+1, A, 2]
        B, T1, A, _ = pos.shape
        Tm = T1 - 1
        Tb = batch["T"].to(pos.device).long()
        r = torch.arange(Tm, device=pos.device)
        out = {}
        for H in self.mh_horizons:
            j = torch.minimum(r.view(1, -1) + H, Tb.view(-1, 1))           # [B, Tm]
            fut = pos.gather(1, j.view(B, Tm, 1, 1).expand(B, Tm, A, 2))
            disp = (fut - pos[:, :Tm]).reshape(-1, 2)
            C = getattr(self, f"mh_cb_{H}")
            out[H] = torch.cdist(disp, C).argmin(-1).view(B, Tm, A)
        return out

    def event_marginal(self, batch: dict, *, legal_mask: bool = True) -> dict:
        """TEACHER-FORCED MOTION LOG-PROBS WITH THE SAME-ROW EVENT MARGINALISED OUT, eval only.

            log p(x_r | hist) = logsumexp_e [ log p(e | hist) + log p(x_r | e, hist) ]

        WHY: in A1 the agents at row r condition on the TRUE event[r] under teacher forcing, which
        the base arm never sees, so A1's raw ce/player and ES1 are not comparable to anything. The
        marginal is (AGENT.md §3 2026-09-30 METRICS). It is CHEAP because the emission block enters
        only at `_last_space`: the trunk runs once, and only the blocks from `_last_space` on are
        re-run per event value e, with PHASE's emission key set to Embed_event[e] +
        Embed_phase[TRANSITION[phase[r], e]] -- what row r would have carried had e been sampled.
        Rows > r are NOT re-run under e (the history stays true); that is the one-step marginal.

        `p(e | hist)` is the PHASE head's softmax, legality-masked by the true phase[r] when
        `legal_mask` (the distribution generation samples from) and restricted to the season's
        `event_valid` support (as in training). NONE survives both, so no row is fully masked. In A2/A3 the agents never read
        PHASE's emission, so this returns the plain conditional -- the selftest asserts it.

        -> {"player": [B, T, 22, V], "ball": [B, T, V] if with_ball, "event": [B, T, 15]} log-probs.
        """
        if self.phase_slot is None:
            raise ValueError("event_marginal needs a semantic arm")
        if self.cfg.prefix_len:
            raise ValueError("event_marginal is not implemented for a prefix model (A1 only)")
        if self.pair_nets is not None:
            raise ValueError("event_marginal is not implemented for a pair-bias model")
        grid, emis = self.assemble(batch)
        B, T, N, d = grid.shape
        E = self.n_emit
        row_mask = batch["row_mask"]
        tmask = self._time_mask(row_mask, T, N, grid.device)          # [B*N, 1, T, T]
        smask4 = self.space_mask.view(1, 1, N, 2 * N)

        def run(x, lo, hi, em):
            for bi in range(lo, hi):
                blk = self.blocks[bi]
                if blk.axis == TIME:
                    h = blk(x.permute(0, 2, 1, 3).reshape(B * N, T, d), attn_mask=tmask)
                    x = h.view(B, N, T, d).permute(0, 2, 1, 3)
                else:
                    last = bi == self._last_space
                    h = blk(x.reshape(B * T, N, d), attn_mask=smask4 if last else self.grid_mask4,
                            kv_extra=em.reshape(B * T, N, d) if last else None)
                    x = h.view(B, T, N, d)
            return x

        ls = self._last_space
        # e IS SUBSTITUTED AT EVERY ROW AT ONCE, which is a per-row marginal ONLY because nothing
        # after `_last_space` mixes rows. A TIME block after it would let row r+1 read row r's
        # substituted e -- so refuse that pattern rather than return a silently wrong mixture.
        if any(self.blocks[bi].axis == TIME for bi in range(ls, len(self.blocks))):
            raise ValueError("event_marginal needs no TIME block after the last space block")
        x_pre = run(grid, 0, ls, emis)
        out0 = self.heads(self.norm_out(run(x_pre, ls, len(self.blocks), emis)), self)
        le = out0["event"].float()
        ph = batch["phase"][:, :T].long()
        if legal_mask:
            legal = torch.as_tensor(V.legal_events(), dtype=torch.bool, device=le.device)
            le = le.masked_fill(~legal[ph], float("-inf"))
        if "event_valid" in batch:                     # the season's support, as in `loss.py`
            le = le.masked_fill(~batch["event_valid"].bool().unsqueeze(1), float("-inf"))
        lw = torch.log_softmax(le, dim=-1)                                   # [B, T, 15]
        trans = torch.as_tensor(V.TRANSITION, dtype=torch.long, device=le.device)
        ident_p = self._identity(batch["role_id"], batch["side_id"])[:, E]  # [B, D]
        acc: dict[str, torch.Tensor] = {}
        for e in range(V.N_EVENT):
            if not bool(torch.isfinite(lw[..., e]).any()):
                continue                                     # illegal everywhere: weight 0
            ev = torch.full_like(ph, e)
            key = ident_p.unsqueeze(1) + self._phase_emission(ev, trans[ph, e])   # [B, T, D]
            em = emis.clone()
            em[:, :, E] = key.to(em.dtype)
            o = self.heads(self.norm_out(run(x_pre, ls, len(self.blocks), em)), self)
            for k in ("player", "ball"):
                if k not in o:
                    continue
                w = lw[..., e].view(*lw.shape[:2], *([1] * (o[k].dim() - 2)))
                t = w + torch.log_softmax(o[k].float(), dim=-1)
                acc[k] = t if k not in acc else torch.logaddexp(acc[k], t)
        acc["event"] = lw
        acc["_player_slots"] = out0["_player_slots"]
        acc["_ball_slot"] = out0["_ball_slot"]
        return acc

    # ---------------------------------------------------------------- incremental (generation)

    def new_cache(self, B: int, T_max: int, device, dtype) -> list[dict | None]:
        """One TIME-axis KV cache per time block; `None` for space blocks (no cross-row state).

        Allocated once for the whole rollout rather than grown per step -- `torch.cat` on every
        step of every group would dominate a 50-step, 23-pass rollout.
        """
        out: list[dict | None] = []
        for blk in self.blocks:
            if blk.axis != TIME:
                out.append(None)
                continue
            shape = (B * self.n_slot, self.cfg.n_head, T_max, self.cfg.head_dim)
            out.append({"k": torch.zeros(shape, device=device, dtype=dtype),
                        "v": torch.zeros(shape, device=device, dtype=dtype),
                        "len": 0, "pending": None})
        return out

    def commit_row(self, cache: list[dict | None]) -> None:
        """Write the just-computed row's K/V into the cache. Call ONCE per timestep, after the
        final group -- see `Attention.forward`'s docstring for why not earlier."""
        for c in cache:
            if c is None or c["pending"] is None:
                continue
            k, v = c["pending"]
            n = c["len"]
            c["k"][:, :, n:n + 1] = k
            c["v"][:, :, n:n + 1] = v
            c["len"] = n + 1
            c["pending"] = None

    def step(self, row: dict, *, row_idx: int, emission_group: int,
             cache: list[dict | None]) -> dict:
        """One row forward, with the history read from `cache`. -> logits for THIS row only.

        `row` carries single-row tensors: `tokens_prev [B, n_emit]` (the PREVIOUS step's tokens,
        BOS at row 0), `pos_now [B, n_emit, 2]` (frame `row_idx`), `emit_tokens [B, n_emit]` and
        `emit_pos [B, n_emit, 2]` (the CURRENT step's tokens and the positions they moved TO, for
        the slots already emitted), plus `role_id`, `side_id`, `ctx`, `prev_ok`, `emit_ok
        [B, n_emit]` (is the step MEASURABLE -- drives the PAD mapping) and optionally
        `emit_filled [B, n_emit]` (has the slot EMITTED YET -- drives the zeroing). The two are
        distinct and conflating them makes `step` disagree with `forward` on a guarded step; see
        the emission block below.

        THE ASYMMETRY BETWEEN `pos_now` AND `emit_pos` IS THE WHOLE POINT and is what the §J
        position-freshness test asserts: the grid slot for agent j holds frame `row_idx`, while the
        emission slot for an already-emitted agent j' holds frame `row_idx + 1`. Feeding
        `pos_now` to both is the silent bug that costs the joint arm most of its benefit.

        SEMANTIC ARMS ADD FIVE [B] KEYS, the PHASE slot's exact analogue of the above:
        `phase_now` (phase[r]), `event_prev` (event[r-1], NONE at row 0) for the grid;
        `emit_event` (event[r]), `emit_phase` (phase[r+1]) and `emit_phase_filled` (has PHASE
        emitted yet in this row) for the emission. All INTEGER IDS -- the sampled class, never a
        probability vector. `emit_phase_filled` is REQUIRED (no default): its truth differs from
        the agents' `emit_filled` in A1, where PHASE emits one pass before them.
        """
        d, N, E = self.cfg.d_model, self.n_slot, self.n_emit
        Bn = row["tokens_prev"].shape[0]
        ident = self._identity(row["role_id"], row["side_id"])                 # [B, N, D]

        # BOS MUST BE INSERTED **AFTER** `_token_ids`, NOT BEFORE, AND ROW 0 IS NOT PAD.
        #
        # `_token_ids` maps every not-ok slot to PAD, and PAD means "this step was UNMEASURABLE"
        # (a `dis`/`s` guard failure) -- a different learned vector from BOS, at the single most
        # important step of a rollout. `rollout` passes `prev_ok = zeros` at row 0, so routing that
        # through `_token_ids` embedded row 0 as PAD while `assemble` gives it BOS: a train/generate
        # mismatch on the first step of every play.
        #
        # And BOS cannot be passed IN either: `_token_ids` unconditionally adds `cfg.vocab` to the
        # ball column, so `BOS = 2V` would become `3V = 3072`, out of range for the
        # `nn.Embedding(2V + 2)` table -- an index error rather than a silent one, but still wrong.
        prev_ids = self._token_ids(row["tokens_prev"].unsqueeze(1),
                                   row["prev_ok"].unsqueeze(1))[:, 0]         # [B, E]
        if row_idx == 0 or not self.cfg.prev_token_input:
            prev_ids = torch.full_like(prev_ids, self.BOS)
        emit_grid = self.tok(prev_ids) + self.pos_mlp(normalise_positions(row["pos_now"]))
        if self.rel_ball is not None:
            if "pos_prev" not in row:
                raise ValueError("relation_inputs: `step` needs row['pos_prev'] (frame row_idx - 1; "
                                 "the row itself at the first row) -- see rollout._generate")
            emit_grid = emit_grid + self._relation_add(row["pos_now"], row["pos_prev"]).to(emit_grid.dtype)
        if self.geo_mlp is not None:
            if "pos_prev" not in row or "pos_prev2" not in row:
                raise ValueError("geometry_inputs: `step` needs row['pos_prev'] and row['pos_prev2'] "
                                 "(frames row_idx - 1 / - 2, clamped to the first row) -- see "
                                 "rollout._generate")
            emit_grid = emit_grid + self._geometry_add(row["pos_now"], row["pos_prev"], row["pos_prev2"],
                                                       row["ctx"]).to(emit_grid.dtype)
        aux = torch.zeros(Bn, 2, d, dtype=emit_grid.dtype, device=emit_grid.device)
        if self.ctx_mlp is not None:
            c = (row["ctx"] - self.ctx_centre) / self.ctx_scale
            aux = torch.cat([aux[:, :1], self.ctx_mlp(c).unsqueeze(1)], dim=1)
        grid_parts = [emit_grid]
        if self.phase_slot is not None:
            grid_parts.append(self._phase_input(row["phase_now"].long(),
                                                row["event_prev"].long()).unsqueeze(1))
        x = (ident + torch.cat(grid_parts + [aux], dim=1)).unsqueeze(1)        # [B, 1, N, D]

        emit_ids = self._token_ids(row["emit_tokens"].unsqueeze(1),
                                   row["emit_ok"].unsqueeze(1))[:, 0]
        emis = ident[:, :E] + self.tok(emit_ids) + \
            self.pos_mlp(normalise_positions(row["emit_pos"]))
        # TWO DISTINCT FLAGS, BECAUSE `emit_ok` WAS CARRYING TWO INCOMPATIBLE MEANINGS.
        #
        #   `emit_ok`      is this step MEASURABLE?  -> drives the PAD mapping in `_token_ids`,
        #                  exactly as `prev_ok` does. False means the `dis`/`s` guards rejected it.
        #   `emit_filled`  has this slot EMITTED YET in this row's group order? -> drives the
        #                  zeroing below. False means the token does not exist yet.
        #
        # Using one flag for both made `step` disagree with `forward` on a guarded step, and T6
        # caught it as a diff at EXACTLY the guarded row (r2) with all four other rows bit-identical
        # at 0.00e+00. `forward`/`assemble` KEEPS a guarded slot's row -- it becomes
        # `ident + tok(PAD) + pos_mlp(...)` -- while `step` zeroed the whole vector, so the two fed
        # different KV into the last space block.
        #
        # THE ZEROING ITSELF IS STILL WANTED, for the reason it was added: a slot that has not
        # emitted must contribute nothing even if the mask were wrong, and a leak there would show up
        # only as a mysteriously better joint arm. It just has to key on "has emitted", not on
        # "is measurable".
        #
        # `emit_filled` DEFAULTS TO `emit_ok` so `rollout.generate` is unchanged: in free generation
        # the two genuinely coincide, because a slot that has emitted has a real sampled token and
        # guardedness is a property of ground-truth data that generation does not have.
        filled = row.get("emit_filled", row["emit_ok"])
        emis = emis * filled.to(emis.dtype).unsqueeze(-1)
        e_parts = [emis]
        if self.phase_slot is not None:
            pe = ident[:, E] + self._phase_emission(row["emit_event"].long(),
                                                     row["emit_phase"].long())
            pe = pe * row["emit_phase_filled"].to(pe.dtype).view(Bn, 1)
            e_parts.append(pe.unsqueeze(1))
        n_used = sum(t.shape[1] for t in e_parts)
        emis = torch.cat(e_parts + [torch.zeros(Bn, N - n_used, d, dtype=emis.dtype,
                                                device=emis.device)], dim=1)

        vis = torch.from_numpy(
            MK.emission_visible_at(self.cfg.with_ball, self.cfg.ordering, emission_group,
                                   self.cfg.semantic)
        ).to(x.device)
        smask = torch.cat([self.space_mask[:, :N],
                           self.space_mask[:, N:] & vis.unsqueeze(0)], dim=1).view(1, 1, N, 2 * N)

        pf = None
        if self.pair_nets is not None:
            if "pos_prev" not in row:
                raise ValueError("pair_bias: `step` needs row['pos_prev'] -- see rollout._generate")
            pf = pair_features(row["pos_now"].float(), row["pos_prev"].float())   # [B, E, E, 5]

        for bi, (blk, c) in enumerate(zip(self.blocks, cache)):
            if blk.axis == TIME:
                h = x.permute(0, 2, 1, 3).reshape(Bn * N, 1, d)
                # No mask: every cached row is strictly earlier and the current row is the query,
                # so causality is structural. A [1, n+1] all-True mask would be a no-op.
                h = blk(h, attn_mask=None, rope_offset=row_idx, cache=c)
                x = h.view(Bn, N, 1, d).permute(0, 2, 1, 3)
            else:
                # ONLY THE FINAL SPACE BLOCK CONSUMES THE EMISSION BLOCK -- IDENTICALLY TO
                # `forward`, AND THIS LINE IS WHY T6 EXISTS.
                #
                # This path previously fed `kv_extra=emis` to EVERY space block while `forward` fed
                # it to the last one only, so the two computed a DIFFERENT FUNCTION -- at row 0
                # already, where the cache is empty and no drift is possible. That is exactly the
                # signature the gate measured: the diff peaked at r0 (1.1e-2 to 1.5e-2 against a
                # 2e-4 tolerance) and did not decay, in all three arms.
                #
                # IT IS A MODEL BUG, NOT A TEST BUG, AND IT IS A DIRECT CONSEQUENCE OF THE CRITICAL
                # FIX: confining emission to the final space block in `forward` closed the
                # self-target leak, and the incremental path was not changed with it. The cost of
                # missing it would not have been the test -- `rollout` drives generation through
                # `step`, so the model would have been TRAINED one way and SAMPLED another, with
                # nothing raising and every rollout metric quietly measuring the wrong function.
                last = bi == self._last_space
                h = blk(x.reshape(Bn, N, d), attn_mask=smask if last else self.grid_mask4,
                        kv_extra=emis if last else None,
                        attn_bias=self._space_bias(bi, pf, 2 * N if last else N))
                x = h.view(Bn, 1, N, d)
        return self.heads(self.norm_out(x), self)

    # ---------------------------------------------------------------- sizing

    def n_params(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def param_report(self) -> dict:
        """Derived, never pinned -- AGENT.md §4 (2026-08-16)'s rule after a pinned count went stale."""
        g = lambda pred: sum(p.numel() for n, p in self.named_parameters() if pred(n))  # noqa: E731
        return {
            "total": self.n_params(),
            "blocks": g(lambda n: n.startswith("blocks.")),
            "embeddings": g(lambda n: n.startswith(("tok.", "role.", "side.", "phase_emb.",
                                                    "event_emb."))),
            "pos_mlp": g(lambda n: n.startswith("pos_mlp.")),
            "ctx_mlp": g(lambda n: n.startswith("ctx_mlp.")),
            "heads": g(lambda n: n.startswith("heads.")),
            "n_slot": self.n_slot, "n_emit": self.n_emit,
            "ordering": self.cfg.ordering, "with_ball": self.cfg.with_ball,
            "semantic": self.cfg.semantic,
            "passes_per_step": MK.n_passes(self.cfg.with_ball, self.cfg.ordering,
                                           self.cfg.semantic),
        }
