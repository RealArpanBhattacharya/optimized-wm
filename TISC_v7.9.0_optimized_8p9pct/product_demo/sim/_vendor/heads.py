# VENDORED from src/tisc_traj/worldmodel/heads.py @ e4915d2d28f5 by product_demo/tools/vendor.py -- DO NOT EDIT.
"""The four readouts. AGENT.md §3 (2026-09-09) §E.1.

    player   Linear(D, V)   on the 22 player grid slots     -> displacement token
    ball     Linear(D, V)   on the ball grid slot           -> displacement token
    terminal Linear(D, 10)  on the EVENT slot               -> {CONTINUE} u 9 endings
    mid-play Linear(D, 16)  on the EVENT slot               -> multi-label sigmoids  (base arms)
    event    Linear(D, 15)  on the PHASE slot               -> softmax, SAMPLED      (semantic arms)

THE SEMANTIC ARMS (`cfg.semantic`, AGENT.md §3 2026-09-30) REPLACE THE 16 SIGMOIDS WITH A 15-WAY
SOFTMAX ON THE NEW PHASE SLOT, and EVENT becomes terminal-only. Everything below about the two
EVENT-slot heads describes the base arms; it is superseded for the semantic ones on two counts:
the multi-label argument (the 0.054% of multi-label steps collapse exactly in phase space,
`vocab.collapse_mid`) and the inertness (the sampled event is the commitment the agents condition
on, so the head must be readable BEFORE or WITH the agents -- EVENT reads after every emission).

--------------------------------------------------------------------------------------------
WHY THE TWO EVENT HEADS SHARE `h_event` BUT NOT THEIR PROJECTIONS
--------------------------------------------------------------------------------------------
They CANNOT merge into one head, for four structural reasons:

  * terminal is mutually exclusive (softmax); mid-play events CO-OCCUR on a frame -- MEASURED at
    1.32% of event-bearing steps (16 of 1,208, 2023 wk 1). A softmax would have to discard a label
    on 1 step in 76, or spread mass and assert "one of these two, unsure which".
  * `CONTINUE` has no mid-play analogue. "Nothing happened this frame" is all sigmoids low and
    needs no class; a merged head would need a `CONTINUE` meaning "no terminal AND no event",
    which is a different and far less useful quantity.
  * the terminal head GATES THE ROLLOUT; the mid-play head is completely inert at generation.
    Delete it at inference and the trajectory is bit-identical.
  * their imbalance profiles need incompatible weighting -- one class weight versus 16 per-label
    `pos_weight`s spanning a 260x range.

AND SHARING `h_event` IS NOT MERE PARAMETER THRIFT: the mid-play labels are CAUSALLY UPSTREAM of
the terminal ones. `END_INCOMPLETE` is 17.95% of terminals and predicting it requires knowing a
pass is in the air and arriving -- which is exactly what `pass_forward` (98.0% `video_ge`) ->
`pass_arrived` (100.0%) encodes. Supervising the mid-play head FORCES the shared representation to
carry that state rather than hoping the terminal head discovers it from geometry. Same argument
for `END_TACKLE` (61.67%) and `first_contact` (56.91%, 100% `video_ge`).

--------------------------------------------------------------------------------------------
SEPARATE PLAYER AND BALL HEADS, NECESSARILY
--------------------------------------------------------------------------------------------
The two codebooks are DIFFERENT FITS over different distributions -- the ball's guarded dynamic
range is 6.34 yd against the player's 1.77, a 3.6x spread, so at equal V its cells are
proportionally coarser (covering radius 0.635 against 0.241 at V=1024). Token id 500 means one
thing for a player and another for the ball, so one shared softmax would be asserting they are the
same vocabulary.

--------------------------------------------------------------------------------------------
THE DECODE MASK LIVES HERE, NOT IN THE LOSS
--------------------------------------------------------------------------------------------
`apply_decode_mask` sets physically-impossible codewords to -inf. It is applied at SAMPLING only,
never during training: the mask exists to stop the model EMITTING a super-human step (1 generated
scene in 630 would contain one otherwise), and applying it to the training objective would instead
teach the model that real-but-rare steps are impossible.

Both mechanisms are static properties of the codebook and they compose because they never apply at
the same time: the reserved rim guarantees the TOKENISER can reach any real target (there is a
target to chase, and an unreachable one diverges); the mask guarantees the MODEL cannot emit an
impossible one (there is no target, so reachability is irrelevant).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import vocab as V


class Heads(nn.Module):
    """Four linear readouts off the trunk's final hidden state."""

    def __init__(self, cfg, mh_vocab: dict | None = None):
        super().__init__()
        d = cfg.d_model
        self.player = nn.Linear(d, cfg.vocab, bias=False)
        self.ball = nn.Linear(d, cfg.vocab, bias=False) if cfg.with_ball else None
        self.terminal = nn.Linear(d, V.N_TERM, bias=False)
        self.semantic = getattr(cfg, "semantic", None)
        sem = self.semantic in V.SEMANTIC_ARMS
        # The register control ("R") keeps the base arm's mid head and has no event head.
        self.mid = None if sem else nn.Linear(d, V.N_MID, bias=False)
        self.event = nn.Linear(d, V.N_EVENT, bias=False) if sem else None
        # MULTI-HORIZON AUXILIARY HEADS (AGENT.md §3 2026-10-06): one Linear(d -> V_H) per horizon on
        # each player's slot, shared across players. Training-only: generation never calls them.
        self.mh = nn.ModuleDict({str(H): nn.Linear(d, v, bias=False)
                                 for H, v in (mh_vocab or {}).items()})
        self.with_ball = cfg.with_ball

    def reset_parameters(self) -> None:
        """Small-normal init. NOT scaled by 1/sqrt(2L): these write to logits, not to a residual
        stream, so the depth correction that applies to block output projections does not."""
        for m in (self.player, self.ball, self.terminal, self.mid, self.event, *self.mh.values()):
            if m is not None:
                nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, x: torch.Tensor, model, mh: bool = False) -> dict:
        """x: [B, T, N, D] the trunk's output. -> logits, sliced to the slots that own them.

        SLICING IS BY THE LAYOUT, NEVER BY A HARDCODED INDEX. `vocab.slot_layout` is the single
        source of truth for where the ball, the players, the EVENT slot and CONTEXT sit, and it
        differs between the ball and no-ball arms (25 slots against 24). A literal `x[:, :, 0]`
        would be the ball in one arm and a player in the other.
        """
        L = model.slot
        off, dfn = L["offence"], L["defence"]
        pl = list(off) + list(dfn)
        h_player = x[:, :, pl]                                  # [B, T, 22, D]
        h_event = x[:, :, model.event_slot]                     # [B, T, D]

        out = {
            "player": self.player(h_player),                    # [B, T, 22, V]
            "terminal": self.terminal(h_event),                 # [B, T, 10]
            # THE SLOT INDICES TRAVEL WITH THE LOGITS, so `loss.py` slices `batch["tokens"]` with
            # exactly the indices the head read from. Without this the loss has to re-derive the
            # layout, and a literal like `tokens[:, :, 1:]` is the ball in the no-ball arm -- a
            # mismatch that trains without error and reports as a worse model.
            "_player_slots": pl,
            "_ball_slot": model.ball_slot,
        }
        if self.mid is not None:
            out["mid"] = self.mid(h_event)                      # [B, T, 16]
        if self.event is not None:
            out["event"] = self.event(x[:, :, model.phase_slot])  # [B, T, 15]
        if self.with_ball:
            out["ball"] = self.ball(x[:, :, model.ball_slot])   # [B, T, V]
        if mh and len(self.mh):
            out["mh"] = {int(H): head(h_player) for H, head in self.mh.items()}   # [B, T, 22, V_H]
        return out


class AuxHeads(nn.Module):
    """THE TRAINING-ONLY LABEL HEADS (wave v7.8, AGENT.md §3 2026-10-21; labels `labels.py`). At every
    row, from the trunk's final hidden state:

      POINTERS  target (11 offence slots + none), carrier (22 players + none), tackle (11 defence
                slots + none): one score per agent slot (a shared Linear(d -> 1) per head over that
                side's slots) and the "none" score from the EVENT slot -> logits [B, T, n_side + 1].
      SCENE     yards (11 bins), first (2), air (7): Linear(d -> n) on the EVENT slot.

    Generation never calls them (`model.step` returns `heads(...)` only), so they shape the trunk
    and nothing else."""

    POINTERS = ("target", "carrier", "tackle")
    SCENE = ("yards", "first", "air")

    def __init__(self, d: int):
        super().__init__()
        from . import labels as LB
        self.score = nn.ModuleDict({k: nn.Linear(d, 1, bias=False) for k in self.POINTERS})
        self.none = nn.ModuleDict({k: nn.Linear(d, 1, bias=False) for k in self.POINTERS})
        self.scene = nn.ModuleDict({k: nn.Linear(d, LB.N_CLASSES[k], bias=False) for k in self.SCENE})

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.02)

    @staticmethod
    def sides(model) -> dict:
        L = model.slot
        off, dfn = list(L["offence"]), list(L["defence"])
        return {"target": off, "carrier": off + dfn, "tackle": dfn}

    def forward(self, x: torch.Tensor, model) -> dict:
        h_event = x[:, :, model.event_slot]                                   # [B, T, D]
        out = {}
        for k, slots in self.sides(model).items():
            sc = self.score[k](x[:, :, slots]).squeeze(-1)                    # [B, T, n_side]
            out[k] = torch.cat([sc, self.none[k](h_event)], dim=-1)          # [B, T, n_side + 1]
        for k in self.SCENE:
            out[k] = self.scene[k](h_event)
        return out


def apply_decode_mask(logits: torch.Tensor, impossible: torch.Tensor) -> torch.Tensor:
    """Set impossible codewords to -inf. `impossible` is [V] bool from `Codebooks.mask(kind)`.

    Exact, zero cost, and it takes `P(>=1 super-human step per generated scene)` from 0.159% --
    one scene in 630 at `v6`'s ~1,096 player tokens per scene -- to exactly zero.

    Uses `-inf` rather than a large negative constant so the softmax is exactly zero on those
    entries and no temperature can resurrect them. `float("-inf")` is safe here because at least
    one codeword is always reachable: the mask is derived from a physical bound well above the
    data's p99.99 (player 1.136 against 1.0183), so it can never mask the whole vocabulary. A
    fully-masked row would give NaN, which is why that bound is stated rather than assumed.
    """
    if impossible.dtype != torch.bool:
        impossible = impossible.bool()
    if bool(impossible.all()):
        raise ValueError("decode mask forbids every codeword; softmax would be NaN")
    return logits.masked_fill(impossible.view(*([1] * (logits.dim() - 1)), -1), float("-inf"))
