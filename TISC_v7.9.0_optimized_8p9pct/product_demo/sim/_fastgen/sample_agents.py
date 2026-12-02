"""Triton inverse-CDF sampling directly from the player and ball heads."""
from __future__ import annotations

_KERNEL = None
_REGISTERED = False


def _build():
    import triton
    import triton.language as tl

    @triton.jit
    def sample(PLAYER, BALL, SLOT_TO_PLAYER, BAD, U, INV_T, TOK, n_rows,
               player_batch_stride: tl.constexpr, player_head_stride: tl.constexpr, player_vocab_stride: tl.constexpr,
               ball_batch_stride: tl.constexpr, ball_vocab_stride: tl.constexpr, bad_slot_stride: tl.constexpr,
               bad_vocab_stride: tl.constexpr, uniform_batch_stride: tl.constexpr, uniform_slot_stride: tl.constexpr,
               NSLOTS: tl.constexpr, VOCAB: tl.constexpr, TILE_V: tl.constexpr, ROWS: tl.constexpr):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        vocab = tl.arange(0, TILE_V)
        slot = row % NSLOTS
        batch = row // NSLOTS
        player = tl.load(SLOT_TO_PLAYER + slot)
        player_row = PLAYER + batch * player_batch_stride + tl.maximum(player, 0) * player_head_stride
        ball_row = BALL + batch * ball_batch_stride
        logits_ptr = tl.where((player >= 0)[:, None], player_row[:, None] + vocab[None, :] * player_vocab_stride,
                              ball_row[:, None] + vocab[None, :] * ball_vocab_stride)
        in_bounds = (row < n_rows)[:, None] & (vocab < VOCAB)[None, :]
        bad = tl.load(BAD + slot[:, None] * bad_slot_stride + vocab[None, :] * bad_vocab_stride,
                      mask=in_bounds, other=True)
        logits = tl.load(logits_ptr, mask=in_bounds & ~bad, other=-float("inf")).to(tl.float32)
        scaled = logits * tl.load(INV_T)
        row_max = tl.max(scaled, axis=1)
        row_max = tl.where(row_max == -float("inf"), 0.0, row_max)
        weights = tl.exp(scaled - row_max[:, None])
        cdf = tl.cumsum(weights, axis=1)
        total = tl.sum(tl.where((vocab == VOCAB - 1)[None, :], cdf, 0.0), axis=1)
        u = tl.load(U + batch * uniform_batch_stride + slot * uniform_slot_stride, mask=row < n_rows, other=0.0)
        target = (u * total)[:, None]
        index = tl.min(tl.where((cdf > target) & (weights > 0), vocab[None, :], VOCAB), axis=1)
        # FP32 uniforms can round to one. The final positive mass, not the final storage slot, is the endpoint.
        last = tl.max(tl.where(weights > 0, vocab[None, :], -1), axis=1)
        token = tl.where(index < VOCAB, index, tl.where(last >= 0, last, VOCAB - 1))
        tl.store(TOK + row, token.to(tl.int64), mask=row < n_rows)

    return sample


def make_slot_map(player_slots, n_slots: int):
    """Map each output slot to its player-head row, with -1 for the ball. Build once per engine."""
    import torch

    if player_slots.ndim != 1 or player_slots.numel() != n_slots - 1:
        raise ValueError("every output slot except the ball needs one player head")
    slot_to_player = torch.full((n_slots,), -1, device=player_slots.device, dtype=torch.int32)
    slot_to_player[player_slots.long()] = torch.arange(n_slots - 1, device=player_slots.device, dtype=torch.int32)
    return slot_to_player


def sample_agents(player, ball, slot_to_player, bad, uniforms, inv_temperature, *, rows_per_cta: int = 4):
    """Return [B, slots] int64 token IDs. Each distribution needs finite mass on an allowed token.

    Uniforms are supplied by the caller with its original RNG and key ordering. The output uses the
    right-side CDF comparison. The arithmetic uses unnormalized FP32 masses and can therefore choose
    a different adjacent token than Torch for draws near a CDF boundary.
    """
    import torch
    import triton

    batch_size, n_players, vocab = player.shape
    n_slots = n_players + 1
    if (ball.shape != (batch_size, vocab) or ball.dtype != player.dtype or not slot_to_player.is_contiguous()
            or slot_to_player.shape != (n_slots,) or bad.shape != (n_slots, vocab)
            or uniforms.shape != (batch_size, n_slots) or inv_temperature.numel() != 1):
        raise ValueError("incompatible player, ball, slot map, logits masks, or uniforms")
    if rows_per_cta not in (1, 2, 4, 8):
        raise ValueError("rows_per_cta must be a power of two from one through eight")
    output = torch.empty((batch_size, n_slots), device=player.device, dtype=torch.long)
    if batch_size == 0:
        return output
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = _build()
    n_rows = batch_size * n_slots
    _KERNEL[(triton.cdiv(n_rows, rows_per_cta),)](
        player, ball, slot_to_player, bad, uniforms, inv_temperature, output, n_rows,
        *player.stride(), *ball.stride(), *bad.stride(), *uniforms.stride(),
        n_slots, vocab, triton.next_power_of_2(vocab), rows_per_cta, num_warps=rows_per_cta,
    )
    return output


def register_ops():
    """Register an opaque call for the inference engine's torch.compile and CUDA graph paths."""
    import torch

    global _REGISTERED
    if _REGISTERED:
        return

    @torch.library.custom_op("fastgen::sample_agent_tokens", mutates_args=(),
                             schema="(Tensor player, Tensor ball, Tensor slot_to_player, Tensor bad, "
                                    "Tensor uniforms, Tensor inv_temperature) -> Tensor")
    def sample_agent_tokens(player, ball, slot_to_player, bad, uniforms, inv_temperature):
        return sample_agents(player, ball, slot_to_player, bad, uniforms, inv_temperature)

    @sample_agent_tokens.register_fake
    def _(player, ball, slot_to_player, bad, uniforms, inv_temperature):
        return player.new_empty((player.shape[0], slot_to_player.shape[0]), dtype=torch.long)

    _REGISTERED = True
