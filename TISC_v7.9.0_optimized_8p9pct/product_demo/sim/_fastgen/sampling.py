# VENDORED from src/tisc_traj/fastgen/sampling.py @ e268788ddb29 by product_demo/tools/vendor_fastgen.py -- DO NOT EDIT.
"""COUNTER-BASED UNIFORMS AND INVERSE-CDF SAMPLING (stage 2).

THE RNG IS A HASH, NOT A STREAM. u = U(seed, sample_id, row, stream) is a pure function, so a sample's
draws do not depend on which other samples share its batch, on the batch size, on dropping ended
samples (stage 3) or on which GPU it runs on (stage 4). It replaces the product loop's per-row
reseeded `torch.Generator`, whose draws depend on the batch layout. The branch property survives:
same (seed, sample_id) => same draws at every row, so an edit at rows >= r leaves rows < r unchanged
and two branches differ only through the edit (common random numbers).

  key   x = sample_id | row << 20 | stream << 32      (sample_id < 2^20, row < 2^12, stream < 2^8)
  hash  z = splitmix64(splitmix64(x) ^ splitmix64(seed))
  u     ((z >>> 40) + 0.5) / 2^24                      in (0, 1), exactly representable in fp32

Streams: 0 .. 22 the agent slots (ball 0, players 1-22), 23 the event, 24 the ending.

ONE UNIFORM PER CATEGORICAL DRAW (inverse CDF): index = #{j : cdf_j <= u * cdf_V}. Entries with
probability 0 (masked to -inf) never get selected: their cdf equals their predecessor's, so the
first cdf exceeding the target is always at a positive-probability entry.

`splitmix64_np` / `uniforms_np` are the numpy (uint64) reference; the torch version emulates logical
shifts on int64 and is checked against it on the GPU (`validate.check_rng`) and in
`tests/test_sampling.py` (numpy only).
"""
from __future__ import annotations

import numpy as np

STREAM_EVENT, STREAM_TERM = 23, 24
_G = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_MASK64 = (1 << 64) - 1


def _s64(c: int) -> int:
    """uint64 constant -> the int64 with the same bits."""
    return c - (1 << 64) if c >= (1 << 63) else c


# ------------------------------------------------------------------------------- numpy reference
def splitmix64_np(x: np.ndarray) -> np.ndarray:
    z = (x.astype(np.uint64) + np.uint64(_G))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(_M1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(_M2)
    return z ^ (z >> np.uint64(31))


def keys_np(sample_id, row: int, stream) -> np.ndarray:
    sid = np.asarray(sample_id, dtype=np.uint64)
    st = np.asarray(stream, dtype=np.uint64)
    return sid[..., None] | (np.uint64(row) << np.uint64(20)) | (st[None, :] << np.uint64(32))


def uniforms_np(seed: int, sample_id, row: int, streams) -> np.ndarray:
    """[B] sample ids x [S] streams -> [B, S] float32 in (0, 1)."""
    with np.errstate(over="ignore"):
        x = keys_np(sample_id, row, streams)
        s = splitmix64_np(np.asarray([int(seed) & _MASK64], dtype=np.uint64))
        z = splitmix64_np(splitmix64_np(x) ^ s)
    return (((z >> np.uint64(40)).astype(np.float64) + 0.5) / float(1 << 24)).astype(np.float32)


# ------------------------------------------------------------------------------- torch (GPU)
def _lsr(z, s: int):
    """Logical right shift of an int64 tensor (torch's >> is arithmetic)."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def _splitmix64(z):
    z = z + _s64(_G)
    z = (z ^ _lsr(z, 30)) * _s64(_M1)
    z = (z ^ _lsr(z, 27)) * _s64(_M2)
    return z ^ _lsr(z, 31)


def uniforms(seed: int, sample_id, row: int, streams):
    """sample_id [B] int64 tensor, streams [S] int64 tensor -> [B, S] float32 in (0, 1).
    Bit-identical to `uniforms_np` (int64 multiply wraps two's-complement on CUDA and CPU)."""
    import torch
    x = sample_id.long().unsqueeze(-1) | (int(row) << 20) | (streams.long().unsqueeze(0) << 32)
    s = _splitmix64(torch.tensor(_s64(int(seed) & _MASK64), dtype=torch.long, device=x.device))
    z = _splitmix64(_splitmix64(x) ^ s)
    return (_lsr(z, 40).double() + 0.5).div(float(1 << 24)).float()


def inverse_cdf(logits, u, temperature: float = 1.0):
    """logits [..., V] fp32 (-inf = forbidden), u [...] in (0, 1) -> index [...] (long)."""
    import torch
    p = torch.softmax(logits.float() / max(temperature, 1e-6), dim=-1)
    cdf = torch.cumsum(p, dim=-1)
    tgt = (u * cdf[..., -1]).unsqueeze(-1)
    idx = torch.searchsorted(cdf, tgt.contiguous(), right=True).squeeze(-1)
    return idx.clamp_(max=logits.shape[-1] - 1)
