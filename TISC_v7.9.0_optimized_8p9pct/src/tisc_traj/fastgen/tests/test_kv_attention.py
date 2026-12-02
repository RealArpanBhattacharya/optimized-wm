"""Optional CUDA or Triton-interpreter regressions for the experimental KV backends."""
import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture
def runtime():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    path = Path(__file__).resolve().parents[1] / "kernels.py"
    spec = importlib.util.spec_from_file_location("fg_kernels", path)
    kernels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels)
    return torch, kernels, device


@pytest.mark.parametrize("cache_dtype", ["bfloat16", "float8_e4m3fn"])
def test_shared_prefix_and_mode_switch(runtime, cache_dtype):
    torch, kernels, device = runtime
    if cache_dtype == "float8_e4m3fn" and device == "cuda" \
            and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires CUDA compute capability 8.9 or newer")
    g = torch.Generator().manual_seed(2026)
    slots, heads, cap, dh, samples, p = 3, 2, 34, 64, 2, 5
    shape = (slots * samples, heads, cap, dh)
    q = torch.randn(*shape[:2], dh, generator=g).to(device=device, dtype=torch.bfloat16)
    dtype = getattr(torch, cache_dtype)
    main = [torch.randn(shape, generator=g).to(device=device, dtype=dtype) for _ in range(2)]
    prefix = [x[:slots, :, :p + 1].clone() for x in main]
    replicated = [x.clone() for x in main]
    for private, shared, reference in zip(main, prefix, replicated):
        reference[:, :, :p] = shared.float().repeat(samples, 1, 1, 1)[:, :, :p].to(dtype)
        private[:, :, :p].fill_(float("nan"))
    count = torch.tensor(p, device=device, dtype=torch.int32)
    n = torch.tensor([0], device=device)
    for row in (0, p - 1, p, 31, 32):
        n.fill_(row)
        expected = kernels.decode_attention(q, *replicated, n)
        actual = kernels.decode_attention(q, *main, n, prefix=prefix, prefix_rows=count)
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)
        count.zero_()
        unshared = kernels.decode_attention(q, *replicated, n, prefix=prefix, prefix_rows=count)
        torch.testing.assert_close(expected, unshared, atol=0, rtol=0)
        count.fill_(p)


def test_fp8_cache_write_saturates(runtime):
    torch, kernels, device = runtime
    if device == "cuda" and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires CUDA compute capability 8.9 or newer")
    m, h, t, d = 3, 2, 6, 64
    levels = torch.tensor([-512, -448, -128, -2, -0.125, 0, 0.125, 2, 128, 448, 512, 1024],
                          device=device, dtype=torch.bfloat16)
    qkv = levels[torch.arange(m * 3 * h * d, device=device) % len(levels)].reshape(m, 3, h, d)
    _, k, v = qkv.unbind(1)
    K = torch.zeros(m, h, t, d, device=device, dtype=torch.float8_e4m3fn)
    V = torch.zeros_like(K)
    n = torch.tensor([3], device=device)
    kernels.store_kv_row(k, -v, K, V, n)
    for cache, projected in ((K, k), (V, -v)):
        expected = projected.clamp(-448, 448).to(cache.dtype).float()
        torch.testing.assert_close(cache[:, :, 3].float(), expected, rtol=0, atol=0)
        assert not cache[:, :, :3].float().any()
        assert not cache[:, :, 4:].float().any()


@pytest.mark.parametrize("shared", [False, True])
def test_indexed_cache_tracks_surviving_futures(runtime, shared):
    torch, kernels, device = runtime
    g = torch.Generator().manual_seed(44)
    capacity, slots, heads, t, d = 6, 3, 2, 9, 64
    shape = (capacity, slots, heads, t, d)
    cache = [torch.randn(shape, generator=g).to(device=device, dtype=torch.bfloat16) for _ in range(2)]
    reference = [x.clone() for x in cache]
    prefix = None
    prefix_rows = None
    if shared:
        prefix = [x[0, :, :, :5].clone() for x in cache]
        prefix_rows = torch.tensor(4, device=device, dtype=torch.int32)
        for packed, bank, expected in zip(cache, prefix, reference):
            packed[:, :, :, :4].fill_(float("nan"))
            expected[:, :, :, :4] = bank[:, :, :4]

    for row, ids in zip((4, 5, 6), ([0, 1, 2, 3, 4, 5], [5, 3, 1, 6], [1, 6])):
        n = torch.tensor([row], device=device)
        gid = torch.tensor(ids, device=device)
        active = gid < capacity
        shape = (len(ids) * slots, heads, d)
        q, k, v = (torch.randn(shape, generator=g).to(device=device, dtype=torch.bfloat16) for _ in range(3))
        kcache, vcache = (x.flatten(0, 1) for x in cache)
        kernels.store_kv_row(k, v, kcache, vcache, n, gid=gid, cache_slots=slots)
        for target, row_values in zip(reference, (k, v)):
            target[gid[active], :, :, row] = row_values.view(len(ids), slots, heads, d)[active]

        valid_q = q.view(len(ids), slots, heads, d)[active].flatten(0, 1)
        valid_cache = [x[gid[active]].flatten(0, 1) for x in reference]
        expected = kernels.decode_attention(valid_q, *valid_cache, n)
        actual = kernels.decode_attention(q, kcache, vcache, n, prefix=prefix,
                                          prefix_rows=prefix_rows, gid=gid, cache_slots=slots)
        actual = actual.view(len(ids), slots, heads, d)
        torch.testing.assert_close(actual[active].flatten(0, 1), expected, rtol=0, atol=0)
        torch.testing.assert_close(actual[~active], torch.zeros_like(actual[~active]))
    for actual, expected in zip(cache, reference):
        # The stable cache keeps private rows at their original future IDs.
        torch.testing.assert_close(actual[:, :, :, 4:], expected[:, :, :, 4:], rtol=0, atol=0)
