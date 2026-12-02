import importlib.util
import sys
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("test_worker_transport", Path(__file__).resolve().parents[1] / "multigpu.py")
MG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MG)


@pytest.mark.parametrize("horizon,n_codes,expected_dtype", [(240, 128, np.int8), (32768, 129, np.int64)])
def test_packed_worker_round_trip_preserves_bounds_and_timed_array_contract(monkeypatch, horizon, n_codes, expected_dtype):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(torch.cuda, "set_device", lambda rank: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda rank: "test GPU")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    outputs = {"T_hat": torch.tensor([1, horizon]), "term": torch.tensor([0, n_codes - 1]),
               "event": torch.tensor([[-1, n_codes - 1], [0, -1]]),
               "pos": torch.arange(164, dtype=torch.float32).reshape(2, 41, 1, 2), "buckets": [(0, 2)]}

    def engine(model, codebooks, **options):
        return SimpleNamespace(h_cap=horizon, V=SimpleNamespace(N_TERM=n_codes, N_EVENT=n_codes), dev="cpu",
                               broadcast_inputs=False, warmup=lambda *a, **k: 0, generate=lambda *a, **k: outputs,
                               graphs={})

    fake_package = SimpleNamespace(
        bench_baseline=SimpleNamespace(load=lambda *a: (SimpleNamespace(h_cap=horizon, model=None, cb=None), {})),
        graphs=SimpleNamespace(GraphEngine=engine), parity=SimpleNamespace(query=lambda *a, **k: (None, None, None)),
    )
    monkeypatch.setitem(sys.modules, "fastgen", fake_package)
    req, resp = Queue(), Queue()
    req.put({"shard": (0, 2), "play": 1, "seed": 42, "want_arrays": True})
    req.put(None)
    MG._worker(0, "model", "data", 2, req, resp, packed_replies=True)
    assert resp.get()["ready"] == 0
    reply = resp.get()
    assert reply["rows"] == horizon
    for name in ("term", "event"):
        assert reply["arrays"][name].dtype == expected_dtype
    assert reply["arrays"]["T_hat"].dtype == (np.int16 if horizon == 240 else np.int64)
    packed_event = reply["arrays"]["event"]
    resp.put(reply)

    reader = MG.MultiGPU.__new__(MG.MultiGPU)
    reader.packed_replies, reader.n_gpu = True, 1
    reader.req, reader.resp, reader.shards = [Queue()], resp, [(0, 2)]
    ticks = iter((1.0, 2.0))

    def clock():
        tick = next(ticks)
        if tick == 2.0:
            assert all(reply["arrays"][key].dtype == np.int64 for key in ("T_hat", "term", "event"))
        return tick

    monkeypatch.setattr(MG, "time", SimpleNamespace(perf_counter=clock))
    result = reader.query(1, 42, want_arrays=True)
    assert result["wall_s"] == 1.0
    arrays = result["parts"][0]["arrays"]
    for name in ("T_hat", "term", "event"):
        np.testing.assert_array_equal(arrays[name], outputs[name].numpy())
    np.testing.assert_array_equal(arrays["pos_frames"], outputs["pos"][:, [10, 20, 40]].numpy())
    if expected_dtype == np.int8:
        assert not np.shares_memory(packed_event, arrays["event"])
