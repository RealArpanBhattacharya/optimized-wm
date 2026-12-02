import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def source_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))


def test_fp8_projection_packs_finite_values_and_traces_cuda_shapes():
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode
    from fastgen.fp8_projection import quantize, scaled_mm

    x = torch.tensor([[0.0, 1.0, -2.0, 448.0, -448.0]])
    packed, scale = quantize(x)
    torch.testing.assert_close(packed.float() * scale, x)
    packed, scale = quantize(torch.zeros_like(x))
    assert scale > 0
    assert torch.isfinite(packed.float()).all()
    assert not packed.float().any()

    with FakeTensorMode():
        a = torch.empty(26000, 320, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(1728, 320, device="cuda", dtype=torch.bfloat16)
        packed, scale = quantize(w)
        output = scaled_mm(a, packed.contiguous().t(), scale)
        assert output.shape == (26000, 1728)
        assert output.dtype == torch.float32


def test_plain_rollout_core_matches_general_graph_without_interventions():
    torch = pytest.importorskip("torch")
    from fastgen.graphs import GraphEngine

    ge = GraphEngine.__new__(GraphEngine)
    ge._slot_to_player = None
    ge.stable_kv = False
    ge.E, ge.dev, ge.V = 3, "cpu", None
    ge.s_r = torch.tensor([2])
    ge.s_seed, ge.s_invt, ge.s_R = torch.tensor(17), torch.tensor(1.2), torch.zeros(1, dtype=torch.long)
    ge.t_ev_mask = torch.ones(4, 3, 3, dtype=torch.bool)
    ge.t_term_mask = torch.ones(4, 3, 3, dtype=torch.bool)
    ge.t_term_mask[2, 1, 0] = False
    ge.t_f_ev = torch.full((4,), -1)
    ge.trans = torch.tensor([[0, 1, 2], [1, 1, 2], [2, 2, 2]])
    b = 5
    random = torch.Generator().manual_seed(213)
    heads = {"player": torch.randn(b, 2, 7, generator=random),
             "ball": torch.randn(b, 7, generator=random), "event": torch.randn(b, 3, generator=random)}
    ge.fe = SimpleNamespace(ls=0, player_slots=[1, 2], ball=0, bad_agents=torch.zeros(3, 7, dtype=torch.bool),
                            streams_agents=torch.arange(3), streams_ev=torch.tensor([31]),
                            streams_term=torch.tensor([32]), C_agents=torch.randn(3, 7, 2, generator=random),
                            heads=lambda _: heads, readout=lambda _x, _saved, emission, _b: emission)
    ge.eng = SimpleNamespace(emission=lambda row, _constants: row["emit_pos"][:, :, 0])
    ge._grid = lambda _: None
    ge._last = lambda _, _b: (None, None)
    st = {"alive": torch.tensor([True, True, False, True, False]), "sid": torch.arange(b), "gid": torch.arange(b),
          "pos_now": torch.randn(b, 3, 2, generator=random), "cur_phase": torch.tensor([0, 1, 2, 0, 1]),
          "ident": None, "aux": None, "T_hat": torch.full((b,), 4), "term": torch.zeros(b, dtype=torch.long)}
    ge.h = {"tokens": torch.full((b, 4, 3), 4), "ok": torch.zeros(b, 4, 3, dtype=torch.bool),
            "pos": torch.ones(b, 5, 3, 2), "event": torch.ones(b, 4, dtype=torch.long),
            "phase": torch.ones(b, 5, dtype=torch.long)}

    general = ge._core(st, [], forced=False)
    plain = ge._core(st, [], forced=False, plain=True)
    assert plain.keys() == general.keys()
    for key in general:
        torch.testing.assert_close(plain[key], general[key], rtol=0, atol=0)


def test_fused_agent_sampler_respects_slot_mapping_and_masks():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from fastgen.graphs import _icdf
    from fastgen.sample_agents import make_slot_map, sample_agents

    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    random = torch.Generator(device=device).manual_seed(123)
    slots = torch.tensor([2, 0], device=device)
    player = torch.randn(11, 2, 53, device=device, generator=random)
    ball = torch.randn(11, 53, device=device, generator=random)
    bad = torch.zeros(3, 53, dtype=torch.bool, device=device)
    bad[0, 39:] = True
    bad[1, 5:11] = True
    bad[2, ::4] = True
    u = torch.rand(11, 3, device=device, generator=random)
    inv_t = torch.tensor(0.8, device=device)
    logits = torch.stack((player[:, 1], ball, player[:, 0]), dim=1).masked_fill(bad, float("-inf"))
    slot_map = make_slot_map(slots, 3)
    torch.testing.assert_close(sample_agents(player, ball, slot_map, bad, u, inv_t), _icdf(logits, u, inv_t))
