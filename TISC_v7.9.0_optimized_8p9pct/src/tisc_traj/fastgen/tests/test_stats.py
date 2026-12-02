"""Torch-free: `python -m pytest src/tisc_traj/fastgen/tests -q` (laptop venv)."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("fg_stats", Path(__file__).resolve().parents[1] / "stats.py")
ST = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ST)


def test_work_hand_example():
    # lengths (P = 0) 1, 2, 4: lockstep 3 * 4 = 12 sample-rows; compact 7.
    w = ST.work([1, 2, 4], P=0)
    assert w["rows_serial"] == 4 and w["lockstep"] == 12 and w["compact"] == 7
    # alive per row = 3, 2, 1, 1 -> buckets (floor 1 not used: floor 8) = 8 each -> 32
    assert w["bucket"] == 32
    # kv rows read: sum over samples of 0 + 1 + ... + (L - 1) = 0 + 1 + 6
    assert w["kv_rows"] == 7


def test_work_prefix_and_equal_lengths():
    w = ST.work([10] * 16, P=5)
    assert w["rows_serial"] == 15 and w["lockstep"] == w["compact"] == 240
    assert w["lockstep_over_compact"] == 1.0 and w["bucket"] == 240      # 16 is a power of two


def test_bucket():
    assert ST._bucket(np.array([0, 1, 8, 9, 300])).tolist() == [0, 8, 8, 16, 512]


def test_summarise_lengths_only():
    rep = {"lengths": [{"plays": [{"i": 3, "T_true": 40, "T_hat": [30, 40, 50], "term": [1, 1, 1],
                                   "nonterm": [0, 0, 0], "wall_n_s": 9.0}]}]}
    s = ST.summarise_stage0(rep)["lengths"]
    assert s["pooled_T"]["max"] == 50 and s["per_play"][0]["rows_serial"] == 55


def _fake(rng, n=400, shift=0.0):
    T = rng.integers(20, 80, n)
    term = rng.integers(1, 10, n)
    ev = np.where(rng.random((n, 60)) < 0.05, rng.integers(1, 15, (n, 60)), 0)
    pf = rng.normal(shift, 1.0, (n, 3, 23, 2))
    return ST.rollout_summary(T, term, ev, pf)


def test_compare_identical_is_zero():
    a = _fake(np.random.default_rng(0))
    c = ST.compare(a, a)
    assert all(v == 0 for v in c.values())


def test_gate_detects_shift():
    rng = np.random.default_rng(1)
    plays = []
    for _ in range(5):
        A, B, C = _fake(rng), _fake(rng), _fake(rng, shift=0.5)
        plays.append({"AB": ST.compare(A, B), "AC": ST.compare(A, C), "BC": ST.compare(B, C)})
    g = ST.gate_stage2(plays)
    assert not g["metrics"]["pos_mean_yd_f10"]["pass"]
    assert g["metrics"]["term_tv"]["pass"]          # same distribution -> within the floor


def test_ks():
    assert ST._ks(np.array([1, 2, 3]), np.array([1, 2, 3])) == 0.0
    assert ST._ks(np.array([0, 0]), np.array([1, 1])) == 1.0


# ---------------------------------------------------------------- gate_v2 (the distribution gate)
def _fake_arm(rng, play_rng_seed: int, n: int = 300, len_shift: float = 0.0, pos_shift: float = 0.0) -> dict:
    """One run of one synthetic play: the play's parameters come from `play_rng_seed` (shared by its arms),
    the samples from `rng` (independent per arm)."""
    pr = np.random.default_rng(play_rng_seed)
    lam, p_term = pr.uniform(30, 70), pr.dirichlet(np.ones(ST.N_TERM))
    p_ev, mu = pr.dirichlet(np.ones(ST.N_EVENT)), pr.normal(0, 10, size=(len(ST.FRAMES), 4, 2))
    T = np.maximum(1, rng.poisson(lam + len_shift, n))
    term = rng.choice(ST.N_TERM, n, p=p_term)
    event = np.where(rng.random((n, 80)) < 0.05, rng.choice(ST.N_EVENT, (n, 80), p=p_ev), 0)
    pos = mu[None] + pos_shift + rng.normal(0, 3, size=(n, len(ST.FRAMES), 4, 2))
    return ST.rollout_summary(T, term, event, pos)


def _fake_gate(seed: int, n_plays: int = 40, **shift) -> dict:
    rng = np.random.default_rng(seed)
    plays = [{"i": j, "R1": _fake_arm(rng, 1000 * seed + j), "R2": _fake_arm(rng, 1000 * seed + j),
              "C": _fake_arm(rng, 1000 * seed + j, **shift)} for j in range(n_plays)]
    return ST.gate_v2(plays, n_perm=2000, seed=seed)


def test_gate_v2_false_fail_rate_under_h0():
    # identical distributions: family-wise false-fail rate must be <= alpha (Holm: below it). 60 gates:
    # Binomial(60, 0.05) has mean 3; >= 9 fails would be ~0.5% likely under a correct gate.
    fails = sum(not _fake_gate(s)["all_pass"] for s in range(60))
    assert fails <= 8, fails


def test_gate_v2_detects_shifts():
    g = _fake_gate(7, len_shift=2.0)                     # +2 rows on a ~50-row mean
    assert not g["all_pass"] and "len_mean" in g["failed"]
    g = _fake_gate(8, pos_shift=0.5)                     # 0.5 yd on every player, spread 3 yd
    assert not g["all_pass"] and any(k.startswith("pos_mean") for k in g["failed"])


def test_gate_v2_identical_candidate_never_fails():
    rng = np.random.default_rng(0)
    plays = []
    for j in range(20):
        a = _fake_arm(rng, j)
        plays.append({"i": j, "R1": a, "R2": _fake_arm(rng, j), "C": a})
    assert ST.gate_v2(plays, n_perm=2000)["all_pass"]


def test_holm():
    assert ST._holm({"a": 0.001, "b": 0.02, "c": 0.04}, 0.05) == {"a": True, "b": True, "c": True}
    assert ST._holm({"a": 0.001, "b": 0.03, "c": 0.04}, 0.05) == {"a": True, "b": False, "c": False}
