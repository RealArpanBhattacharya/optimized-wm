"""Torch-free tests of the numpy RNG reference (`sampling.uniforms_np`)."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("fg_sampling", Path(__file__).resolve().parents[1] / "sampling.py")
SA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SA)


def test_splitmix64_known_values():
    # splitmix64 sequence from state 0 (Vigna's reference): first outputs
    out = SA.splitmix64_np(np.array([0, _G := 0x9E3779B97F4A7C15], dtype=np.uint64))
    assert int(out[0]) == 0xE220A8397B1DCDAF
    assert int(out[1]) == 0x6E789E6AA1B965F4


def test_uniforms_range_and_determinism():
    u = SA.uniforms_np(7, np.arange(1000), 3, np.arange(25))
    assert u.shape == (1000, 25) and u.dtype == np.float32
    assert (u > 0).all() and (u < 1).all()
    assert np.array_equal(u, SA.uniforms_np(7, np.arange(1000), 3, np.arange(25)))


def test_uniforms_depend_only_on_own_key():
    a = SA.uniforms_np(7, np.arange(1000), 3, np.arange(25))
    b = SA.uniforms_np(7, np.array([5, 999, 0]), 3, np.arange(25))
    assert np.array_equal(a[[5, 999, 0]], b)


def test_uniforms_distinct_and_uniform():
    u = SA.uniforms_np(1, np.arange(4000), 10, np.arange(25)).ravel()
    assert len(np.unique(u)) > 0.99 * len(u)
    hist = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
    assert np.abs(hist - 0.1).max() < 0.01
    v = SA.uniforms_np(2, np.arange(4000), 10, np.arange(25)).ravel()
    assert abs(np.corrcoef(u, v)[0, 1]) < 0.02
    w = SA.uniforms_np(1, np.arange(4000), 11, np.arange(25)).ravel()
    assert abs(np.corrcoef(u, w)[0, 1]) < 0.02
