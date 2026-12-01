"""Tests for the analysis-suite helpers in scripts/gen_analysis that carry statistics."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "gen_analysis"))
import extra_metrics as em  # noqa: E402


def _unbiased_mmd(x, y, kern):
    n = len(x)
    kxx, kyy, kxy = kern(x, x), kern(y, y), kern(x, y)
    off = ~np.eye(n, dtype=bool)
    return kxx[off].mean() + kyy[off].mean() - 2 * kxy.mean()


def test_mmd_u_matches_the_unbiased_estimator():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 8)), rng.normal(0.5, 1, size=(40, 8))
    for kern in (em.poly_kernel, lambda a, b: em.rbf_kernel(a, b, 2.0)):
        got = em.mmd_u(kern(x, x), kern(y, y), kern(x, y))
        assert np.isclose(got, _unbiased_mmd(x, y, kern))


def test_mmd_u_on_a_resample_without_repeats_is_the_subset_estimate():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(30, 5)), rng.normal(size=(30, 5)) * 1.5
    k = em.poly_kernel
    idx = rng.permutation(30)[:17]
    got = em.mmd_u(k(x, x), k(y, y), k(x, y), idx)
    assert np.isclose(got, _unbiased_mmd(x[idx], y[idx], k))


def test_mmd_u_ignores_copies_of_one_image_within_a_set():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(20, 4)), rng.normal(size=(20, 4))
    k = em.poly_kernel
    idx = np.array([0, 0, 0, 1, 2])  # a resample with repeats: no x_0-with-itself term may enter
    got = em.mmd_u(k(x, x), k(y, y), k(x, y), idx)
    xs, ys = x[idx], y[idx]
    same = idx[:, None] == idx[None, :]
    want = k(xs, xs)[~same].mean() + k(ys, ys)[~same].mean() - 2 * k(xs, ys).mean()
    assert np.isclose(got, want)


def test_mmd_is_near_zero_for_one_distribution_and_positive_for_two():
    rng = np.random.default_rng(3)
    x, y, z = rng.normal(size=(300, 6)), rng.normal(size=(300, 6)), rng.normal(1.0, 1, size=(300, 6))
    k = lambda a, b: em.rbf_kernel(a, b, 3.0)  # noqa: E731
    same = em.mmd_u(k(x, x), k(y, y), k(x, y))
    diff = em.mmd_u(k(x, x), k(z, z), k(x, z))
    assert abs(same) < 0.01 < diff


def test_fid_is_zero_for_identical_features_and_grows_with_a_shift():
    rng = np.random.default_rng(4)
    f = rng.normal(size=(500, 4))
    assert abs(em.fid(f, f)) < 1e-6
    assert em.fid(f, f + 1.0) > 3.9
