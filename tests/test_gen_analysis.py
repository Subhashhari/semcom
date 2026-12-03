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


import consistency_report as cr  # noqa: E402


def test_auroc_matches_the_pairwise_definition_with_ties():
    rng = np.random.default_rng(5)
    s = rng.integers(0, 5, 60).astype(float)
    pos = rng.random(60) < 0.4
    p, n = s[pos], s[~pos]
    want = ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))
    assert np.isclose(cr.auroc(s, pos), want)
    assert cr.auroc(np.arange(10.0), np.arange(10) >= 5) == 1.0


def test_crc_threshold_keeps_the_bound_and_is_the_largest():
    rng = np.random.default_rng(6)
    score = rng.random(400)
    wrong = rng.random(400) < score * 0.4  # high scores fail more often
    a = 0.05
    t = cr.crc_threshold(score, wrong, a)
    n = len(score)
    risk = lambda t_: ((score <= t_) & wrong).mean()  # noqa: E731
    assert n / (n + 1) * risk(t) + 1 / (n + 1) <= a
    nxt = np.sort(score)[np.searchsorted(np.sort(score), t, side="right")]
    assert n / (n + 1) * risk(nxt) + 1 / (n + 1) > a


def test_pair_dump_cuts_every_file_to_the_same_images(tmp_path):
    import pair_dump as pd
    img = np.arange(6 * 3 * 2 * 2, dtype=np.uint8).reshape(6, 3, 2, 2)
    np.savez(tmp_path / "orig.npz", image=img, index=np.array([10, 20, 30, 40, 50, 60]), label=np.arange(6))
    np.savez(tmp_path / "sub.npz", recon=img[[4, 1]], index=np.array([50, 20]))
    np.savez(tmp_path / "full.npz", recon=img + 1, index=np.array([10, 20, 30, 40, 50, 60]))
    pd.main([str(tmp_path / "out"), str(tmp_path / "orig.npz"), str(tmp_path / "sub.npz"),
             f"a__0={tmp_path / 'sub.npz'}", f"b__0={tmp_path / 'full.npz'}"])
    o, a, b = (np.load(tmp_path / "out" / f) for f in ("_original.npz", "a__0.npz", "b__0.npz"))
    assert (o["index"] == [50, 20]).all() and (o["label"] == [4, 1]).all()
    assert (a["recon"] == o["image"]).all() and (b["recon"] == o["image"] + 1).all()
