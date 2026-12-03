"""Synthetic-data checks for lwcca.pwcca. Run: python tests/test_pwcca.py  (or pytest, if installed)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lwcca.pwcca import RegularisedCCA, pwcca_score, pwcca_train_dev_test  # noqa: E402

RNG = np.random.default_rng(0)
GRID = [1e-6, 1e-4, 1e-2]


def split(n):
    idx = RNG.permutation(n)
    return idx[: int(.8 * n)], idx[int(.8 * n): int(.9 * n)], idx[int(.9 * n):]


def test_rotation_gives_one():
    x = RNG.standard_normal((5000, 20))
    q, _ = np.linalg.qr(RNG.standard_normal((20, 20)))
    r = pwcca_train_dev_test(x, x @ q, *split(5000), GRID)
    assert r.test_score > 0.999


def test_independent_gives_zero():
    x, y = RNG.standard_normal((5000, 30)), RNG.standard_normal((5000, 10))
    r = pwcca_train_dev_test(x, y, *split(5000), GRID)
    assert abs(r.test_score) < 0.1


def test_known_correlations_recovered():
    n, rhos = 200000, np.array([0.9, 0.6, 0.3])
    z = RNG.standard_normal((n, 3))
    x = np.hstack([z, RNG.standard_normal((n, 2))])
    y = rhos * z + np.sqrt(1 - rhos ** 2) * RNG.standard_normal((n, 3))
    _, _, s = RegularisedCCA(x, y).fit(1e-8, 1e-8)
    assert np.allclose(s, rhos, atol=0.01)


def test_invariant_to_linear_transform_of_x():
    x = RNG.standard_normal((5000, 15))
    y = x[:, :5] @ RNG.standard_normal((5, 8)) + RNG.standard_normal((5000, 8))
    m = RNG.standard_normal((15, 15))
    a, b, _ = RegularisedCCA(x, y).fit(1e-10, 1e-10)
    a2, b2, _ = RegularisedCCA(x @ m, y).fit(1e-10, 1e-10)
    # Top canonical correlation is invariant; check via projected correlations.
    c1 = np.corrcoef(x @ a[:, 0], y @ b[:, 0])[0, 1]
    c2 = np.corrcoef(x @ m @ a2[:, 0], y @ b2[:, 0])[0, 1]
    assert abs(abs(c1) - abs(c2)) < 1e-6


def test_matches_sklearn_top_correlation():
    from sklearn.cross_decomposition import CCA
    x = RNG.standard_normal((3000, 6))
    y = x[:, :2] @ RNG.standard_normal((2, 4)) + 0.5 * RNG.standard_normal((3000, 4))
    _, _, s = RegularisedCCA(x, y).fit(1e-10, 1e-10)
    u, v = CCA(n_components=1, max_iter=5000, tol=1e-10).fit_transform(x, y)
    assert abs(s[0] - abs(np.corrcoef(u[:, 0], v[:, 0])[0, 1])) < 1e-3


def test_one_hot_labels_score_between_0_and_1():
    labels = RNG.integers(0, 20, 6000)
    y = np.eye(20)[labels]
    centres = RNG.standard_normal((20, 40))
    x = centres[labels] + 1.0 * RNG.standard_normal((6000, 40))
    r = pwcca_train_dev_test(x, y, *split(6000), GRID)
    noisy = pwcca_train_dev_test(RNG.standard_normal((6000, 40)), y, *split(6000), GRID)
    assert 0.5 < r.test_score <= 1.0 and noisy.test_score < 0.1


def test_score_on_training_data_with_tiny_eps_matches_svd():
    x, y = RNG.standard_normal((4000, 5)), RNG.standard_normal((4000, 5))
    y[:, 0] += x[:, 0]
    a, b, s = RegularisedCCA(x, y).fit(1e-12, 1e-12)
    u, v = x @ a, y @ b
    corr = [abs(np.corrcoef(u[:, i], v[:, i])[0, 1]) for i in range(5)]
    assert np.allclose(corr, s, atol=1e-6)
    assert 0 < pwcca_score(x, y, a, b) <= 1


if __name__ == '__main__':
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print(f'PASS  {name}')
            except AssertionError as e:
                failed += 1
                print(f'FAIL  {name}  {e!r}')
    raise SystemExit(failed)
