import numpy as np

from prefsim.model import Config, make_catalog, make_shopper
from prefsim.realdata import real_world, FEATURES


def test_real_catalog_shape_and_standardization():
    w = real_world()
    X = w["X"]
    assert X.shape == (w["n"], len(FEATURES)) == (199, 10)
    assert np.allclose(X.mean(0), 0, atol=1e-8)
    assert np.allclose(X.std(0, ddof=1), 1, atol=1e-8)


def test_theta_star_signs_and_norm():
    w = real_world()
    th = w["theta_star"]
    assert th[0] == -1.5                                  # price weight fixed negative
    assert np.isclose(np.linalg.norm(th[1:]), 1.0)        # attribute part has unit norm
    assert th[FEATURES.index("horsepower")] > 0           # sanity: more power is valued


def test_world_switch_uses_real_catalog_and_default_is_synthetic():
    rng = np.random.default_rng(0)
    cfg = Config(d=10, extra={"world": "autos"})
    X = make_catalog(rng, cfg)
    th = make_shopper(rng, cfg)
    assert X.shape == (30, 10)
    assert th[0] < 0
    # every catalog row is an actual car from the pool
    pool = real_world()["X"]
    assert all(np.any(np.all(np.isclose(pool, row), axis=1)) for row in X)
    # default world is unchanged (synthetic Gaussian features, d=4)
    Xs = make_catalog(np.random.default_rng(0), Config())
    assert Xs.shape == (30, 4) and not np.allclose(Xs, pool[:30, :4])
