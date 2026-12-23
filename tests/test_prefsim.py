import numpy as np

from prefsim import designs as dz
from prefsim.model import Config, fisher_info, fit_map, make_catalog, make_shopper, option_feats


def _lse(Z, th):
    u = Z @ th
    return u.max() + np.log(np.exp(u - u.max()).sum())


def test_fisher_equals_hessian_of_log_partition():
    # For MNL, Fisher info = Hessian of log sum_k exp(z_k . theta) (leave row z=0 included)
    rng = np.random.default_rng(0)
    cfg = Config()
    X, th = make_catalog(rng, cfg), make_shopper(rng, cfg)
    for k in (2, 5):
        Z = option_feats(X, rng.choice(30, k, replace=False))
        h, d = 1e-4, cfg.d
        H = np.zeros((d, d))
        for a in range(d):
            for b in range(d):
                ea, eb = np.eye(d)[a] * h, np.eye(d)[b] * h
                H[a, b] = (_lse(Z, th + ea + eb) - _lse(Z, th + ea - eb) - _lse(Z, th - ea + eb)
                           + _lse(Z, th - ea - eb)) / (4 * h * h)
        assert np.allclose(fisher_info(Z, th), H, atol=1e-5)


def test_frank_wolfe_converges_and_beats_uniform():
    rng = np.random.default_rng(1)
    cfg = Config()
    X, th = make_catalog(rng, cfg), make_shopper(rng, cfg)
    P = dz.all_pairs(30)
    D, info = dz.a_optimal_static_design(X, th, P, 1 / 300)
    assert info["converged"] and info["rel_gap"] < 1e-5
    assert abs(D.sum() - 1) < 1e-12 and (D >= 0).all()
    Is = dz.pair_fishers(X, th, P)
    f = lambda w: np.trace(np.linalg.inv(np.eye(4) / 300 + np.tensordot(w, Is, 1)))
    assert f(D) < f(np.full(len(P), 1 / len(P)))
    # no single vertex or random design beats the FW solution
    for _ in range(50):
        w = rng.dirichlet(np.ones(len(P)) * 0.1)
        assert f(D) <= f(w) + 1e-9


def test_greedy_and_exhaustive_shapes():
    rng = np.random.default_rng(2)
    cfg = Config()
    X, th = make_catalog(rng, cfg), make_shopper(rng, cfg)
    S = dz.greedy_subset(X, th, np.eye(4), 10, dz.score_A)
    assert len(set(S)) == 10
    ex = dz.AdaptiveExhaustiveRule(X, "A", k=2).propose(0, th, np.eye(4), None)
    gr = dz.greedy_subset(X, th, np.eye(4), 2, dz.score_A)
    s_ex = dz.score_A(np.eye(4) + fisher_info(option_feats(X, ex), th))
    s_gr = dz.score_A(np.eye(4) + fisher_info(option_feats(X, gr), th))
    assert s_ex >= s_gr - 1e-12


def test_map_fit_recovers_theta_with_lots_of_data():
    rng = np.random.default_rng(3)
    cfg = Config()
    X, th = make_catalog(rng, cfg), make_shopper(rng, cfg)
    S = np.array([rng.choice(30, 3, replace=False) for _ in range(5000)])
    Zs = option_feats(X, S)
    u = Zs @ th
    p = np.exp(u - u.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    cs = (p.cumsum(1) < rng.random((len(S), 1))).sum(1)
    est = fit_map(Zs, cs, np.zeros(4), 1.0, iters=20)
    assert np.linalg.norm(est - th) < 0.15
