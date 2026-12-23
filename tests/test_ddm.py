import numpy as np

from prefsim import ddm


def test_survival_series_matches_closed_form_mean():
    # the series is only conditionally convergent at t = 0, so start at 1e-3 where S = 1 to many digits
    ts = np.linspace(1e-3, 40, 200001)
    for v in (0.0, 0.7, 3.0):
        S = ddm.dt_survival(ts, v)
        assert abs(S[0] - 1) < 1e-9
        assert abs(1e-3 + np.trapezoid(S, ts) - ddm.mean_dt(v)) < 2e-4


def test_navarro_fuss_density_integrates_to_choice_probs_and_factorizes():
    ts = np.linspace(1e-4, 30, 300001)
    for v in (-1.0, 0.0, 0.4, 2.5):
        pu = np.trapezoid(np.exp(ddm.wiener_logpdf(ts, 1, v)), ts)
        pl = np.trapezoid(np.exp(ddm.wiener_logpdf(ts, -1, v)), ts)
        assert abs(pu - ddm.p_upper(v)) < 1e-4 and abs(pl - (1 - ddm.p_upper(v))) < 1e-4
        t = np.array([0.02, 0.4, 2.0])
        for y in (1, -1):
            assert np.allclose(ddm.wiener_logpdf(t, y, v), y * v - v * v * t / 2 + ddm.log_h(t, 1.0), atol=1e-10)


def test_exact_sampler_matches_closed_forms():
    rng = np.random.default_rng(0)
    n = 40000
    for v in (0.0, 1.0, 3.0):
        y, t = ddm.sample_ddm(np.full(n, v), rng.random(n), rng.random(n))
        assert abs((y > 0).mean() - ddm.p_upper(v)) < 4 * np.sqrt(0.25 / n)
        assert abs(t.mean() - ddm.mean_dt(v)) < 4 * t.std() / np.sqrt(n)


def test_fisher_informations_by_monte_carlo():
    rng = np.random.default_rng(1)
    n = 60000
    for v in (0.0, 1.5):
        y, t = ddm.sample_ddm(np.full(n, v), rng.random(n), rng.random(n))
        score = y - t * v                               # d/dv log p(y, t | v), a = 1
        assert abs(score.mean()) < 0.02
        assert abs(score.var() / ddm.info_joint(v) - 1) < 0.05
        sc = 2 * ((y + 1) / 2 - ddm.p_upper(v))
        assert abs(sc.var() / ddm.info_choice(v) - 1) < 0.08


def _data(n=80, d=4, seed=2):
    rng = np.random.default_rng(seed)
    th = rng.normal(size=d)
    DX = rng.normal(size=(n, d)) * 1.4
    V = DX @ th
    y, dt = ddm.sample_ddm(V, rng.random(n), rng.random(n))
    return th, DX, y, dt + ddm.T0_DEFAULT


def test_full_ddm_map_is_stationary_point_of_navarro_fuss_posterior():
    th, DX, y, rt = _data()
    est = ddm.FullDDM(4)
    for t in range(len(y)):
        est.update(DX[t], y[t], rt[t])
    f = lambda x: 0.5 * x @ x - ddm.wiener_logpdf(rt - ddm.T0_DEFAULT, y, DX @ x).sum()
    h = 1e-5
    g = np.array([(f(est.theta + h * e) - f(est.theta - h * e)) / (2 * h) for e in np.eye(4)])
    assert np.abs(g).max() < 1e-4


def test_choice_and_threshold_estimators_reach_stationary_points():
    th, DX, y, rt = _data(seed=3)
    ch, tr = ddm.ChoiceOnly(4), ddm.Threshold(4)
    for t in range(len(y)):
        ch.update(DX[t], y[t], rt[t]); tr.update(DX[t], y[t], rt[t])
    p = 1 / (1 + np.exp(-2 * DX @ ch.theta))
    g = ch.theta - 2 * DX.T @ ((y + 1) / 2 - p)
    assert np.abs(g).max() < 1e-6
    S = (rt > np.median(rt)).astype(float)
    _, g = tr._f_g(tr.phi, DX, y.astype(float), S)
    assert np.abs(g).max() < 1e-4
    assert np.linalg.norm(tr.theta - th) < 1.5 * np.linalg.norm(th)


def test_profile_a_estimate_recovers_true_a():
    rng = np.random.default_rng(4)
    th = np.array([-1.5, 0.5, 0.3, -0.2])
    DX = rng.normal(size=(1500, 4)) * 1.4
    y, dt = ddm.sample_ddm(DX @ th, rng.random(1500), rng.random(1500))
    est = ddm.FullDDM(4, a=0.5, estimate_a=True)
    for t in range(1500):
        est.update(DX[t], y[t], dt[t] + ddm.T0_DEFAULT)
    assert abs(est.a_hat - 1.0) < 0.1
