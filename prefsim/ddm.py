"""Task 6: response times from a drift-diffusion model (DDM), pairs only, NO outside option.

Shopper model (assumed, not estimated from data):
  * question = pair (i, j), dx = x_i - x_j, utility gap v = theta*' dx  (the drift)
  * evidence X_s starts at 0, dX = v ds + dW (unit noise), absorbing barriers +a (pick i) and -a (pick j)
  * y = +1 if +a is hit first (pick i), -1 otherwise; decision time DT = first-passage time; RT = DT + t0
  Defaults a = 1, t0 = 0.3 (both known to the estimators unless stated otherwise).

Closed forms (unbiased start, symmetric barriers):
  P(y=+1 | v)  = 1 / (1 + exp(-2 a v))
  E[DT | v]    = (a / v) tanh(a v)            (-> a^2 as v -> 0)
  The DT distribution does not depend on which barrier is hit. Its survival function is a fast series
  (derived from the driftless exit-time density, odd k only, lam_k = k^2 pi^2 / (8 a^2)):
      S(t | v) = cosh(a v) * pi / (2 a^2) * sum_{k odd} k sin(k pi / 2) exp(-(lam_k + v^2/2) t) / (lam_k + v^2/2)
  so (y, DT) can be drawn EXACTLY: y from a uniform u1, DT by inverting S at a second uniform u2.
  This also gives common random numbers: every rule/estimator uses the same (u1, u2) at step t.

Likelihood. The Wiener first-passage density (Navarro & Fuss 2009) for barrier separation A = 2a, start
w = 1/2 factorizes as
      p(y, t | v) = exp(y a v - v^2 t / 2) * h(t; a),     h(t; a) = f(t / (4 a^2) | 0, 1, 1/2) / (4 a^2),
and h does not depend on v. So with a and t0 known, the log-likelihood is QUADRATIC in theta:
      log p = a y theta'dx - (t/2) (theta'dx)^2 + const
and the MAP under a N(0, I) prior is  theta_hat = (I + sum t_n dx_n dx_n')^{-1} a sum y_n dx_n.
`wiener_logpdf` implements the Navarro-Fuss series; tests check it against this factorization.

Fisher information of one pair (per unit dx dx'):
  choice only (logistic with scale 2a):   a^2 / cosh^2(a v)
  joint (choice, RT) under the DDM:       E[DT | v] = (a / v) tanh(a v)
  Both equal a^2 at v = 0; the joint one decays like a/|v| instead of exponentially.
"""
import math
from statistics import NormalDist

import numpy as np

A_DEFAULT = 1.0
T0_DEFAULT = 0.3
N_SERIES = 200          # odd terms in the survival series (k = 1, 3, ..., 399)


# ---------------- closed forms ----------------
def p_upper(v, a=A_DEFAULT):
    return 1.0 / (1.0 + np.exp(-2.0 * a * np.asarray(v, float)))


def mean_dt(v, a=A_DEFAULT):
    v = np.abs(np.asarray(v, float))
    small = v * a < 1e-6
    out = np.where(small, a * a, a * np.tanh(a * v) / np.where(small, 1.0, v))
    return out


def info_choice(v, a=A_DEFAULT):
    """Fisher information of the choice alone, per unit dx dx'."""
    return a * a / np.cosh(np.clip(a * np.asarray(v, float), -300, 300)) ** 2


def info_joint(v, a=A_DEFAULT):
    """Fisher information of (choice, decision time) under the DDM, per unit dx dx'."""
    return mean_dt(v, a)


# ---------------- exact sampler ----------------
def dt_survival(t, v, a=A_DEFAULT, n_terms=N_SERIES):
    """P(DT > t | v), broadcast over t and v."""
    t = np.asarray(t, float)[..., None]
    v = np.abs(np.asarray(v, float))[..., None]
    k = 2.0 * np.arange(n_terms) + 1.0
    sgn = np.where(np.arange(n_terms) % 2 == 0, 1.0, -1.0)          # sin(k pi / 2) for odd k
    rate = k * k * np.pi ** 2 / (8 * a * a) + v * v / 2
    # cosh(a v) * exp(-v^2 t / 2) combined in log space to avoid overflow for large |v|
    logc = a * v + np.log1p(np.exp(-2 * a * v)) - np.log(2.0)
    terms = sgn * k / rate * np.exp(logc - rate * t)
    return np.pi / (2 * a * a) * terms.sum(-1)


def dt_quantile(u, v, a=A_DEFAULT, iters=45):
    """Inverse CDF of DT given v, by bisection on the survival function: returns t with P(DT <= t) = u."""
    u = np.asarray(u, float)
    v = np.broadcast_to(np.asarray(v, float), u.shape)
    lo = np.full(u.shape, 1e-4 * a * a)
    hi = np.full(u.shape, 40.0 * a * a)
    target = 1.0 - u
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = dt_survival(mid, v, a) > target         # survival still above target -> t too small
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    return 0.5 * (lo + hi)


def sample_ddm(v, u1, u2, a=A_DEFAULT):
    """Exact draw of (y, DT) from pre-drawn uniforms (u1 -> choice, u2 -> decision time)."""
    y = np.where(np.asarray(u1) < p_upper(v, a), 1, -1)
    return y, dt_quantile(u2, v, a)


def euler_ddm(v, n, a=A_DEFAULT, dt=1e-4, rng=None, t_max=20.0):
    """Euler-Maruyama simulation of the DDM, used ONLY to verify the exact sampler."""
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.zeros(n)
    t = np.zeros(n)
    y = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    sd = math.sqrt(dt)
    steps = 0
    while alive.any() and steps * dt < t_max:
        idx = np.flatnonzero(alive)
        x[idx] += v * dt + sd * rng.standard_normal(len(idx))
        t[idx] += dt
        up, dn = x[idx] >= a, x[idx] <= -a
        y[idx[up]], y[idx[dn]] = 1, -1
        alive[idx[up | dn]] = False
        steps += 1
    return y, t


# ---------------- alternative RT process (robustness) ----------------
# RT = t0 + LogNormal(log m(|v|), LN_SIGMA), m(|v|) = LN_M0 * exp(-LN_KAPPA |v|): median decreasing in |v|.
# LN_M0 and LN_KAPPA roughly match the DDM's median DT at v = 0 and v = 2 (a = 1); see ddm_experiments.check_ddm.
LN_M0, LN_KAPPA, LN_SIGMA = 0.75, 0.32, 0.5
_ND = NormalDist()


def lognormal_dt(v, u2):
    z = np.array([_ND.inv_cdf(min(max(float(q), 1e-12), 1 - 1e-12)) for q in np.ravel(u2)]).reshape(np.shape(u2))
    return LN_M0 * np.exp(-LN_KAPPA * np.abs(v) + LN_SIGMA * z)


# ---------------- Navarro & Fuss (2009) Wiener first-passage-time density ----------------
def _nf_log_f(u, w, eps=1e-10):
    """log f(u | v=0, A=1, w): density of hitting the LOWER barrier at normalized time u = t / A^2,
    start at w*A. Chooses the small- or large-time series per element by the Navarro-Fuss term counts."""
    u = np.asarray(u, float)
    out = np.empty_like(u)
    # term counts
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = np.where(np.pi * u * eps < 1,
                      np.maximum(np.sqrt(np.maximum(-2 * np.log(np.pi * u * eps) / (np.pi ** 2 * u), 0)),
                                 1 / (np.pi * np.sqrt(u))),
                      1 / (np.pi * np.sqrt(u)))
        c = 2 * np.sqrt(2 * np.pi * u) * eps
        ks = np.where(c < 1, np.maximum(2 + np.sqrt(np.maximum(-2 * u * np.log(c), 0)), np.sqrt(u) + 1), 2.0)
    small = ks < kl
    if small.any():
        us = u[small]
        K = int(np.ceil(ks[small].max()))
        k = np.arange(-((K - 1) // 2), (K - 1) // 2 + (K - 1) % 2 + 1)[None, :]
        wk = w + 2 * k
        # factor out exp(-w^2 / 2u) (the k=0 term) for numerical stability
        s = (wk * np.exp(-(wk ** 2 - w * w) / (2 * us[:, None]))).sum(1)
        out[small] = -0.5 * np.log(2 * np.pi * us ** 3) - w * w / (2 * us) + np.log(s)
    if (~small).any():
        ul = u[~small]
        K = int(np.ceil(kl[~small].max()))
        k = np.arange(1, K + 1)[None, :]
        s = (k * np.exp(-k ** 2 * np.pi ** 2 * ul[:, None] / 2) * np.sin(k * np.pi * w)).sum(1)
        out[~small] = np.log(np.pi * np.maximum(s, 1e-300))
    return out


def wiener_logpdf(t, y, v, a=A_DEFAULT):
    """log density of (choice y in {+1: upper barrier +a, -1: lower barrier -a}, decision time t) for drift v,
    barriers at +-a (separation A = 2a), unbiased start. Navarro & Fuss (2009):
        lower:  p(t) = exp(-v A w - v^2 t / 2) f(t / A^2 | 0, 1, w) / A^2
        upper:  same with v -> -v, w -> 1 - w."""
    t, y, v = np.broadcast_arrays(np.asarray(t, float), np.asarray(y), np.asarray(v, float))
    A, w = 2.0 * a, 0.5
    vv = np.where(y > 0, -v, v)              # upper barrier = lower barrier of the mirrored process
    ww = np.where(y > 0, 1 - w, w)            # (w = 1/2 here, so ww = w)
    return -vv * A * ww - vv ** 2 * t / 2 + _nf_log_f(t / A ** 2, 0.5) - 2 * np.log(A)


def log_h(t, a):
    """log h(t; a): the v-free factor of the Wiener density (see module docstring)."""
    return _nf_log_f(np.asarray(t, float) / (4 * a * a), 0.5) - np.log(4 * a * a)


# ---------------- estimators (all MAP, theta ~ N(0, I)) ----------------
def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def _softplus(z):
    return np.logaddexp(0.0, z)


class ChoiceOnly:
    """(a) logistic likelihood P(y=+1) = sigmoid(2 a theta'dx), a assumed known. Newton to convergence."""
    name = "choice"

    def __init__(self, d, a=A_DEFAULT, max_iter=30):
        self.a, self.max_iter = a, max_iter
        self.theta = np.zeros(d)
        self.dx, self.y = [], []

    def update(self, dx, y, rt):
        self.dx.append(dx); self.y.append(y)
        D = np.array(self.dx); Y = np.array(self.y, float)
        th, s = self.theta.copy(), 2 * self.a
        f = lambda th: 0.5 * th @ th + _softplus(-s * Y * (D @ th)).sum()   # negative log posterior
        fc = f(th)
        for _ in range(self.max_iter):
            p = _sigmoid(s * (D @ th))
            g = th - s * D.T @ ((Y + 1) / 2 - p)                     # gradient of the negative log posterior
            H = np.eye(len(th)) + s * s * (D * (p * (1 - p))[:, None]).T @ D
            step = np.linalg.solve(H, g)
            t = 1.0                                                  # backtracking (plain Newton can overshoot)
            while t > 1e-8 and f(th - t * step) > fc:
                t *= 0.5
            th = th - t * step
            fc = f(th)
            if np.abs(t * step).max() < 1e-9:
                break
        self.theta = th
        return th


class FullDDM:
    """(c) joint likelihood of (choice, RT) under the DDM with a and t0 known (or assumed: misspecification).
    Exact MAP: theta_hat = (I + sum t_n dx dx')^{-1} a sum y_n dx_n, t_n = RT_n - t0 (see module docstring).
    estimate_a=True: a is also estimated, by maximizing the profile log posterior over a log grid
    (flat prior on log a); for fixed a the theta-MAP is a * (I + Q)^{-1} s, so the profile is
    a^2 s'(I+Q)^{-1}s / 2 + sum_n log h(t_n; a)."""
    name = "ddm"
    A_GRID = np.exp(np.linspace(np.log(0.25), np.log(4.0), 81))

    def __init__(self, d, a=A_DEFAULT, t0=T0_DEFAULT, estimate_a=False):
        self.a, self.t0, self.estimate_a = a, t0, estimate_a
        self.P = np.eye(d)
        self.s = np.zeros(d)
        self.H = np.zeros(len(self.A_GRID))
        self.theta = np.zeros(d)
        self.a_hat = a

    def update(self, dx, y, rt):
        t = max(rt - self.t0, 1e-6)
        self.P += t * np.outer(dx, dx)
        self.s += y * dx
        m = np.linalg.solve(self.P, self.s)
        if self.estimate_a:
            self.H += log_h(np.full(len(self.A_GRID), t), self.A_GRID)
            prof = 0.5 * self.A_GRID ** 2 * (self.s @ m) + self.H
            self.a_hat = float(self.A_GRID[int(np.argmax(prof))])
        self.theta = self.a_hat * m
        return self.theta


class Threshold:
    """(b) choice term + slow/fast term. slow_n = RT_n > tau, tau = median RT of this shopper's answers so far
    (labels are recomputed every round). P(slow | v) = sigmoid(c - b |v|), b = exp(beta) > 0, c and beta
    estimated jointly with theta. Priors: theta ~ N(0, I), c ~ N(0, 2^2), beta ~ N(0, 1).
    |v| is smoothed as sqrt(v^2 + 1e-4). Damped Newton with a finite-difference Hessian of the analytic gradient."""
    name = "threshold"
    C_SD, BETA_SD, EPS2 = 2.0, 1.0, 1e-4

    def __init__(self, d, a=A_DEFAULT, max_iter=30):
        self.a, self.d, self.max_iter = a, d, max_iter
        self.phi = np.zeros(d + 2)           # theta, c, beta
        self.dx, self.y, self.rt = [], [], []

    @property
    def theta(self):
        return self.phi[:self.d]

    def _f_g(self, phi, D, Y, S):
        th, c, beta = phi[:self.d], phi[self.d], phi[self.d + 1]
        b, s2 = np.exp(np.clip(beta, -30, 30)), 2 * self.a
        v = D @ th
        r = np.sqrt(v * v + self.EPS2)
        eta = c - b * r
        f = (0.5 * th @ th + 0.5 * (c / self.C_SD) ** 2 + 0.5 * (beta / self.BETA_SD) ** 2
             + _softplus(-s2 * Y * v).sum()
             + (_softplus(eta) - S * eta).sum())
        dv = -s2 * Y * _sigmoid(-s2 * Y * v)          # choice term, d/dv
        de = _sigmoid(eta) - S                         # slow term, d/deta
        dv = dv + de * (-b * v / r)
        g = np.concatenate([th + D.T @ dv, [c / self.C_SD ** 2 + de.sum(),
                                            beta / self.BETA_SD ** 2 + (de * (-b * r)).sum()]])
        return f, g

    def update(self, dx, y, rt):
        self.dx.append(dx); self.y.append(y); self.rt.append(rt)
        D = np.array(self.dx); Y = np.array(self.y, float); R = np.array(self.rt)
        S = (R > np.median(R)).astype(float)
        phi = self.phi.copy()
        f, g = self._f_g(phi, D, Y, S)
        n, h = len(phi), 1e-5
        for _ in range(self.max_iter):
            H = np.empty((n, n))
            for j in range(n):
                e = np.zeros(n); e[j] = h
                H[:, j] = (self._f_g(phi + e, D, Y, S)[1] - self._f_g(phi - e, D, Y, S)[1]) / (2 * h)
            H = 0.5 * (H + H.T)
            lam = 0.0
            while True:          # Levenberg damping if the Hessian is not positive definite
                try:
                    np.linalg.cholesky(H + lam * np.eye(n))
                    break
                except np.linalg.LinAlgError:
                    lam = max(2 * lam, 1e-3)
            step = np.linalg.solve(H + lam * np.eye(n), g)
            t = 1.0
            while t > 1e-6:
                fc, gc = self._f_g(phi - t * step, D, Y, S)
                if fc <= f:
                    break
                t *= 0.5
            if t <= 1e-6:
                break
            phi, f, g = phi - t * step, fc, gc
            if np.abs(t * step).max() < 1e-8:
                break
        self.phi = phi
        return self.theta


ESTIMATORS = {"choice": "(a) choice only", "threshold": "(b) threshold (slow/fast)", "ddm": "(c) full DDM"}


def make_estimator(key, d, a=A_DEFAULT, t0=T0_DEFAULT):
    if key == "choice":
        return ChoiceOnly(d, a)
    if key == "threshold":
        return Threshold(d, a)
    if key == "ddm":
        return FullDDM(d, a, t0)
    if key == "ddm_ahat":
        return FullDDM(d, a, t0, estimate_a=True)
    raise KeyError(key)
