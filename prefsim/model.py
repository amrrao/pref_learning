"""Choice model: MNL with an outside option ("leave", utility 0), its Fisher information,
and the MAP estimator (N(0, ridge^-1 I) prior, damped Newton).

Conventions used everywhere:
  * An assortment S is an int array of k product indices.
  * Its option-feature matrix Z has k+1 rows: row 0 is "leave" (all-zero features), rows 1..k are X[S].
  * Every function accepts leading batch dimensions on Z, e.g. (n_candidates, k+1, d).
Nothing here assumes d=4 or k=2.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Config:
    n_products: int = 30
    d: int = 4
    T: int = 300
    ridge: float = 1.0          # prior precision: N(0, I) prior -> MAP estimate
    newton_iters: int = 3       # warm-started damped-Newton iterations per round (as in v1)
    n_shoppers: int = 40
    seeds: tuple = (0, 1, 2, 3, 4)
    feature_names: tuple = ("price", "rating", "brand", "shipping")
    extra: dict = field(default_factory=dict)


# ---------------- catalog / shopper ----------------
# cfg.extra["world"] selects the world: "synthetic" (default) or "autos" (real UCI car catalog, d=10).
def make_catalog(rng, cfg):
    if cfg.extra.get("world") == "autos":
        from .realdata import make_catalog as real_catalog
        return real_catalog(rng, cfg, cfg.n_products)
    return rng.normal(size=(cfg.n_products, cfg.d))


def make_shopper(rng, cfg):
    """Synthetic: price-sensitive buyer with negative weight on feature 0 (price), N(0, 0.5^2) on the rest."""
    if cfg.extra.get("world") == "autos":
        from .realdata import make_shopper as real_shopper
        return real_shopper(rng, cfg)
    theta = rng.normal(scale=0.5, size=cfg.d)
    theta[0] = -abs(rng.normal(1.5, 0.3))
    return theta


# ---------------- choice model ----------------
def option_feats(X, S):
    """(k+1, d) option features [leave, X[S]]; works for batched S of shape (..., k)."""
    S = np.asarray(S)
    XS = X[S]
    zero = np.zeros(XS.shape[:-2] + (1, X.shape[1]))
    return np.concatenate([zero, XS], axis=-2)


def choice_probs(Z, theta):
    """Choice probabilities over the k+1 options (last-but-one axis of Z)."""
    u = Z @ theta
    e = np.exp(u - u.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def sample_choice(p, u01):
    """Inverse-CDF draw from p using a pre-drawn uniform (lets all rules share response noise)."""
    return min(int(np.searchsorted(np.cumsum(p), u01, side="right")), len(p) - 1)


def fisher_info(Z, theta):
    """Fisher information of one MNL observation with options Z (row 0 = leave, z=0):
       I = sum_k p_k z_k z_k^T - m m^T,  m = sum_k p_k z_k.   Batched over leading dims of Z."""
    p = choice_probs(Z, theta)
    m = np.einsum("...k,...kd->...d", p, Z)
    S2 = np.einsum("...k,...kd,...ke->...de", p, Z, Z)
    return S2 - m[..., :, None] * m[..., None, :]


# ---------------- MAP estimator ----------------
def neg_loglik(Zs, cs, theta, ridge):
    """Negative log posterior for observations Zs (n, k+1, d), choices cs (n,)."""
    u = Zs @ theta
    mx = u.max(axis=1)
    lse = mx + np.log(np.exp(u - mx[:, None]).sum(axis=1))
    return 0.5 * ridge * theta @ theta - (u[np.arange(len(cs)), cs] - lse).sum()


def grad_hess(Zs, cs, theta, ridge):
    """Gradient of the log posterior and Hessian of the NEGATIVE log posterior
       (= ridge*I + observed Fisher information at theta)."""
    d = Zs.shape[-1]
    P = choice_probs(Zs, theta)                         # (n, k+1)
    m = np.einsum("nk,nkd->nd", P, Zs)                  # (n, d)
    g = -ridge * theta + (Zs[np.arange(len(cs)), cs] - m).sum(axis=0)
    Zf = Zs.reshape(-1, d)
    H = ridge * np.eye(d) + (Zf * P.reshape(-1, 1)).T @ Zf - m.T @ m
    return g, H


def fit_map(Zs, cs, theta0, ridge, iters=3):
    """Regularized MLE (MAP) via damped Newton with backtracking -- same algorithm as v1's fit_mle,
    vectorized over observations."""
    theta = theta0.copy()
    f = neg_loglik(Zs, cs, theta, ridge)
    for _ in range(iters):
        g, H = grad_hess(Zs, cs, theta, ridge)
        step = np.linalg.solve(H, g)
        a = 1.0
        while a > 1e-4:
            cand = theta + a * step
            fc = neg_loglik(Zs, cs, cand, ridge)
            if fc <= f:
                theta, f = cand, fc
                break
            a *= 0.5
        if np.linalg.norm(a * step) < 1e-6:
            break
    return theta
