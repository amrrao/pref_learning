"""Question-selection rules.

Every rule is an object with
    .k                         assortment size it shows
    .propose(t, theta_hat, A, rng) -> int array of k product indices
Static rules pre-sample all T questions when constructed and ignore theta_hat / A.
Adaptive rules re-plan every round at the current estimate theta_hat, given the accumulated
information A (prior ridge*I + sum of per-question Fisher matrices).
"""
from itertools import combinations

import numpy as np

from .model import fisher_info, option_feats


def all_pairs(n):
    return np.array(list(combinations(range(n), 2)))


# ---------------- design criteria (higher score = better) ----------------
def score_D(M):
    """D-optimality: log det M. Batched over leading dims."""
    return np.linalg.slogdet(M)[1]


def score_A(M):
    """A-optimality: -tr(M^{-1}). Batched over leading dims."""
    return -np.trace(np.linalg.inv(M), axis1=-2, axis2=-1)


CRITERIA = {"D": score_D, "A": score_A}


# =====================================================================
# Static (offline) designs -- Han, Goyal & Ma, "Which Pairs to Compare for LLM Post-Training?"
# =====================================================================
# ASSUMPTION (mapping of their criterion to our setting):
#   They choose a distribution D over candidate pairs e to minimise  tr( I(theta) Sigma_D(theta)^{-1} ),
#   with Sigma_D = sum_e D(e) I_e(theta). Here
#     * I_e is OUR per-question Fisher information (MNL with outside option, options {leave, i, j}),
#     * the weighting matrix I(theta) is the identity, because our loss is ||theta_hat - theta*||^2
#       (asymptotically E||theta_hat - theta*||^2 ~ tr(Sigma_D^{-1}) / T), so their criterion becomes
#       A-optimal design:  minimise tr( (lam*I + Sigma_D)^{-1} ),
#     * a ridge lam*I is added so the inverse exists. Default lam = 1/T (the N(0,I) prior's precision
#       spread over T questions), i.e. tiny next to the per-question information.
#   If their weighting is meant to be something else (e.g. the information of a downstream task),
#   pass it as `W` below: the solver minimises tr(W Sigma^{-1}) for any PSD W.
def frank_wolfe_design(Is, lam, W=None, tol=1e-6, max_iter=20000):
    """Minimise f(D) = tr(W (lam I + sum_e D_e Is[e])^{-1}) over the probability simplex.

    Away-step Frank-Wolfe with exact line search.
      gradient:   df/dD_e = -tr(W M^{-1} I_e M^{-1})
      duality gap: g(D) = <grad, D> - min_e grad_e  >=  f(D) - f*   (convexity), so gap -> 0 certifies optimality.
    Stops when gap / f < tol.  Returns (D, info dict with f, gap history, iterations, converged flag).
    """
    E, d, _ = Is.shape
    W = np.eye(d) if W is None else W
    Iflat = Is.reshape(E, -1)
    D = np.full(E, 1.0 / E)                  # start from uniform (full support)
    S = np.tensordot(D, Is, 1)               # Sigma_D (without ridge)
    hist = []
    converged = False
    for it in range(max_iter):
        M = lam * np.eye(d) + S
        Minv = np.linalg.inv(M)
        f = np.trace(W @ Minv)
        G = Minv @ W @ Minv
        grad = -Iflat @ G.ravel()
        s = int(np.argmin(grad))
        gD = grad @ D
        gap = gD - grad[s]
        hist.append((f, gap))
        if gap <= tol * f:
            converged = True
            break
        active = np.flatnonzero(D > 0)
        a = int(active[np.argmax(grad[active])])
        fw = gap >= grad[a] - gD or D[a] >= 1.0     # Frank-Wolfe step (toward s) vs away step (from a)
        if fw:                                      # direction e_s - D
            gmax, dS = 1.0, Is[s] - S
        else:                                       # direction D - e_a
            gmax, dS = D[a] / (1.0 - D[a]), S - Is[a]
        gamma = _line_search_trace(M, dS, W, gmax)
        if fw:
            D *= (1 - gamma); D[s] += gamma
        else:
            D *= (1 + gamma); D[a] -= gamma
            if D[a] < 1e-15:
                D[a] = 0.0
        D = np.maximum(D, 0.0); D /= D.sum()
        S = S + gamma * dS
        if it % 500 == 499:                         # refresh to avoid drift
            S = np.tensordot(D, Is, 1)
    f_final, gap_final = hist[-1]
    return D, dict(f=f_final, gap=gap_final, rel_gap=gap_final / f_final, iters=len(hist),
                   converged=converged, support=int((D > 1e-4).sum()), hist=np.array(hist))


def _line_search_trace(M, dM, W, gmax):
    """argmin_{0<=g<=gmax} tr(W (M + g dM)^{-1}).  With M = L L^T and L^{-1} dM L^{-T} = V diag(l) V^T,
    tr(W (M+g dM)^{-1}) = sum_i w_i / (1 + g l_i),  w_i = (V^T L^{-1} W L^{-T} V)_ii >= 0  -> convex 1-D.
    Solved by bisection on the derivative."""
    L = np.linalg.cholesky(M)
    Li = np.linalg.inv(L)
    lam, V = np.linalg.eigh(Li @ dM @ Li.T)
    w = np.einsum("ij,jk,ki->i", V.T, Li @ W @ Li.T, V)
    deriv = lambda g: -(w * lam / (1 + g * lam) ** 2).sum()
    if deriv(0.0) >= 0:
        return 0.0
    if deriv(gmax) <= 0:
        return gmax
    lo, hi = 0.0, gmax
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if deriv(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pair_fishers(X, theta, pairs):
    """Fisher matrix of every pair at theta: (n_pairs, d, d)."""
    return fisher_info(option_feats(X, pairs), theta)


def a_optimal_static_design(X, theta0, pairs, lam, **kw):
    return frank_wolfe_design(pair_fishers(X, theta0, pairs), lam, **kw)


def popularity_design(X, theta0, pairs):
    """Han-Goyal-Ma's 'pi_0-weighted' baseline: P(i,j) proportional to s_i s_j, s = softmax(X theta0)."""
    u = X @ theta0
    s = np.exp(u - u.max()); s /= s.sum()
    w = s[pairs[:, 0]] * s[pairs[:, 1]]
    return w / w.sum()


class StaticRule:
    """Sample T questions i.i.d. from a fixed distribution over candidate assortments, up front."""

    def __init__(self, candidates, probs, T, rng, info=None):
        self.k = candidates.shape[1]
        self.info = info or {}
        self.plan = candidates[rng.choice(len(candidates), size=T, p=probs)]

    def propose(self, t, theta_hat, A, rng):
        return self.plan[t]


# =====================================================================
# Adaptive rules
# =====================================================================
class RandomRule:
    """Uniformly random k-subset each round (k=2: uniformly random pair)."""

    def __init__(self, n, k):
        self.n, self.k = n, k
        self.pairs = all_pairs(n) if k == 2 else None

    def propose(self, t, theta_hat, A, rng):
        if self.k == 2:   # same draw as v1 (index into the pair list)
            return self.pairs[rng.integers(len(self.pairs))]
        return np.sort(rng.choice(self.n, size=self.k, replace=False))


class AdaptiveExhaustiveRule:
    """Exhaustive search over all k-subsets: argmax_S score(A + I_S(theta_hat)). Used when C(n, k) is small."""

    def __init__(self, X, criterion, k=2):
        self.X, self.k = X, k
        self.cands = all_pairs(len(X)) if k == 2 else np.array(list(combinations(range(len(X)), k)))
        self.score = CRITERIA[criterion]

    def propose(self, t, theta_hat, A, rng):
        I = fisher_info(option_feats(self.X, self.cands), theta_hat)
        return self.cands[int(np.argmax(self.score(A[None] + I)))]


AdaptivePairRule = AdaptiveExhaustiveRule    # k = 2 (v1's adaptive rule)
EXHAUSTIVE_MAX = 5000                        # search all subsets when C(n, k) <= this, else greedy


def adaptive_subset_rule(X, k, criterion):
    from math import comb
    if comb(len(X), k) <= EXHAUSTIVE_MAX:
        return AdaptiveExhaustiveRule(X, criterion, k)
    return AdaptiveGreedyRule(X, k, criterion)


def greedy_subset(X, theta, A, k, score):
    """Greedy assortment selection: start empty, add the product that gives the best score(A + I_S)
    until |S| = k.  HEURISTIC: no optimality guarantee (the MNL-with-outside-option information is not
    monotone/submodular in S in general); see experiments.greedy_sanity for a check vs random search."""
    n = len(X)
    S = []
    for _ in range(k):
        cand = np.setdiff1d(np.arange(n), S)
        sets = np.concatenate([np.tile(S, (len(cand), 1)).astype(int), cand[:, None]], axis=1)
        I = fisher_info(option_feats(X, sets), theta)
        S.append(int(cand[np.argmax(score(A[None] + I))]))
    return np.sort(np.array(S))


class AdaptiveGreedyRule:
    def __init__(self, X, k, criterion):
        self.X, self.k = X, k
        self.score = CRITERIA[criterion]

    def propose(self, t, theta_hat, A, rng):
        return greedy_subset(self.X, theta_hat, A, self.k, self.score)
