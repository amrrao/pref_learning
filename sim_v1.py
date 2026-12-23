"""
v1 simulation: learning a shopper's preferences from pairwise choices
(MNL with an outside option -- the whiteboard model).

Question: how many pairs does the platform need to show to learn theta*,
and does choosing pairs adaptively beat choosing them at random?
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---------------- setup ----------------
N_PRODUCTS = 30      # catalog size
D = 4                # features: [price, rating, brand, shipping speed]
T = 300              # max pairs shown per shopper
REPS = 40            # simulated shoppers (Monte Carlo runs)
RIDGE = 1.0          # Gaussian prior N(0, I) on theta -> MAP estimate; keeps early fits stable

FEATURES = ["price", "rating", "brand", "shipping"]


def make_catalog():
    return rng.normal(size=(N_PRODUCTS, D))


def make_shopper():
    # price-sensitive buyer: negative weight on price, positive on the rest
    theta = rng.normal(scale=0.5, size=D)
    theta[0] = -abs(rng.normal(1.5, 0.3))
    return theta


ALL_PAIRS = np.array([(i, j) for i in range(N_PRODUCTS) for j in range(i + 1, N_PRODUCTS)])


# ---------------- choice model ----------------
def option_feats(X, i, j):
    """Rows = options [leave, i, j]; leave has utility 0 -> zero features."""
    return np.stack([np.zeros(D), X[i], X[j]])


def choice_probs(Z, theta):
    u = Z @ theta                       # leave -> 0
    e = np.exp(u - u.max())
    return e / e.sum()


def shopper_choose(Z, theta_true):
    return rng.choice(3, p=choice_probs(Z, theta_true))   # 0=leave, 1=i, 2=j


def pair_fisher(Z, theta):
    p = choice_probs(Z, theta)
    m = p @ Z
    return (Z * p[:, None]).T @ Z - np.outer(m, m)


# ---------------- estimator (MLE via Newton) ----------------
def neg_loglik(data, theta):
    val = 0.5 * RIDGE * theta @ theta
    for Z, c in data:
        u = Z @ theta
        val -= u[c] - (u.max() + np.log(np.exp(u - u.max()).sum()))
    return val


def fit_mle(data, theta0, iters=8):
    """Regularized MLE (MAP) via damped Newton with backtracking line search."""
    theta = theta0.copy()
    f = neg_loglik(data, theta)
    for _ in range(iters):
        g = -RIDGE * theta
        H = RIDGE * np.eye(D)
        for Z, c in data:
            p = choice_probs(Z, theta)
            m = p @ Z
            g += Z[c] - m
            H += (Z * p[:, None]).T @ Z - np.outer(m, m)
        step = np.linalg.solve(H, g)
        a = 1.0
        while a > 1e-4:
            cand = theta + a * step
            fc = neg_loglik(data, cand)
            if fc <= f:
                theta, f = cand, fc
                break
            a *= 0.5
        if np.linalg.norm(a * step) < 1e-6:
            break
    return theta


# ---------------- pair-selection rules ----------------
def pick_random(X, theta_hat, A):
    return ALL_PAIRS[rng.integers(len(ALL_PAIRS))]


def pick_adaptive(X, theta_hat, A):
    """D-optimal: pick the pair that most increases log det(info matrix)
    under the current estimate theta_hat (re-plug-in every round)."""
    Xi, Xj = X[ALL_PAIRS[:, 0]], X[ALL_PAIRS[:, 1]]
    ui, uj = Xi @ theta_hat, Xj @ theta_hat
    mx = np.maximum(0, np.maximum(ui, uj))
    e0, ei, ej = np.exp(-mx), np.exp(ui - mx), np.exp(uj - mx)
    s = e0 + ei + ej
    pi, pj = ei / s, ej / s
    m = pi[:, None] * Xi + pj[:, None] * Xj
    I = (pi[:, None, None] * Xi[:, :, None] * Xi[:, None, :]
         + pj[:, None, None] * Xj[:, :, None] * Xj[:, None, :]
         - m[:, :, None] * m[:, None, :])
    _, logdet = np.linalg.slogdet(A[None] + I)
    return ALL_PAIRS[np.argmax(logdet)]


def run(rule, X, theta_true):
    theta_hat = np.zeros(D)
    A = RIDGE * np.eye(D)
    data, errs, leaves = [], [], 0
    for t in range(T):
        i, j = rule(X, theta_hat, A)
        Z = option_feats(X, i, j)
        c = shopper_choose(Z, theta_true)
        leaves += (c == 0)
        data.append((Z, c))
        theta_hat = fit_mle(data, theta_hat, iters=3)
        A = A + pair_fisher(Z, theta_hat)
        errs.append(np.linalg.norm(theta_hat - theta_true))
    return np.array(errs), leaves / T


# ---------------- experiment ----------------
if __name__ == "__main__":
    rules = {"random pairs": pick_random, "adaptive (D-optimal)": pick_adaptive}
    results = {k: [] for k in rules}
    leave_rate = {k: [] for k in rules}

    for r in range(REPS):
        X, theta_true = make_catalog(), make_shopper()
        for name, rule in rules.items():
            e, lv = run(rule, X, theta_true)
            results[name].append(e)
            leave_rate[name].append(lv)

    ts = np.arange(1, T + 1)
    plt.figure(figsize=(7, 4.5))
    for name in rules:
        E = np.array(results[name])
        med = np.median(E, axis=0)
        lo, hi = np.percentile(E, [25, 75], axis=0)
        plt.plot(ts, med, label=name)
        plt.fill_between(ts, lo, hi, alpha=0.2)
    c = np.median(np.array(results["random pairs"]), axis=0)[50] * np.sqrt(51)
    plt.plot(ts[20:], c / np.sqrt(ts[20:]), "k--", lw=1, label=r"$\propto 1/\sqrt{T}$")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("pairs shown (T)")
    plt.ylabel(r"$\|\hat\theta_T - \theta^*\|$")
    plt.title("Learning shopper preferences: random vs adaptive pairs")
    plt.legend(); plt.tight_layout()
    plt.savefig("error_vs_T.png", dpi=150)

    print(f"{'rule':24s} {'err@50':>8s} {'err@300':>8s} {'pairs to err<0.5':>18s} {'leave rate':>10s}")
    for name in rules:
        E = np.array(results[name])
        hit = [np.argmax(e < 0.5) + 1 if (e < 0.5).any() else np.nan for e in E]
        print(f"{name:24s} {np.median(E[:,49]):8.3f} {np.median(E[:,-1]):8.3f} "
              f"{np.nanmedian(hit):18.0f} {np.mean(leave_rate[name]):10.2f}")
