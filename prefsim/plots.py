"""Plots: medians across all (seed, shopper) runs with IQR bands, log-log axes."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# reference categorical palette (fixed order) and a sequential blue ramp for ordered values
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9.5, "legend.frameon": False, "lines.linewidth": 1.8,
})


def _band(ax, x, E, color, label, ls="-", alpha=0.13):
    E = E.reshape(-1, E.shape[-1])          # pool seeds x shoppers
    med = np.median(E, axis=0)
    lo, hi = np.percentile(E, [25, 75], axis=0)
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0)
    ax.plot(x, med, color=color, ls=ls, label=label)
    return med


def _ref_line(ax, x, med, anchor=50):
    c = med[anchor - 1] * np.sqrt(x[anchor - 1])
    xs = x[x >= 10]
    ax.plot(xs, c / np.sqrt(xs), color=INK2, ls=(0, (4, 3)), lw=1, label=r"$\propto 1/\sqrt{T}$")


YLABEL = {"errs": (r"$\|\hat\theta - \theta^*\|$  (median, IQR band)", 0.5),
          "rel": (r"relative error $\|\hat\theta - \theta^*\| / \|\theta^*\|$  (median, IQR band)", 0.25),
          "pred": (r"prediction error $\|X(\hat\theta - \theta^*)\| / \|X\theta^*\|$  (median, IQR)", None)}


def _fmt(ax, xlabel, metric="errs"):
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    lab, thr = YLABEL[metric]
    ax.set_ylabel(lab)
    if thr is not None:
        ax.axhline(thr, color=INK2, lw=0.8, ls=":")


def plot_benchmark(res, labels, cfg, path, metric="errs"):
    x = np.arange(1, cfg.T + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    # (a) headline comparison
    ax = axes[0]
    head = ["uniform", "pop_r1", "static_zero", "static_oracle", "adapt_D", "adapt_A"]
    for j, key in enumerate(head):
        med = _band(ax, x, res[key][metric], CAT[j], labels[key])
        if key == "uniform":
            _ref_line(ax, x, med)
    _fmt(ax, "questions shown (T)", metric)
    ax.set_title("(a) static designs vs adaptive rules", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="lower left")
    # (b) plug-in sensitivity of the static A-opt design
    ax = axes[1]
    sweep = ["static_oracle", "static_r0.5", "static_r1", "static_r2", "static_zero"]
    for j, key in enumerate(sweep):
        _band(ax, x, res[key][metric], SEQ[::-1][j], labels[key], alpha=0.08)
    _band(ax, x, res["adapt_A"][metric], CAT[5], labels["adapt_A"] + " (reference)", ls="--", alpha=0.0)
    _band(ax, x, res["uniform"][metric], INK2, labels["uniform"] + " (reference)", ls=":", alpha=0.0)
    _fmt(ax, "questions shown (T)", metric)
    ax.set_title("(b) static A-opt: quality of the plug-in guess θ0", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.suptitle(f"{_world(cfg)}: {cfg.n_products} products, d={cfg.d}, "
                 f"{len(cfg.seeds)} seeds × {cfg.n_shoppers} shoppers", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _world(cfg):
    return ("Real UCI car catalog, synthetic θ* (hedonic proxy)" if cfg.extra.get("world") == "autos"
            else "Synthetic data")


def plot_prediction(res, labels, cfg, path):
    """(a) utility prediction error over the shopper's catalog, (b) top-1 match rate, vs T."""
    x = np.arange(1, cfg.T + 1)
    head = ["uniform", "pop_oracle", "static_zero", "static_oracle", "adapt_D", "adapt_A"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax = axes[0]
    for j, key in enumerate(head):
        _band(ax, x, res[key]["pred"], CAT[j], labels[key])
    _fmt(ax, "questions shown (T)", "pred")
    ax.set_title("(a) utility prediction error over the catalog", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="lower left")
    ax = axes[1]
    for j, key in enumerate(head):
        ax.plot(x, res[key]["top1"].reshape(-1, cfg.T).mean(0), color=CAT[j], label=labels[key])
    ax.set_xscale("log"); ax.set_ylim(0, 1)
    ax.set_xlabel("questions shown (T)")
    ax.set_ylabel("top-1 match rate (share of shoppers)")
    ax.set_title("(b) argmax predicted utility = argmax true utility", loc="left", color=INK)
    fig.suptitle(f"{_world(cfg)}: {cfg.n_products} products, d={cfg.d}, "
                 f"{len(cfg.seeds)} seeds × {cfg.n_shoppers} shoppers", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bestofk(res, labels, ks, cfg, path, metric="errs"):
    x = np.arange(1, cfg.T + 1)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), sharey=True)
    for c, key in enumerate(labels):
        for r, view in enumerate(("T", "kT")):
            ax = axes[r, c]
            for j, k in enumerate(ks):
                xx = x if view == "T" else k * x
                _band(ax, xx, res[(key, k)][metric], SEQ[j], f"k={k}", alpha=0.10)
            _fmt(ax, "questions shown (T)" if view == "T" else "products viewed (k × T)", metric)
            ax.set_title(f"{labels[key]} — vs {'questions' if view == 'T' else 'products viewed'}",
                         loc="left", color=INK, fontsize=9.5)
            if c == 0:
                ax.legend(fontsize=8.5, loc="lower left", title="assortment size")
            if c > 0:
                ax.set_ylabel("")
    fig.suptitle("Best-of-k (synthetic data). Adaptive subsets: exhaustive search for k≤3, GREEDY (heuristic) for k≥5. "
                 "Top: per question. Bottom: per product viewed (crude proxy for shopper effort).",
                 color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dscale(per_d, dims, keys, T, path):
    """Questions to stay below 0.5 vs d: mean ± std over seeds of the per-seed median over shoppers."""
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    d = np.array(dims, float)
    for c, key in zip([CAT[1], CAT[0]], keys):
        ys = [per_d[dd][key]["T_stay<0.5"] for dd in dims]
        mu = np.array([np.mean(y) for y in ys]); sd = np.array([np.std(y, ddof=1) for y in ys])
        ax.errorbar(d, mu, yerr=sd, color=c, marker="o", capsize=3, label=key.replace("_", "-"))
        if np.isfinite(mu).all():
            b, a = np.polyfit(d, mu, 1)
            xs = np.linspace(d.min(), d.max(), 50)
            ax.plot(xs, a + b * xs, color=c, ls=(0, (4, 3)), lw=1)
    ax.set_xlabel("number of features d")
    ax.set_ylabel(f"questions to stay below 0.5 (T={T})")
    ax.set_xticks(dims)
    ax.legend()
    ax.set_title("Questions vs. features (dashed: linear fit)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_ddm6a(res, cfg, path, label):
    """Task 6A: relative error vs T for the three estimators on identical data."""
    x = np.arange(1, cfg.T + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    main = [("choice", 1.0), ("threshold", 1.0), ("ddm", 1.0), ("ddm_ahat", 1.0)]
    col = {"choice": CAT[0], "threshold": CAT[1], "ddm": CAT[2], "ddm_ahat": CAT[6]}
    ax = axes[0]
    for ek in main:
        _band(ax, x, res[("ddm", ek)]["rel"], col[ek[0]], label(*ek), ls="--" if ek[0] == "ddm_ahat" else "-")
    _fmt(ax, "questions shown (T), uniformly random pairs", "rel")
    ax.set_title("(a) DDM shoppers, a and t0 known", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="lower left")
    ax = axes[1]
    for key in ("choice", "threshold", "ddm"):
        for a, ls in ((0.5, ":"), (2.0, "--")):
            _band(ax, x, res[("ddm", (key, a))]["rel"], col[key], label(key, a), ls=ls, alpha=0.0)
    _band(ax, x, res[("ddm", ("ddm_ahat", 1.0))]["rel"], col["ddm_ahat"], label("ddm_ahat", 1.0), alpha=0.08)
    _fmt(ax, "questions shown (T)", "rel")
    ax.set_ylabel("")
    ax.set_title("(b) misspecified a (true a = 1)", loc="left", color=INK)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)
    ax = axes[2]
    for ek in main:
        _band(ax, x, res[("lognormal", ek)]["rel"], col[ek[0]], label(*ek), ls="--" if ek[0] == "ddm_ahat" else "-")
    _fmt(ax, "questions shown (T)", "rel")
    ax.set_ylabel("")
    ax.set_title("(c) RTs from a lognormal process (not a DDM)", loc="left", color=INK)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.suptitle(f"Task 6A (synthetic): pairs, no outside option, {len(cfg.seeds)} seeds × {cfg.n_shoppers} shoppers, "
                 "all estimators fit to identical answers", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ddm6b(res, rules, ests, cfg, path):
    """Task 6B: relative error vs T per question rule, one panel per estimator."""
    from .ddm import ESTIMATORS
    x = np.arange(1, cfg.T + 1)
    fig, axes = plt.subplots(1, len(ests), figsize=(5.4 * len(ests), 4.8), sharey=True)
    for c, e in enumerate(ests):
        ax = axes[c]
        for j, r in enumerate(rules):
            _band(ax, x, res[(r, e)]["rel"], CAT[j], rules[r], alpha=0.07, ls="--" if r.endswith("10") else "-")
        _fmt(ax, "questions shown (T)", "rel")
        if c:
            ax.set_ylabel("")
        ax.set_title(f"estimator {ESTIMATORS[e]}", loc="left", color=INK)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Task 6B (synthetic DDM shoppers, a=1, t0=0.3): question rule × estimator, "
                 f"{len(cfg.seeds)} seeds × {cfg.n_shoppers} shoppers", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
