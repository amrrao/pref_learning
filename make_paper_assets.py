"""Export paper assets from saved results (no simulation is re-run).

  python make_paper_assets.py
    -> results/latex/*.tex      booktabs tables (from the CSV tables)
    -> results/figures/*.pdf    vector figures (from the saved .npz trajectories; d-scaling from dscale_table.csv)
    -> results/figures/captions.md

Requires the .npz files written by `run.py --exp benchmark/bestofk/realdata/ddm` (not tracked in git).
"""
import csv
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})   # embed TrueType: editable, journal-safe

from prefsim import plots
from prefsim.experiments import BENCH_RULES, K_RULES
from prefsim.model import Config
from prefsim import ddm_experiments as dx

R = "results"
LATEX, FIGS = os.path.join(R, "latex"), os.path.join(R, "figures")


# ---------------- LaTeX ----------------
def read(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def cell(s):
    """'0.306 ± 0.019' -> '$0.306 \\pm 0.019$';  '>T in 5/5 seeds' -> 'not reached (5/5)'."""
    s = s.strip()
    m = re.fullmatch(r">T in (\d+)/(\d+) seeds", s)
    if m:
        return rf"n.r.\ ({m.group(1)}/{m.group(2)})"
    if "±" in s:
        a, b = [x.strip() for x in s.split("±")]
        return f"${a} \\pm {b}$"
    return s


RULE_TEX = {
    "uniform (= random pairs)": "uniform (random pairs)", "uniform": "uniform (random pairs)",
    "popularity, θ0=θ*": r"popularity, $\theta_0=\theta^*$",
    "popularity, ‖θ0−θ*‖=1": r"popularity, $\|\theta_0-\theta^*\|=1$",
    "static A-opt, θ0=θ* (oracle)": r"static A-opt, $\theta_0=\theta^*$ (oracle)",
    "static A-opt, ‖θ0−θ*‖=0.5": r"static A-opt, $\|\theta_0-\theta^*\|=0.5$",
    "static A-opt, ‖θ0−θ*‖=1": r"static A-opt, $\|\theta_0-\theta^*\|=1$",
    "static A-opt, ‖θ0−θ*‖=2": r"static A-opt, $\|\theta_0-\theta^*\|=2$",
    "static A-opt, θ0=0": r"static A-opt, $\theta_0=0$",
    "adaptive D-opt": "adaptive D-opt", "adaptive A-opt": "adaptive A-opt",
    # Task 6B rules
    "close (min |θ̂'Δx|)": r"close: $\min|\hat\theta^\top\Delta x|$",
    "extreme (max |θ̂'Δx|, ‖Δx‖ > median)": r"extreme: $\max|\hat\theta^\top\Delta x|$, $\|\Delta x\|>$ median",
    "close-10% (random among 10% smallest |θ̂'Δx|)": r"close-10\%: random among 10\% smallest $|\hat\theta^\top\Delta x|$",
    "extreme-10% (random among 10% largest |θ̂'Δx|, ‖Δx‖ > median)":
        r"extreme-10\%: random among 10\% largest $|\hat\theta^\top\Delta x|$, $\|\Delta x\|>$ median",
    "random": "random", "A-opt, choice info": "A-opt, choice information",
    "A-opt, joint (choice, RT) info": "A-opt, joint (choice, RT) information",
}


def tex_label(s):
    if s not in RULE_TEX:
        raise KeyError(f"no LaTeX label for {s!r}; add it to RULE_TEX")
    return RULE_TEX[s]


def write_table(name, caption, label, header, rows, align, note=None):
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip", rf"\parbox{{\linewidth}}{{\footnotesize {note}}}"]
    lines += [r"\end{table}", ""]
    with open(os.path.join(LATEX, name), "w") as f:
        f.write("\n".join(lines))


PROTO = (r"Each entry: median over 40 shoppers per seed, mean $\pm$ std over 5 seeds. "
         r"``Questions'' = first $T$ after which the relative error $\|\hat\theta-\theta^*\|/\|\theta^*\|$ stays below 0.25. ")


def tables():
    os.makedirs(LATEX, exist_ok=True)
    # Task 1 / 5: benchmark, relative error
    h, rows = read(f"{R}/benchmark_table.csv")
    ix = [h.index(c) for c in ("rel err@50 (median; mean±std over seeds)", "rel err@300 (median; mean±std over seeds)",
                               "questions to stay rel<0.25 (median)", "frac shoppers never rel<0.25",
                               "questions to stay abs<0.5 (median)")]
    write_table("tab_benchmark_relative.tex",
                "Static designs vs.\\ adaptive rules (synthetic, pairs with outside option, $d=4$, $T=300$).",
                "tab:benchmark",
                ["rule", "rel.\\ err @50", "rel.\\ err @300", "questions (rel.\\ $<0.25$)", "frac.\\ never",
                 "questions (abs.\\ $<0.5$)"],
                [[tex_label(r[0])] + [cell(r[j]) for j in ix] for r in rows], "lccccc",
                PROTO + "Last column: the earlier absolute-error criterion $\\|\\hat\\theta-\\theta^*\\|<0.5$.")
    # Task 2 / 5: best-of-k, relative error
    h, rows = read(f"{R}/bestofk_table.csv")
    ix = [h.index(c) for c in ("rel err@10 (median; mean±std over seeds)", "rel err@50 (median; mean±std over seeds)",
                               "rel err@300 (median; mean±std over seeds)", "questions to stay rel<0.25 (median)",
                               "products viewed to stay rel<0.25 (k x median questions)")]
    out = []
    for r in rows:
        m = re.match(r"(.*), k=(\d+)(?: \((exhaustive|greedy)\))?", r[0])
        rule, k, how = m.group(1), m.group(2), m.group(3)
        out.append([rule, k + (f" ({'exh.' if how == 'exhaustive' else 'greedy'})" if how else "")] +
                   [cell(r[j]) for j in ix])
    write_table("tab_bestofk_relative.tex",
                "Best-of-$k$ assortments (synthetic, $d=4$, $T=300$).", "tab:bestofk",
                ["rule", "$k$", "rel.\\ err @10", "rel.\\ err @50", "rel.\\ err @300", "questions",
                 "products viewed"], out, "llccccc",
                PROTO + "Products viewed $= k \\times$ questions. Adaptive subsets: exhaustive search for $k\\le3$, "
                        "greedy (heuristic, no optimality guarantee) for $k\\ge5$.")
    # Task 3: d-scaling
    h, rows = read(f"{R}/dscale_table.csv")
    out = [[r[0], r[1], cell(r[2]), cell(r[6]), cell(r[3]), cell(r[7])] for r in rows]
    write_table("tab_dscale.tex", "Questions to reach the threshold vs.\\ number of features $d$ (synthetic, $T=600$).",
                "tab:dscale",
                ["$d$", "median $\\|\\theta^*\\|$", "uniform, abs.\\ 0.5", "adaptive A, abs.\\ 0.5",
                 "uniform, rel.\\ 0.25", "adaptive A, rel.\\ 0.25"], out, "cccccc",
                "Questions until the error stays below the threshold; median over 40 shoppers per seed, mean $\\pm$ std "
                "over 5 seeds. n.r.\\ ($m/5$): the per-seed median was not reached within $T$ in $m$ of 5 seeds.")
    # Task 4 / 5: real catalog
    h, rows = read(f"{R}/realdata/benchmark_table.csv")
    cols = ["rel err@50 (median; mean±std over seeds)", "rel err@1000 (median; mean±std over seeds)",
            "frac shoppers never rel<0.25",
            "pred err@50 ||X(th-th*)||/||X th*|| (median)", "pred err@1000 ||X(th-th*)||/||X th*|| (median)",
            "top-1 match rate@50", "top-1 match rate@1000"]
    ix = [h.index(c) for c in cols]
    write_table("tab_realdata.tex",
                "Real UCI car catalog ($d=10$, $T=1000$; $\\theta^*$ is a hedonic-regression proxy, not estimated "
                "from choices).", "tab:realdata",
                ["rule", "rel.\\ @50", "rel.\\ @1000", "frac.\\ never rel.\\ $<0.25$", "pred.\\ @50",
                 "pred.\\ @1000", "top-1 @50", "top-1 @1000"],
                [[tex_label(r[0])] + [cell(r[j]) for j in ix] for r in rows], "lccccccc",
                "Prediction error $\\|X(\\hat\\theta-\\theta^*)\\|/\\|X\\theta^*\\|$ over the shopper's 30-car catalog "
                "(median); top-1 = share of shoppers with $\\arg\\max_i x_i^\\top\\hat\\theta=\\arg\\max_i x_i^\\top\\theta^*$. "
                "Median over 40 shoppers per seed, mean $\\pm$ std over 5 seeds.")
    # Task 6A
    h, rows = read(f"{R}/ddm/ddm6a_table.csv")
    out = []
    for r in rows:
        world = "DDM" if r[0].startswith("DDM") else "lognormal"
        est = r[1].replace("assumes a=", "assumes $a=").replace(", a estimated", ", $a$ estimated")
        est = re.sub(r"\$a=([\d.]+)", r"$a=\1$", est)
        out.append([world, est] + [cell(x) for x in r[2:]])
    write_table("tab_ddm6a.tex",
                "Estimators fit to identical answers (synthetic DDM shoppers, pairs without outside option, uniformly "
                "random pairs, $T=300$; true $a=1$, $t_0=0.3$).", "tab:ddm6a",
                ["RT process", "estimator", "rel.\\ @10", "rel.\\ @30", "rel.\\ @100", "rel.\\ @300", "questions",
                 "frac.\\ never", "angle @300 ($^\\circ$)"], out, "llccccccc",
                PROTO + "Lognormal: RT $= t_0 + \\mathrm{LogNormal}(\\ln 0.75 - 0.32|v|,\\,0.5)$, same choices as the DDM "
                        "world. n.r.\\ ($m/5$): not reached within $T$ in $m$ of 5 seeds.")
    # Task 6B grid
    h, rows = read(f"{R}/ddm/ddm6b_grid.csv")
    added = {"close-10%", "extreme-10%"}
    out = []
    for r in rows:
        lab = tex_label(r[0])
        if any(r[0].startswith(a) for a in added):
            lab += r"\textsuperscript{\dag}"
        out.append([lab] + [cell(x) for x in r[1:]])
    write_table("tab_ddm6b.tex",
                "Questions until the relative error stays below 0.25, question rule $\\times$ estimator (synthetic DDM "
                "shoppers, $a=1$, $t_0=0.3$, $T=300$).", "tab:ddm6b",
                ["rule"] + [x.replace("(a)", "(a)").replace("(b)", "(b)").replace("(c)", "(c)") for x in h[1:]],
                out, "lccc",
                "Median over 40 shoppers per seed, mean $\\pm$ std over 5 seeds. n.r.\\ ($m/5$): not reached within "
                "$T$ in $m$ of 5 seeds. \\textsuperscript{\\dag}Diversity-controlled variants (uniform draw among the 10\\% "
                "closest / most extreme pairs), not part of the original rule set.")


# ---------------- figures ----------------
def load(path, keys, name):
    z = np.load(path)
    res = {}
    for key in keys:
        n = name(key)
        res[key] = {"errs": z[f"{n}__errs"], "rel": z[f"{n}__rel"], "pred": z[f"{n}__pred"],
                    "top1": z[f"{n}__top1"].astype(float)}
    return res


def figures():
    os.makedirs(FIGS, exist_ok=True)
    cfg = Config()
    res = load(f"{R}/benchmark_errors.npz", list(BENCH_RULES), str)
    plots.plot_benchmark(res, BENCH_RULES, cfg, f"{FIGS}/fig_benchmark_relative.pdf", metric="rel")
    ks = (2, 3, 5, 10, 15)
    keys = [(a, k) for a in K_RULES for k in ks]
    res = load(f"{R}/bestofk_errors.npz", keys, lambda kk: f"{kk[0]}_k{kk[1]}")
    plots.plot_bestofk(res, K_RULES, ks, cfg, f"{FIGS}/fig_bestofk_relative.pdf", metric="rel")
    rcfg = Config(d=10, T=1000, extra={"world": "autos"})
    res = load(f"{R}/realdata/benchmark_errors.npz", list(BENCH_RULES), str)
    plots.plot_prediction(res, BENCH_RULES, rcfg, f"{FIGS}/fig_realdata_prediction.pdf")
    plots.plot_benchmark(res, BENCH_RULES, rcfg, f"{FIGS}/fig_realdata_relative.pdf", metric="rel")
    # DDM 6A / 6B (only relative-error trajectories are saved, which is all these figures use)
    z = np.load(f"{R}/ddm/ddm6a_rel.npz")
    res = {}
    for k in z.files:
        w, rest = k.split("__")
        est, a = rest.rsplit("_a", 1)
        res[(w, (est, float(a)))] = {"rel": z[k]}
    plots.plot_ddm6a(res, cfg, f"{FIGS}/fig_ddm6a.pdf", dx._label_6a)
    z = np.load(f"{R}/ddm/ddm6b_rel.npz")
    res = {tuple(k.split("__")): {"rel": z[k]} for k in z.files}
    plots.plot_ddm6b(res, dx.RULES_6B, dx.EST_6B, cfg, f"{FIGS}/fig_ddm6b.pdf")
    plot_dscale_from_table(f"{FIGS}/fig_dscale.pdf")


def _pm(s):
    if "±" not in s:
        return np.nan, np.nan
    a, b = s.split("±")
    return float(a), float(b)


def plot_dscale_from_table(path):
    """Two panels (absolute 0.5 / relative 0.25) from dscale_table.csv (mean ± std over seeds of per-seed medians).
    Points whose per-seed median was not reached in some seed are omitted and marked in the legend."""
    import matplotlib.pyplot as plt
    h, rows = read(f"{R}/dscale_table.csv")
    d = np.array([float(r[0]) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    for ax, (title, cu, ca) in zip(axes, [("absolute threshold ‖θ̂−θ*‖ < 0.5", 2, 6),
                                          ("relative threshold ‖θ̂−θ*‖/‖θ*‖ < 0.25", 3, 7)]):
        for col, c, lab in ((cu, plots.CAT[1], "uniform pairs"), (ca, plots.CAT[0], "adaptive A-opt")):
            mu, sd = np.array([_pm(r[col]) for r in rows]).T
            ok = np.isfinite(mu)
            miss = "" if ok.all() else f" (d={', '.join(str(int(x)) for x in d[~ok])}: not reached)"
            ax.errorbar(d[ok], mu[ok], yerr=sd[ok], color=c, marker="o", capsize=3, label=lab + miss)
        ax.set_xlabel("number of features d")
        ax.set_ylabel("questions to stay below threshold")
        ax.set_xticks(d)
        ax.set_title(title, loc="left", color=plots.INK, fontsize=9.5)
        ax.legend(fontsize=8.5)
    fig.suptitle("Synthetic data, T = 600, 5 seeds × 40 shoppers (mean ± std over seeds of per-seed medians)",
                 color=plots.INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


CAPTIONS = """# Figure captions (one sentence each)

- **fig_benchmark_relative.pdf**: Median relative error ‖θ̂−θ*‖/‖θ*‖ (IQR band) versus number of questions for static and adaptive pair designs on synthetic shoppers (d = 4, 5 seeds × 40 shoppers); (a) compares designs, (b) varies the plug-in guess θ0 of the static A-optimal design.
- **fig_bestofk_relative.pdf**: Median relative error versus questions (top) and versus products viewed (bottom) for random, adaptive D-optimal and adaptive A-optimal assortments of size k ∈ {2, 3, 5, 10, 15} (synthetic, d = 4; greedy selection for k ≥ 5).
- **fig_dscale.pdf**: Questions until the error stays below the absolute (0.5) or relative (0.25) threshold versus the number of features d, for uniform pairs and adaptive A-optimal pairs (synthetic, T = 600; mean ± std over 5 seeds of per-shopper medians).
- **fig_realdata_prediction.pdf**: Utility prediction error ‖X(θ̂−θ*)‖/‖Xθ*‖ over the shopper's catalog (a) and top-1 match rate (b) versus questions on the real UCI car catalog (d = 10) with a hedonic-proxy θ*.
- **fig_realdata_relative.pdf**: Median relative parameter error versus questions on the real UCI car catalog (d = 10, T = 1000) with a hedonic-proxy θ*.
- **fig_ddm6a.pdf**: Median relative error versus questions for choice-only, threshold and full-DDM estimators fit to identical answers from simulated drift-diffusion shoppers (a), with misspecified boundary a (b), and with lognormal (non-DDM) response times (c).
- **fig_ddm6b.pdf**: Median relative error versus questions for five question-selection rules plus two diversity-controlled variants (dashed), under choice-only, full-DDM and threshold estimators (simulated DDM shoppers, a = 1, t0 = 0.3).
"""


if __name__ == "__main__":
    tables()
    figures()
    with open(os.path.join(FIGS, "captions.md"), "w") as f:
        f.write(CAPTIONS)
    print("wrote", sorted(os.listdir(LATEX)), sorted(os.listdir(FIGS)))
