"""Experiment runners.

Randomness (new experiments):
  * shopper (seed, i): catalog X, theta*, a random unit direction u (used for plug-in guesses
    theta_0 = theta* + r0 u, shared across r0), and T pre-drawn uniforms for the shopper's answers.
    All rules see the SAME shopper and the SAME answer uniforms (common random numbers), so rule
    differences are not confounded by different shoppers.
  * each rule gets its own stream for its own randomness (random pairs, static sampling).
The legacy experiment instead replays v1's single global stream so it reproduces v1 numerically.
"""
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

from . import designs as dz
from .model import (Config, choice_probs, fisher_info, fit_map, make_catalog, make_shopper,
                    option_feats, sample_choice)

THRESH = 0.5
REL_THRESH = 0.25   # relative error: ||theta_hat - theta*|| / ||theta*||


# ---------------- core loop ----------------
def run_loop(X, theta_true, rule, T, cfg, rule_rng, respond, info_at="running", path=None):
    """One shopper x one rule for T questions. Returns (errors (T,), leave indicator (T,)).

    info_at: how the accumulated information A handed to the rule is formed.
      "running" (default, v1 behaviour): A += I(Z_t, theta_hat_t), i.e. each question's Fisher matrix is
                 frozen at the estimate when it was asked.
      "current": A = ridge*I + sum_s I(Z_s, theta_hat_t), recomputed at the CURRENT estimate every round
                 (= the Hessian of the negative log posterior at theta_hat_t, i.e. the Newton Hessian).
    path: optional (T, d) array, filled with theta_hat after each answer."""
    d, K = X.shape[1], rule.k
    Zs = np.zeros((T, K + 1, d))
    cs = np.zeros(T, dtype=int)
    theta_hat = np.zeros(d)
    A = cfg.ridge * np.eye(d)
    errs = np.empty(T)
    for t in range(T):
        S = rule.propose(t, theta_hat, A, rule_rng)
        Z = option_feats(X, S)
        c = respond(t, choice_probs(Z, theta_true))
        Zs[t], cs[t] = Z, c
        theta_hat = fit_map(Zs[:t + 1], cs[:t + 1], theta_hat, cfg.ridge, cfg.newton_iters)
        if info_at == "current":
            A = cfg.ridge * np.eye(d) + fisher_info(Zs[:t + 1], theta_hat).sum(0)
        else:
            A = A + fisher_info(Z, theta_hat)    # as in v1: information accumulated at the running estimate
        errs[t] = np.linalg.norm(theta_hat - theta_true)
        if path is not None:
            path[t] = theta_hat
    return errs, cs == 0


# ---------------- shoppers and rules ----------------
def shopper_ctx(seed, i, cfg):
    rng = np.random.default_rng([seed, i])
    X = make_catalog(rng, cfg)
    theta = make_shopper(rng, cfg)
    u = rng.normal(size=cfg.d); u /= np.linalg.norm(u)
    U = rng.random(cfg.T)
    return dict(X=X, theta=theta, u=u, U=U)


BENCH_RULES = {   # key -> display label
    "uniform": "uniform (= random pairs)",
    "pop_oracle": "popularity, θ0=θ*",
    "pop_r1": "popularity, ‖θ0−θ*‖=1",
    "static_oracle": "static A-opt, θ0=θ* (oracle)",
    "static_r0.5": "static A-opt, ‖θ0−θ*‖=0.5",
    "static_r1": "static A-opt, ‖θ0−θ*‖=1",
    "static_r2": "static A-opt, ‖θ0−θ*‖=2",
    "static_zero": "static A-opt, θ0=0",
    "adapt_D": "adaptive D-opt",
    "adapt_A": "adaptive A-opt",
}
K_RULES = {"random": "random", "D": "adaptive D-opt", "A": "adaptive A-opt"}


def k_label(key, k, n=30):
    from math import comb
    if key == "random":
        return f"random, k={k}"
    return f"{K_RULES[key]}, k={k} ({'exhaustive' if comb(n, k) <= dz.EXHAUSTIVE_MAX else 'greedy'})"


def theta0_for(key, ctx):
    if key.endswith("oracle"):
        return ctx["theta"]
    if key.endswith("zero"):
        return np.zeros_like(ctx["theta"])
    r0 = float(key.split("_r")[1])
    return ctx["theta"] + r0 * ctx["u"]


def build_rule(key, k, ctx, cfg, rng):
    X, n = ctx["X"], cfg.n_products
    if key in ("uniform", "random"):
        return dz.RandomRule(n, k)
    if key == "adapt_D":
        return dz.AdaptivePairRule(X, "D")
    if key == "adapt_A":
        return dz.AdaptivePairRule(X, "A")
    if key in ("D", "A"):
        return dz.adaptive_subset_rule(X, k, key)     # exhaustive if C(n,k) <= 5000 (k<=3 here), else greedy
    pairs = dz.all_pairs(n)
    th0 = theta0_for(key, ctx)
    lam = cfg.extra.get("design_ridge", 1.0 / cfg.T)
    if key.startswith("static"):
        D, info = dz.a_optimal_static_design(X, th0, pairs, lam)
        info.pop("hist")
    elif key.startswith("pop"):
        D, info = dz.popularity_design(X, th0, pairs), {}
    else:
        raise KeyError(key)
    # quality of the design under the TRUE theta*: tr((lam I + Sigma_D(theta*))^{-1})
    I_true = dz.pair_fishers(X, ctx["theta"], pairs)
    info["true_A_crit"] = float(np.trace(np.linalg.inv(lam * np.eye(cfg.d) + np.tensordot(D, I_true, 1))))
    return dz.StaticRule(pairs, D, cfg.T, rng, info)


CUR_SUFFIX = "_cur"   # rule key suffix: same rule, accumulated information recomputed at the current estimate


def path_metrics(path, theta, X):
    """Per-question error metrics from the estimate path (T, d):
       abs  = ||theta_hat - theta*||
       rel  = ||theta_hat - theta*|| / ||theta*||                  (primary metric from Task 5 on)
       pred = ||X (theta_hat - theta*)|| / ||X theta*||           (utility prediction error over the catalog)
       top1 = argmax_i x_i.theta_hat == argmax_i x_i.theta*         (top-1 match over the catalog)"""
    diff = path - theta
    ab = np.linalg.norm(diff, axis=1)
    return dict(abs=ab, rel=ab / np.linalg.norm(theta),
                pred=np.linalg.norm(diff @ X.T, axis=1) / np.linalg.norm(X @ theta),
                top1=(np.argmax(path @ X.T, axis=1) == np.argmax(X @ theta)).astype(float))


def run_task(task):
    cfg, seed, i, key, k = task
    ctx = shopper_ctx(seed, i, cfg)
    rng = np.random.default_rng([seed, i, zlib.crc32(f"{key}|{k}".encode())])
    info_at = "current" if key.endswith(CUR_SUFFIX) else "running"
    base_key = key[:-len(CUR_SUFFIX)] if key.endswith(CUR_SUFFIX) else key
    rule = build_rule(base_key, k, ctx, cfg, rng)
    path = np.empty((cfg.T, cfg.d))
    errs, leaves = run_loop(ctx["X"], ctx["theta"], rule, cfg.T, cfg, rng,
                            lambda t, p: sample_choice(p, ctx["U"][t]), info_at=info_at, path=path)
    m = path_metrics(path, ctx["theta"], ctx["X"])
    assert np.allclose(m["abs"], errs)
    return task[1:], m, leaves.mean(), getattr(rule, "info", {})


def run_grid(tasks, workers, label):
    out = {}
    t0 = time.time()
    n = len(tasks)
    step = max(1, n // 20)
    with Pool(workers) as pool:
        for j, (key, m, lv, info) in enumerate(pool.imap_unordered(run_task, tasks, chunksize=2)):
            out[key] = (m, lv, info)
            if (j + 1) % step == 0 or j + 1 == n:
                el = time.time() - t0
                print(f"  [{label}] {j + 1}/{n} runs  {el:6.0f}s elapsed, ~{el / (j + 1) * (n - j - 1):5.0f}s left",
                      flush=True)
    return out


METRICS = ("abs", "rel", "pred", "top1")


def collect(out, cfg, keys, k_of):
    """-> {key: dict(errs = abs error (S, N, T), rel, pred, top1 (S, N, T), leave (S, N), info list)}"""
    res = {}
    for key in keys:
        k = k_of(key)
        rk = key[0] if isinstance(key, tuple) else key
        get = lambda s, i: out[(s, i, rk, k)]
        r = {m: np.array([[get(s, i)[0][m] for i in range(cfg.n_shoppers)] for s in cfg.seeds]) for m in METRICS}
        r["errs"] = r.pop("abs")
        r["leave"] = np.array([[get(s, i)[1] for i in range(cfg.n_shoppers)] for s in cfg.seeds])
        r["info"] = [get(s, i)[2] for s in cfg.seeds for i in range(cfg.n_shoppers)]
        res[key] = r
    return res


def save_res(path, res, name=str):
    arrs = {}
    for key, r in res.items():
        for m in ("errs", "rel", "pred"):
            arrs[f"{name(key)}__{m}"] = r[m].astype(np.float32)
        arrs[f"{name(key)}__top1"] = r["top1"].astype(np.uint8)
        arrs[f"{name(key)}__leave"] = r["leave"]
    np.savez_compressed(path, **arrs)


# ---------------- metrics ----------------
def questions_to_stay_below(errs, thresh=THRESH):
    """First T after which the error STAYS below thresh (1-based). inf if still >= thresh at the end."""
    bad = errs >= thresh
    if bad[-1]:
        return np.inf
    if not bad.any():
        return 1.0
    return float(np.flatnonzero(bad)[-1] + 2)


def per_seed_metrics(E, L, at=(10, 50, 300)):
    """E: (S, N, T). Per seed: median over shoppers. Returns dict name -> (S,) array."""
    m = {f"err@{t}": np.median(E[:, :, t - 1], axis=1) for t in at if t <= E.shape[2]}
    stay = np.array([[questions_to_stay_below(e) for e in Es] for Es in E])
    m["T_stay<0.5"] = np.median(stay, axis=1)
    m["censored_frac"] = np.isinf(stay).mean(axis=1)
    m["leave_rate"] = L.mean(axis=1)
    return m


def full_metrics(r, at, pred_at=()):
    """Absolute metrics (as before) plus relative-error metrics, and optionally prediction metrics at pred_at."""
    m = per_seed_metrics(r["errs"], r["leave"], at)
    for t in at:
        if t <= r["rel"].shape[2]:
            m[f"rel@{t}"] = np.median(r["rel"][:, :, t - 1], axis=1)
    stay = np.array([[questions_to_stay_below(e, REL_THRESH) for e in Es] for Es in r["rel"]])
    m["T_rel"] = np.median(stay, axis=1)
    m["censored_rel"] = np.isinf(stay).mean(axis=1)
    for t in pred_at:
        m[f"pred@{t}"] = np.median(r["pred"][:, :, t - 1], axis=1)
        m[f"top1@{t}"] = r["top1"][:, :, t - 1].mean(axis=1)
    return m


def fmt(vals, digits=3):
    vals = np.asarray(vals, float)
    if np.isinf(vals).any():
        return f">{'T'} in {np.isinf(vals).sum()}/{len(vals)} seeds"
    return f"{vals.mean():.{digits}f} ± {vals.std(ddof=1) if len(vals) > 1 else 0:.{digits}f}"


def write_csv(path, header, rows):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------- experiments ----------------
def exp_legacy(cfg, outdir):
    """Re-run v1 (random pairs vs adaptive D-opt, seed 0) through the refactored code, replaying v1's
    single global RNG stream, and compare with results/v1_baseline_seed0.npz from the original code."""
    rng = np.random.default_rng(0)
    rules = {"random": lambda X: dz.RandomRule(cfg.n_products, 2),
             "dopt": lambda X: dz.AdaptivePairRule(X, "D")}
    E = {k: [] for k in rules}
    Lv = {k: [] for k in rules}
    t0 = time.time()
    for r in range(cfg.n_shoppers):
        X, theta = make_catalog(rng, cfg), make_shopper(rng, cfg)
        for name, mk in rules.items():
            e, lv = run_loop(X, theta, mk(X), cfg.T, cfg, rng, lambda t, p: rng.choice(len(p), p=p))
            E[name].append(e); Lv[name].append(lv.mean())
        if (r + 1) % 10 == 0:
            print(f"  [legacy] shopper {r + 1}/{cfg.n_shoppers}  {time.time() - t0:.0f}s", flush=True)
    rows, ok = [], True
    base_path = os.path.join(outdir, "v1_baseline_seed0.npz")
    base = np.load(base_path) if os.path.exists(base_path) else None
    for name in rules:
        new = np.array(E[name])
        line = [name, float(np.median(new[:, 49])), float(np.median(new[:, -1])), float(np.mean(Lv[name]))]
        if base is not None:
            old = base[f"err_{name}"]
            diff = np.abs(new - old).max()
            same_leave = np.allclose(np.array(Lv[name]), base[f"leave_{name}"])
            line += [float(np.median(old[:, 49])), float(np.median(old[:, -1])), float(base[f"leave_{name}"].mean()),
                     float(diff), bool(same_leave)]
            ok &= diff < 1e-6 and same_leave
        rows.append(line)
    write_csv(os.path.join(outdir, "legacy_check.csv"),
              ["rule", "new_err@50", "new_err@300", "new_leave", "v1_err@50", "v1_err@300", "v1_leave",
               "max_abs_traj_diff", "leave_rates_equal"], rows)
    for r in rows:
        print("   " + ", ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in r))
    print(f"  legacy reproduction: {'PASS' if ok else 'FAIL'}" if base is not None else "  (no v1 baseline found)")
    return ok


def summarize(res, keys, label_of, cfg, at, pred_at=()):
    """Table: relative-error columns first (primary), then the old absolute columns, then leave rate,
    then prediction metrics at pred_at. Returns (header, rows, per-seed header, per-seed rows, metrics)."""
    cols = ([(f"rel@{t}", f"rel err@{t} (median; mean±std over seeds)", 3) for t in at] +
            [("T_rel", f"questions to stay rel<{REL_THRESH} (median)", 1),
             ("censored_rel", f"frac shoppers never rel<{REL_THRESH}", 2)] +
            [(f"err@{t}", f"abs err@{t}", 3) for t in at] +
            [("T_stay<0.5", "questions to stay abs<0.5 (median)", 1),
             ("censored_frac", "frac shoppers never abs<0.5", 2),
             ("leave_rate", "leave rate", 3)] +
            [c for t in pred_at for c in ((f"pred@{t}", f"pred err@{t} ||X(th-th*)||/||X th*|| (median)", 3),
                                          (f"top1@{t}", f"top-1 match rate@{t}", 2))])
    header = ["rule"] + [c[1] for c in cols]
    rows, raw, ms = [], [], {}
    for key in keys:
        m = full_metrics(res[key], at, pred_at)
        ms[key] = m
        rows.append([label_of(key)] + [fmt(m[c[0]], c[2]) for c in cols])
        for s, seed in enumerate(cfg.seeds):
            raw.append([label_of(key), seed] + [m[c[0]][s] for c in cols])
    return header, rows, ["rule", "seed"] + [c[0] for c in cols], raw, ms


def exp_benchmark(cfg, outdir, workers):
    keys = list(BENCH_RULES)
    tasks = [(cfg, s, i, key, 2) for s in cfg.seeds for i in range(cfg.n_shoppers) for key in keys]
    print(f"benchmark: {len(tasks)} runs ({len(keys)} rules x {len(cfg.seeds)} seeds x {cfg.n_shoppers} shoppers, T={cfg.T})")
    out = run_grid(tasks, workers, "benchmark")
    res = collect(out, cfg, keys, lambda key: 2)
    save_res(os.path.join(outdir, "benchmark_errors.npz"), res)
    at = (50, cfg.T)
    pred_at = tuple(t for t in sorted({50, 300, cfg.T}) if t <= cfg.T)
    header, rows, rh, raw, _ = summarize(res, keys, BENCH_RULES.get, cfg, at, pred_at)
    write_csv(os.path.join(outdir, "benchmark_table.csv"), header, rows)
    write_csv(os.path.join(outdir, "benchmark_per_seed.csv"), rh, raw)
    paired = paired_ratios(res, "adapt_A", ["uniform", "static_oracle", "static_r1", "static_zero", "adapt_D"],
                           BENCH_RULES.get, cfg, ts=(50, cfg.T))
    write_csv(os.path.join(outdir, "benchmark_paired.csv"),
              ["comparison", "T", "median ratio err(other)/err(adaptive A) (mean±std over seeds)",
               "frac shoppers where adaptive A lower (mean±std)"], paired)
    # static design diagnostics
    drows = []
    for key in keys:
        info = res[key]["info"]
        if not info or "true_A_crit" not in info[0]:
            continue
        tc = np.array([d["true_A_crit"] for d in info])
        row = [BENCH_RULES[key], np.median(tc)]
        if "rel_gap" in info[0]:
            rg = np.array([d["rel_gap"] for d in info])
            row += [rg.max(), all(d["converged"] for d in info), np.median([d["iters"] for d in info]),
                    np.median([d["support"] for d in info])]
        drows.append(row)
    # uniform design for reference
    uc = []
    for s in cfg.seeds:
        for i in range(cfg.n_shoppers):
            ctx = shopper_ctx(s, i, cfg)
            I = dz.pair_fishers(ctx["X"], ctx["theta"], dz.all_pairs(cfg.n_products))
            uc.append(np.trace(np.linalg.inv(np.eye(cfg.d) / cfg.T + I.mean(0))))
    drows.insert(0, [BENCH_RULES["uniform"], np.median(uc)])
    write_csv(os.path.join(outdir, "static_designs.csv"),
              ["design", "median true tr(Sigma_D(theta*)^-1)", "max FW rel. duality gap", "all converged",
               "median FW iters", "median support (D>1e-4)"], drows)
    from . import plots
    plots.plot_benchmark(res, BENCH_RULES, cfg, os.path.join(outdir, "benchmark_error_vs_T.png"), metric="rel")
    plots.plot_benchmark(res, BENCH_RULES, cfg, os.path.join(outdir, "benchmark_error_vs_T_abs.png"), metric="errs")
    plots.plot_prediction(res, BENCH_RULES, cfg, os.path.join(outdir, "benchmark_prediction.png"))
    print_table(header, rows)
    return res


def paired_ratios(res, ref, others, label_of, cfg, ts=(50, 300), metric="errs"):
    """Paired ratio err(other)/err(ref) per shopper. The ratio is the same for absolute and relative error
    (same shopper, same ||theta*||)."""
    rows = []
    Er = res[ref][metric]
    for o in others:
        Eo = res[o][metric]
        for t in ts:
            ratio = np.median(Eo[:, :, t - 1] / Er[:, :, t - 1], axis=1)
            win = (Er[:, :, t - 1] < Eo[:, :, t - 1]).mean(axis=1)
            rows.append([f"{label_of(o)} vs {label_of(ref)}", t, fmt(ratio), fmt(win, 2)])
    return rows


def exp_bestofk(cfg, outdir, workers, ks=(2, 3, 5, 10, 15)):
    tasks = [(cfg, s, i, key, k) for s in cfg.seeds for i in range(cfg.n_shoppers)
             for key in K_RULES for k in ks]
    print(f"best-of-k: {len(tasks)} runs ({len(K_RULES)} rules x k in {ks} x {len(cfg.seeds)} seeds x "
          f"{cfg.n_shoppers} shoppers, T={cfg.T})")
    # heaviest tasks first for better load balance
    tasks.sort(key=lambda t: -(t[4] if t[3] != "random" else 0))
    out = run_grid(tasks, workers, "best-of-k")
    keys = [(key, k) for key in K_RULES for k in ks]
    res = collect(out, cfg, keys, lambda kk: kk[1])
    save_res(os.path.join(outdir, "bestofk_errors.npz"), res, name=lambda kk: f"{kk[0]}_k{kk[1]}")
    label = lambda kk: k_label(kk[0], kk[1], cfg.n_products)
    at = (10, 50, cfg.T)
    header, rows, rh, raw, ms = summarize(res, keys, label, cfg, at)
    # products viewed to reach the threshold = k * questions (relative and absolute)
    header += [f"products viewed to stay rel<{REL_THRESH} (k x median questions)",
               "products viewed to stay abs<0.5 (k x median questions)"]
    for row, kk in zip(rows, keys):
        row += [fmt(kk[1] * ms[kk]["T_rel"], 0), fmt(kk[1] * ms[kk]["T_stay<0.5"], 0)]
    write_csv(os.path.join(outdir, "bestofk_table.csv"), header, rows)
    write_csv(os.path.join(outdir, "bestofk_per_seed.csv"), rh, raw)
    # small budget: T = 10
    sb = []
    for key in K_RULES:
        for k in (2, 3, 15):
            m = ms[(key, k)]
            sb.append([k_label(key, k, cfg.n_products), k, 10 * k, fmt(m["rel@10"]), fmt(m["err@10"]),
                       fmt(m["leave_rate"], 3)])
    write_csv(os.path.join(outdir, "smallbudget_table.csv"),
              ["rule", "k", "products viewed (10k)", "relative error after 10 questions (median; mean±std over seeds)",
               "absolute error after 10 questions", "leave rate"], sb)
    from . import plots
    plots.plot_bestofk(res, K_RULES, ks, cfg, os.path.join(outdir, "bestofk_error.png"), metric="rel")
    plots.plot_bestofk(res, K_RULES, ks, cfg, os.path.join(outdir, "bestofk_error_abs.png"), metric="errs")
    print_table(header, rows)
    print_table(["rule", "k", "viewed", "rel@10", "abs@10", "leave"], sb)
    return res


def greedy_sanity(cfg, outdir, ks=(2, 3, 5, 10, 15), n_cases=30, n_random=2000, seed=123):
    """Greedy vs best of n_random random k-subsets (and vs exhaustive search when C(n,k) <= 5000),
    at a perturbed estimate theta_hat = theta* + N(0, 0.3^2 I) and an A built from 20 random questions.
    Reports the criterion GAIN over A (no new question) achieved by each method."""
    from math import comb
    from itertools import combinations
    from .model import fisher_info as FI
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        for crit in ("D", "A"):
            sc = dz.CRITERIA[crit]
            g_r, g_x, win = [], [], []
            for c in range(n_cases):
                ctx = shopper_ctx(10_000 + c, 0, cfg)
                X = ctx["X"]
                th = ctx["theta"] + 0.3 * rng.normal(size=cfg.d)
                past = np.array([rng.choice(cfg.n_products, k, replace=False) for _ in range(20)])
                A = cfg.ridge * np.eye(cfg.d) + FI(option_feats(X, past), th).sum(0)
                base = sc(A)
                gg = sc(A + FI(option_feats(X, dz.greedy_subset(X, th, A, k, sc)), th)) - base
                R = np.array([rng.choice(cfg.n_products, k, replace=False) for _ in range(n_random)])
                gr = sc(A[None] + FI(option_feats(X, R), th)).max() - base
                g_r.append(gg / gr); win.append(gg >= gr - 1e-12)
                if comb(cfg.n_products, k) <= 5000:
                    allS = np.array(list(combinations(range(cfg.n_products), k)))
                    gx = sc(A[None] + FI(option_feats(X, allS), th)).max() - base
                    g_x.append(gg / gx)
            rows.append([k, crit, np.median(g_r), np.min(g_r), np.mean(win),
                         np.median(g_x) if g_x else "", np.min(g_x) if g_x else ""])
            print(f"  [greedy sanity] k={k:2d} {crit}: greedy/best-random gain median {np.median(g_r):.3f} "
                  f"min {np.min(g_r):.3f}" + (f"; greedy/exhaustive median {np.median(g_x):.3f} min {np.min(g_x):.3f}"
                                              if g_x else ""), flush=True)
    write_csv(os.path.join(outdir, "greedy_sanity.csv"),
              ["k", "criterion", "median gain ratio greedy/best-of-2000-random",
               "min gain ratio greedy/best-random", "frac cases greedy >= best-random",
               "median gain ratio greedy/exhaustive", "min gain ratio greedy/exhaustive"], rows)


def exp_dscale(cfg, outdir, workers, dims=(2, 4, 6, 8, 12, 16), T=600):
    """Questions needed vs number of features d (synthetic world), uniform pairs vs adaptive A-opt.
    One run per (d, rule, seed, shopper). Fits questions ~ a + b*d and reports the fit and a log-log slope."""
    from dataclasses import replace
    keys = ["uniform", "adapt_A"]
    per_d = {}
    for d in dims:
        cfg_d = replace(cfg, d=d, T=T, extra={"world": "synthetic"})
        tasks = [(cfg_d, s, i, key, 2) for s in cfg_d.seeds for i in range(cfg_d.n_shoppers) for key in keys]
        print(f"dscale d={d}: {len(tasks)} runs, T={T}", flush=True)
        out = run_grid(tasks, workers, f"d={d}")
        res = collect(out, cfg_d, keys, lambda key: 2)
        per_d[d] = {key: per_seed_metrics(res[key]["errs"], res[key]["leave"], (T,)) for key in keys}
        # relative metric: error / ||theta*|| (the absolute threshold gets harder as ||theta*|| grows with d)
        norms = np.array([[np.linalg.norm(shopper_ctx(s, i, cfg_d)["theta"]) for i in range(cfg_d.n_shoppers)]
                          for s in cfg_d.seeds])
        for key in keys:
            rel = res[key]["errs"] / norms[:, :, None]
            q = np.array([[questions_to_stay_below(e, REL_THRESH) for e in Es] for Es in rel])
            per_d[d][key]["T_rel"] = np.median(q, axis=1)
            per_d[d][key]["norm_median"] = float(np.median(norms))
    rows = []
    for d in dims:
        row = [d, f"{per_d[d][keys[0]]['norm_median']:.2f}"]
        for key in keys:
            m = per_d[d][key]
            row += [fmt(m["T_stay<0.5"], 1), fmt(m["T_rel"], 1), fmt(m["err@%d" % T]), fmt(m["censored_frac"], 2)]
        rows.append(row)
    header = ["d", "median ||theta*||"] + [f"{k}: {x}" for k in keys for x in
              ("questions to stay <0.5 (absolute; median over shoppers; mean±std over seeds)",
               f"questions to stay <{REL_THRESH} relative",
               f"err@{T}", "frac shoppers never <0.5 (absolute)")]
    write_csv(os.path.join(outdir, "dscale_table.csv"), header, rows)
    # linear and log-log fits of questions vs d, for both metrics
    fits = []
    for metric, field in (("absolute 0.5", "T_stay<0.5"), (f"relative {REL_THRESH}", "T_rel")):
        for key in keys:
            ys = np.array([per_d[d][key][field] for d in dims], float)   # (D, S)
            if not np.isfinite(ys).all():
                fits.append([metric, key, "n/a (some runs never reach the threshold within T)", "", ""])
                continue
            x = np.repeat(np.array(dims, float), ys.shape[1])
            y = ys.reshape(-1)
            b, a = np.polyfit(x, y, 1)
            r2 = 1 - ((y - (a + b * x)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            p = np.polyfit(np.log(np.array(dims, float)), np.log(ys.mean(1)), 1)[0]
            fits.append([metric, key, f"questions ≈ {a:.1f} + {b:.2f}·d (R² = {r2:.3f})", f"log-log slope = {p:.2f}", ""])
    write_csv(os.path.join(outdir, "dscale_fit.csv"), ["threshold", "rule", "linear fit", "log-log slope", ""], fits)
    from . import plots
    plots.plot_dscale(per_d, dims, keys, T, os.path.join(outdir, "dscale_questions_vs_d.png"))
    print_table(["d", "||theta*||"] + [f"{k} (abs)" for k in keys] + [f"{k} (rel)" for k in keys],
                [[r[0], r[1]] + [r[2 + 4 * j] for j in range(len(keys))] + [r[3 + 4 * j] for j in range(len(keys))]
                 for r in rows])
    print_table(["threshold", "rule", "fit", "log-log slope"], [f[:4] for f in fits])
    return per_d


def print_table(header, rows):
    w = [max(len(str(h)), *(len(str(r[j])) for r in rows)) for j, h in enumerate(header)]
    print("  " + " | ".join(str(h).ljust(w[j]) for j, h in enumerate(header)))
    for r in rows:
        print("  " + " | ".join(str(x).ljust(w[j]) for j, x in enumerate(r)))


def exp_infocheck(cfg, outdir, workers):
    """Task 5.5: adaptive A-/D-opt with the accumulated information A recomputed at the CURRENT estimate
    (= Newton Hessian) vs the default (per-question Fisher matrices frozen at the estimate of their round).
    Same shoppers and answer noise as the Task 1 benchmark."""
    keys = ["adapt_A", "adapt_A" + CUR_SUFFIX, "adapt_D", "adapt_D" + CUR_SUFFIX]
    labels = {"adapt_A": "adaptive A-opt (A frozen, default)", "adapt_A_cur": "adaptive A-opt (A at current θ̂)",
              "adapt_D": "adaptive D-opt (A frozen, default)", "adapt_D_cur": "adaptive D-opt (A at current θ̂)"}
    tasks = [(cfg, s, i, key, 2) for s in cfg.seeds for i in range(cfg.n_shoppers) for key in keys]
    print(f"infocheck: {len(tasks)} runs, T={cfg.T}")
    out = run_grid(tasks, workers, "infocheck")
    res = collect(out, cfg, keys, lambda key: 2)
    at = (50, cfg.T)
    header, rows, rh, raw, _ = summarize(res, keys, labels.get, cfg, at)
    write_csv(os.path.join(outdir, "infocheck_table.csv"), header, rows)
    write_csv(os.path.join(outdir, "infocheck_per_seed.csv"), rh, raw)
    paired = []
    for base in ("adapt_A", "adapt_D"):
        paired += paired_ratios(res, base, [base + CUR_SUFFIX], labels.get, cfg, ts=(50, cfg.T), metric="rel")
    write_csv(os.path.join(outdir, "infocheck_paired.csv"),
              ["comparison", "T", "median ratio err(current)/err(frozen) (mean±std over seeds)",
               "frac shoppers where frozen lower (mean±std)"], paired)
    print_table(header, rows)
    print_table(["comparison", "T", "ratio", "frozen lower"], paired)
    return res
