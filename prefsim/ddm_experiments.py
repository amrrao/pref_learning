"""Task 6 experiments: does response time (RT) help the platform learn theta faster?

World: synthetic catalog and shopper as in Task 1 (30 products, d = 4, same shopper_ctx), but questions are
PAIRS with NO outside option: the shopper must pick i or j. Choices and RTs come from the DDM in prefsim/ddm.py
(a = 1, t0 = 0.3), or, for the robustness check, choices from the same logistic model and RTs from a lognormal
process. Common random numbers: shopper (seed, i) has uniforms u1[t] (choice) and u2[t] (RT) for step t, shared
by every estimator and every question rule; random question sequences are shared too.

6A  fixed uniformly random pairs; estimators (a) choice, (b) threshold, (c) full DDM on IDENTICAL data;
    robustness: misspecified a (0.5, 2), a estimated (profile likelihood), lognormal RTs.
6B  question rules close / extreme / random / A-opt (choice info) / A-opt (joint info) x estimators.
"""
import os
import time
import zlib
from multiprocessing import Pool

import numpy as np

from . import ddm
from .designs import all_pairs
from .experiments import REL_THRESH, fmt, print_table, questions_to_stay_below, shopper_ctx, write_csv
from .model import Config

FEATS = ("price", "rating", "brand", "shipping")
CHECK_T = (10, 30, 100, 300)


def _streams(seed, i, T):
    ru = np.random.default_rng([seed, i, 6])
    u1, u2 = ru.random(T), ru.random(T)
    rq = np.random.default_rng([seed, i, 61])
    qidx = rq.integers(435, size=T)              # the uniformly random pair sequence (6A, and 'random' in 6B)
    return u1, u2, qidx


def _respond(v, u1, u2, world, a_true=ddm.A_DEFAULT, t0=ddm.T0_DEFAULT):
    y = 1 if u1 < ddm.p_upper(v, a_true) else -1
    if world == "lognormal":
        dt = float(ddm.lognormal_dt(np.array([v]), np.array([u2]))[0])
    else:
        dt = float(ddm.dt_quantile(np.array([u2]), np.array([v]), a_true)[0])
    return y, t0 + dt


# ---------------- 6A ----------------
# (estimator key, assumed a) per world
EST_6A = {
    "ddm": [("choice", 1.0), ("threshold", 1.0), ("ddm", 1.0),
            ("choice", 0.5), ("choice", 2.0), ("threshold", 0.5), ("threshold", 2.0),
            ("ddm", 0.5), ("ddm", 2.0), ("ddm_ahat", 1.0)],
    "lognormal": [("choice", 1.0), ("threshold", 1.0), ("ddm", 1.0), ("ddm_ahat", 1.0)],
}


def run_6a(task):
    cfg, seed, i, world = task
    ctx = shopper_ctx(seed, i, cfg)
    X, theta = ctx["X"], ctx["theta"]
    u1, u2, qidx = _streams(seed, i, cfg.T)
    P = all_pairs(cfg.n_products)[qidx]
    DX = X[P[:, 0]] - X[P[:, 1]]
    V = DX @ theta
    Y = np.where(u1 < ddm.p_upper(V), 1, -1)
    DT = ddm.lognormal_dt(V, u2) if world == "lognormal" else ddm.dt_quantile(u2, V)
    RT = ddm.T0_DEFAULT + DT
    paths = {}
    for key, a in EST_6A[world]:
        est = ddm.make_estimator(key, cfg.d, a=a)
        paths[(key, a)] = np.array([est.update(DX[t], Y[t], RT[t]).copy() for t in range(cfg.T)])
    return (seed, i, world), dict(paths=paths, theta=theta, rt=RT)


# ---------------- 6B ----------------
RULES_6B = {"close": "close (min |θ̂'Δx|)", "extreme": "extreme (max |θ̂'Δx|, ‖Δx‖ > median)",
            "close10": "close-10% (random among 10% smallest |θ̂'Δx|)",
            "extreme10": "extreme-10% (random among 10% largest |θ̂'Δx|, ‖Δx‖ > median)",
            "random": "random", "aopt_choice": "A-opt, choice info", "aopt_rt": "A-opt, joint (choice, RT) info"}
# close10 / extreme10 are NOT in the spec: the spec's argmax/argmin rules keep asking the same few pairs
# (extreme: 1-5 distinct pairs in 100 questions), so these randomized versions separate "close vs extreme"
# from "no question diversity".
EST_6B = ("choice", "ddm", "threshold")


def choose(rule, t, theta_hat, DXc, past_dx, big, qidx, rng):
    if rule == "random":
        return int(qidx[t])
    jitter = 1e-9 * rng.random(len(DXc))          # breaks exact ties at random (e.g. theta_hat = 0 at t = 0)
    vhat = DXc @ theta_hat
    if rule == "close":
        return int(np.argmin(np.abs(vhat) + jitter))
    if rule == "extreme":
        return int(np.argmax(np.where(big, np.abs(vhat) + jitter, -np.inf)))
    if rule == "close10":
        score = np.abs(vhat) + jitter
        pool = np.flatnonzero(score <= np.quantile(score, 0.10))
        return int(rng.choice(pool))
    if rule == "extreme10":
        score = np.where(big, np.abs(vhat) + jitter, -np.inf)
        pool = np.flatnonzero(score >= np.quantile(score[big], 0.90))
        return int(rng.choice(pool))
    info = ddm.info_choice if rule == "aopt_choice" else ddm.info_joint
    d = DXc.shape[1]
    A = np.eye(d)
    if past_dx:
        D = np.array(past_dx)
        A += (D * info(D @ theta_hat)[:, None]).T @ D    # information of past questions at the CURRENT estimate
    Ai = np.linalg.inv(A)
    w = info(vhat)
    G = DXc @ Ai                                  # rows: (A^-1 dx)'
    gain = w * (G * G).sum(1) / (1 + w * (G * DXc).sum(1))   # tr(A^-1) - tr((A + w dx dx')^-1)
    return int(np.argmax(gain + jitter))


def run_6b(task):
    cfg, seed, i, rule, est_key = task
    ctx = shopper_ctx(seed, i, cfg)
    X, theta = ctx["X"], ctx["theta"]
    u1, u2, qidx = _streams(seed, i, cfg.T)
    cands = all_pairs(cfg.n_products)
    DXc = X[cands[:, 0]] - X[cands[:, 1]]
    nrm = np.linalg.norm(DXc, axis=1)
    big = nrm > np.median(nrm)
    rng = np.random.default_rng([seed, i, zlib.crc32(rule.encode())])
    est = ddm.make_estimator(est_key, cfg.d)
    path, rts, vs, qs, past = np.empty((cfg.T, cfg.d)), np.empty(cfg.T), np.empty(cfg.T), np.empty(cfg.T, int), []
    th = np.zeros(cfg.d)
    for t in range(cfg.T):
        q = choose(rule, t, th, DXc, past, big, qidx, rng)
        dx = DXc[q]
        v = float(dx @ theta)
        y, rt = _respond(v, u1[t], u2[t], "ddm")
        th = est.update(dx, y, rt).copy()
        past.append(dx)
        path[t], rts[t], vs[t], qs[t] = th, rt, v, q
    return (seed, i, rule, est_key), dict(path=path, theta=theta, rt=rts, v=vs, q=qs)


# ---------------- shared helpers ----------------
def _pool_map(fn, tasks, workers, label):
    out, t0, n = {}, time.time(), len(tasks)
    step = max(1, n // 10)
    with Pool(workers) as pool:
        for j, (k, r) in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            out[k] = r
            if (j + 1) % step == 0 or j + 1 == n:
                el = time.time() - t0
                print(f"  [{label}] {j + 1}/{n}  {el:5.0f}s elapsed, ~{el / (j + 1) * (n - j - 1):5.0f}s left", flush=True)
    return out


def _metrics(paths, thetas):
    """paths (S, N, T, d), thetas (S, N, d) -> rel (S,N,T), abs, angle in degrees, per-feature abs error (S,N,T,d)."""
    diff = paths - thetas[:, :, None, :]
    ab = np.linalg.norm(diff, axis=-1)
    rel = ab / np.linalg.norm(thetas, axis=-1)[:, :, None]
    cos = (paths * thetas[:, :, None, :]).sum(-1) / (np.linalg.norm(paths, axis=-1) * np.linalg.norm(thetas, axis=-1)[:, :, None] + 1e-300)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return dict(rel=rel, abs=ab, angle=ang, feat=np.abs(diff))


def _row_stats(m, T):
    """Per-seed medians over shoppers; returns dict of (S,) arrays."""
    r = {f"rel@{t}": np.median(m["rel"][:, :, t - 1], axis=1) for t in CHECK_T if t <= T}
    stay = np.array([[questions_to_stay_below(e, REL_THRESH) for e in Es] for Es in m["rel"]])
    r["T_rel"] = np.median(stay, axis=1)
    r["cens"] = np.isinf(stay).mean(axis=1)
    r[f"angle@{T}"] = np.median(m["angle"][:, :, T - 1], axis=1)
    return r


def _fmt_T(vals):
    vals = np.asarray(vals, float)
    if np.isinf(vals).any():
        return f">T in {np.isinf(vals).sum()}/{len(vals)} seeds"
    return fmt(vals, 1)


def _label_6a(key, a, world="ddm"):
    base = {"choice": "(a) choice only", "threshold": "(b) threshold", "ddm": "(c) full DDM",
            "ddm_ahat": "(c) full DDM, a estimated"}[key]
    return base + ("" if key == "ddm_ahat" or a == 1.0 else f", assumes a={a:g}")


# ---------------- experiment drivers ----------------
def exp_6a(cfg, outdir, workers):
    tasks = [(cfg, s, i, w) for w in EST_6A for s in cfg.seeds for i in range(cfg.n_shoppers)]
    print(f"6A: {len(tasks)} shopper runs (each fits all estimators on identical data), T={cfg.T}")
    out = _pool_map(run_6a, tasks, workers, "6A")
    S, N = len(cfg.seeds), cfg.n_shoppers
    res = {}
    for world, ests in EST_6A.items():
        thetas = np.array([[out[(s, i, world)]["theta"] for i in range(N)] for s in cfg.seeds])
        for ek in ests:
            P = np.array([[out[(s, i, world)]["paths"][ek] for i in range(N)] for s in cfg.seeds])
            res[(world, ek)] = _metrics(P, thetas)
        res[(world, "rt")] = np.array([[out[(s, i, world)]["rt"] for i in range(N)] for s in cfg.seeds])
    T = cfg.T
    np.savez_compressed(os.path.join(outdir, "ddm6a_rel.npz"),
                        **{f"{w}__{k}_a{a:g}": v["rel"].astype(np.float32) for (w, ek), v in res.items()
                           if ek != "rt" for k, a in [ek]})
    # main table + robustness table
    header = (["world (RT process)", "estimator"] + [f"rel err@{t}" for t in CHECK_T if t <= T] +
              [f"questions to stay rel<{REL_THRESH} (median)", f"frac never rel<{REL_THRESH}",
               f"angle(θ̂, θ*)@{T} (deg)"])
    rows, raw = [], []
    for world, ests in EST_6A.items():
        for ek in ests:
            st = _row_stats(res[(world, ek)], T)
            wl = "DDM (a=1, t0=0.3)" if world == "ddm" else "lognormal RT (DDM-misspecified)"
            rows.append([wl, _label_6a(*ek)] + [fmt(st[f"rel@{t}"]) for t in CHECK_T if t <= T] +
                        [_fmt_T(st["T_rel"]), fmt(st["cens"], 2), fmt(st[f"angle@{T}"], 1)])
            for si, seed in enumerate(cfg.seeds):
                raw.append([world, _label_6a(*ek), seed] + [st[k][si] for k in st])
    write_csv(os.path.join(outdir, "ddm6a_table.csv"), header, rows)
    write_csv(os.path.join(outdir, "ddm6a_per_seed.csv"),
              ["world", "estimator", "seed"] + list(_row_stats(res[("ddm", ("choice", 1.0))], T)), raw)
    # per-feature coefficient error
    frows = []
    for ek in EST_6A["ddm"][:3]:
        for t in (50, T):
            f = np.median(res[("ddm", ek)]["feat"][:, :, t - 1, :], axis=1)      # (S, d)
            frows.append([_label_6a(*ek), t] + [fmt(f[:, j]) for j in range(cfg.d)])
    write_csv(os.path.join(outdir, "ddm6a_feature_error.csv"),
              ["estimator", "T"] + [f"|θ̂−θ*| {n} (median; mean±std over seeds)" for n in FEATS[:cfg.d]], frows)
    # paired comparison vs choice only (same data)
    prow = []
    ref = res[("ddm", ("choice", 1.0))]["rel"]
    for world in EST_6A:
        for ek in [("threshold", 1.0), ("ddm", 1.0), ("ddm_ahat", 1.0)]:
            o = res[(world, ek)]["rel"]
            ref_w = res[(world, ("choice", 1.0))]["rel"]
            for t in (50, T):
                prow.append([world, _label_6a(*ek), t, fmt(np.median(o[:, :, t - 1] / ref_w[:, :, t - 1], axis=1)),
                             fmt((o[:, :, t - 1] < ref_w[:, :, t - 1]).mean(axis=1), 2)])
    write_csv(os.path.join(outdir, "ddm6a_paired.csv"),
              ["world", "estimator", "T", "median ratio rel err(estimator)/rel err(choice only)",
               "frac shoppers where estimator lower"], prow)
    from . import plots
    plots.plot_ddm6a(res, cfg, os.path.join(outdir, "ddm6a_rel_vs_T.png"), _label_6a)
    print_table(header[:2] + header[3:], [r[:2] + r[3:] for r in rows])
    print_table(["estimator", "T"] + list(FEATS[:cfg.d]), frows)
    print_table(["world", "estimator", "T", "ratio vs choice", "frac lower"], prow)
    return res


def exp_6b(cfg, outdir, workers, ests=EST_6B):
    tasks = [(cfg, s, i, r, e) for e in ests for r in RULES_6B for s in cfg.seeds for i in range(cfg.n_shoppers)]
    tasks.sort(key=lambda t: t[4] != "threshold")        # slowest estimator first
    print(f"6B: {len(tasks)} runs ({len(RULES_6B)} rules x {len(ests)} estimators x {len(cfg.seeds)} seeds x "
          f"{cfg.n_shoppers} shoppers), T={cfg.T}")
    out = _pool_map(run_6b, tasks, workers, "6B")
    N, T = cfg.n_shoppers, cfg.T
    res = {}
    for e in ests:
        for r in RULES_6B:
            P = np.array([[out[(s, i, r, e)]["path"] for i in range(N)] for s in cfg.seeds])
            th = np.array([[out[(s, i, r, e)]["theta"] for i in range(N)] for s in cfg.seeds])
            m = _metrics(P, th)
            m["rt"] = np.array([[out[(s, i, r, e)]["rt"] for i in range(N)] for s in cfg.seeds])
            m["absv"] = np.abs(np.array([[out[(s, i, r, e)]["v"] for i in range(N)] for s in cfg.seeds]))
            m["distinct"] = np.array([[len(np.unique(out[(s, i, r, e)]["q"])) for i in range(N)] for s in cfg.seeds])
            res[(r, e)] = m
    np.savez_compressed(os.path.join(outdir, "ddm6b_rel.npz"),
                        **{f"{r}__{e}": m["rel"].astype(np.float32) for (r, e), m in res.items()})
    header = (["rule", "estimator"] + [f"rel err@{t}" for t in CHECK_T if t <= T] +
              [f"questions to stay rel<{REL_THRESH} (median)", f"frac never rel<{REL_THRESH}",
               "mean RT per question (s)", "median |true utility gap| of questions asked",
               f"distinct pairs asked in {T} questions (median)"])
    rows, raw, grid = [], [], {}
    for e in ests:
        for r in RULES_6B:
            m = res[(r, e)]
            st = _row_stats(m, T)
            rtm = m["rt"].mean(axis=(1, 2))
            gap = np.median(m["absv"].reshape(len(cfg.seeds), -1), axis=1)
            grid[(r, e)] = st["T_rel"]
            dist = np.median(m["distinct"], axis=1)
            rows.append([RULES_6B[r], ddm.ESTIMATORS[e]] + [fmt(st[f"rel@{t}"]) for t in CHECK_T if t <= T] +
                        [_fmt_T(st["T_rel"]), fmt(st["cens"], 2), fmt(rtm, 3), fmt(gap, 2), fmt(dist, 0)])
            for si, seed in enumerate(cfg.seeds):
                raw.append([r, e, seed] + [st[k][si] for k in st] + [rtm[si], gap[si], dist[si]])
    write_csv(os.path.join(outdir, "ddm6b_table.csv"), header, rows)
    write_csv(os.path.join(outdir, "ddm6b_per_seed.csv"),
              ["rule", "estimator", "seed"] + list(_row_stats(res[("random", ests[0])], T)) + ["mean_rt", "median_abs_gap", "distinct_pairs"], raw)
    # compact grid: questions to rel < 0.25
    g_rows = [[RULES_6B[r]] + [_fmt_T(grid[(r, e)]) for e in ests] for r in RULES_6B]
    write_csv(os.path.join(outdir, "ddm6b_grid.csv"),
              ["rule \\ estimator"] + [ddm.ESTIMATORS[e] for e in ests], g_rows)
    # paired: extreme vs close, per estimator
    prow = []
    for e in ests:
        for a_, b_ in [("extreme", "close"), ("extreme10", "close10"), ("aopt_rt", "aopt_choice"),
                       ("extreme10", "random"), ("close10", "random")]:
            for t in sorted({30, 100, T}):
                ra, rb = res[(a_, e)]["rel"][:, :, t - 1], res[(b_, e)]["rel"][:, :, t - 1]
                prow.append([ddm.ESTIMATORS[e], f"{a_} vs {b_}", t, fmt(np.median(ra / rb, axis=1)),
                             fmt((ra < rb).mean(axis=1), 2)])
    write_csv(os.path.join(outdir, "ddm6b_paired.csv"),
              ["estimator", "comparison (A vs B)", "T", "median ratio rel err A / rel err B",
               "frac shoppers where A lower"], prow)
    from . import plots
    plots.plot_ddm6b(res, RULES_6B, ests, cfg, os.path.join(outdir, "ddm6b_rel_vs_T.png"))
    print_table(header, rows)
    print_table(["rule"] + list(ests), g_rows)
    print_table(["estimator", "comparison", "T", "ratio", "frac A lower"], prow)
    return res


def check_ddm(outdir, vs=(0.0, 0.5, 1.0, 2.0, 4.0), n_exact=20000, n_euler=4000, dt=1e-4, seed=7):
    """Exact sampler vs closed forms and vs an Euler simulation; Monte-Carlo check of both Fisher informations."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in vs:
        y, t = ddm.sample_ddm(np.full(n_exact, v), rng.random(n_exact), rng.random(n_exact))
        ye, te = ddm.euler_ddm(v, n_euler, dt=dt, rng=rng)
        grid = np.sort(np.concatenate([t, te]))
        ks = np.abs(np.searchsorted(np.sort(t), grid, side="right") / len(t)
                    - np.searchsorted(np.sort(te), grid, side="right") / len(te)).max()
        score_joint = y * ddm.A_DEFAULT - t * v                # d/dv log p(y, t | v)
        score_choice = 2 * ddm.A_DEFAULT * ((y + 1) / 2 - ddm.p_upper(v))
        rows.append([v, ddm.p_upper(v), (y > 0).mean(), (ye > 0).mean(), float(ddm.mean_dt(v)), t.mean(), te.mean(),
                     ks, float(ddm.info_joint(v)), score_joint.var(), float(ddm.info_choice(v)), score_choice.var(),
                     np.median(t), float(ddm.LN_M0 * np.exp(-ddm.LN_KAPPA * v))])
    header = ["drift v", "P(+a) closed", "P(+a) exact sampler", f"P(+a) Euler dt={dt:g}",
              "E[DT] closed", "E[DT] exact sampler", "E[DT] Euler", "KS distance DT exact vs Euler",
              "joint Fisher closed E[DT]", "joint Fisher MC Var(score)", "choice Fisher closed", "choice Fisher MC",
              "median DT (DDM)", "median DT (lognormal alt.)"]
    write_csv(os.path.join(outdir, "ddm_check.csv"), header, [[f"{x:.4f}" for x in r] for r in rows])
    print_table(["v", "P closed", "P exact", "P Euler", "E[DT] closed", "exact", "Euler", "KS",
                 "I_joint", "MC", "I_choice", "MC", "med DDM", "med LN"],
                [[f"{x:.3f}" for x in r] for r in rows])
    return rows


def run_all(cfg, outdir, workers, quick=False):
    from dataclasses import replace
    cfg = replace(cfg, d=4, extra={"world": "synthetic"})
    t0 = time.time()
    check_ddm(outdir, n_exact=4000 if quick else 20000, n_euler=1000 if quick else 4000)
    print(f"  ddm check done ({time.time() - t0:.0f}s)")
    exp_6a(cfg, outdir, workers)
    exp_6b(cfg, outdir, workers)
