"""Run the ORIGINAL v1 code (sim_v1.py, an unmodified copy of the original v1 script sim.py) with seed 0
and save its full error trajectories, so the refactor can be checked against them.

This reproduces sim_v1.py's __main__ loop line-for-line (same global rng, same call order);
the only addition is saving the arrays instead of just printing medians.
Usage:  python save_v1_baseline.py   ->  results/v1_baseline_seed0.npz, results/v1_baseline_table.txt
"""
import os
import numpy as np
import sim_v1 as v1   # importing creates v1.rng = default_rng(0), exactly as running the script does

rules = {"random pairs": v1.pick_random, "adaptive (D-optimal)": v1.pick_adaptive}
results = {k: [] for k in rules}
leave_rate = {k: [] for k in rules}
for r in range(v1.REPS):
    X, theta_true = v1.make_catalog(), v1.make_shopper()
    for name, rule in rules.items():
        e, lv = v1.run(rule, X, theta_true)
        results[name].append(e)
        leave_rate[name].append(lv)
    print(f"shopper {r + 1}/{v1.REPS}", flush=True)

os.makedirs("results", exist_ok=True)
np.savez("results/v1_baseline_seed0.npz",
         err_random=np.array(results["random pairs"]), err_dopt=np.array(results["adaptive (D-optimal)"]),
         leave_random=np.array(leave_rate["random pairs"]), leave_dopt=np.array(leave_rate["adaptive (D-optimal)"]))

lines = [f"{'rule':24s} {'err@50':>8s} {'err@300':>8s} {'pairs to err<0.5':>18s} {'leave rate':>10s}"]
for name in rules:
    E = np.array(results[name])
    hit = [np.argmax(e < 0.5) + 1 if (e < 0.5).any() else np.nan for e in E]   # v1 metric: first dip
    lines.append(f"{name:24s} {np.median(E[:,49]):8.3f} {np.median(E[:,-1]):8.3f} "
                 f"{np.nanmedian(hit):18.0f} {np.mean(leave_rate[name]):10.2f}")
open("results/v1_baseline_table.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
