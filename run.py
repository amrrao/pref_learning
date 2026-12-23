"""Entry point.

  python run.py --exp legacy      # refactored code reproduces v1 (seed 0) -> results/legacy_check.csv
  python run.py --exp benchmark   # static (Han-Goyal-Ma) designs vs adaptive rules, pairs
  python run.py --exp bestofk     # assortments of size k (+ greedy sanity check, small-budget table)
  python run.py --exp dscale      # questions vs number of features d (synthetic), uniform vs adaptive A
  python run.py --exp realdata    # benchmark rules on the real UCI car catalog (d=10), -> results/realdata/
  python run.py --exp infocheck   # Task 5.5: adaptive rules with information recomputed at the current estimate
  python run.py --exp ddm         # Task 6: response times (drift-diffusion model), experiments 6A + 6B -> results/ddm/
  python run.py --exp all
Options: --seeds 0 1 2 3 4  --shoppers 40  --T 300  --workers N  --quick (2 seeds x 8 shoppers x T=100)
"""
import os
# One BLAS/OpenMP thread per process. Set (not setdefault) before numpy is imported; multiprocessing workers
# are spawned and inherit this environment, so N workers use N cores instead of N x (BLAS threads).
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
for v in THREAD_VARS:
    os.environ[v] = "1"

import argparse
import time

from prefsim import experiments as ex
from prefsim.model import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["legacy", "benchmark", "bestofk", "sanity", "dscale", "realdata", "infocheck", "ddm", "all"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--shoppers", type=int, default=40)
    ap.add_argument("--T", type=int, default=300)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.shoppers, a.T = [0, 1], 8, 100
        a.out = os.path.join(a.out, "quick")
    os.makedirs(a.out, exist_ok=True)
    cfg = Config(T=a.T, n_shoppers=a.shoppers, seeds=tuple(a.seeds))
    t0 = time.time()
    if a.exp in ("legacy", "all"):
        ex.exp_legacy(Config(T=300, n_shoppers=40), "results")
    if a.exp in ("benchmark", "all"):
        ex.exp_benchmark(cfg, a.out, a.workers)
    if a.exp in ("bestofk", "sanity", "all"):
        ex.greedy_sanity(cfg, a.out)
    if a.exp in ("bestofk", "all"):
        ex.exp_bestofk(cfg, a.out, a.workers)
    if a.exp in ("dscale", "all"):
        ex.exp_dscale(cfg, a.out, a.workers, T=a.T if a.quick else 600)
    if a.exp in ("realdata", "all"):
        # real catalog is ill-conditioned (feature correlations up to 0.97): error is still ~0.9 at T=300,
        # so use T=1000 for the real world (see diag_realdata.py)
        real_cfg = Config(d=10, T=a.T if a.quick else 1000, n_shoppers=a.shoppers, seeds=tuple(a.seeds),
                          extra={"world": "autos"})
        real_out = os.path.join(a.out, "realdata")
        os.makedirs(real_out, exist_ok=True)
        ex.exp_benchmark(real_cfg, real_out, a.workers)
    if a.exp in ("infocheck", "all"):
        ex.exp_infocheck(cfg, a.out, a.workers)
    if a.exp in ("ddm", "all"):
        from prefsim import ddm_experiments as dx
        ddm_out = os.path.join(a.out, "ddm")
        os.makedirs(ddm_out, exist_ok=True)
        dx.run_all(cfg, ddm_out, a.workers, quick=a.quick)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
