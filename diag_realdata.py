import numpy as np
from prefsim import designs as dz
from prefsim.model import Config, make_catalog, make_shopper
from prefsim.experiments import shopper_ctx, run_loop
from prefsim import designs as dz
from prefsim.realdata import real_world
from prefsim.model import sample_choice, choice_probs, option_feats

w = real_world()
C = np.corrcoef(w["X"].T)
ev = np.linalg.eigvalsh(C)
print("pool correlation eigenvalues:", np.round(ev, 3))
print("max |offdiag corr|:", np.round(np.abs(C - np.eye(10)).max(), 3))
print("norm theta*:", np.round(np.linalg.norm(w["theta_star"]), 3))

for world, T in [("autos", 300), ("autos", 1000), ("synthetic", 300)]:
    d = 10
    cfg = Config(d=d, T=T, n_shoppers=6, seeds=(0,), extra={"world": world})
    E = []
    for i in range(6):
        ctx = shopper_ctx(0, i, cfg)
        rule = dz.AdaptivePairRule(ctx["X"], "A")
        rng = np.random.default_rng(i)
        errs, _ = run_loop(ctx["X"], ctx["theta"], rule, T, cfg, rng, lambda t, p: sample_choice(p, ctx["U"][t]))
        E.append(errs)
    E = np.array(E)
    print(f"{world:9s} T={T:5d} adaptive-A median err@50 {np.median(E[:,49]):.3f}  "
          f"@{T} {np.median(E[:,-1]):.3f}   norm(theta*) median {np.median([np.linalg.norm(shopper_ctx(0,i,cfg)['theta']) for i in range(6)]):.2f}")
