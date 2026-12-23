# Learning a shopper's preferences: static vs adaptive question design

**All numbers below come from synthetic data**: 30 products, each with d=4 Gaussian features (labeled price, rating, brand, shipping). θ* is drawn per shopper, with the price weight forced negative. The shopper picks one shown product or leaves, under MNL with an outside option (leave = utility 0). The estimator is the MAP fit from v1 (N(0, I) prior, 3 warm-started damped-Newton steps per answer).

**Protocol.** 5 seeds × 40 shoppers, T = 300 questions. Every rule faces the same shoppers and the same answer noise (common random numbers).
- **Tables:** each number is a per-seed median over the 40 shoppers, reported as mean ± std across the 5 seeds.
- **Plots:** median and IQR over all 200 runs.
- **"Questions to stay < 0.5":** the first T after which the error never rises back above 0.5. v1's metric was the first dip below 0.5, so the two are not comparable (v1 reported 32 / 15; under this metric the same rules need 96 / 58).

## Reproducing v1

`python run.py --exp legacy` replays v1's single RNG stream through the refactored code and compares against `results/v1_baseline_seed0.npz`. That file was produced by running the unmodified original (`sim_v1.py`, an unmodified copy of the original v1 script `sim.py`).

Result: **PASS**. Every answer and leave rate is identical, and error trajectories agree to within 1.2e-7 (Newton tolerance).

| rule | err@50 | err@300 | leave rate |
|---|---|---|---|
| random pairs | 0.554 | 0.234 | 0.30 |
| adaptive D-opt | 0.360 | 0.172 | 0.20 |

These match the original printout in `results/v1_original/table.txt`. The refactor runs v1 about 16× faster: 8 s vs 134 s.

## The rules

| rule | type | what it does |
|---|---|---|
| uniform | static | each question is a uniformly random pair (same as v1's random rule) |
| static A-opt, θ0 | static | design D over all 435 pairs minimising tr((λI + Σ_e D(e) I_e(θ0))⁻¹), solved once with Frank-Wolfe; T pairs sampled i.i.d. from D up front |
| … θ0 = θ* (oracle) | static | upper bound for static designs (needs the unknown θ*) |
| … ‖θ0−θ*‖ = r0 | static | plug-in guess θ0 = θ* + r0·u, with u a random unit direction (shared across r0 for each shopper), r0 ∈ {0.5, 1, 2} |
| … θ0 = 0 | static | prior mean (no information about the shopper) |
| popularity, θ0 | static | P(i, j) ∝ s_i s_j with s = softmax(Xθ0) (Han–Goyal–Ma's "π₀-weighted" baseline), at θ0 = θ* and at ‖θ0−θ*‖ = 1. At θ0 = 0 it reduces to uniform. |
| adaptive D-opt | adaptive | each round: argmax over pairs of log det(A + I_pair(θ̂)) (v1's rule) |
| adaptive A-opt | adaptive | each round: argmin over pairs of tr((A + I_pair(θ̂))⁻¹). Same criterion as the static design, re-planned every round. |

**Assumption.** I mapped Han, Goyal & Ma's criterion tr(I(θ) Σ_D(θ)⁻¹) to our setting as follows:
- I_e is our MNL-with-outside-option Fisher information.
- The weighting I(θ) is the identity, because our loss is ‖θ̂−θ*‖². That makes the criterion A-optimality.
- The ridge is λ = 1/T.

The solver accepts any PSD weighting W if their I(θ) should be something else (`designs.frank_wolfe_design`).

**Frank-Wolfe check.** I used away-step FW with exact line search, stopping at relative duality gap ≤ 1e-6. Over 1,000 solves, the largest final relative gap was 5e-5; a few solves hit the 20k-iteration cap at that level. The median solve took about 900 iterations. Optimal designs put their weight on about 8 pairs (`static_designs.csv`).

## Task 1: static benchmark vs adaptive rules (pairs)

![benchmark](results/benchmark_error_vs_T_abs.png)

*Absolute error. The relative-error version of this plot and table is in Task 5.*

| rule | err@50 | err@300 | questions to stay < 0.5 | leave rate | design quality at θ*: tr(Σ_D⁻¹) |
|---|---|---|---|---|---|
| uniform (= random pairs) | 0.537 ± 0.041 | 0.234 ± 0.012 | 95.8 ± 15.6 | 0.286 ± 0.006 | 20.8 |
| popularity, θ0=θ* | 0.580 ± 0.016 | 0.267 ± 0.024 | 112.5 ± 23.4 | 0.062 ± 0.007 | 27.0 |
| popularity, ‖θ0−θ*‖=1 | 0.600 ± 0.053 | 0.273 ± 0.025 | 121.5 ± 10.2 | 0.075 ± 0.011 | 27.5 |
| static A-opt, θ0=θ* (oracle) | 0.425 ± 0.033 | 0.174 ± 0.010 | 50.3 ± 5.0 | 0.242 ± 0.019 | 11.2 |
| static A-opt, ‖θ0−θ*‖=0.5 | 0.410 ± 0.060 | 0.178 ± 0.018 | 49.9 ± 4.9 | 0.245 ± 0.014 | 11.9 |
| static A-opt, ‖θ0−θ*‖=1 | 0.465 ± 0.044 | 0.185 ± 0.004 | 59.7 ± 10.7 | 0.226 ± 0.013 | 14.9 |
| static A-opt, ‖θ0−θ*‖=2 | 0.538 ± 0.049 | 0.225 ± 0.021 | 83.5 ± 8.9 | 0.215 ± 0.009 | 20.7 |
| static A-opt, θ0=0 | 0.477 ± 0.024 | 0.207 ± 0.034 | 67.6 ± 12.3 | 0.215 ± 0.015 | 19.2 |
| adaptive D-opt | 0.420 ± 0.035 | 0.176 ± 0.013 | 57.9 ± 13.4 | 0.218 ± 0.013 | — |
| adaptive A-opt | **0.394 ± 0.045** | **0.165 ± 0.017** | **46.2 ± 8.9** | 0.237 ± 0.018 | — |

The last column is the median over shoppers. 0–3% of shoppers never stay below 0.5 within 300 questions (11% for popularity at θ*). See `benchmark_table.csv`.

**Paired comparison against adaptive A-opt.** Same shopper, same answer noise. The ratio is the median of err(other) / err(adaptive A). Full table in `benchmark_paired.csv`.

| other rule | ratio @ T=50 | ratio @ T=300 | share of shoppers where adaptive A is lower @300 |
|---|---|---|---|
| uniform | 1.34 ± 0.10 | 1.52 ± 0.28 | 0.72 ± 0.04 |
| static oracle | 1.10 ± 0.12 | 1.08 ± 0.10 | 0.54 ± 0.07 |
| static ‖θ0−θ*‖=1 | 1.15 ± 0.11 | 1.14 ± 0.11 | 0.56 ± 0.06 |
| static θ0=0 | 1.19 ± 0.17 | 1.25 ± 0.18 | 0.64 ± 0.11 |
| adaptive D-opt | 1.06 ± 0.10 | 1.03 ± 0.14 | 0.52 ± 0.11 |

## Task 2: best-of-k assortments

The adaptive rules choose the assortment S that is best for the criterion at θ̂:
- **k ≤ 3:** exhaustive search over all C(30, k) subsets (435 or 4,060).
- **k ≥ 5:** greedy selection, adding the product that most improves the criterion, one at a time. **This is a heuristic with no optimality guarantee.**

I used exhaustive search for small k because greedy is noticeably suboptimal there (`greedy_sanity.csv`). At k=2, greedy's gain was 0.92 of the optimum at the median and 0.40 in the worst case for D-opt. For k = 10–15, greedy beats the best of 2,000 random k-subsets in 93–97% of cases, with a median gain 10–19% higher. Its gap to the true optimum at k ≥ 5 is unknown. Random = uniformly random k-subset.

![best-of-k](results/bestofk_error_abs.png)

*Absolute error. The relative-error version is in Task 5.*

| rule | k | err@10 | err@50 | err@300 | questions to stay < 0.5 | products viewed (k × questions) | leave rate |
|---|---|---|---|---|---|---|---|
| random | 2 | 0.999 ± 0.110 | 0.529 ± 0.045 | 0.237 ± 0.007 | 86.9 ± 9.7 | 174 ± 19 | 0.286 |
| random | 3 | 0.910 ± 0.044 | 0.493 ± 0.056 | 0.209 ± 0.024 | 67.2 ± 11.4 | 202 ± 34 | 0.183 |
| random | 5 | 0.800 ± 0.022 | 0.436 ± 0.031 | 0.179 ± 0.011 | 49.9 ± 5.7 | 250 ± 28 | 0.098 |
| random | 10 | 0.755 ± 0.021 | 0.389 ± 0.030 | 0.165 ± 0.015 | 41.7 ± 3.9 | 417 ± 39 | 0.038 |
| random | 15 | 0.704 ± 0.042 | 0.374 ± 0.029 | 0.156 ± 0.009 | 37.1 ± 6.6 | 556 ± 99 | 0.023 |
| adaptive D-opt | 2 (exh.) | 0.734 ± 0.058 | 0.420 ± 0.035 | 0.176 ± 0.013 | 57.9 ± 13.4 | 116 ± 27 | 0.218 |
| adaptive D-opt | 3 (exh.) | 0.667 ± 0.060 | 0.360 ± 0.029 | 0.152 ± 0.023 | 40.0 ± 6.4 | 120 ± 19 | 0.172 |
| adaptive D-opt | 5 (greedy) | 0.667 ± 0.043 | 0.336 ± 0.029 | 0.152 ± 0.017 | 33.7 ± 10.8 | 168 ± 54 | 0.193 |
| adaptive D-opt | 10 (greedy) | 0.615 ± 0.037 | 0.289 ± 0.010 | 0.126 ± 0.010 | 24.6 ± 2.9 | 246 ± 29 | 0.126 |
| adaptive D-opt | 15 (greedy) | 0.627 ± 0.057 | 0.299 ± 0.020 | 0.129 ± 0.007 | 26.5 ± 3.6 | 398 ± 54 | 0.073 |
| adaptive A-opt | 2 (exh.) | 0.716 ± 0.062 | 0.394 ± 0.045 | 0.165 ± 0.017 | 46.2 ± 8.9 | 92 ± 18 | 0.237 |
| adaptive A-opt | 3 (exh.) | 0.696 ± 0.072 | 0.350 ± 0.010 | 0.154 ± 0.014 | 38.5 ± 2.3 | 116 ± 7 | 0.181 |
| adaptive A-opt | 5 (greedy) | 0.653 ± 0.032 | 0.319 ± 0.035 | 0.140 ± 0.013 | 29.0 ± 3.6 | 145 ± 18 | 0.230 |
| adaptive A-opt | 10 (greedy) | 0.591 ± 0.042 | 0.299 ± 0.028 | 0.133 ± 0.015 | 24.7 ± 3.3 | 247 ± 33 | 0.123 |
| adaptive A-opt | 15 (greedy) | 0.607 ± 0.033 | 0.306 ± 0.008 | 0.129 ± 0.010 | 24.7 ± 4.0 | 370 ± 60 | 0.068 |

Notes on this table:
- The k=2 adaptive rows are identical to the Task 1 adaptive rows: same rule, shoppers and noise.
- The k=2 random row differs from Task 1's uniform row (86.9 vs 95.8 questions) only through which random pairs were drawn. That gap is a direct read of how noisy this column is.

**Small budget (T = 10 questions)** (`smallbudget_table.csv`). Read off the T=300 runs at T=10; this is equivalent because no rule depends on the horizon.

| rule | k=2 (20 products viewed) | k=3 (30 viewed) | k=15 (150 viewed) |
|---|---|---|---|
| random | 0.999 ± 0.110 | 0.910 ± 0.044 | 0.704 ± 0.042 |
| adaptive D-opt | 0.734 ± 0.058 | 0.667 ± 0.060 | 0.627 ± 0.057 |
| adaptive A-opt | 0.716 ± 0.062 | 0.696 ± 0.072 | 0.607 ± 0.033 |

## Takeaways (synthetic data, d=4; not validated on real shoppers)

1. **A good static design is worth almost as much as adaptivity, but only if you already know θ\*.** With θ* known, static A-opt roughly halves the questions needed versus uniform (50 vs 96) and cuts the error at T=300 from 0.23 to 0.17. That gap is far outside seed noise.
2. **The static design is only as good as its guess θ0.** A guess within 0.5 of θ* matches the oracle. At distance 1 it needs about 60 questions; at distance 2 it is no better than uniform (84 questions, and the same design quality at θ*: 20.7 vs 20.8). The uninformed θ0=0 design (68 questions) beats a badly wrong guess.
3. **Adaptive A-opt is best on every headline metric, but its edge over the oracle static design is within seed noise.** It needs 46 ± 9 questions vs 50 ± 5, and the paired error ratio at T=300 is 1.08 ± 0.10. What adaptivity buys is reaching oracle-level performance *without* knowing θ*, which clearly beats the realistic plug-ins (θ0=0 has a paired ratio of 1.25 ± 0.18). **Adaptive D-opt vs A-opt is within noise** (ratio 1.03 ± 0.14).
4. **The popularity heuristic is the worst rule for learning but the best for engagement.** It needs 112–122 questions vs 96 for uniform, while cutting the leave rate from 29% to 6–8%. It shows pairs the shopper likes, which are less informative about trade-offs. This is a real tension if leaving is costly.
5. **Larger assortments mean fewer questions but more products viewed.**
   - Per question, larger k helps up to about k=10, after which it saturates: 46 → 25 questions to stay below 0.5 for adaptive A-opt, with k=10 vs 15 within noise.
   - Per product viewed, small k is far more efficient: 92 products at k=2 vs 370 at k=15.
   - With a 10-question budget, k=15 beats k=2 clearly for random (0.70 vs 1.00). For adaptive rules the gain is modest (0.61 vs 0.72, roughly 2 seed std).
   - Larger k also lowers the leave rate.
   - All k ≥ 5 adaptive numbers depend on greedy selection being close to optimal, which is not verified.

## Reproducing

```
cd pref_learning
../.venv/bin/python run.py --exp legacy      # ~10 s, checks v1 reproduction
../.venv/bin/python run.py --exp benchmark   # ~90 s on 8 cores
../.venv/bin/python run.py --exp bestofk     # ~3.5 min on 8 cores (includes greedy sanity check)
../.venv/bin/python run.py --exp dscale      # Task 3
../.venv/bin/python run.py --exp realdata    # Task 4, ~7 min (T = 1000)
../.venv/bin/python run.py --exp infocheck   # Task 5.5, ~30 s
../.venv/bin/python run.py --exp ddm         # Task 6 (6A + 6B + sampler check), ~8 min -> results/ddm/
../.venv/bin/python run.py --exp all --quick # 2 seeds x 8 shoppers x T=100 smoke test
../.venv/bin/python -m pytest -q tests
```

Code layout:
- `prefsim/model.py`: choice probabilities, Fisher information, MAP fit, synthetic catalog and shopper.
- `prefsim/designs.py`: criteria, Frank-Wolfe static design, popularity design, random / exhaustive / greedy rules.
- `prefsim/experiments.py`: runners, metrics, tables.
- `prefsim/plots.py`: figures.

Hooks for out-of-scope extensions:
- **Number of features:** `Config.d`; nothing assumes d=4.
- **Real catalogs or a realistic θ\*:** swap `make_catalog` / `make_shopper`.
- **Stopping rules:** `run_loop` returns the whole trajectory; a stopping rule is a check inside that loop.
- **Other feedback types:** add a response model plus its Fisher information next to `fisher_info`. Every rule only consumes Fisher matrices.
- **Coarse-then-assortment strategies:** compose a rule that switches `propose` behaviour after a threshold.

One baseline detail kept from v1: the accumulated information A adds each question's Fisher matrix at the estimate θ̂ *at that time*, rather than recomputing it at the current θ̂. Recomputing would be free, since it equals the Newton Hessian, and may help the adaptive rules slightly.

---

## Task 3: questions vs. number of features d (synthetic)

`python run.py --exp dscale` · 5 seeds × 40 shoppers · T = 600 · uniform pairs vs adaptive A-opt · `results/dscale_*.csv`, `dscale_questions_vs_d.png`

| d | median ‖θ\*‖ | uniform, abs. 0.5 | adaptive A, abs. 0.5 | uniform, rel. 0.25 | adaptive A, rel. 0.25 |
|---|---|---|---|---|---|
| 2 | 1.55 | 38.1 ± 7.8 | 18.4 ± 3.1 | 74.3 ± 11.2 | 33.6 ± 3.9 |
| 4 | 1.72 | 95.8 ± 15.6 | 46.2 ± 8.9 | 132.3 ± 11.6 | 70.3 ± 8.8 |
| 6 | 1.85 | 136.2 ± 13.6 | 80.5 ± 5.3 | 156.0 ± 16.6 | 101.5 ± 22.7 |
| 8 | 1.98 | 246.4 ± 35.5 | 133.2 ± 9.3 | 248.2 ± 35.8 | 137.3 ± 13.5 |
| 12 | 2.20 | 435.6 ± 53.5 | 286.6 ± 22.5 | 368.2 ± 29.6 | 247.7 ± 13.5 |
| 16 | 2.46 | not reached in 5/5 seeds | 521.5 ± 25.0 | not reached in 2/5 seeds | 376.9 ± 14.9 |

Questions to stay below the threshold (median over shoppers; mean ± std over seeds). Relative threshold: ‖θ̂ − θ\*‖ / ‖θ\*‖ < 0.25.

**Fits, adaptive A-opt:**
- Absolute 0.5: questions ≈ −104.9 + 35.75·d (R² = 0.94), log-log slope 1.60. The curve steepens with d.
- Relative 0.25: questions ≈ −34.1 + 24.4·d (R² = 0.97), log-log slope 1.15. This is close to linear.

**Reading.** The absolute threshold confounds dimension with target size, because ‖θ\*‖ grows with √d and the same absolute error is a smaller fraction of a larger target. Under the relative threshold, questions grow roughly linearly in d for adaptive A-opt, and uniform pairs need about 1.5–2.2× as many. The uniform fit is not reported because it is censored at d = 16. Only d ≤ 16 was tested, so this does not establish linearity beyond that range.

## Task 4: real product catalog (UCI automobiles, d = 10)

`python run.py --exp realdata` · 5 seeds × 40 shoppers · T = 1000 · `results/realdata/`

**Data.** UCI "Automobile" (imports-85), 205 cars, 199 usable. Features: log price, wheel-base, length, width, height, curb-weight, engine-size, horsepower, city-mpg, highway-mpg, all z-scored. Each shopper sees 30 cars drawn from the pool.

**θ\* is an assumption.** No real choice data exists here. θ\* is a hedonic proxy: an OLS regression of standardized log price on the standardized attributes (R² = 0.87). Its direction, rescaled to unit norm, gives the attribute weights. The price weight is fixed at −1.5, the synthetic default. Shoppers get N(0, 0.2²) noise on attribute weights. Hedonic signs: horsepower, width, curb-weight, highway-mpg positive; city-mpg and wheel-base negative (collinear with size and power).

**Conditioning.** Feature correlations reach 0.97, and the smallest eigenvalue of the correlation matrix is 0.019 (largest 7.0). At T = 300 error stays near 0.9 for every rule, and T = 1000 was needed. On a 6-shopper diagnostic run (`diag_realdata.py`), adaptive A-opt's median error goes 0.93 → 0.37 between T = 300 and T = 1000 (the full run's T = 1000 median is 0.48). The synthetic world at d = 10 has median error 0.28 at T = 300 on the same diagnostic.

| rule | err@50 | err@1000 (abs.) | questions to stay <0.5 (median) | frac shoppers never <0.5 |
|---|---|---|---|---|
| uniform | 1.59 ± 0.09 | 0.59 ± 0.03 | not reached (5/5 seeds) | 0.65 ± 0.05 |
| popularity, θ0=θ\* | 1.66 ± 0.06 | 0.67 ± 0.04 | not reached | 0.80 ± 0.08 |
| static A-opt, θ0=θ\* (oracle) | 1.47 ± 0.07 | 0.48 ± 0.02 | not reached in 1/5 seeds | 0.45 ± 0.04 |
| static A-opt, ‖θ0−θ\*‖=1 | 1.49 ± 0.06 | 0.51 ± 0.03 | not reached in 3/5 seeds | 0.48 ± 0.07 |
| static A-opt, θ0=0 | 1.50 ± 0.08 | 0.46 ± 0.03 | 948 ± 35 | 0.42 ± 0.05 |
| adaptive D-opt | 1.52 ± 0.06 | 0.53 ± 0.02 | not reached | 0.55 ± 0.04 |
| adaptive A-opt | 1.46 ± 0.07 | 0.48 ± 0.03 | not reached in 1/5 seeds | 0.41 ± 0.14 |

**Reading.** The ordering matches the synthetic world: adaptive A-opt and the oracle static design lead, uniform is clearly behind, and popularity is worst for learning. The 0.5 threshold is hard in this catalog. The relative-error threshold, prediction error and top-1 match are now reported in Task 5. The "static θ0=0" row sits at about the same error as the adaptive rules, so on this catalog the prior-mean design does surprisingly well.

## Limits

- Real-data θ\* comes from a hedonic regression, not from observed choices. Results show how the methods behave under that assumption, not how real shoppers choose.
- The d sweep covers d ∈ {2, …, 16} with a synthetic world only.
- Best-of-k from Task 2 is unchanged.
- The Task 4 table above is from the original run. The Task 5 rerun reproduces it only up to floating-point noise (see Task 5).

---

## Task 5: relative error everywhere

**Metric.** The primary metric is now the relative error ‖θ̂ − θ\*‖ / ‖θ\*‖, computed per shopper. The headline count is "questions until the relative error stays below 0.25" (the same threshold as Task 3). Absolute error is kept as a secondary column. Every table lists the relative columns first, then the old absolute columns, unchanged. Tables: each number is the per-seed median over 40 shoppers, given as mean ± std over 5 seeds. Plots: median and IQR over all 200 runs.

**Reproducibility.**
- Synthetic experiments (Tasks 1 and 2): the rerun reproduces every old absolute number exactly. All 7 old columns × 25 rows match.
- `--exp legacy`: PASS again.
- Real catalog (Task 4): reproduced only up to floating-point noise. The static designs differ from the original run at the 1e-15 level, from BLAS summation order (this run pins BLAS to 1 thread per worker). On this ill-conditioned catalog over 1,000 sequential steps, that is enough to flip a sampled pair or a near-tied argmax in 8 of the 50 rule × seed cells, and those runs then diverge. Every table entry moved by ≤ 0.03, well below the seed std.
- Paired error ratios (`benchmark_paired.csv`) are identical under relative and absolute error, because both runs in a pair share the same ‖θ\*‖.

### Task 1 (static vs adaptive, pairs), relative error

![benchmark, relative](results/benchmark_error_vs_T.png)

| rule | rel err@50 | rel err@300 | questions to stay rel < 0.25 | questions to stay abs < 0.5 (old) |
|---|---|---|---|---|
| uniform (= random pairs) | 0.306 ± 0.019 | 0.139 ± 0.008 | 131.8 ± 11.8 | 95.8 ± 15.6 |
| popularity, θ0=θ\* | 0.325 ± 0.007 | 0.151 ± 0.008 | 162.3 ± 31.4 | 112.5 ± 23.4 |
| popularity, ‖θ0−θ\*‖=1 | 0.354 ± 0.034 | 0.159 ± 0.016 | 160.7 ± 13.1 | 121.5 ± 10.2 |
| static A-opt, θ0=θ\* (oracle) | 0.252 ± 0.017 | 0.104 ± 0.005 | **68.3 ± 4.0** | 50.3 ± 5.0 |
| static A-opt, ‖θ0−θ\*‖=0.5 | 0.248 ± 0.021 | 0.100 ± 0.008 | **67.3 ± 7.9** | 49.9 ± 4.9 |
| static A-opt, ‖θ0−θ\*‖=1 | 0.265 ± 0.022 | 0.107 ± 0.006 | 88.2 ± 12.9 | 59.7 ± 10.7 |
| static A-opt, ‖θ0−θ\*‖=2 | 0.302 ± 0.025 | 0.129 ± 0.010 | 117.6 ± 16.3 | 83.5 ± 8.9 |
| static A-opt, θ0=0 | 0.275 ± 0.019 | 0.118 ± 0.016 | 96.1 ± 11.3 | 67.6 ± 12.3 |
| adaptive D-opt | 0.239 ± 0.021 | 0.104 ± 0.007 | 78.2 ± 7.4 | 57.9 ± 13.4 |
| adaptive A-opt | **0.224 ± 0.022** | **0.097 ± 0.011** | **70.3 ± 8.8** | 46.2 ± 8.9 |

1–15% of shoppers never stay below 0.25 within 300 questions (`benchmark_table.csv`). The same file also reports prediction error and top-1 match for the synthetic world.

### Task 2 (best-of-k), relative error

![best-of-k, relative](results/bestofk_error.png)

| rule | k | rel err@10 | rel err@50 | rel err@300 | questions to stay rel < 0.25 | products viewed (k × questions) | questions to stay abs < 0.5 (old) |
|---|---|---|---|---|---|---|---|
| random | 2 | 0.567 ± 0.056 | 0.319 ± 0.030 | 0.137 ± 0.006 | 116.7 ± 4.5 | 233 ± 9 | 86.9 ± 9.7 |
| random | 3 | 0.534 ± 0.032 | 0.276 ± 0.036 | 0.124 ± 0.012 | 91.0 ± 19.0 | 273 ± 57 | 67.2 ± 11.4 |
| random | 5 | 0.475 ± 0.015 | 0.245 ± 0.024 | 0.107 ± 0.011 | 69.7 ± 9.7 | 348 ± 49 | 49.9 ± 5.7 |
| random | 10 | 0.431 ± 0.017 | 0.230 ± 0.006 | 0.095 ± 0.009 | 59.7 ± 4.0 | 597 ± 40 | 41.7 ± 3.9 |
| random | 15 | 0.399 ± 0.027 | 0.224 ± 0.022 | 0.090 ± 0.005 | 54.1 ± 6.8 | 812 ± 102 | 37.1 ± 6.6 |
| adaptive D-opt | 2 (exh.) | 0.423 ± 0.043 | 0.239 ± 0.021 | 0.104 ± 0.007 | 78.2 ± 7.4 | 156 ± 15 | 57.9 ± 13.4 |
| adaptive D-opt | 3 (exh.) | 0.380 ± 0.017 | 0.215 ± 0.015 | 0.090 ± 0.013 | 60.6 ± 18.8 | 182 ± 56 | 40.0 ± 6.4 |
| adaptive D-opt | 5 (greedy) | 0.378 ± 0.031 | 0.198 ± 0.013 | 0.089 ± 0.010 | 47.8 ± 11.1 | 239 ± 55 | 33.7 ± 10.8 |
| adaptive D-opt | 10 (greedy) | 0.354 ± 0.026 | 0.171 ± 0.012 | 0.073 ± 0.007 | 35.9 ± 6.8 | 359 ± 68 | 24.6 ± 2.9 |
| adaptive D-opt | 15 (greedy) | 0.349 ± 0.028 | 0.179 ± 0.017 | 0.076 ± 0.004 | 36.0 ± 2.8 | 540 ± 41 | 26.5 ± 3.6 |
| adaptive A-opt | 2 (exh.) | 0.419 ± 0.029 | 0.224 ± 0.022 | 0.097 ± 0.011 | 70.3 ± 8.8 | 141 ± 18 | 46.2 ± 8.9 |
| adaptive A-opt | 3 (exh.) | 0.416 ± 0.036 | 0.209 ± 0.012 | 0.088 ± 0.009 | 52.8 ± 5.4 | 158 ± 16 | 38.5 ± 2.3 |
| adaptive A-opt | 5 (greedy) | 0.367 ± 0.023 | 0.183 ± 0.019 | 0.082 ± 0.006 | 39.9 ± 6.3 | 200 ± 31 | 29.0 ± 3.6 |
| adaptive A-opt | 10 (greedy) | 0.340 ± 0.027 | 0.174 ± 0.021 | 0.077 ± 0.007 | 32.8 ± 4.6 | 328 ± 46 | 24.7 ± 3.3 |
| adaptive A-opt | 15 (greedy) | 0.356 ± 0.018 | 0.176 ± 0.005 | 0.074 ± 0.004 | 35.2 ± 2.5 | 528 ± 37 | 24.7 ± 4.0 |

### Task 4 (real UCI car catalog, d = 10, T = 1000): relative, prediction and top-1 metrics

![realdata, relative](results/realdata/benchmark_error_vs_T.png)
![realdata, prediction](results/realdata/benchmark_prediction.png)

The prediction error is ‖X(θ̂ − θ\*)‖ / ‖Xθ\*‖ over the shopper's 30-car catalog. Top-1 match is the share of shoppers for whom argmax_i x_i·θ̂ = argmax_i x_i·θ\*.

| rule | rel err@50 | rel err@1000 | frac never rel < 0.25 | pred err@50 | pred err@1000 | top-1 @50 | top-1 @300 | top-1 @1000 |
|---|---|---|---|---|---|---|---|---|
| uniform | 0.832 ± 0.042 | 0.313 ± 0.015 | 0.73 ± 0.07 | 0.736 ± 0.042 | 0.210 ± 0.022 | 0.37 ± 0.05 | 0.66 ± 0.06 | 0.76 ± 0.05 |
| popularity, θ0=θ\* | 0.884 ± 0.034 | 0.367 ± 0.040 | 0.79 ± 0.07 | 0.803 ± 0.059 | 0.237 ± 0.018 | 0.36 ± 0.08 | 0.66 ± 0.07 | 0.80 ± 0.04 |
| popularity, ‖θ0−θ\*‖=1 | 0.870 ± 0.030 | 0.393 ± 0.028 | 0.90 ± 0.03 | 0.830 ± 0.062 | 0.271 ± 0.019 | 0.42 ± 0.08 | 0.70 ± 0.07 | 0.78 ± 0.08 |
| static A-opt, θ0=θ\* (oracle) | 0.814 ± 0.042 | 0.252 ± 0.013 | 0.52 ± 0.04 | 0.742 ± 0.052 | 0.193 ± 0.016 | 0.34 ± 0.06 | 0.62 ± 0.05 | 0.75 ± 0.04 |
| static A-opt, ‖θ0−θ\*‖=0.5 | 0.793 ± 0.037 | 0.255 ± 0.030 | 0.53 ± 0.14 | 0.721 ± 0.054 | 0.186 ± 0.008 | 0.31 ± 0.04 | 0.61 ± 0.09 | 0.77 ± 0.05 |
| static A-opt, ‖θ0−θ\*‖=1 | 0.783 ± 0.027 | 0.263 ± 0.024 | 0.52 ± 0.09 | 0.715 ± 0.057 | 0.197 ± 0.007 | 0.38 ± 0.10 | 0.66 ± 0.07 | 0.77 ± 0.12 |
| static A-opt, ‖θ0−θ\*‖=2 | 0.844 ± 0.015 | 0.283 ± 0.011 | 0.64 ± 0.05 | 0.817 ± 0.034 | 0.217 ± 0.016 | 0.29 ± 0.07 | 0.54 ± 0.10 | 0.78 ± 0.06 |
| static A-opt, θ0=0 | 0.781 ± 0.055 | 0.251 ± 0.011 | 0.51 ± 0.05 | 0.713 ± 0.063 | 0.187 ± 0.010 | 0.40 ± 0.05 | 0.64 ± 0.08 | 0.77 ± 0.03 |
| adaptive D-opt | 0.804 ± 0.039 | 0.282 ± 0.011 | 0.62 ± 0.03 | **0.693 ± 0.062** | **0.171 ± 0.017** | 0.42 ± 0.07 | 0.64 ± 0.08 | 0.78 ± 0.05 |
| adaptive A-opt | **0.754 ± 0.040** | **0.251 ± 0.017** | **0.50 ± 0.08** | 0.730 ± 0.049 | 0.196 ± 0.010 | 0.36 ± 0.07 | 0.59 ± 0.07 | 0.79 ± 0.08 |

"Questions to stay rel < 0.25" is not reported. For every rule the per-seed median is censored in at least 3 of 5 seeds: about half of shoppers or more never get there in 1,000 questions. The table gives the censored fraction instead. Full table: `realdata/benchmark_table.csv`.

### Task 5.5: accumulated information at the current θ̂

`python run.py --exp infocheck`. Option `info_at="current"` in `run_loop` sets A = I + Σ_s I(Z_s, θ̂_t), recomputed every round; this equals the Newton Hessian. Same shoppers and noise as Task 1.

| rule | rel err@50 | rel err@300 | questions to stay rel < 0.25 | paired ratio err(current)/err(frozen) @50 | @300 |
|---|---|---|---|---|---|
| adaptive A-opt, A frozen (default) | 0.224 ± 0.022 | 0.097 ± 0.011 | 70.3 ± 8.8 | — | — |
| adaptive A-opt, A at current θ̂ | 0.217 ± 0.025 | 0.093 ± 0.006 | 58.6 ± 11.4 | 1.02 ± 0.05 | 1.04 ± 0.16 |
| adaptive D-opt, A frozen (default) | 0.239 ± 0.021 | 0.104 ± 0.007 | 78.2 ± 7.4 | — | — |
| adaptive D-opt, A at current θ̂ | 0.227 ± 0.023 | 0.098 ± 0.011 | 69.1 ± 12.3 | 0.96 ± 0.07 | 0.97 ± 0.07 |

**Verdict: no detectable change, so the old behavior stays the default.** The threshold counts drop by about 10 questions, but that is about one seed std. The per-shopper paired error ratios are 1.02–1.04 (A-opt) and 0.96–0.97 (D-opt), each within one std of 1. The frozen variant wins for 45–53% of shoppers.

### Takeaways (Task 5)

1. **The relative metric does not change any Task 1 conclusion; it makes the margins clearer.** Adaptive A-opt (70 ± 9 questions) and the oracle static design (68 ± 4) are tied, as before. Both need about half of uniform's 132 ± 12. Popularity is still worst (160+).
2. **The oracle-vs-adaptive ordering flips between metrics, but both orderings are within noise.** Absolute: adaptive 46 vs oracle 50. Relative: adaptive 70 vs oracle 68. Read this as a tie, not a ranking.
3. **Best-of-k: per question, k = 10 is enough** (32.8 ± 4.6 for adaptive A-opt; k = 15 gives 35.2 ± 2.5, a tie). Per product viewed, k = 2 remains the most efficient: 141 products for adaptive A-opt vs 528 at k = 15.
4. **Real catalog: parameter error is not the right lens on its own.** No rule gets most shoppers below 25% relative error in 1,000 questions, because the catalog is collinear. Prediction error over the catalog is lower and keeps falling: 0.17–0.27 at T = 1000. The poorly identified directions are exactly those the catalog barely varies along. On prediction, adaptive D-opt is lowest (0.171 ± 0.017 vs 0.187–0.197 for the A-opt designs). That is about 1–1.5 seed std, so suggestive only. **Top-1 match is indistinguishable across rules** (0.75–0.80 at T = 1000, all within noise). Popularity is clearly worst on prediction error.
5. **Recomputing A at the current θ̂ (Task 5.5): no measurable effect.** Kept off by default.

---

## Task 6: response times (drift-diffusion model)

`python run.py --exp ddm` → `results/ddm/`. Code: `prefsim/ddm.py` (model, sampler, Navarro–Fuss density, estimators) and `prefsim/ddm_experiments.py`.

**Everything here is synthetic and the response model is assumed.** Catalog and θ\* are the Task 1 synthetic world (30 products, d = 4, same shoppers).
- **Questions are pairs with NO outside option**: the shopper must pick i or j. This is a different choice model from Tasks 1–5 (logistic, not MNL with a leave option), so the numbers are not comparable to those tasks.
- **Response model (assumed): a drift-diffusion model.** Drift v = θ\*ᵀ(x_i − x_j), unit noise, barriers ±a with a = 1, start at 0, non-decision time t0 = 0.3 s. Both a and t0 are known to the estimators unless stated otherwise.
- **Sampling is exact, not Euler.** The choice is drawn from P(i) = 1/(1 + e^{−2av}). The decision time is drawn by inverting its survival function. That function has a closed-form series, because with an unbiased start the decision-time distribution does not depend on which barrier is hit.
- **Common random numbers.** Step t uses the same two uniforms for every estimator and every rule.
- 5 seeds × 40 shoppers, T = 300.

**Sampler verification** (`ddm_check.csv`; 20,000 exact draws and 4,000 Euler paths at dt = 1e-4, per drift):

| drift v | P(i) closed | P(i) exact | E[DT] closed | E[DT] exact | E[DT] Euler | KS exact vs Euler | joint Fisher E[DT] | Var(score), MC |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.500 | 0.496 | 1.000 | 1.007 | 1.030 | 0.017 | 1.000 | 1.000 |
| 0.5 | 0.731 | 0.729 | 0.924 | 0.926 | 0.918 | 0.018 | 0.924 | 0.930 |
| 1 | 0.881 | 0.881 | 0.762 | 0.763 | 0.759 | 0.017 | 0.762 | 0.769 |
| 2 | 0.982 | 0.983 | 0.482 | 0.483 | 0.484 | 0.017 | 0.482 | 0.478 |
| 4 | 1.000 | 1.000 | 0.250 | 0.249 | 0.254 | 0.022 | 0.250 | 0.244 |

- The exact sampler matches both closed forms within Monte Carlo error.
- All KS distances to the Euler simulation are below the 5% critical value (about 0.024 for these sample sizes).
- Euler runs about 3% slow at v = 0. That is the known barrier-overshoot bias of discretized diffusions.
- Unit tests (`tests/test_ddm.py`) also check that the Navarro–Fuss density integrates to the closed-form choice probabilities.

**A useful identity (exact, not an approximation).** The Wiener first-passage density factorizes as p(y, t | v) = exp(y·a·v − v²t/2) · h(t; a), where h does not depend on v. So with a and t0 known, the full-DDM log-likelihood is **quadratic in θ**:

  log p = a·y·θᵀΔx − (t/2)(θᵀΔx)² + const

- The MAP estimate has a closed form: θ̂ = (I + Σ t_n Δx_n Δx_nᵀ)⁻¹ · a·Σ y_n Δx_n.
- The per-question Fisher information is E[DT | v]·ΔxΔxᵀ = (a/v)·tanh(av)·ΔxΔxᵀ.
- Choice alone gives a²/cosh²(av)·ΔxΔxᵀ.
- The two are equal at v = 0. Away from v = 0, choice information decays exponentially in |v| but joint information decays only like 1/|v|. **That is the mechanism that could make extreme pairs useful with RT.**
- The Navarro & Fuss (2009) series is implemented (`wiener_logpdf`). Tests confirm the closed-form MAP is a stationary point of the series-based posterior. The series is needed for the "a estimated" variant, where the h(t; a) term matters.

**Estimators** (all MAP with θ ~ N(0, I), all fit to identical data):
- (a) **Choice only**: logistic likelihood with scale 2a.
- (b) **Threshold**: a slow label is set when RT exceeds the median RT of the shopper's answers so far, recomputed every round. P(slow | v) = σ(c − b|v|), with c and b = e^β estimated jointly with θ. Priors on the nuisance parameters, my choice: c ~ N(0, 2²), β ~ N(0, 1). |v| is smoothed as √(v² + 1e-4).
- (c) **Full DDM**: the closed form above.
- Extra variant: **(c) with a estimated** jointly, by profile likelihood over a log grid of a values from 0.25 to 4 with a flat prior on log a. Not requested; added because the misspecified-a check showed it matters.

### 6A: estimators on identical data (uniformly random pairs)

![6A](results/ddm/ddm6a_rel_vs_T.png)

| RT process | estimator | rel err@30 | rel err@100 | rel err@300 | questions to stay rel < 0.25 | frac never | angle(θ̂, θ\*)@300 |
|---|---|---|---|---|---|---|---|
| DDM | (a) choice only | 0.341 ± 0.018 | 0.214 ± 0.028 | 0.128 ± 0.012 | 107.4 ± 29.4 | 0.09 | 3.8° |
| DDM | (b) threshold | 0.316 ± 0.009 | 0.200 ± 0.025 | 0.120 ± 0.014 | 104.0 ± 25.1 | 0.08 | 3.4° |
| DDM | **(c) full DDM** | **0.223 ± 0.020** | **0.116 ± 0.009** | **0.066 ± 0.004** | **31.8 ± 3.9** | 0.00 | 2.8° |
| DDM | (c) full DDM, a estimated | 0.236 ± 0.022 | 0.125 ± 0.005 | 0.070 ± 0.006 | 38.6 ± 5.2 | 0.00 | 2.8° |
| DDM | (a) choice, assumes a = 0.5 | 0.332 ± 0.027 | 0.494 ± 0.022 | 0.738 ± 0.034 | never (5/5 seeds) | 1.00 | 3.8° |
| DDM | (a) choice, assumes a = 2 | 0.497 ± 0.030 | 0.499 ± 0.020 | 0.505 ± 0.017 | never | 0.98 | 3.8° |
| DDM | (b) threshold, assumes a = 0.5 | 0.284 ± 0.012 | 0.438 ± 0.026 | 0.712 ± 0.032 | never | 1.00 | 3.4° |
| DDM | (b) threshold, assumes a = 2 | 0.478 ± 0.026 | 0.491 ± 0.022 | 0.504 ± 0.014 | never | 0.98 | 3.4° |
| DDM | (c) full DDM, assumes a = 0.5 | 0.529 ± 0.016 | 0.503 ± 0.007 | 0.498 ± 0.004 | never | 1.00 | 2.8° |
| DDM | (c) full DDM, assumes a = 2 | 1.005 ± 0.059 | 1.019 ± 0.016 | 1.016 ± 0.018 | never | 1.00 | 2.8° |
| lognormal | (a) choice only | 0.341 ± 0.018 | 0.214 ± 0.028 | 0.128 ± 0.012 | 107.4 ± 29.4 | 0.09 | 3.8° |
| lognormal | (b) threshold | 0.307 ± 0.018 | 0.198 ± 0.029 | 0.113 ± 0.013 | 99.6 ± 27.2 | 0.07 | 3.1° |
| lognormal | (c) full DDM | 0.244 ± 0.013 | 0.162 ± 0.015 | 0.136 ± 0.011 | 51.3 ± 6.6 | 0.04 | 2.8° |
| lognormal | (c) full DDM, a estimated | 0.251 ± 0.026 | 0.151 ± 0.015 | 0.108 ± 0.006 | 56.0 ± 8.9 | 0.03 | 2.8° |

- Angles are medians over shoppers (seed std ≤ 0.5°).
- "Lognormal" means RT = t0 + LogNormal with median 0.75·e^{−0.32|v|} and σ = 0.5. This roughly matches the DDM's median decision time at v = 0 and v = 2. Choices are the same as in the DDM world (same uniforms), so (a) is identical across the two worlds.

**Paired, same shopper and same answers** (`ddm6a_paired.csv`). Median ratio rel err(estimator) / rel err(choice only):

| estimator | DDM RTs @50 | DDM RTs @300 | lognormal RTs @50 | lognormal RTs @300 |
|---|---|---|---|---|
| (b) threshold | 0.98 ± 0.05 | 0.98 ± 0.03 | 0.91 ± 0.05 | 0.95 ± 0.04 |
| (c) full DDM | 0.62 ± 0.04 | 0.54 ± 0.04 | 0.75 ± 0.10 | 1.05 ± 0.18 |
| (c) full DDM, a estimated | 0.65 ± 0.05 | 0.56 ± 0.06 | 0.76 ± 0.06 | 0.85 ± 0.05 |

**Per-feature coefficient error |θ̂_f − θ\*_f|** at T = 300, median over shoppers (`ddm6a_feature_error.csv`; T = 50 also in the file):

| estimator | price | rating | brand | shipping |
|---|---|---|---|---|
| (a) choice only | 0.141 ± 0.031 | 0.067 ± 0.007 | 0.071 ± 0.010 | 0.064 ± 0.011 |
| (b) threshold | 0.128 ± 0.026 | 0.054 ± 0.010 | 0.061 ± 0.008 | 0.061 ± 0.008 |
| (c) full DDM | 0.052 ± 0.006 | 0.038 ± 0.005 | 0.041 ± 0.002 | 0.035 ± 0.006 |

The price coefficient is the largest in θ\* (about −1.5) and has the largest error for (a) and (b). Most of the full DDM's advantage comes from price: its error is 2.7× smaller there, vs 1.7–1.8× on the other features.

### 6B: question rules × estimators (DDM shoppers)

![6B](results/ddm/ddm6b_rel_vs_T.png)

Every rule is re-planned each round from the current θ̂ of the estimator in its cell. The two A-opt rules use the information of past questions recomputed at the current θ̂, plus prior I.

**Important caveat about the spec's "extreme" rule.** "Largest |θ̂ᵀΔx| among pairs with ‖Δx‖ above the median" asks only **2–5 distinct pairs in 300 questions**, because the argmax barely moves as θ̂ changes. It therefore never learns the directions orthogonal to those pairs, with or without RT. "Close" is less degenerate (about 50 distinct pairs) but also concentrated. To separate close vs extreme from the lack of question diversity, I **added two variants that were not in the spec**:
- **close-10%**: a uniformly random pair among the 10% with the smallest |θ̂ᵀΔx|.
- **extreme-10%**: a uniformly random pair among the 10% largest |θ̂ᵀΔx| among the large-‖Δx‖ pairs.

**Questions to stay rel < 0.25** (`ddm6b_grid.csv`; "never" = the per-seed median is censored in all 5 seeds):

| rule | (a) choice only | (b) threshold | (c) full DDM | mean RT per question (s) | distinct pairs / 300 |
|---|---|---|---|---|---|
| close (spec) | 114 ± 38 | 129 ± 29 | 52 ± 32 | 1.27 | ~50 |
| extreme (spec) | never | never | never | 0.50–0.55 | 2–5 |
| close-10% (added) | 174 ± 30 | 143 ± 32 | 81 ± 23 | 1.26 | ~75 |
| extreme-10% (added) | never | never (70% of shoppers) | 70 ± 10 | 0.50–0.53 | ~35 |
| random | 107 ± 29 | 104 ± 25 | 32 ± 4 | 0.89 | 218 |
| A-opt, choice info | **47 ± 9** | **53 ± 12** | 17.9 ± 3.5 | 1.03 | ~33 |
| A-opt, joint (choice, RT) info | 105 ± 12 | 99 ± 21 | **13.5 ± 1.7** | 0.84 | ~18 |

Relative error at T = 30 / 100 / 300 for every cell is in `ddm6b_table.csv`.

**Paired ratios** (median rel err A / rel err B, same shoppers; `ddm6b_paired.csv`):

| comparison | (a) choice @100 | (a) choice @300 | (c) DDM @100 | (c) DDM @300 |
|---|---|---|---|---|
| extreme-10% / close-10% | 3.15 ± 0.29 | 3.31 ± 0.54 | 0.94 ± 0.10 | 0.84 ± 0.09 |
| A-opt joint / A-opt choice | 1.30 ± 0.22 | 1.52 ± 0.25 | 0.81 ± 0.09 | 0.78 ± 0.13 |
| extreme-10% / random | 2.44 ± 0.28 | 3.61 ± 0.52 | 1.44 ± 0.10 | 1.74 ± 0.21 |

### Takeaways (Task 6)

1. **The full RT likelihood roughly triples learning speed when the DDM is right.** On identical answers, (c) needs 32 ± 4 questions vs 107 ± 29 for choice only. Its error is 0.54× choice-only's at T = 300, lower for 88% of shoppers. Estimating a as well costs little (39 ± 5 questions).
2. **The simple slow/fast threshold is not enough; within seed noise it is a tie with choice only** (104 vs 107 questions; paired ratio 0.98 ± 0.03). A median split throws away most of the information in RT. On the RT side it only sees one noisy bit per question, and it spends data on two nuisance parameters.
3. **Robustness.**
   - (i) **Misspecified a ruins every estimator, (b) included.** The choice likelihood only identifies a·θ, and the DDM term identifies θ/a. So a wrong a rescales θ̂: by 1/2 or 2 for (a) and (b), by 2 or 1/2 for (c). Relative error stalls at 0.5–1.0, while the direction of θ̂ is unaffected (angles unchanged). The fix is to estimate a, which only RT data make possible: "(c), a estimated" recovers 39 questions.
   - (ii) **Non-DDM (lognormal) RTs**: (c) still helps early (51 vs 107 questions; error ratio 0.75 at T = 50), but its bias makes it plateau. At T = 300 it is tied with choice only (ratio 1.05 ± 0.18). (b) stays a small, consistent gain (ratio 0.91–0.95), so it is more robust than (c), but its gain is small. Estimating a makes (c) degrade less (ratio 0.85 ± 0.05 at T = 300).
4. **Close vs extreme.** With choice only, close beats extreme decisively (diversity-matched: extreme-10% has 3.3× the error of close-10%). **With RT, extreme pairs become competitive**: extreme-10% vs close-10% is 70 ± 10 vs 81 ± 23 questions, paired ratio 0.84 ± 0.09 at T = 300. That is a tie or a slight edge for extreme, and extreme questions are answered 2.5× faster (0.50 vs 1.26 s). **But neither heuristic is good.** Both lose clearly to random pairs (32) and to A-opt (14–18). The spec's argmax "extreme" fails for every estimator because it asks almost the same pair every time.
5. **The design should match the estimator.** With the DDM estimator, A-opt on the joint information is best: 13.5 ± 1.7 questions vs 17.9 ± 3.5 for A-opt on choice information. The paired ratio is 0.78 ± 0.13 at T = 300 (64% of shoppers), a modest edge of 1.5–2 std. Its questions are also faster: roughly 11 s of total shopper decision time to the threshold, vs 19 s. With a choice-only or threshold estimator, the same RT-aware design is about 2× *worse* than choice A-opt (105 vs 47 questions): it picks easy pairs whose value only the full RT likelihood can extract.

**Not verified / limits.** The DDM with known, shopper-independent a and t0 is an assumption, never tested against real response times. Real RTs also include attention lapses, learning and fatigue. I did not test a misspecified t0, across-trial drift variability, or shopper-specific a. The threshold model's priors on c and b are my choice. The added close-10% / extreme-10% rules use a 10% cutoff that was not tuned.

---

## Task 7: GitHub repo

- Files added:
  - `README.md`: what the project is, how to run every experiment, where outputs go.
  - `requirements.txt`: numpy ≥ 2, matplotlib, pytest.
  - `.gitignore`: excludes `.venv`, caches, `*.npz` except the v1 baseline the legacy check needs, `results/quick/`, logs. CSV tables and PNG plots are kept.
  - `LICENSE`: a placeholder. It notes that the bundled UCI dataset is CC BY 4.0.
- Tests: 14 pass (`python -m pytest -q tests`), including the 7 new DDM tests.
- Code, tables and plots are in a private GitHub repository.

---

## Summary

- **Task 5 (relative error, threshold 0.25; synthetic d = 4, pairs).**
  - Questions to stay below 25% relative error: adaptive A-opt 70 ± 9, static A-opt with oracle θ0 68 ± 4 (tie), adaptive D-opt 78 ± 7, static θ0 = 0 96 ± 11, uniform 132 ± 12, popularity 160+.
  - Best-of-k (adaptive A-opt): 70 → 33 questions from k = 2 to k = 10; k = 15 is a tie with k = 10. k = 2 is still the most efficient per product viewed (141 vs 528).
  - Recomputing A at the current θ̂: no detectable effect (paired error ratio 0.96–1.04); the default is unchanged.
- **Task 4 rerun (real car catalog, d = 10, T = 1000).**
  - About 50% of shoppers never reach 25% relative error under the best rules (73% for uniform).
  - Prediction error over the catalog is lower: 0.17 (adaptive D-opt) to 0.27 (popularity).
  - Top-1 match is 0.75–0.80 for every rule, which is a tie. Collinear features make θ hard to pin down but matter less for predicting utilities.
- **Task 6 (DDM response times, synthetic, a = 1 and t0 = 0.3 assumed and known, pairs without an outside option).**
  - The full DDM likelihood cuts questions to 25% error from 107 ± 29 (choice only) to 32 ± 4. The median-split threshold model is a tie with choice only (104 ± 25).
  - A wrong a breaks all three estimators (norm off by 2×, direction fine). Estimating a fixes it (39 questions).
  - With lognormal RTs, the full DDM's advantage disappears by T = 300; the threshold model keeps a small gain.
  - Close vs extreme: with choice only, close wins (diversity-matched extreme has 3.3× the error). With RT, extreme becomes competitive (paired ratio 0.84 ± 0.09) and is answered 2.5× faster. Both lose to random pairs (32) and A-opt (14–18).
  - The best cell is A-opt on joint information with the DDM estimator: 13.5 ± 1.7 questions.
  - The spec's argmax "extreme" rule asks only 2–5 distinct pairs and never converges.
- **Task 7.** The code, tables and plots are in a private GitHub repository with a README, requirements, .gitignore and a license placeholder. All 14 tests pass.
