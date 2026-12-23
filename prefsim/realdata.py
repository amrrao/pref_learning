"""Real product catalog: UCI "Automobile" (imports-85), 205 cars, 1985 US market.

Source: https://archive.ics.uci.edu/ml/datasets/automobile  (file imports-85.data, saved to data/).

Features (d = 10), all numeric, z-scored over the cars with no missing values:
  0. log(price)      -- the price feature; its weight is forced negative, as in the synthetic world
  1-9. wheel-base, length, width, height, curb-weight, engine-size, horsepower, city-mpg, highway-mpg

What is real and what is an assumption:
  * The catalog (which cars exist and their features) is real. Each shopper sees 30 cars drawn
    from the 199 usable ones (6 cars have a '?' in one of the 10 features and are dropped).
  * There is NO real choice data, so theta* is an assumption. We use a hedonic proxy: an OLS fit
    of standardized log price on the standardized non-price attributes gives the market's implicit
    value of each attribute. Its direction is used for the attribute weights, rescaled to unit
    norm, and the price weight is fixed at -1.5 (the synthetic default). Shoppers are theta* plus
    N(0, 0.2^2) noise on attribute weights, with a negative price weight drawn as in make_shopper.
    Attributes that are collinear with others can get signs that are hard to read; the hedonic
    coefficients are printed so that is visible.
"""
import csv
import functools
import os

import numpy as np

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "imports-85.data")
# column order of imports-85.data (see imports-85.names)
COLS = ["symboling", "normalized-losses", "make", "fuel-type", "aspiration", "num-of-doors",
        "body-style", "drive-wheels", "engine-location", "wheel-base", "length", "width", "height",
        "curb-weight", "engine-type", "num-of-cylinders", "engine-size", "fuel-system", "bore",
        "stroke", "compression-ratio", "horsepower", "peak-rpm", "city-mpg", "highway-mpg", "price"]
FEATURES = ["log price", "wheel-base", "length", "width", "height", "curb-weight", "engine-size",
            "horsepower", "city-mpg", "highway-mpg"]
ATTRS = FEATURES[1:]
PRICE_WEIGHT = -1.5
ATTR_SHRINK = 0.2   # sd of per-shopper noise on attribute weights
UNIT_NORM = 1.0     # norm of the attribute part of theta*


def _read_rows(path=DATA):
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) == len(COLS):
                yield dict(zip(COLS, row))


@functools.lru_cache(maxsize=None)
def real_world():
    """-> dict(X (n, 10) z-scored catalog pool, theta_star (10,), hedonic (9,), names (10,),
    raw (n, 10) un-standardized features, n = number of usable cars)."""
    rows = []
    for r in _read_rows():
        vals = [r[c] for c in FEATURES[1:]] + [r["price"]]
        if any(v == "?" for v in vals):
            continue
        rows.append(dict(zip(FEATURES[1:], map(float, vals[:-1])), price=float(vals[-1])))
    raw = np.array([[np.log(r["price"])] + [r[a] for a in ATTRS] for r in rows])
    mu, sd = raw.mean(0), raw.std(0, ddof=1)
    X = (raw - mu) / sd
    # hedonic regression: z(log price) on z(attributes) with intercept
    A = np.column_stack([np.ones(len(X)), X[:, 1:]])
    beta, *_ = np.linalg.lstsq(A, X[:, 0], rcond=None)
    hed = beta[1:]
    attr_w = hed / np.linalg.norm(hed) * UNIT_NORM
    theta_star = np.concatenate([[PRICE_WEIGHT], attr_w])
    return dict(X=X, theta_star=theta_star, hedonic=hed, names=FEATURES, raw=raw,
                n=len(X), r2=1 - np.var(A @ beta - X[:, 0]) / np.var(X[:, 0]))


def make_catalog(rng, cfg, n_products):
    pool = real_world()["X"]
    idx = rng.choice(len(pool), size=n_products, replace=False)
    return pool[idx]


def make_shopper(rng, cfg):
    ts = real_world()["theta_star"]
    theta = ts.copy()
    theta[1:] += rng.normal(scale=ATTR_SHRINK, size=len(ts) - 1)
    theta[0] = -abs(rng.normal(-PRICE_WEIGHT, 0.3))
    return theta


if __name__ == "__main__":
    w = real_world()
    print(f"usable cars: {w['n']} (of 205); hedonic R^2 = {w['r2']:.3f}")
    for name, b, t in zip(ATTRS, w["hedonic"], w["theta_star"][1:]):
        print(f"  {name:>12s}: hedonic coef {b:+.3f}   theta* {t:+.3f}")
    print(f"  theta*[price] = {w['theta_star'][0]:+.2f}")
