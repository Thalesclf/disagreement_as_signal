"""Mechanism check: are larger characteristic premia also more variable over time?

Monthly cross-sectional regressions (Fama-MacBeth) of 1-month volatility-scaled returns on the 24
basis functions over the training universe. For each basis function: mean premium, its time-series
standard deviation and t-statistic. If |mean| and sd are proportional across basis functions, the
estimation uncertainty of a pooled model points in the same directions as the true signal.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from build_panel import FEATURES  # noqa: E402
from model import MonthlyDesign  # noqa: E402
from run_empirical import load, target_column  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    panel, _ = load()
    ycol = target_column(panel, 1, "vs")
    d = MonthlyDesign(panel, FEATURES, ycol, "sp500", squares=True)
    names = FEATURES + [f + "^2" for f in FEATURES]
    B = []
    for i, t in enumerate(d.dates):
        if d.G[i] is None:
            continue
        B.append(np.linalg.solve(d.G[i] + 1e-6 * np.eye(d.p), d.c[i]))
    B = np.array(B)
    mean, sd = B.mean(0), B.std(0, ddof=1)
    t = mean / sd * np.sqrt(len(B))
    tab = pd.DataFrame({"mean": mean, "sd": sd, "t": t, "sharpe_m": mean / sd}, index=names)
    rho, p = spearmanr(np.abs(mean), sd)
    pear = np.corrcoef(np.abs(mean), sd)[0, 1]
    out = {"n_months": int(len(B)), "spearman_absmean_sd": float(rho), "p": float(p),
           "pearson_absmean_sd": float(pear), "median_abs_sharpe": float(np.median(np.abs(mean / sd)))}
    os.makedirs(os.path.join(ROOT, "results", "premia"), exist_ok=True)
    tab.to_csv(os.path.join(ROOT, "results", "premia", "fm_premia.csv"))
    json.dump(out, open(os.path.join(ROOT, "results", "premia", "summary.json"), "w"), indent=1)
    print(tab.sort_values("sd").round(4).to_string())
    print(out)


if __name__ == "__main__":
    main()
