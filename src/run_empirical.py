"""Empirical study: walk-forward forecasts for one specification.

The design was not pre-registered. The first run (tag "primary") used the raw 3-month return as the target
and had no skill; the target was then changed to the volatility-scaled return (tag "vs_primary"), with every
other choice kept. Both runs and seven variants are reported in the paper. Configuration of vs_primary:

  universe        S&P 500 point-in-time members with clean data; selection within the same universe
  features        12 price/volume characteristics, cross-sectional ranks + centred squares (24 regressors)
  target          3-month forward return divided by trailing 3-month volatility (raw return with --target raw),
                  demeaned and winsorized (1%/99%) within each month
  training        expanding window of months whose labels are realized (purged by 3 months), min 60
  ridge penalty   blocked 5-fold CV inside each training window (mean monthly rank IC)
  ensemble        B = 64 moving-block bootstrap resamples of the training months, block length 12
  portfolios      top-K equal weight, K in {5, 10, 20, 30, 50}, three overlapping 3-month tranches
  main comparison EB versus RAW (ensemble mean) for K in {5, 10, 20, 30, 50}: Sharpe-ratio difference of
                  excess returns (circular block bootstrap, Holm-adjusted across sizes)

Usage: python run_empirical.py [tag] [--horizon H] [--universe U] [--select S] [--window W] [--L L] [--nosq]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_panel import FEATURES  # noqa: E402
from model import MonthlyDesign, walk_forward  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
LAST_FULL = pd.Timestamp("2020-10-30")


def load(filled: bool = True):
    """Panel and monthly returns. filled=True uses the last traded price in the month a stock's data end."""
    panel = pd.read_csv(os.path.join(ROOT, "data_proc", "panel.csv.gz"), parse_dates=["date"])
    name = "monthly_returns_filled.csv.gz" if filled else "monthly_returns.csv.gz"
    mret = pd.read_csv(os.path.join(ROOT, "data_proc", name), index_col=0, parse_dates=True)
    mret = mret[mret.index <= LAST_FULL]
    panel = panel[panel["date"] <= LAST_FULL].copy()
    me = list(mret.index)
    pos = {d: i for i, d in enumerate(me)}
    last = pos[LAST_FULL]
    for h in (1, 3, 6, 12):
        too_late = panel["date"].map(lambda d: pos[d] + h > last)
        panel.loc[too_late, f"fwd_{h}m"] = np.nan
    panel["all"] = True
    return panel, mret


def target_column(panel: pd.DataFrame, horizon: int, kind: str) -> str:
    """Name of the training target; 'vs' adds forward return / (trailing vol * sqrt(h/12))."""
    col = f"fwd_{horizon}m"
    if kind == "vs":
        panel[col + "_vs"] = panel[col] / (panel["vol_3m"] * np.sqrt(horizon / 12.0))
        col += "_vs"
    return col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="primary")
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--universe", default="sp500", help="training universe column")
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--L", type=int, default=12)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--nosq", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--lam", type=float, default=None, help="fixed ridge penalty (default: CV per window)")
    ap.add_argument("--target", default="vs", choices=["raw", "vs"],
                    help="raw: forward return; vs: forward return / trailing volatility (risk units)")
    a = ap.parse_args()
    panel, mret = load()
    t0 = time.time()
    ycol = target_column(panel, a.horizon, a.target)
    design = MonthlyDesign(panel, FEATURES, ycol, a.universe, squares=not a.nosq)
    pred, extras = walk_forward(design, horizon=a.horizon, B=a.B, L=a.L, window=a.window, seed=a.seed,
                                last_date=LAST_FULL, fixed_lambda=a.lam, keep_betas=True)
    out = os.path.join(ROOT, "results", a.tag)
    os.makedirs(out, exist_ok=True)
    pred.drop(columns=["beta_full", "sign_stab"]).to_csv(os.path.join(out, "predictions.csv.gz"), index=False)
    np.savez_compressed(os.path.join(out, "ensemble.npz"), dates=np.array([str(d.date()) for d in extras["dates"]]),
                        betas=extras["betas"].astype(np.float32), beta_full=extras["beta_full"],
                        fm_t=extras["fm_t"], lam=extras["lam"])
    meta = vars(a) | {"ycol": ycol, "n_months_oos": int(pred["date"].nunique()), "first_oos": str(pred["date"].min().date()),
                      "last_oos": str(pred["date"].max().date()), "runtime_s": round(time.time() - t0, 1),
                      "features": FEATURES}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
