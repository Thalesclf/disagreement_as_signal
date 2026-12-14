"""Factor-adjusted performance of the concentrated portfolios.

Monthly excess returns (over the one-month T-bill) of the top-K portfolios and of the equal-weight covered
universe are regressed on the Fama-French five factors, and on the five factors plus a momentum factor,
and on those plus short-term reversal and low-volatility factors, all three built from the same covered
universe (long the top 30% minus the bottom 30% of the characteristic, equal-weighted, monthly), since the
official series are not in the local data.
Active returns (portfolio minus the equal-weight covered universe) are regressed on the same factors.
Alphas are annualized (x12); t-statistics use Newey-West errors with three lags.

Usage: python factors.py TAG [--select sp500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from portfolio import load_ff5  # noqa: E402
from run_empirical import load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def nw_ols(y: np.ndarray, X: np.ndarray, lags: int = 3):
    """OLS with Newey-West (Bartlett) standard errors; X includes the constant."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for l in range(1, lags + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    r2 = 1 - e @ e / np.sum((y - y.mean()) ** 2)
    return b, b / se, r2


def sort_factor(panel: pd.DataFrame, mret: pd.DataFrame, universe: str, col: str, sign: float = 1.0) -> pd.Series:
    """Long the top 30% minus the bottom 30% of `col` (sign=-1 reverses), equal weight, next-month return."""
    me = mret.index
    pos = {d: i for i, d in enumerate(me)}
    out = {}
    for d, g in panel[panel[universe]].groupby("date"):
        g = g[np.isfinite(g[col])]
        i = pos.get(d)
        if i is None or i + 1 >= len(me) or len(g) < 50:
            continue
        lo, hi = g[col].quantile([0.3, 0.7])
        r = mret.iloc[i + 1]
        top = r.reindex(g.loc[g[col] >= hi, "symbol"]).fillna(0.0).mean()
        bottom = r.reindex(g.loc[g[col] <= lo, "symbol"]).fillna(0.0).mean()
        out[me[i + 1]] = sign * (top - bottom)
    return pd.Series(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    port = pd.read_csv(os.path.join(out, f"portfolio_returns_{a.select}.csv"), index_col=0, parse_dates=True)
    dec_path = os.path.join(out, f"decision_returns_{a.select}.csv")
    if os.path.exists(dec_path):
        dec = pd.read_csv(dec_path, index_col=0, parse_dates=True)
        for c in ("sel_10", "sel_20"):
            if c in dec:
                port[c] = dec[c].reindex(port.index)
    panel, mret = load()
    ff = load_ff5()
    mon = port.index.to_period("M")
    F = ff.reindex(mon)
    F.index = port.index
    # factors built from the same covered universe: momentum, short-term reversal, low volatility
    F["umd"] = sort_factor(panel, mret, a.select, "mom_12_1", 1.0).reindex(port.index)
    F["str"] = sort_factor(panel, mret, a.select, "rev_1m", -1.0).reindex(port.index)
    F["lowvol"] = sort_factor(panel, mret, a.select, "vol_3m", -1.0).reindex(port.index)
    rf = F["rf"].to_numpy()
    res = {"months": int(len(port)), "start": str(port.index[0].date()), "end": str(port.index[-1].date())}
    cols5 = ["mkt_rf", "smb", "hml", "rmw", "cma"]
    MODELS = (("ff5", cols5), ("ff5_umd", cols5 + ["umd"]), ("ff5_all", cols5 + ["umd", "str", "lowvol"]))
    res["factor_means_ann"] = {c: float(12 * F[c].mean()) for c in ("umd", "str", "lowvol")}
    for name in [c for c in ("raw_10", "single_10", "eb_10", "ceb_10", "sel_10", "tstat_10", "voladj_10",
                             "raw_20", "eb_20", "bench") if c in port]:
        for model, cols in MODELS:
            X = np.column_stack([np.ones(len(port))] + [F[c].to_numpy() for c in cols])
            ok = np.isfinite(X).all(1) & np.isfinite(port[name].to_numpy())
            y = port[name].to_numpy() - rf
            b, t, r2 = nw_ols(y[ok], X[ok])
            res[f"{name}_{model}"] = {"alpha_ann": float(12 * b[0]), "t_alpha": float(t[0]), "r2": float(r2),
                                      "betas": {c: float(v) for c, v in zip(cols, b[1:])},
                                      "t_betas": {c: float(v) for c, v in zip(cols, t[1:])}}
        if name != "bench":
            act = port[name].to_numpy() - port["bench"].to_numpy()
            for model, cols in MODELS:
                X = np.column_stack([np.ones(len(port))] + [F[c].to_numpy() for c in cols])
                ok = np.isfinite(X).all(1) & np.isfinite(act)
                b, t, r2 = nw_ols(act[ok], X[ok])
                res[f"{name}_active_{model}"] = {"alpha_ann": float(12 * b[0]), "t_alpha": float(t[0]),
                                                 "r2": float(r2),
                                                 "betas": {c: float(v) for c, v in zip(cols, b[1:])}}
    json.dump(res, open(os.path.join(out, f"factors_{a.select}.json"), "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict) and "alpha_ann" in v:
            print(f"{k:28s} alpha {v['alpha_ann']:+.4f} t={v['t_alpha']:+.2f} R2={v['r2']:.2f} "
                  + " ".join(f"{c}={x:+.2f}" for c, x in v["betas"].items()))


if __name__ == "__main__":
    main()
