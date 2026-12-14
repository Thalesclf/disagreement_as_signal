"""Time-series diagnostics of the ensemble signal: IC term structure, persistence, stability by year,
and subperiod portfolio statistics.

Usage: python timeseries.py TAG [--select sp500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from portfolio import block_bootstrap_ci, newey_west_t, sharpe, spearman, to_excess  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    pred = pred[pred[a.select]]
    res = {}
    # IC term structure: rank correlation of the forecast with volatility-scaled returns at h months
    ts = {}
    for h in (1, 3, 6, 12):
        ics = []
        for d, g in pred.groupby("date"):
            y = g[f"fwd_{h}m"] / g["vol_3m"]
            ok = np.isfinite(y)
            if ok.sum() > 30:
                ics.append(spearman(g["m"].to_numpy()[ok], y.to_numpy()[ok]))
        ics = np.array(ics)
        ts[h] = {"ic": float(np.nanmean(ics)), "t": float(newey_west_t(ics, max(h, 1))), "n": int(len(ics))}
    res["ic_term_structure"] = ts
    # Persistence: rank autocorrelation of the forecast across months, common stocks only
    wide = pred.pivot(index="date", columns="symbol", values="m")
    ranks = wide.rank(axis=1, pct=True)
    pers = {}
    for lag in (1, 3, 6, 12):
        vals = []
        for i in range(lag, len(ranks)):
            a0, a1 = ranks.iloc[i - lag], ranks.iloc[i]
            ok = a0.notna() & a1.notna()
            if ok.sum() > 30:
                vals.append(np.corrcoef(a0[ok], a1[ok])[0, 1])
        pers[lag] = float(np.mean(vals))
    phi = pers[1]
    res["rank_autocorr"] = pers
    res["half_life_months"] = float(np.log(0.5) / np.log(phi))
    # Disagreement-reliability gap by calendar year
    rel = pd.read_csv(os.path.join(out, f"reliability_{a.select}.csv"), index_col=0, parse_dates=True)
    gap = (rel["ic_hi"] - rel["ic_lo"])
    by_year = pd.DataFrame({"ic": rel["ic_raw"], "ic_lo": rel["ic_lo"], "ic_hi": rel["ic_hi"], "gap": gap}).groupby(
        rel.index.year).mean()
    by_year.to_csv(os.path.join(out, f"by_year_{a.select}.csv"))
    res["years_gap_positive"] = int((by_year["gap"] > 0).sum())
    res["years_total"] = int(len(by_year))
    res["years_ic_positive"] = int((by_year["ic"] > 0).sum())
    # Subperiod portfolio statistics, raw versus EB
    port = pd.read_csv(os.path.join(out, f"portfolio_returns_{a.select}.csv"), index_col=0, parse_dates=True)
    sub = {}
    for name, (lo, hi) in {"2006-2012": ("2006-01-01", "2012-12-31"), "2013-2020": ("2013-01-01", "2020-12-31")}.items():
        p = port.loc[lo:hi].apply(to_excess)
        row = {"bench_sharpe": sharpe(p["bench"])}
        for K in (10, 20):
            ci = block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [p[f"eb_{K}"], p[f"raw_{K}"]])
            row[f"raw_{K}"] = sharpe(p[f"raw_{K}"])
            row[f"eb_{K}"] = sharpe(p[f"eb_{K}"])
            row[f"dsr_{K}"] = ci[0]
            row[f"dsr_ci_{K}"] = [ci[1], ci[2]]
        sub[name] = row
    res["subperiods"] = sub
    json.dump(res, open(os.path.join(out, f"timeseries_{a.select}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print(by_year.round(3).to_string())


if __name__ == "__main__":
    main()
