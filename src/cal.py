"""Calibration-weighted ranking (exploratory, added after the main results; also pre-registered for 2021-2026).

The calibration slope of realized on forecast returns differs across disagreement terciles: forecasts of
low-disagreement stocks are too dispersed relative to what they deliver, those of high-disagreement stocks
are about right. The rule CAL rescales each forecast by the slope of its disagreement tercile, estimated
walk-forward: at formation date t it uses only months whose 3-month outcomes are realized by t (formation
dates up to t - 3), takes the median of their monthly slopes (robust to the heavy tails of monthly slopes),
and needs 24 such months. Score = slope_k(i) * m_i, where k(i) is the tercile of s_i within the universe.

Usage: python cal.py TAG [--select sp500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from portfolio import (benchmark, block_bootstrap_ci, form_tranches, newey_west_t, sharpe,  # noqa: E402
                       to_excess, tranche_portfolio)
from run_empirical import load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
KS = [5, 10, 20, 30, 50]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    ap.add_argument("--cost", type=float, default=0.001)
    ap.add_argument("--min_hist", type=int, default=24)
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    h = json.load(open(os.path.join(out, "meta.json")))["horizon"]
    rel = pd.read_csv(os.path.join(out, f"reliability_{a.select}.csv"), index_col=0, parse_dates=True)
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    _, mret = load()
    dates = sorted(pred["date"].unique())
    cal_rows, slopes_used = [], {}
    for d in dates:
        d = pd.Timestamp(d)
        past = rel[rel.index <= d - pd.offsets.MonthEnd(h)]
        if len(past) < a.min_hist:
            continue
        sl = {k: float(past[f"slope_{k}"].median()) for k in ("lo", "mid", "hi")}
        slopes_used[d] = sl
        g = pred[(pred["date"] == d) & pred[a.select]].copy()
        q = g["s"].rank(pct=True)
        k = np.where(q <= 1 / 3, "lo", np.where(q <= 2 / 3, "mid", "hi"))
        g["cal"] = g["m"].to_numpy() * np.array([sl[x] for x in k])
        cal_rows.append(g[["date", "symbol", "cal"]])
    cal = pd.concat(cal_rows, ignore_index=True)
    pred = pred.merge(cal, on=["date", "symbol"], how="inner")
    bench = benchmark(pred, mret, a.select)
    res = {"first_date": str(pd.Timestamp(min(slopes_used)).date()),
           "slopes_last": slopes_used[max(slopes_used)],
           "slopes_mean": {k: float(np.mean([v[k] for v in slopes_used.values()])) for k in ("lo", "mid", "hi")}}
    port = {}
    for K in KS:
        for rule in ("raw", "cal"):
            port[(rule, K)] = tranche_portfolio(form_tranches(pred, rule, K, a.select), mret, hold=3, cost=a.cost)[0]
    start = max(s.index.min() for s in port.values()); end = min(s.index.max() for s in port.values())
    bench = bench[(bench.index >= start) & (bench.index <= end)]
    for K in KS:
        r_raw = port[("raw", K)].loc[start:end]; r_cal = port[("cal", K)].loc[start:end]
        ci = block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [to_excess(r_cal), to_excess(r_raw)])
        act = r_cal - bench.reindex(r_cal.index)
        res[f"K{K}"] = {"sharpe_raw": sharpe(to_excess(r_raw)), "sharpe_cal": sharpe(to_excess(r_cal)),
                        "dsr": ci[0], "ci": [ci[1], ci[2]], "p_two": ci[4],
                        "active_cal": float(12 * act.mean()), "t_active_cal": float(newey_west_t(act.to_numpy(), 3))}
    ov = []
    for d, g in pred[pred[a.select]].groupby("date"):
        ov.append(len(set(g.nlargest(10, "m")["symbol"]) & set(g.nlargest(10, "cal")["symbol"])) / 10)
    res["overlap_10"] = float(np.mean(ov))
    res["start"], res["end"], res["months"] = str(start.date()), str(end.date()), int(len(bench))
    json.dump(res, open(os.path.join(out, f"cal_{a.select}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
