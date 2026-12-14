"""Value of information for the top-K decision: which uncertainty would be worth removing?

Three rankings of the same stocks at each formation date t, all with the pooled ridge of the paper:
  raw       the ensemble mean, fitted on the months whose labels are known at t (the strategy);
  long-run  an oracle that knows the long-run premia: the same ridge (same penalty) fitted on every month
            of 2000-2020 except those whose label window overlaps t..t+h, i.e. past and future data;
            it removes the estimation error that the bootstrap disagreement measures;
  period    an oracle that knows the premia realized over t..t+h: the cross-sectional regression of the
            realized target on the month's characteristics; it also removes the time variation of premia,
            but not the stock-specific part of returns.
Each ranking forms the same top-K portfolios as the paper (three overlapping 3-month tranches, costs).
The oracles are not strategies; they bound what better knowledge of each layer could add.

Usage: python voi.py TAG [--select sp500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from build_panel import FEATURES  # noqa: E402
from model import MonthlyDesign, ridge_from_weights  # noqa: E402
from portfolio import (benchmark, block_bootstrap_ci, form_tranches, newey_west_t, sharpe,  # noqa: E402
                       spearman, to_excess, tranche_portfolio)
from run_empirical import load, target_column  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    ap.add_argument("--cost", type=float, default=0.001)
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    meta = json.load(open(os.path.join(out, "meta.json")))
    h = meta["horizon"]
    panel, mret = load()
    design = MonthlyDesign(panel, FEATURES, target_column(panel, h, meta["target"]), meta["universe"],
                           squares=not meta["nosq"])
    ens = np.load(os.path.join(out, "ensemble.npz"))
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    pred["y"] = pred[f"fwd_{h}m"] / (pred["vol_3m"] * np.sqrt(h / 12.0))
    valid = np.array([g is not None for g in design.G])
    Gall = np.stack([g if g is not None else np.zeros((design.p, design.p)) for g in design.G])
    call = np.stack([c if c is not None else np.zeros(design.p) for c in design.c])
    nall = np.where(valid, design.n, 0.0)
    extra = []
    for i, ds in enumerate(ens["dates"]):
        d = pd.Timestamp(str(ds))
        t = design.dates.index(d)
        X, syms = design.X[d], design.syms[d]
        lam = float(ens["lam"][i])
        w = (valid & (np.abs(np.arange(len(design.dates)) - t) >= h)).astype(float)[None]
        b_lr = ridge_from_weights(Gall, call, nall, w, lam)[0]
        if design.G[t] is not None:
            b_per = np.linalg.solve(design.G[t] + 1e-3 * design.n[t] * np.eye(design.p), design.c[t])
            per = X @ b_per
        else:
            per = np.full(len(X), np.nan)
        extra.append(pd.DataFrame({"date": d, "symbol": syms, "oracle_lr": X @ b_lr, "oracle_period": per}))
    pred = pred.merge(pd.concat(extra, ignore_index=True), on=["date", "symbol"], how="left")
    pred = pred[np.isfinite(pred["oracle_period"])]
    res, port = {}, {}
    bench = benchmark(pred, mret, a.select)
    for rule in ("raw", "oracle_lr", "oracle_period"):
        ics = []
        for d, g in pred[pred[a.select] & np.isfinite(pred["y"])].groupby("date"):
            col = "m" if rule == "raw" else rule
            ics.append(spearman(g[col].to_numpy(), g["y"].to_numpy()))
        ics = np.array(ics)
        res[rule] = {"ic": float(np.nanmean(ics)), "ic_t": float(newey_west_t(ics, h))}
        for K in (10, 20):
            r = tranche_portfolio(form_tranches(pred, rule, K, a.select), mret, hold=3, cost=a.cost)[0]
            port[(rule, K)] = r
    start = max(s.index.min() for s in port.values()); end = min(s.index.max() for s in port.values())
    bench = bench[(bench.index >= start) & (bench.index <= end)]
    for (rule, K), r in port.items():
        r = r[(r.index >= start) & (r.index <= end)]
        act = r - bench.reindex(r.index)
        res[rule][f"K{K}"] = {"sharpe": sharpe(to_excess(r)), "ann_ret": float(12 * r.mean()),
                              "active": float(12 * act.mean()), "t_active": float(newey_west_t(act.to_numpy(), 3))}
    res["bench_sharpe"] = sharpe(to_excess(bench))
    for K in (10, 20):
        x = to_excess(port[("oracle_lr", K)]); y = to_excess(port[("raw", K)])
        x, y = x[(x.index >= start) & (x.index <= end)], y[(y.index >= start) & (y.index <= end)]
        ci = block_bootstrap_ci(lambda u, v: sharpe(u) - sharpe(v), [x, y])
        res[f"lr_minus_raw_K{K}"] = {"dsr": ci[0], "ci": [ci[1], ci[2]], "p_two": ci[4]}
    # agreement between the raw top 10 and the long-run oracle's top 10
    ov = []
    for d, g in pred[pred[a.select]].groupby("date"):
        t1 = set(g.nlargest(10, "m")["symbol"]); t2 = set(g.nlargest(10, "oracle_lr")["symbol"])
        ov.append(len(t1 & t2) / 10)
    res["overlap_raw_lr_10"] = float(np.mean(ov))
    json.dump(res, open(os.path.join(out, f"voi_{a.select}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
