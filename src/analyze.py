"""Evaluate one experiment: forecast reliability by disagreement, the optimizer's curse, portfolios.

Usage: python analyze.py TAG [--select sp500|nasdaq100] [--hold 3] [--horizon 3] [--cost 0.001]
Writes results/TAG/summary_<select>.json and CSV tables.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from model import eb_shrink  # noqa: E402
from portfolio import (benchmark, block_bootstrap_ci, form_tranches, newey_west_t,  # noqa: E402
                       perf_table, scores, sharpe, spearman, to_excess, tranche_portfolio)
from run_empirical import load  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RULES = ["raw", "eb", "ceb", "single", "tstat", "lcb", "voladj", "eb_voladj"]
KS = [5, 10, 20, 30, 50]


def reliability(pred: pd.DataFrame, select: str, y_col: str) -> dict:
    """Per-month diagnostics of forecast reliability against realized demeaned targets (model units)."""
    rows = []
    for d, g in pred.groupby("date"):
        g = g[g[select] & np.isfinite(g[y_col])]
        if len(g) < 30:
            continue
        y = g[y_col].to_numpy(); y = y - y.mean()
        m, s = g["m"].to_numpy(), g["s"].to_numpy()
        eb, tau2 = eb_shrink(m, s)
        q = (pd.Series(s).rank(pct=True).to_numpy())
        r = {"date": d, "n": len(g), "ic_raw": spearman(m, y), "ic_eb": spearman(eb, y),
             "ic_single": spearman(g["single"].to_numpy(), y),
             "noise_share": float(np.mean(s ** 2) / np.var(m)), "tau2": tau2,
             "corr_s_vol": spearman(s, g["vol_3m"].to_numpy()),
             "corr_s_absm": spearman(s, np.abs(m))}
        # calibration slope of realized on forecast, overall and by disagreement tercile
        for name, sel in [("all", np.ones(len(g), bool)), ("lo", q <= 1 / 3), ("mid", (q > 1 / 3) & (q <= 2 / 3)),
                          ("hi", q > 2 / 3)]:
            mm, yy = m[sel], y[sel]
            r[f"slope_{name}"] = float(np.cov(mm, yy)[0, 1] / np.var(mm, ddof=1))
            r[f"ic_{name}"] = spearman(mm, yy)
            # accuracy in the target's units: out-of-sample R^2 against a zero forecast, absolute error,
            # the size of the outcome itself, and the Pearson correlation
            r[f"r2_{name}"] = float(1.0 - np.sum((yy - mm) ** 2) / np.sum(yy ** 2))
            r[f"mae_{name}"] = float(np.mean(np.abs(yy - mm)))
            r[f"absy_{name}"] = float(np.mean(np.abs(yy)))
            r[f"pear_{name}"] = float(np.corrcoef(mm, yy)[0, 1])
            r[f"maesk_{name}"] = 1.0 - r[f"mae_{name}"] / r[f"absy_{name}"]     # absolute-error skill vs zero
        # Fama-MacBeth: y = a + b m + c m (q - 1/2) + d (q - 1/2)
        Z = np.column_stack([np.ones(len(g)), m / m.std(), (m / m.std()) * (q - 0.5), q - 0.5])
        coef = np.linalg.lstsq(Z, y, rcond=None)[0]
        r.update({"fm_b": coef[1], "fm_c": coef[2], "fm_d": coef[3]})
        # Control for signal strength: add the interaction with the rank of |m|
        qa = pd.Series(np.abs(m)).rank(pct=True).to_numpy()
        mz = m / m.std()
        Z2 = np.column_stack([np.ones(len(g)), mz, mz * (q - 0.5), mz * (qa - 0.5), q - 0.5, qa - 0.5])
        coef2 = np.linalg.lstsq(Z2, y, rcond=None)[0]
        r.update({"fm2_b": coef2[1], "fm2_c_s": coef2[2], "fm2_c_absm": coef2[3]})
        # Double sort: within terciles of |m|, IC among the low-s half and the high-s half
        for tq, (a0, a1) in enumerate([(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.0001)]):
            band = (qa > a0) & (qa <= a1)
            sb = s[band]
            med = np.median(sb)
            r[f"ds_ic_absm{tq}_slo"] = spearman(m[band][sb <= med], y[band][sb <= med])
            r[f"ds_ic_absm{tq}_shi"] = spearman(m[band][sb > med], y[band][sb > med])
        # optimizer's curse among the top-K by the raw forecast and by EB
        for K in (10, 20, 50):
            top_raw = np.argsort(-m)[:K]
            top_eb = np.argsort(-eb)[:K]
            r[f"surp_raw_{K}"] = float(m[top_raw].mean() - y[top_raw].mean())
            r[f"pred_raw_{K}"] = float(m[top_raw].mean())
            r[f"real_raw_{K}"] = float(y[top_raw].mean())
            r[f"pred_ebsel_m_{K}"] = float(m[top_eb].mean())
            r[f"pred_ebsel_eb_{K}"] = float(eb[top_eb].mean())
            r[f"real_eb_{K}"] = float(y[top_eb].mean())
            r[f"s_raw_{K}"] = float(np.median(s[top_raw]) / np.median(s))
            r[f"s_eb_{K}"] = float(np.median(s[top_eb]) / np.median(s))
            r[f"overlap_{K}"] = len(set(top_raw) & set(top_eb)) / K
        rows.append(r)
    df = pd.DataFrame(rows).set_index("date")
    return df


def summarize_reliability(df: pd.DataFrame, lags: int) -> dict:
    out = {}
    for c in df.columns:
        if c == "n":
            continue
        x = df[c].to_numpy(float)
        out[c] = {"mean": float(np.nanmean(x)), "t": float(newey_west_t(x, lags))}
    # differences high minus low disagreement tercile, and the sensitivity of key t-statistics to the HAC lag
    for a in ("ic", "r2", "mae", "absy", "pear", "maesk"):
        d = (df[f"{a}_hi"] - df[f"{a}_lo"]).to_numpy(float)
        out[f"{a}_hi_minus_lo"] = {"mean": float(np.nanmean(d)), "t": float(newey_west_t(d, lags))}
    out["hac_lags"] = {}
    for key, x in (("fm2_c_s", df["fm2_c_s"]), ("ic_hi_minus_lo", df["ic_hi"] - df["ic_lo"]),
                   ("r2_hi_minus_lo", df["r2_hi"] - df["r2_lo"])):
        out["hac_lags"][key] = {str(L): float(newey_west_t(x.to_numpy(float), L)) for L in (3, 6, 12, 24)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    ap.add_argument("--hold", type=int, default=3)
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--cost", type=float, default=0.001)
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    _, mret = load()
    lags = max(a.horizon, a.hold)

    meta = json.load(open(os.path.join(out, "meta.json")))
    y_col = meta.get("ycol", f"fwd_{a.horizon}m")
    if y_col.endswith("_vs") and y_col not in pred:
        pred[y_col] = pred[f"fwd_{a.horizon}m"] / (pred["vol_3m"] * np.sqrt(a.horizon / 12.0))
    rel = reliability(pred, a.select, y_col)
    rel.to_csv(os.path.join(out, f"reliability_{a.select}.csv"))
    summ = {"reliability": summarize_reliability(rel, lags), "n_months": int(len(rel))}
    # Incidence of holdings whose data end inside the holding month (last traded price is used)
    _, mret_raw = load(filled=False)
    summ["ended_positions"] = {}

    bench = benchmark(pred, mret, a.select)
    port, gross, turns = {}, {}, {}
    for K in KS:
        for rule in RULES:
            tr = form_tranches(pred, rule, K, a.select)
            r_net, r_gross, tv = tranche_portfolio(tr, mret, hold=a.hold, cost=a.cost)
            port[(rule, K)], gross[(rule, K)], turns[(rule, K)] = r_net, r_gross, tv
            if rule in ("raw", "eb") and K in (10, 20):
                pos = {d: i for i, d in enumerate(mret.index)}
                n_pos = n_end = 0
                for d, syms in tr.items():
                    for h in range(1, a.hold + 1):
                        i = pos[d] + h
                        if i < len(mret.index):
                            raw_r = mret_raw.iloc[i].reindex(syms)
                            fil_r = mret.iloc[i].reindex(syms)
                            n_pos += len(syms); n_end += int((raw_r.isna() & fil_r.notna()).sum())
                summ["ended_positions"][f"{rule}_{K}"] = [n_end, n_pos]
    start = max(s.index.min() for s in port.values())
    end = min(s.index.max() for s in port.values())
    bench = bench[(bench.index >= start) & (bench.index <= end)]
    for d in (port, gross, turns):
        for k in d:
            d[k] = d[k][(d[k].index >= start) & (d[k].index <= end)]
    pd.DataFrame({f"{r}_{K}": s for (r, K), s in port.items()} | {"bench": bench}).to_csv(
        os.path.join(out, f"portfolio_returns_{a.select}.csv"))
    pd.DataFrame({f"{r}_{K}": s for (r, K), s in turns.items()}).to_csv(os.path.join(out, f"turnover_{a.select}.csv"))
    exc = {k: to_excess(v) for k, v in port.items()}       # excess over the one-month T-bill, for Sharpe ratios

    tables = {}
    for K in KS:
        t = perf_table({r: port[(r, K)] for r in RULES}, bench)
        t["turnover_ann"] = [12 * turns[(r, K)].mean() for r in RULES]
        t["sharpe_gross"] = [sharpe(to_excess(gross[(r, K)])) for r in RULES]
        tables[K] = t
        t.to_csv(os.path.join(out, f"perf_K{K}_{a.select}.csv"))
    summ["bench"] = {"ann_ret": float(12 * bench.mean()), "sharpe": sharpe(to_excess(bench)),
                     "ret_vol": sharpe(bench), "ann_vol": float(np.sqrt(12) * bench.std(ddof=1)),
                     "start": str(start.date()), "end": str(end.date()), "n": int(len(bench))}
    summ["perf"] = {int(K): t.round(5).to_dict(orient="index") for K, t in tables.items()}

    # Primary tests: EB minus RAW, and each control versus RAW, for every K
    tests = {}
    for K in KS:
        for rule in ["eb", "ceb", "tstat", "lcb", "voladj", "eb_voladj", "single"]:
            d = port[(rule, K)] - port[("raw", K)]
            sh = block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [exc[(rule, K)], exc[("raw", K)]])
            tests[f"{rule}_vs_raw_K{K}"] = {"mean_diff_ann": float(12 * d.mean()),
                                            "t_nw": float(newey_west_t(d.to_numpy(), lags)),
                                            "sharpe_diff": sh[0], "ci": [sh[1], sh[2]], "p_one_sided": sh[3],
                                            "p_two": sh[4]}
        d = port[("eb_voladj", K)] - port[("voladj", K)]
        sh = block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [exc[("eb_voladj", K)], exc[("voladj", K)]])
        tests[f"eb_voladj_vs_voladj_K{K}"] = {"mean_diff_ann": float(12 * d.mean()),
                                              "t_nw": float(newey_west_t(d.to_numpy(), lags)),
                                              "sharpe_diff": sh[0], "ci": [sh[1], sh[2]], "p_one_sided": sh[3],
                                              "p_two": sh[4]}
    summ["tests"] = tests
    # Holm adjustment of the EB-versus-raw family (five sizes) for several bootstrap block lengths
    holm_L = {}
    for L in (3, 6, 12, 24):
        ps = {K: block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [exc[("eb", K)], exc[("raw", K)]], L=L)[4]
              for K in KS}
        items, run, adj = sorted(ps.items(), key=lambda kv: kv[1]), 0.0, {}
        for r_, (K, pv) in enumerate(items):
            run = max(run, min(1.0, (len(items) - r_) * pv)); adj[K] = run
        holm_L[str(L)] = {"p": {str(K): ps[K] for K in KS}, "holm": {str(K): adj[K] for K in KS},
                          "min_holm": float(min(adj.values()))}
    summ["holm_eb_by_block"] = holm_L
    json.dump(summ, open(os.path.join(out, f"summary_{a.select}.json"), "w"), indent=1, default=float)

    pd.set_option("display.width", 200)
    keys = ["ic_raw", "ic_eb", "ic_single", "noise_share", "corr_s_vol", "corr_s_absm", "slope_all", "slope_lo",
            "slope_mid", "slope_hi", "ic_lo", "ic_mid", "ic_hi", "fm_b", "fm_c", "fm_d"]
    print("months:", len(rel))
    for k in keys:
        v = summ["reliability"][k]
        print(f"  {k:14s} {v['mean']: .4f}  (t={v['t']: .2f})")
    for K in (10, 20, 50):
        R = summ["reliability"]
        print(f"  K={K}: raw pred {R[f'pred_raw_{K}']['mean']:.4f} real {R[f'real_raw_{K}']['mean']:.4f} "
              f"| EB-selected: m {R[f'pred_ebsel_m_{K}']['mean']:.4f} eb {R[f'pred_ebsel_eb_{K}']['mean']:.4f} "
              f"real {R[f'real_eb_{K}']['mean']:.4f} | s ratio raw {R[f's_raw_{K}']['mean']:.2f} "
              f"eb {R[f's_eb_{K}']['mean']:.2f} overlap {R[f'overlap_{K}']['mean']:.2f}")
    print("benchmark:", summ["bench"])
    for K in KS:
        print(f"--- K={K}")
        print(tables[K][["ann_ret", "ann_vol", "sharpe", "active", "ir", "t_active", "maxdd", "turnover_ann"]].round(3).to_string())
    for k, v in tests.items():
        if k.startswith(("eb_vs", "voladj_vs", "eb_voladj_vs_voladj", "tstat_vs")):
            print(f"  {k:28s} diff/yr {v['mean_diff_ann']: .4f} t={v['t_nw']: .2f} dSharpe {v['sharpe_diff']: .3f} "
                  f"CI [{v['ci'][0]: .3f},{v['ci'][1]: .3f}] p={v['p_one_sided']:.3f}")


if __name__ == "__main__":
    main()
