"""Decision-aware analysis of one walk-forward run (uses results/TAG/ensemble.npz).

1. Mechanism test. The bootstrap covariance of the coefficients is split into the basis functions whose
   premia were significant inside each training window (|Fama-MacBeth t| >= 2, computed walk-forward) and
   the rest. s_strong^2 = x_S' S_SS x_S and s_weak^2 = x_W' S_WW x_W. If disagreement marks reliable forecasts
   because it measures exposure to strong but volatile premia, the IC should rise with s_strong, not s_weak.
   Second split (added after the first was uninformative): directions whose training-window premia have
   above-median |mean| and above-median volatility (s_lv) against the rest (s_rest). In regime C of the
   simulation the t-ratios of signal and noise directions are equal by construction, so the |t| split
   cannot separate them while the magnitude split can.
2. Decision rules that respect the shared (correlated) errors of a pooled model:
   'ceb'   coefficient-space empirical Bayes (computed in the walk-forward), and
   'sel_K' the fraction of ensemble members that put the stock in their own top K (joint, not marginal).
3. Fragility of the shortlist: the mean selection frequency of the raw top 10, against the realized
   3-month active return of that tranche.

Usage: python decision.py TAG [--select sp500]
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
from model import MonthlyDesign  # noqa: E402
from portfolio import (block_bootstrap_ci, form_tranches, newey_west_t, sharpe,  # noqa: E402
                       spearman, to_excess, tranche_portfolio)
from run_empirical import load, target_column  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
KS = [5, 10, 20, 30, 50]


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
    ycol = target_column(panel, h, meta["target"])
    design = MonthlyDesign(panel, FEATURES, ycol, meta["universe"], squares=not meta["nosq"])
    ens = np.load(os.path.join(out, "ensemble.npz"))
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    yv = pred[f"fwd_{h}m"] / (pred["vol_3m"] * np.sqrt(h / 12.0))
    pred["y"] = yv

    rows, prior_rows = [], []
    for i, ds in enumerate(ens["dates"]):
        d = pd.Timestamp(str(ds))
        X, syms = design.X[d], design.syms[d]
        betas = ens["betas"][i].astype(float)
        S = np.cov(betas, rowvar=False)
        strong = np.abs(ens["fm_t"][i]) >= 2.0
        # Directions whose premia are both large and volatile inside the training window (above-median
        # |mean| and above-median standard deviation of the Fama-MacBeth premia, non-overlapping months)
        t_i = design.dates.index(d)
        train = [j for j in range(t_i - h + 1) if design.G[j] is not None]
        Bfm = np.array([np.linalg.solve(design.G[j] + 1e-6 * np.eye(design.p), design.c[j]) for j in train[::h]])
        mu_abs, sd = np.abs(Bfm.mean(0)), Bfm.std(0, ddof=1)
        lv = (mu_abs >= np.median(mu_abs)) & (sd >= np.median(sd))
        s_lv = np.sqrt(np.einsum("ij,jk,ik->i", X[:, lv], S[np.ix_(lv, lv)], X[:, lv]))
        s_rest = np.sqrt(np.einsum("ij,jk,ik->i", X[:, ~lv], S[np.ix_(~lv, ~lv)], X[:, ~lv]))
        Xs, Xw = X[:, strong], X[:, ~strong]
        s_strong = np.sqrt(np.einsum("ij,jk,ik->i", Xs, S[np.ix_(strong, strong)], Xs)) if strong.any() else np.zeros(len(X))
        s_weak = np.sqrt(np.einsum("ij,jk,ik->i", Xw, S[np.ix_(~strong, ~strong)], Xw)) if (~strong).any() else np.zeros(len(X))
        sdk = np.sqrt(np.diag(S))
        tk = ens["beta_full"][i] / sdk
        prior_rows.append({"date": d, "rho_abst_sd": spearman(np.abs(tk), sdk),
                           "rho_absb_sd": spearman(np.abs(ens["beta_full"][i]), sdk)})
        P = X @ betas.T
        # Model-free extremeness of the characteristics: Mahalanobis leverage in the month's basis
        Xc = X - X.mean(axis=0)
        Cx = np.cov(Xc, rowvar=False) + 1e-6 * np.eye(X.shape[1])
        lev = np.einsum("ij,jk,ik->i", Xc, np.linalg.inv(Cx), Xc)
        g = pd.DataFrame({"date": d, "symbol": syms, "s_strong": s_strong, "s_weak": s_weak, "lev": lev,
                          "s_lv": s_lv, "s_rest": s_rest, "n_strong": int(strong.sum()), "n_lv": int(lv.sum()),
                          "share_lv": (s_lv ** 2) / np.maximum(s_lv ** 2 + s_rest ** 2, 1e-18)})
        gp = pred[pred["date"] == d].set_index("symbol").reindex(syms)
        in_u = gp[a.select].fillna(False).to_numpy(bool)
        Pu = P[in_u]
        for K in KS:
            freq = np.zeros(len(X))
            if in_u.sum() >= K:
                top = np.argsort(-Pu, axis=0)[:K]          # K x members, indices within the universe
                cnt = np.zeros(in_u.sum())
                np.add.at(cnt, top.ravel(), 1.0)
                freq[in_u] = cnt / P.shape[1]
            g[f"sel_{K}"] = freq
        rows.append(g)
    extra = pd.concat(rows, ignore_index=True)
    pred = pred.merge(extra, on=["date", "symbol"], how="left")
    pred[["date", "symbol", "s_strong", "s_weak", "lev", "s_lv", "s_rest", "n_strong", "n_lv"] + [f"sel_{K}" for K in KS]].to_csv(
        os.path.join(out, "decision_columns.csv.gz"), index=False)
    res = {"n_strong_mean": float(extra.groupby("date")["n_strong"].first().mean()),
           "n_lv_mean": float(extra.groupby("date")["n_lv"].first().mean()),
           "share_lv_mean": float(extra["share_lv"].mean())}
    pr = pd.DataFrame(prior_rows)
    res["prior_shape"] = {"rho_abst_sd_mean": float(pr["rho_abst_sd"].mean()),
                          "rho_abst_sd_share_neg": float((pr["rho_abst_sd"] < 0).mean()),
                          "rho_absb_sd_mean": float(pr["rho_absb_sd"].mean()), "n_windows": int(len(pr))}

    # 1. Mechanism: IC by terciles of s_strong and s_weak; interactions holding |m| fixed
    recs = []
    for d, g in pred[pred[a.select] & np.isfinite(pred["y"])].groupby("date"):
        if len(g) < 30:
            continue
        y = g["y"].to_numpy(); y = y - y.mean()
        m = g["m"].to_numpy(); mz = m / m.std()
        r = {"date": d}
        q = {}
        for name in ("s_strong", "s_weak", "s", "lev", "s_lv", "s_rest"):
            q[name] = pd.Series(g[name].to_numpy()).rank(pct=True).to_numpy()
            r[f"ic_{name}_lo"] = spearman(m[q[name] <= 1 / 3], y[q[name] <= 1 / 3])
            r[f"ic_{name}_hi"] = spearman(m[q[name] > 2 / 3], y[q[name] > 2 / 3])
        qa = pd.Series(np.abs(m)).rank(pct=True).to_numpy()
        Z = np.column_stack([np.ones(len(g)), mz, mz * (q["s_strong"] - .5), mz * (q["s_weak"] - .5),
                             mz * (qa - .5), q["s_strong"] - .5, q["s_weak"] - .5, qa - .5])
        c = np.linalg.lstsq(Z, y, rcond=None)[0]
        r.update({"int_strong": c[2], "int_weak": c[3], "int_absm": c[4]})
        r["corr_strong_weak"] = spearman(g["s_strong"].to_numpy(), g["s_weak"].to_numpy())
        r["corr_s_lev"] = spearman(g["s"].to_numpy(), g["lev"].to_numpy())
        # Is disagreement more than a proxy for extreme characteristics? s and leverage together, |m| fixed
        Z3 = np.column_stack([np.ones(len(g)), mz, mz * (q["s"] - .5), mz * (q["lev"] - .5), mz * (qa - .5),
                              q["s"] - .5, q["lev"] - .5, qa - .5])
        c3 = np.linalg.lstsq(Z3, y, rcond=None)[0]
        r.update({"int_s_joint": c3[2], "int_lev_joint": c3[3]})
        Z4 = np.column_stack([np.ones(len(g)), mz, mz * (q["s_lv"] - .5), mz * (q["s_rest"] - .5), mz * (qa - .5),
                              q["s_lv"] - .5, q["s_rest"] - .5, qa - .5])
        c4 = np.linalg.lstsq(Z4, y, rcond=None)[0]
        r.update({"int_lv": c4[2], "int_rest": c4[3], "int_lv_minus_rest": c4[2] - c4[3]})
        r["corr_lv_rest"] = spearman(g["s_lv"].to_numpy(), g["s_rest"].to_numpy())
        recs.append(r)
    mech = pd.DataFrame(recs).set_index("date")
    mech.to_csv(os.path.join(out, f"mechanism_{a.select}.csv"))
    res["mechanism"] = {c: {"mean": float(mech[c].mean()), "t": float(newey_west_t(mech[c].to_numpy(), h))}
                        for c in mech.columns}

    # 2. Decision rules: raw, per-name EB, coefficient-space EB, ensemble selection frequency
    port, turn = {}, {}
    for K in KS:
        for rule in ("raw", "eb", "ceb", f"sel_{K}"):
            tr = form_tranches(pred, rule, K, a.select)
            key = (rule.split("_")[0] if rule.startswith("sel") else rule, K)
            r_net, _, tv = tranche_portfolio(tr, mret, hold=3, cost=a.cost)
            port[key], turn[key] = r_net, tv
    start = max(s.index.min() for s in port.values()); end = min(s.index.max() for s in port.values())
    for k in port:
        port[k] = port[k][(port[k].index >= start) & (port[k].index <= end)]
    res["rules"] = {}
    for K in KS:
        for rule in ("raw", "eb", "ceb", "sel"):
            r = port[(rule, K)]
            entry = {"sharpe": sharpe(to_excess(r)), "ann_ret": float(12 * r.mean()),
                     "ann_vol": float(np.sqrt(12) * r.std(ddof=1))}
            if rule != "raw":
                ci = block_bootstrap_ci(lambda x, y: sharpe(x) - sharpe(y), [to_excess(r), to_excess(port[("raw", K)])])
                dd = r - port[("raw", K)]
                entry.update({"dsr": ci[0], "ci": [ci[1], ci[2]], "p_one_sided": ci[3], "p_two": ci[4],
                              "mean_diff_ann": float(12 * dd.mean()), "t_nw": float(newey_west_t(dd.to_numpy(), 3))})
            res["rules"][f"{rule}_{K}"] = entry
    pd.DataFrame({f"{r}_{K}": s for (r, K), s in port.items()}).to_csv(os.path.join(out, f"decision_returns_{a.select}.csv"))
    pd.DataFrame({f"{r}_{K}": s for (r, K), s in turn.items()}).to_csv(os.path.join(out, f"decision_turnover_{a.select}.csv"))
    # overlap of the selected sets with the raw ranking
    ov = {}
    for K in (10, 20):
        tr_raw = form_tranches(pred, "raw", K, a.select)
        for rule in ("ceb", f"sel_{K}"):
            tr = form_tranches(pred, rule, K, a.select)
            ov[f"{rule.split('_')[0]}_{K}"] = float(np.mean([len(set(tr[d]) & set(tr_raw[d])) / K for d in tr]))
    res["overlap_with_raw"] = ov

    # 3. Fragility of the raw top 10 and its realized 3-month active return
    idx = list(mret.index); pos = {d: i for i, d in enumerate(idx)}
    frag = []
    for d, g in pred[pred[a.select]].groupby("date"):
        i = pos[d]
        if i + 3 >= len(idx):
            continue
        top = g.nlargest(10, "m")
        F = float(top["sel_10"].mean())
        cum = (1 + mret.iloc[i + 1:i + 4]).prod() - 1
        r_top = cum.reindex(top["symbol"]).fillna(0.0).mean()
        r_all = cum.reindex(g["symbol"]).fillna(0.0).mean()
        frag.append({"date": d, "F": F, "active": float(r_top - r_all), "disp_m": float(g["m"].std())})
    frag = pd.DataFrame(frag).set_index("date")
    frag.to_csv(os.path.join(out, f"fragility_{a.select}.csv"))
    z = (frag["F"] - frag["F"].mean()) / frag["F"].std()
    beta = float(np.cov(z, frag["active"])[0, 1] / np.var(z, ddof=1))
    # Test of a zero slope: mean of z_t * (active_t - mean) with Newey-West errors (3 overlapping months)
    tb = newey_west_t((z * (frag["active"] - frag["active"].mean())).to_numpy(), 3)
    res["fragility"] = {"mean_F": float(frag["F"].mean()), "sd_F": float(frag["F"].std()),
                        "spearman_F_active": spearman(frag["F"].to_numpy(), frag["active"].to_numpy()),
                        "slope_active_per_sd_F": beta, "t_slope_nw": float(tb),
                        "spearman_F_dispersion": spearman(frag["F"].to_numpy(), frag["disp_m"].to_numpy()),
                        "n": int(len(frag))}
    json.dump(res, open(os.path.join(out, f"decision_{a.select}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
