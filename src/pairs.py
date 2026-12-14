"""Decision-level uncertainty: does the uncertainty of a pairwise comparison predict ranking inversions?

A concentrated portfolio is a set of pairwise decisions: hold i rather than j. In the pooled linear model
the estimation error of the comparison is (x_i - x_j)' e, whose bootstrap variance is the contrast variance

    v_ij = (x_i - x_j)' S (x_i - x_j) = C_ii + C_jj - 2 C_ij,      C = X S X',

with S the bootstrap covariance of the coefficients. Two names with large disagreement (C_ii, C_jj large)
can still be compared reliably if their errors are shared (C_ij large). For every month and every pair of
S&P 500 members we record the forecast gap g = |m_i - m_j|, the contrast variance v, the sum of the two
names' own variances w = C_ii + C_jj, their error correlation rho = C_ij / sqrt(C_ii C_jj), and whether the
realized order of the volatility-scaled 3-month returns agrees with the forecast order (concordance).

Tests, as monthly cross-sectional regressions averaged over months (Newey-West t, 3 lags):
  (1) conc ~ q(g) + q(v) + q(g) q(v)                      does contrast uncertainty change how informative
                                                          a forecast gap is?
  (2) conc ~ q(g) + q(w) + q(rho) + q(g) q(w) + q(g) q(rho)  name-level uncertainty and shared errors apart
with q() the within-month percentile rank minus 1/2. The same regressions are run on the boundary pairs of
the ten-stock decision (a raw top-10 name against a name ranked 11 to 50). Also reported: the share of the
variance of a pairwise outcome that is epistemic, mean v / (mean v + mean (y_i - y_j)^2), and the expected
share of boundary decisions inverted by estimation error alone, mean Phi(-g / sqrt(v)).

Usage: python pairs.py TAG [--select sp500]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

sys.path.insert(0, os.path.dirname(__file__))
from build_panel import FEATURES  # noqa: E402
from model import MonthlyDesign  # noqa: E402
from portfolio import newey_west_t  # noqa: E402
from run_empirical import load, target_column  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def q(x):
    return rankdata(x) / len(x) - 0.5


def ols(y, *cols):
    Z = np.column_stack([np.ones(len(y))] + list(cols))
    return np.linalg.lstsq(Z, y, rcond=None)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--select", default="sp500")
    a = ap.parse_args()
    out = os.path.join(ROOT, "results", a.tag)
    meta = json.load(open(os.path.join(out, "meta.json")))
    h = meta["horizon"]
    panel, _ = load()
    design = MonthlyDesign(panel, FEATURES, target_column(panel, h, meta["target"]), meta["universe"],
                           squares=not meta["nosq"])
    ens = np.load(os.path.join(out, "ensemble.npz"))
    pred = pd.read_csv(os.path.join(out, "predictions.csv.gz"), parse_dates=["date"])
    pred["y"] = pred[f"fwd_{h}m"] / (pred["vol_3m"] * np.sqrt(h / 12.0))
    rows = []
    for i, ds in enumerate(ens["dates"]):
        d = pd.Timestamp(str(ds))
        X, syms = design.X[d], design.syms[d]
        gp = pred[pred["date"] == d].set_index("symbol").reindex(syms)
        ok = gp[a.select].fillna(False).to_numpy(bool) & np.isfinite(gp["y"].to_numpy())
        if ok.sum() < 30:
            continue
        Xu, m, y = X[ok], gp["m"].to_numpy()[ok], gp["y"].to_numpy()[ok]
        y = y - y.mean()
        S = np.cov(ens["betas"][i].astype(float), rowvar=False)
        C = Xu @ S @ Xu.T
        s2 = np.diag(C)
        n = len(m)
        # What disagreement measures: exposure to the time variation of premia. Psi = covariance of the
        # monthly cross-sectional premia inside the training window (non-overlapping months).
        t_i = design.dates.index(d)
        train = [j for j in range(t_i - h + 1) if design.G[j] is not None][::h]
        Bfm = np.array([np.linalg.solve(design.G[j] + 1e-6 * np.eye(design.p), design.c[j]) for j in train])
        Psi = np.cov(Bfm, rowvar=False)
        e2 = np.einsum("ij,jk,ik->i", Xu, Psi, Xu)
        r_exp = {"rho_s2_premexp": float(np.corrcoef(rankdata(s2), rankdata(e2))[0, 1]),
                 "s2_over_premexp": float(np.median(s2 / e2)), "n_train_nonoverlap": len(train)}
        # share of the realized cross-section explained by the period's own premia, by disagreement tercile
        if design.G[t_i] is not None:
            b_per = np.linalg.solve(design.G[t_i] + 1e-3 * design.n[t_i] * np.eye(design.p), design.c[t_i])
            f = Xu @ b_per
            qs = rankdata(s2) / n
            for nm, sel in (("lo", qs <= 1 / 3), ("hi", qs > 2 / 3)):
                yy, ff = y[sel] - y[sel].mean(), f[sel] - f[sel].mean()
                r_exp[f"factor_r2_{nm}"] = float(1 - np.sum((yy - ff) ** 2) / np.sum(yy ** 2))
        I, J = np.triu_indices(n, 1)
        dm, dy = m[I] - m[J], y[I] - y[J]
        g = np.abs(dm)
        v = s2[I] + s2[J] - 2 * C[I, J]
        w = s2[I] + s2[J]
        rho = C[I, J] / np.sqrt(s2[I] * s2[J])
        conc = (dm * dy > 0).astype(float)
        r = {"date": d, "n_pairs": len(g), "conc": conc.mean(), "rho_mean": rho.mean(), **r_exp,
             "epi_share": v.mean() / (v.mean() + np.mean(dy ** 2)),
             "v_over_w": np.mean(v / w)}
        b1 = ols(conc, q(g), q(v), q(g) * q(v))
        r.update({"all_g": b1[1], "all_v": b1[2], "all_gv": b1[3]})
        b2 = ols(conc, q(g), q(w), q(rho), q(g) * q(w), q(g) * q(rho))
        r.update({"all2_g": b2[1], "all2_w": b2[2], "all2_rho": b2[3], "all2_gw": b2[4], "all2_grho": b2[5]})
        # concordance in the top and bottom decile of the gap, split at the median contrast variance
        dec = np.floor(q(g) * 10 + 5).clip(0, 9)
        diffs = []
        for k in range(10):
            sel = dec == k
            med = np.median(v[sel])
            c_lo, c_hi = conc[sel & (v <= med)].mean(), conc[sel & (v > med)].mean()
            r[f"conc_d{k}_lowv"], r[f"conc_d{k}_highv"] = c_lo, c_hi
            diffs.append(c_lo - c_hi)
        r["conc_lowv_minus_highv"] = float(np.mean(diffs))
        r["conc_top_gap_decile"] = conc[dec == 9].mean()
        r["conc_bottom_gap_decile"] = conc[dec == 0].mean()
        # boundary pairs of the ten-stock decision: a raw top-10 name against a name ranked 11 to 50
        order = np.argsort(-m)
        top, cont = order[:10], order[10:50]
        bi, bj = np.repeat(top, len(cont)), np.tile(cont, len(top))
        bdm, bdy = m[bi] - m[bj], y[bi] - y[bj]
        bv = s2[bi] + s2[bj] - 2 * C[bi, bj]
        bconc = (bdy > 0).astype(float)                  # bdm > 0 by construction
        r["bnd_conc"] = bconc.mean()
        r["bnd_epi_inversion"] = float(np.mean(norm.cdf(-bdm / np.sqrt(bv))))
        r["bnd_epi_share"] = bv.mean() / (bv.mean() + np.mean(bdy ** 2))
        bb = ols(bconc, q(bdm), q(bv), q(bdm) * q(bv))
        r.update({"bnd_g": bb[1], "bnd_v": bb[2], "bnd_gv": bb[3]})
        medb = np.median(bv)
        r["bnd_conc_lowv_minus_highv"] = bconc[bv <= medb].mean() - bconc[bv > medb].mean()
        rows.append(r)
    df = pd.DataFrame(rows).set_index("date")
    df.to_csv(os.path.join(out, f"pairs_{a.select}.csv"))
    res = {c: {"mean": float(df[c].mean()), "t": float(newey_west_t(df[c].to_numpy(float), h)),
               "t_lag12": float(newey_west_t(df[c].to_numpy(float), 12))}
           for c in df.columns if c not in ("n_pairs", "n_train_nonoverlap")}
    res["n_months"] = int(len(df)); res["pairs_per_month"] = float(df["n_pairs"].mean())
    json.dump(res, open(os.path.join(out, f"pairs_{a.select}.json"), "w"), indent=1)
    for c, v in res.items():
        if isinstance(v, dict):
            print(f"{c:28s} {v['mean']: .5f}  t={v['t']: .2f}  t12={v['t_lag12']: .2f}")
    print("months", res["n_months"], "pairs/month", round(res["pairs_per_month"]))


if __name__ == "__main__":
    main()
