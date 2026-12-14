"""Controlled experiment with known alphas: when does disagreement-aware shrinkage help?

Regime A  name-specific errors: each stock's alpha is estimated from its own return history (as for a
          per-name time-series signal or a per-document text score). Errors are independent across
          names; the exchangeable empirical-Bayes prior is correct.
Regime B  pooled model, volatile premia carry no signal: three characteristics have stable positive
          premia, three have zero-mean premia that vary strongly over time.
Regime C  pooled model, volatile premia carry the signal: the three characteristics with the largest
          mean premia also have the most variable premia; the other three are weak and stable.

B and C run the exact estimator of the empirical study (ranked characteristics, pooled ridge with
blocked-CV penalty, 64-member moving-block bootstrap ensemble) on simulated panels. Outputs per regime:
the rank correlation between disagreement and absolute forecast error, IC by disagreement tercile, and
the true alpha captured by the top-K names under the raw and the shrunk ranking.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(__file__))
from model import MonthlyDesign, basis, cs_rank, eb_shrink, walk_forward  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
KS = (10, 20, 50)


def sp(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def topk_metrics(m, s, alpha, y=None, ceb=None):
    eb, _ = eb_shrink(m, s)
    oracle = np.sort(alpha)[::-1]
    out = {"rho_s_abserr": sp(s, np.abs(m - alpha))}
    q = rankdata(s) / len(s)
    for name, sel in [("lo", q <= 1 / 3), ("hi", q > 2 / 3)]:
        out[f"ic_true_{name}"] = sp(m[sel], alpha[sel])
        if y is not None:
            out[f"ic_real_{name}"] = sp(m[sel], y[sel])
    for K in KS:
        r = np.argsort(-m)[:K]
        e = np.argsort(-eb)[:K]
        best = oracle[:K].mean()
        out[f"cap_raw_{K}"] = alpha[r].mean() / best
        out[f"cap_eb_{K}"] = alpha[e].mean() / best
        out[f"surp_raw_{K}"] = (m[r] - alpha[r]).mean() / alpha.std()
        out[f"surp_eb_{K}"] = (eb[e] - alpha[e]).mean() / alpha.std()
        # selection effect alone: EB-selected names judged by their unshrunk forecasts
        out[f"surp_ebsel_raw_{K}"] = (m[e] - alpha[e]).mean() / alpha.std()
        if ceb is not None:
            c = np.argsort(-ceb)[:K]
            out[f"cap_ceb_{K}"] = alpha[c].mean() / best
    return out


def regime_a(rep: int, N: int = 400, months: int = 120, B: int = 64) -> list[dict]:
    """Per-name estimation: alpha_i ~ N(0, tau^2); r_it = alpha_i + sigma_i z_it over n_i months."""
    rng = np.random.default_rng(1000 + rep)
    res = []
    for _ in range(20):                      # 20 independent cross-sections per replication
        tau = 0.004
        alpha = rng.normal(0, tau, N)
        sigma = 0.08 * np.exp(rng.normal(0, 0.5, N))            # monthly residual vol, heterogeneous
        n = rng.integers(24, months + 1, N)                      # history length per name
        m, s = np.empty(N), np.empty(N)
        for i in range(N):
            r = alpha[i] + sigma[i] * rng.standard_t(5, n[i]) / np.sqrt(5 / 3)
            idx = rng.integers(0, n[i], (B, n[i]))
            boot = r[idx].mean(axis=1)
            m[i], s[i] = boot.mean(), boot.std(ddof=1)
        res.append(topk_metrics(m, s, alpha))
    return res


def pooled_panel(rep: int, mu: np.ndarray, sig: np.ndarray, N: int = 300, T: int = 180):
    """Simulated panel with persistent heavy-tailed characteristics and time-varying premia."""
    rng = np.random.default_rng(2000 + rep)
    p = len(mu)
    z = rng.standard_t(4, (N, p))
    rows, alphas = [], []
    for t in range(T):
        z = 0.95 * z + np.sqrt(1 - 0.95 ** 2) * rng.standard_t(4, (N, p))
        R = np.column_stack([cs_rank(z[:, k]) for k in range(p)])
        X = basis(R, squares=False)
        beta_t = mu + sig * rng.standard_normal(p)
        alpha = X @ mu
        y = X @ beta_t + rng.standard_normal(N)
        df = pd.DataFrame(z, columns=[f"c{k}" for k in range(p)])
        df["symbol"] = np.arange(N)
        df["date"] = pd.Timestamp("2000-01-31") + pd.offsets.MonthEnd(t)
        df["fwd_1m"] = y
        df["alpha"] = alpha
        df["all"] = True
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def regime_pooled(rep: int, mu, sig) -> list[dict]:
    panel = pooled_panel(rep, np.asarray(mu, float), np.asarray(sig, float))
    feats = [c for c in panel.columns if c.startswith("c")]
    design = MonthlyDesign(panel, feats, "fwd_1m", "all", squares=False)
    pred = walk_forward(design, horizon=1, B=64, L=12, min_train=60, seed=rep)
    truth = panel[["date", "symbol", "alpha"]]
    pred = pred.merge(truth, on=["date", "symbol"])
    res = []
    for _, g in pred.groupby("date"):
        g = g[np.isfinite(g["fwd_1m"])]
        res.append(topk_metrics(g["m"].to_numpy(), g["s"].to_numpy(), g["alpha"].to_numpy(),
                                g["fwd_1m"].to_numpy(), g["ceb"].to_numpy()))
    return res


REGIMES = {
    "B_noise_directions": ([0.04, 0.04, 0.04, 0.0, 0.0, 0.0], [0.03, 0.03, 0.03, 0.15, 0.15, 0.15]),
    "C_signal_directions": ([0.05, 0.05, 0.05, 0.01, 0.01, 0.01], [0.15, 0.15, 0.15, 0.03, 0.03, 0.03]),
}


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return {c: {"mean": float(df[c].mean()), "se": float(df[c].std(ddof=1) / np.sqrt(len(df))), "n": int(len(df))}
            for c in df}


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    out = {}
    rows = [r for rep in range(reps) for r in regime_a(rep)]
    out["A_name_specific"] = summarize(rows)
    print("A done", flush=True)
    for name, (mu, sig) in REGIMES.items():
        per_rep = []
        for rep in range(reps):
            rr = regime_pooled(rep, mu, sig)
            avg = pd.DataFrame(rr).mean().to_dict()                # one average per replication
            for K in KS:
                avg[f"d_ceb_raw_{K}"] = avg[f"cap_ceb_{K}"] - avg[f"cap_raw_{K}"]
                avg[f"d_eb_raw_{K}"] = avg[f"cap_eb_{K}"] - avg[f"cap_raw_{K}"]
            per_rep.append(avg)
            print(name, rep, flush=True)
        out[name] = summarize(per_rep)
    os.makedirs(os.path.join(ROOT, "results", "simulation"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "simulation", "summary.json"), "w"), indent=1)
    for k, v in out.items():
        print("=====", k)
        print("  ".join(f"{c}={v[c]['mean']:.3f}±{v[c]['se']:.3f}" for c in v))


if __name__ == "__main__":
    main()
