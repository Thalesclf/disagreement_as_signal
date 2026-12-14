"""Selection rules, overlapping-tranche long-only portfolios and performance statistics."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from model import eb_shrink

FF5 = os.path.join(os.path.dirname(__file__), "..", "data_ext", "ff5_monthly.csv")


def load_ff5() -> pd.DataFrame:
    """Fama-French five factors and the one-month T-bill return, monthly, indexed by calendar month."""
    df = pd.read_csv(FF5)
    df.index = pd.PeriodIndex(df.pop("month"), freq="M")
    return df


def to_excess(r: pd.Series) -> pd.Series:
    """Monthly return series (month-end dates) minus the one-month T-bill return of the same month."""
    rf = load_ff5()["rf"]
    m = r.index.to_period("M")
    return pd.Series(r.to_numpy() - rf.reindex(m).to_numpy(), index=r.index)


def scores(g: pd.DataFrame, rule: str, z: float = 1.0, tau_mult: float = 1.0) -> np.ndarray:
    m, s = g["m"].to_numpy(), g["s"].to_numpy()
    if rule == "raw":
        return m
    if rule == "single":
        return g["single"].to_numpy()
    if rule == "ceb":
        return g["ceb"].to_numpy()
    if rule.startswith("sel_"):
        # ensemble selection frequency for this K, ties broken by the ensemble mean
        return g[rule].to_numpy() + 1e-9 * pd.Series(g["m"].to_numpy()).rank(pct=True).to_numpy()
    if rule == "eb":
        return eb_shrink(m, s, tau_mult=tau_mult)[0]
    if rule == "tstat":
        return m / s
    if rule == "lcb":
        return m - z * s
    if rule == "voladj":
        return m / g["vol_3m"].to_numpy()
    if rule == "eb_voladj":
        return eb_shrink(m, s, tau_mult=tau_mult)[0] / g["vol_3m"].to_numpy()
    if rule in g.columns:                      # any precomputed score column (e.g. the oracle rankings)
        return g[rule].to_numpy()
    raise ValueError(rule)


def form_tranches(pred: pd.DataFrame, rule: str, K: int, universe: str, **kw) -> dict:
    """Top-K symbols by rule at each formation date, chosen within the universe of that date."""
    out = {}
    for d, g in pred.groupby("date"):
        g = g[g[universe]]
        if len(g) < K:
            continue
        sc = scores(g, rule, **kw)
        top = np.argsort(-sc, kind="stable")[:K]
        out[d] = list(g["symbol"].to_numpy()[top])
    return out


def tranche_portfolio(tranches: dict, monthly_ret: pd.DataFrame, hold: int = 3, cost: float = 0.0):
    """Monthly returns of the average of the last `hold` equal-weight tranches (Jegadeesh-Titman).

    The return of month-end t -> next month-end uses tranches formed at t, t-1, ..., t-hold+1.
    Turnover is measured against the weights after the previous month's price moves (drifted weights),
    so trades that restore the target weights are counted. A position whose return is missing is already
    in cash (the filled return series ends a delisted stock at its last traded price).
    Returns (net return series, gross series, one-way turnover series)."""
    me = monthly_ret.index
    pos = {d: i for i, d in enumerate(me)}
    form_dates = sorted(tranches)
    rets, gross, turns, prev_w = {}, {}, {}, None
    for k, t in enumerate(form_dates):
        if k < hold - 1:
            continue
        i = pos[t]
        if i + 1 >= len(me):
            break
        active = form_dates[k - hold + 1:k + 1]
        w = {}
        for td in active:
            for s in tranches[td]:
                w[s] = w.get(s, 0.0) + 1.0 / (hold * len(tranches[td]))
        r_next = monthly_ret.iloc[i + 1]
        # monthly_ret is the filled series: a missing value means the position is already in cash
        rs = {s: (0.0 if not np.isfinite(r_next.get(s, np.nan)) else float(r_next[s])) for s in w}
        r = sum(wt * rs[s] for s, wt in w.items())
        if prev_w is None:
            turn = 1.0
        else:
            keys = set(w) | set(prev_w)
            turn = 0.5 * sum(abs(w.get(s, 0.0) - prev_w.get(s, 0.0)) for s in keys)
        prev_w = {s: wt * (1.0 + rs[s]) / (1.0 + r) for s, wt in w.items()}   # weights after drift
        d_next = me[i + 1]
        gross[d_next] = r
        rets[d_next] = r - cost * 2.0 * turn
        turns[d_next] = turn
    return pd.Series(rets), pd.Series(gross), pd.Series(turns)


def benchmark(pred: pd.DataFrame, monthly_ret: pd.DataFrame, universe: str) -> pd.Series:
    me = monthly_ret.index
    pos = {d: i for i, d in enumerate(me)}
    out = {}
    for d, g in pred.groupby("date"):
        g = g[g[universe]]
        i = pos[d]
        if i + 1 < len(me):
            r = monthly_ret.iloc[i + 1].reindex(g["symbol"]).fillna(0.0)
            out[me[i + 1]] = r.mean()
    return pd.Series(out)


# ---------------------------------------------------------------- statistics
def newey_west_t(x: np.ndarray, lags: int = 3) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for l in range(1, lags + 1):
        v += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(v / n)


def sharpe(r: pd.Series) -> float:
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def max_drawdown(r: pd.Series) -> float:
    w = (1 + r).cumprod()
    return float((w / w.cummax() - 1).min())


def block_bootstrap_ci(stat, series: list[pd.Series], B: int = 5000, L: int = 6, seed: int = 11,
                       alpha: float = 0.05):
    """Circular block bootstrap of stat(*aligned series).

    Returns (point, lower, upper, share of draws <= 0, two-sided p-value of the null-centred test
    P[|stat* - point| >= |point|])."""
    df = pd.concat(series, axis=1).dropna()
    X = df.to_numpy()
    n = len(X)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / L))
    vals = np.empty(B)
    for b in range(B):
        st = rng.integers(0, n, size=nb)
        idx = ((st[:, None] + np.arange(L)[None]) % n).ravel()[:n]
        cols = [pd.Series(X[idx, j]) for j in range(X.shape[1])]
        vals[b] = stat(*cols)
    point = stat(*[df.iloc[:, j] for j in range(X.shape[1])])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    p_two = float(np.mean(np.abs(vals - point) >= abs(point)))
    return point, lo, hi, float(np.mean(vals <= 0)), p_two


def perf_table(series: dict, bench: pd.Series) -> pd.DataFrame:
    """Sharpe ratios use returns in excess of the one-month T-bill; active return and IR are against bench."""
    rows = []
    for name, r in series.items():
        b = bench.reindex(r.index)
        a = r - b
        rows.append({"rule": name, "ann_ret": 12 * r.mean(), "ann_vol": np.sqrt(12) * r.std(ddof=1),
                     "sharpe": sharpe(to_excess(r)), "ret_vol": sharpe(r), "active": 12 * a.mean(),
                     "te": np.sqrt(12) * a.std(ddof=1), "ir": sharpe(a), "t_active": newey_west_t(a.to_numpy()),
                     "maxdd": max_drawdown(r)})
    return pd.DataFrame(rows).set_index("rule")


def spearman(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])
