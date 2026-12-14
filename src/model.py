"""Ensemble alpha model, disagreement and disagreement-aware (empirical-Bayes) selection.

Model. Each month the characteristics are ranked cross-sectionally to (-1/2, 1/2); the basis is
the linear ranks and their centred squares, scaled to unit variance. A ridge regression maps the
basis to cross-sectionally demeaned, winsorized forward returns, pooled over the training months.

Ensemble. B members are fitted on moving-block bootstrap resamples of the training *months*
(blocks of L months), which keeps the cross-sectional dependence within a month and the serial
dependence of the coefficients across months. Because each month enters through its Gram matrix
X_m'X_m and moment X_m'y_m, a member costs one p x p solve.

For stock i at month t: m_it = mean_b f_b(x_it) (ensemble forecast), s_it = sd_b f_b(x_it)
(disagreement). Empirical-Bayes posterior mean with prior alpha ~ (0, tau^2) and error variance
s^2: m * tau^2 / (tau^2 + s^2), tau^2 = max(Var_cs(m) - mean(s^2), floor * Var_cs(m)).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

LIN_SCALE = np.sqrt(12.0)    # 1/sd of U(-1/2, 1/2)
SQ_SCALE = np.sqrt(180.0)    # 1/sd of u^2 - 1/12 for u ~ U(-1/2, 1/2)


def cs_rank(v: np.ndarray) -> np.ndarray:
    """Cross-sectional rank to (-1/2, 1/2); missing values map to 0 (the median)."""
    out = np.zeros_like(v, dtype=float)
    ok = np.isfinite(v)
    n = ok.sum()
    if n > 1:
        out[ok] = (rankdata(v[ok]) - 0.5) / n - 0.5
    return out


def basis(ranks: np.ndarray, squares: bool = True) -> np.ndarray:
    lin = ranks * LIN_SCALE
    if not squares:
        return lin
    return np.hstack([lin, (ranks ** 2 - 1.0 / 12.0) * SQ_SCALE])


def winsor_demean(y: np.ndarray, q: float = 0.01) -> np.ndarray:
    lo, hi = np.nanquantile(y, [q, 1 - q])
    z = np.clip(y, lo, hi)
    return z - np.nanmean(z)


class MonthlyDesign:
    """Per-month design matrices and sufficient statistics for pooled ridge fits."""

    def __init__(self, panel: pd.DataFrame, features: list[str], target: str, universe: str,
                 squares: bool = True):
        self.dates = sorted(panel["date"].unique())
        self.X, self.y, self.syms, self.raw = {}, {}, {}, {}
        G, c, n = [], [], []
        for d in self.dates:
            g = panel[(panel["date"] == d) & panel[universe]]
            R = np.column_stack([cs_rank(g[f].to_numpy(float)) for f in features])
            X = basis(R, squares)
            y = g[target].to_numpy(float)
            self.X[d], self.syms[d], self.raw[d] = X, g["symbol"].to_numpy(), g
            ok = np.isfinite(y)
            if ok.sum() > 30:
                yt = winsor_demean(y[ok])
                Xo = X[ok]
                self.y[d] = (ok, yt)
                G.append(Xo.T @ Xo); c.append(Xo.T @ yt); n.append(ok.sum())
            else:
                G.append(None); c.append(None); n.append(0)
        self.G, self.c, self.n = G, c, np.array(n, dtype=float)
        self.p = next(x for x in G if x is not None).shape[0]

    def stats(self, idx: np.ndarray):
        G = np.stack([self.G[i] for i in idx])
        c = np.stack([self.c[i] for i in idx])
        return G, c, self.n[idx]


def ridge_from_weights(G, c, n, w, lam):
    """beta = (sum_m w_m G_m + lam * sum_m w_m n_m I)^-1 sum_m w_m c_m, for each row of w."""
    p = G.shape[1]
    A = np.einsum("bm,mij->bij", w, G) + (lam * (w @ n))[:, None, None] * np.eye(p)[None]
    rhs = np.einsum("bm,mi->bi", w, c)
    return np.linalg.solve(A, rhs[..., None])[..., 0]


def block_bootstrap_weights(M: int, B: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Multiplicity of each of M months in B moving-block bootstrap resamples (block length L)."""
    L = min(L, M)
    nb = int(np.ceil(M / L))
    w = np.zeros((B, M))
    for b in range(B):
        starts = rng.integers(0, M - L + 1, size=nb)
        idx = (starts[:, None] + np.arange(L)[None]).ravel()[:M]
        np.add.at(w[b], idx, 1.0)
    return w


def choose_lambda(design: MonthlyDesign, train_idx: np.ndarray, gap: int, grid: np.ndarray,
                  folds: int = 5) -> float:
    """Blocked K-fold CV inside the training window (purged by `gap` months): mean monthly rank IC."""
    M = len(train_idx)
    edges = np.linspace(0, M, folds + 1).astype(int)
    G, c, n = design.stats(train_idx)
    score = np.zeros(len(grid))
    for k in range(folds):
        val = np.arange(edges[k], edges[k + 1])
        trn = np.array([j for j in range(M) if j < edges[k] - gap or j >= edges[k + 1] + gap])
        if len(trn) < 24:
            continue
        w = np.zeros((len(grid), M)); w[:, trn] = 1.0
        betas = np.stack([ridge_from_weights(G, c, n, w[j:j + 1], lam)[0] for j, lam in enumerate(grid)])
        for j in val:
            d = design.dates[train_idx[j]]
            ok, yt = design.y[d]
            pred = design.X[d][ok] @ betas.T
            ry = rankdata(yt)
            for g in range(len(grid)):
                score[g] += np.corrcoef(rankdata(pred[:, g]), ry)[0, 1]
    return float(grid[int(np.argmax(score))])


def eb_shrink(m: np.ndarray, s: np.ndarray, floor: float = 0.05, tau_mult: float = 1.0):
    v = np.var(m)
    tau2 = max(v - np.mean(s ** 2), floor * v) * tau_mult
    return m * tau2 / (tau2 + s ** 2), tau2


def training_fm_t(design: MonthlyDesign, train: np.ndarray, horizon: int) -> np.ndarray:
    """Fama-MacBeth t-statistics of the basis premia inside the training window, on non-overlapping months."""
    idx = train[::max(horizon, 1)]
    B = np.array([np.linalg.solve(design.G[j] + 1e-6 * np.eye(design.p), design.c[j]) for j in idx])
    return B.mean(0) / (B.std(0, ddof=1) + 1e-12) * np.sqrt(len(B))


def coefficient_eb(betas: np.ndarray, floor: float = 0.05):
    """Coefficient-space empirical Bayes: prior beta ~ N(0, w^2 I), bootstrap error covariance S.

    Posterior mean w^2 (w^2 I + S)^-1 beta_bar, with w^2 = max(mean(beta_bar^2) - mean(diag S), floor *
    mean(beta_bar^2)). Directions that the bootstrap estimates poorly are shrunk more."""
    bbar = betas.mean(axis=0)
    S = np.cov(betas, rowvar=False)
    v = float(np.mean(bbar ** 2))
    w2 = max(v - float(np.mean(np.diag(S))), floor * v)
    return np.linalg.solve(w2 * np.eye(len(bbar)) + S, w2 * bbar), w2


def walk_forward(design: MonthlyDesign, horizon: int, min_train: int = 60, B: int = 64, L: int = 12,
                 window: int | None = None, lam_grid=None, seed: int = 7, last_date=None,
                 fixed_lambda: float | None = None, keep_betas: bool = False):
    """Out-of-sample forecasts. For month t the training months are those with labels realized by t.

    With keep_betas=True also returns, per forecast month, the bootstrap coefficients (B x p), the full-sample
    fit, the chosen penalty and the Fama-MacBeth t-statistics of the premia inside the training window."""
    if lam_grid is None:
        lam_grid = np.logspace(-3, 1, 9)
    rng = np.random.default_rng(seed)
    dates = design.dates
    out = []
    extras = {"dates": [], "betas": [], "beta_full": [], "fm_t": [], "lam": []}
    for t_i, t in enumerate(dates):
        if last_date is not None and t > last_date:
            break
        train = np.array([j for j in range(t_i - horizon + 1) if design.G[j] is not None])
        if window is not None:
            train = train[-window:]
        if len(train) < min_train:
            continue
        lam = fixed_lambda if fixed_lambda is not None else choose_lambda(design, train, horizon, lam_grid)
        G, c, n = design.stats(train)
        w_full = np.ones((1, len(train)))
        beta_full = ridge_from_weights(G, c, n, w_full, lam)[0]
        W = block_bootstrap_weights(len(train), B, L, rng)
        betas = ridge_from_weights(G, c, n, W, lam)
        X = design.X[t]
        P = X @ betas.T                     # stocks x members
        m, s = P.mean(axis=1), P.std(axis=1, ddof=1)
        single = X @ beta_full
        eb, tau2 = eb_shrink(m, s)
        bceb, _ = coefficient_eb(betas)
        g = design.raw[t]
        res = pd.DataFrame({"date": t, "symbol": design.syms[t], "m": m, "s": s, "single": single,
                            "eb": eb, "ceb": X @ bceb, "tau2": tau2, "lam": lam})
        res["sign_stab"] = [np.mean(np.sign(betas) == np.sign(beta_full), axis=0)] * len(res)
        res["beta_full"] = [beta_full] * len(res)
        for col in g.columns:
            if col.startswith("fwd_") or col in ("vol_3m", "sp500", "nasdaq100", "dvol_3m", "beta_12m"):
                res[col] = g[col].to_numpy()
        out.append(res)
        if keep_betas:
            extras["dates"].append(t); extras["betas"].append(betas); extras["beta_full"].append(beta_full)
            extras["fm_t"].append(training_fm_t(design, train, horizon)); extras["lam"].append(lam)
    pred = pd.concat(out, ignore_index=True)
    if not keep_betas:
        return pred
    for k in ("betas", "beta_full", "fm_t", "lam"):
        extras[k] = np.array(extras[k])
    return pred, extras
