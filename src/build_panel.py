"""Build the monthly panel: point-in-time universe, price/volume characteristics and forward returns.

All characteristics at month end t use only data up to and including t. Forward returns are
total returns (prices are dividend-adjusted) from the close of month end t to later month ends.
Output (CSV, readable by any pandas version): data_proc/panel.csv.gz (long format),
data_proc/monthly_returns.csv.gz and data_proc/monthly_returns_filled.csv.gz (dates x symbols; the
filled version uses the last traded price in the month a stock's data end).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import calendar, load_panel, member_mask, membership  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "data_proc")
FEATURES = ["mom_12_1", "mom_6_1", "rev_1m", "hi52", "vol_3m", "beta_12m", "max_1m",
            "skew_3m", "ac1_3m", "dvol_3m", "dvol_trend", "season"]


def month_ends(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().values)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    cal = calendar()
    syms = sorted(set(membership("sp500").symbol) | set(membership("nasdaq100").symbol))
    pan = load_panel(syms, fields=("close", "volume", "high"))
    close, volume, high = pan["close"], pan["volume"], pan["high"]
    syms = list(close.columns)
    print(f"symbols with data: {len(syms)}")

    # Cleaning. lr = daily log return of the adjusted close.
    #  (a) one-day spikes: |lr_t| > log 1.5 reversed the next day to within 25% -> both days set to 0;
    #  (b) impossible moves for index members: lr > log 3 (+200%) or lr < log 0.1 (-90%) -> set to 0;
    #  (c) symbols with 3 or more such errors have a broken adjustment history and are dropped.
    lr = np.log(close).diff()
    nxt = lr.shift(-1)
    spike = (lr.abs() > np.log(1.5)) & (np.sign(nxt) == -np.sign(lr)) & ((lr + nxt).abs() < 0.25 * lr.abs())
    spike_pair = spike | spike.shift(1, fill_value=False)
    extreme = (lr > np.log(3.0)) | (lr < np.log(0.1))
    err = spike_pair | extreme
    n_err = err.sum()
    broken = list(n_err[n_err >= 3].index)
    print(f"daily data errors: {int(err.sum().sum())} in {int((n_err > 0).sum())} symbols; dropped as broken: {broken}")
    keep = [c for c in close.columns if c not in broken]
    lr = lr[keep].mask(err[keep], 0.0)
    close, volume, high = close[keep], volume[keep], high[keep]
    syms = keep
    first = close.apply(lambda c: c.first_valid_index())
    # Cleaned total-return index (starts at 1 on each symbol's first valid day; NaN where no price).
    tri = np.exp(lr.fillna(0.0).cumsum()).where(close.notna())
    for s0, d0 in first.items():
        tri.loc[:d0, s0] = np.where(tri.loc[:d0, s0].index == d0, 1.0, np.nan)
    ret = tri.pct_change(fill_method=None)
    dollar_vol = close * volume
    close = tri  # every price-based quantity below uses the cleaned index

    me = month_ends(cal)
    me = me[me <= cal[-1]]
    sp_mask = member_mask("sp500", me, syms)
    nq_mask = member_mask("nasdaq100", me, syms)

    # Equal-weighted market return over the current S&P 500 members with data (for beta).
    sp_daily = member_mask("sp500", cal, syms)
    mkt = ret.where(sp_daily).mean(axis=1)

    logp = np.log(close)
    pos = {d: i for i, d in enumerate(cal)}
    rows = []
    for t_idx, t in enumerate(me):
        if t_idx < 12:
            continue
        i = pos[t]
        # month-end indices for 1, 6, 12 months back
        t1, t6, t12 = pos[me[t_idx - 1]], pos[me[t_idx - 6]], pos[me[t_idx - 12]]
        lp = logp.iloc
        f = pd.DataFrame(index=syms)
        f["mom_12_1"] = lp[t1] - lp[t12]
        f["mom_6_1"] = lp[t1] - lp[t6]
        f["rev_1m"] = lp[i] - lp[t1]
        win252 = close.iloc[max(0, i - 251):i + 1]
        f["hi52"] = close.iloc[i] / win252.max()
        r63 = ret.iloc[max(0, i - 62):i + 1]
        n63 = r63.notna().sum()
        f["vol_3m"] = r63.std() * np.sqrt(252)
        f["skew_3m"] = r63.skew()
        f["ac1_3m"] = r63.apply(lambda c: c.autocorr(1) if c.notna().sum() > 40 else np.nan)
        r252 = ret.iloc[max(0, i - 251):i + 1]
        m252 = mkt.iloc[max(0, i - 251):i + 1]
        mc = m252 - m252.mean()
        f["beta_12m"] = (r252.sub(r252.mean()).mul(mc, axis=0)).mean() / (mc ** 2).mean()
        f["max_1m"] = ret.iloc[t1 + 1:i + 1].max()
        dv63 = dollar_vol.iloc[max(0, i - 62):i + 1].mean()
        dv252 = dollar_vol.iloc[max(0, i - 251):i + 1].mean()
        f["dvol_3m"] = np.log(dv63)
        f["dvol_trend"] = np.log(dv63 / dv252)
        # Seasonality: mean return in the same calendar month of past years (up to 5 years).
        same = []
        for k in range(1, 6):
            j = t_idx + 1 - 12 * k  # the month that starts after me[t_idx] in year -k
            if j - 1 >= 0 and j < len(me):
                same.append(lp[pos[me[j]]] - lp[pos[me[j - 1]]])
        f["season"] = pd.concat(same, axis=1).mean(axis=1) if same else np.nan
        # Data requirements: full 12-month price history and 60 of the last 63 daily returns.
        ok = logp.iloc[t12].notna() & logp.iloc[i].notna() & (n63 >= 60) & (win252.notna().sum() >= 240)
        f = f[ok]
        f["date"] = t
        f["sp500"] = sp_mask.loc[t, f.index].values
        f["nasdaq100"] = nq_mask.loc[t, f.index].values
        rows.append(f.reset_index(names="symbol"))
    panel = pd.concat(rows, ignore_index=True)

    # Forward total returns over 1 and 3 months (month end t -> t+h).
    px_me = close.loc[me]
    for h in (1, 3, 6, 12):
        fwd = px_me.shift(-h) / px_me - 1.0
        fwd = fwd.stack(future_stack=True).rename(f"fwd_{h}m")
        fwd.index.names = ["date", "symbol"]
        panel = panel.merge(fwd.reset_index(), on=["date", "symbol"], how="left")
    monthly_ret = (px_me / px_me.shift(1) - 1.0)
    # Month in which a stock's data end (acquisition or delisting): without delisting returns, the
    # standard convention is the return to the last traded price in that month; the position is
    # then held in cash (zero return) for the rest of its holding period.
    month_key = pd.Series(cal.year * 100 + cal.month, index=cal)
    last_px = close.groupby(month_key.values).last()
    last_px.index = me[:len(last_px)]
    partial = last_px / px_me.shift(1) - 1.0
    ended = monthly_ret.isna() & px_me.shift(1).notna()
    filled = monthly_ret.mask(ended, partial.where(partial.notna(), 0.0))
    n_ended = int(ended.sum().sum())
    print(f"stock-months where the data end inside the month: {n_ended}")

    panel = panel[(panel.sp500 | panel.nasdaq100)].reset_index(drop=True)
    panel.to_csv(os.path.join(OUT, "panel.csv.gz"), index=False)
    monthly_ret.to_csv(os.path.join(OUT, "monthly_returns.csv.gz"))
    filled.to_csv(os.path.join(OUT, "monthly_returns_filled.csv.gz"))
    by = panel.groupby("date").agg(n=("symbol", "size"), n_sp=("sp500", "sum"), n_nq=("nasdaq100", "sum"))
    print(by.iloc[::24].to_string())
    print(panel[FEATURES + ["fwd_1m", "fwd_3m"]].describe().T.round(4).to_string())


if __name__ == "__main__":
    main()
