"""Reader for the Qlib US daily dataset (binary feature files) and point-in-time index membership.

Each feature file is little-endian float32: the first value is the start index into the trading
calendar, followed by one value per trading day. Prices are split- and dividend-adjusted, so
close * volume is the raw dollar volume.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

QLIB_DIR = os.environ.get(
    "QLIB_US_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_raw", "qlib_us"))


@lru_cache(maxsize=1)
def calendar() -> pd.DatetimeIndex:
    with open(f"{QLIB_DIR}/calendars/day.txt") as fh:
        return pd.DatetimeIndex(pd.to_datetime(fh.read().split()))


def load_field(symbol: str, field: str) -> pd.Series | None:
    path = f"{QLIB_DIR}/features/{symbol.lower()}/{field}.day.bin"
    if not os.path.exists(path):
        return None
    arr = np.fromfile(path, dtype="<f4")
    if arr.size < 2:
        return None
    start = int(arr[0])
    values = arr[1:].astype(np.float64)
    cal = calendar()
    return pd.Series(values, index=cal[start:start + len(values)], name=symbol)


def membership(index_name: str) -> pd.DataFrame:
    """Point-in-time membership intervals (symbol, start, end) of 'sp500' or 'nasdaq100'."""
    df = pd.read_csv(f"{QLIB_DIR}/instruments/{index_name}.txt", sep="\t", header=None,
                     names=["symbol", "start", "end"])
    df["start"] = pd.to_datetime(df["start"])
    df["end"] = pd.to_datetime(df["end"]).clip(upper=pd.Timestamp("2030-01-01"))
    return df


def member_mask(index_name: str, dates: pd.DatetimeIndex, symbols: list[str]) -> pd.DataFrame:
    """Boolean frame (dates x symbols): True when the symbol was an index member on that date."""
    mem = membership(index_name)
    out = pd.DataFrame(False, index=dates, columns=symbols)
    for row in mem.itertuples(index=False):
        if row.symbol in out.columns:
            out.loc[(dates >= row.start) & (dates <= row.end), row.symbol] = True
    return out


def load_panel(symbols: list[str], fields=("close", "volume", "high")) -> dict[str, pd.DataFrame]:
    """Daily panels (dates x symbols) for the requested fields; symbols without data are dropped."""
    cal = calendar()
    panels = {f: {} for f in fields}
    for s in symbols:
        series = {f: load_field(s, f) for f in fields}
        if any(v is None for v in series.values()):
            continue
        for f, v in series.items():
            panels[f][s] = v
    return {f: pd.DataFrame(d).reindex(cal) for f, d in panels.items()}
