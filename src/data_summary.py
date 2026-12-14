"""Data facts quoted in the paper: coverage of point-in-time index membership, cleaning, panel size."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import calendar, load_field, membership  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
BROKEN = ['ABK', 'CBE', 'CEG', 'CHK', 'EP', 'GR', 'HNZ', 'MEDI', 'MEE', 'PTV', 'SBL', 'SGP', 'SIRI', 'TIE', 'TRB', 'TSG']


def main():
    cal = calendar()
    out = {"calendar_start": str(cal[0].date()), "calendar_end": str(cal[-1].date()), "broken_dropped": len(BROKEN)}
    panel = pd.read_csv(os.path.join(ROOT, "data_proc", "panel.csv.gz"), parse_dates=["date"])
    sp = panel[panel["sp500"]]
    out["panel_rows_sp500"] = int(len(sp))
    out["sp500_names_per_month_min"] = int(sp.groupby("date").size().min())
    out["sp500_names_per_month_max"] = int(sp.groupby("date").size().max())
    out["sp500_symbols_total"] = int(sp["symbol"].nunique())
    mem = membership("sp500")
    have = {s: load_field(s, "close") for s in mem.symbol.unique()}
    cov = {}
    for y in range(2000, 2021):
        d = cal[cal >= pd.Timestamp(f"{y}-01-01")][0]
        members = mem[(mem.start <= d) & (mem.end >= d)].symbol.unique()
        ok = [s for s in members if s not in BROKEN and have[s] is not None and d in have[s].index
              and np.isfinite(have[s].get(d, np.nan))]
        cov[y] = round(len(ok) / len(members), 3)
    out["sp500_coverage"] = cov
    raw = pd.read_csv(os.path.join(ROOT, "data_proc", "monthly_returns.csv.gz"), index_col=0, parse_dates=True)
    fil = pd.read_csv(os.path.join(ROOT, "data_proc", "monthly_returns_filled.csv.gz"), index_col=0, parse_dates=True)
    out["ended_stock_months"] = int((raw.isna() & fil.notna()).sum().sum())
    nq = panel[panel["nasdaq100"]]
    out["ndx_names_per_month_2006"] = int(nq[nq["date"].dt.year == 2006].groupby("date").size().mean())
    out["ndx_names_per_month_2019"] = int(nq[nq["date"].dt.year == 2019].groupby("date").size().mean())
    json.dump(out, open(os.path.join(ROOT, "results", "data_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
