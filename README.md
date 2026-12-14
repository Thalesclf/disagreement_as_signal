# When Disagreement Is Signal

Code, results and LaTeX sources of the paper

**When Disagreement Is Signal: Forecast versus Decision Uncertainty in Concentrated Equity Portfolios**<br>
Thales Coelho Leite Fava, Instituto Tecnológico de Aeronáutica and Giant Steps Capital

* Paper (PDF): [Google Drive](https://drive.google.com/file/d/1Bz_9NqFT75-5faN-jovEMXAWHhs7oKKh/view?usp=sharing), or [`paper/main.pdf`](paper/main.pdf) in this repository
* Code: [github.com/Thalesclf/disagreement_as_signal](https://github.com/Thalesclf/disagreement_as_signal)

The question: can the disagreement of an ensemble of alpha models tell which stock picks to distrust, and
does shrinking uncertain forecasts improve concentrated long-only portfolios? The paper separates forecast
uncertainty (one stock), decision uncertainty (a comparison between two stocks) and the value of information
for the portfolio. On S&P 500 stocks from 2006 to 2020, high-disagreement forecasts rank better (despite
larger absolute errors), uncertain comparisons are ordered correctly more often, and no uncertainty-aware
ranking (per-name shrinkage, coefficient-space shrinkage, ensemble selection frequency, recalibration)
improves the ten-stock portfolio; neither would perfect knowledge of the long-run coefficients. In a pooled
model, disagreement measures a stock's exposure to time-varying premia. A controlled experiment shows when
per-name shrinkage does pay, and the paper states pre-registered hypotheses for 2021-2026.

The results are exploratory: the data omit most delisted firms, the target was changed once after a
failed first run (both runs are reported), several analyses were added after two external reviews, and all
variants share the same out-of-sample years.

## Reproducing everything

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

The script downloads the Qlib US daily dataset (450 MB) from GitHub and checks its SHA-256 against the file
used for the paper (the release file is mutable; the script stops on a mismatch). It then builds the monthly
panel, runs the primary specification and eight variants, the decision-aware analysis, the simulation and
the diagnostics, and rebuilds the figures, the tables, the number macros (`paper/numbers.tex`) and
`paper/main.pdf`. It takes up to an hour on two cores. Every number in the paper is a macro generated
from `results/`, so nothing is typed by hand. All saved outputs are CSV, JSON or NumPy `.npz` files, so
they can be read without matching the pandas version.

This repository includes the processed monthly panel (`data_proc/`), so the models can be rerun without the
raw download (start `scripts/run_all.sh` at step 3), and the full outputs of the primary specification. For
the eight variants it includes the summaries, portfolio returns and ensemble coefficients but not the
forecast files (`predictions.csv.gz`), which the script regenerates.

To rebuild only the tables, the number macros and the figures from the saved results, and then the paper:

```bash
python3 src/tables.py
python3 src/figures.py
cd paper && xelatex main.tex && xelatex main.tex
```

The `paper/` folder is self-contained and compiles on its own with xelatex.

## Layout

| Path | Contents |
|---|---|
| `requirements.txt` | package versions that produced the saved results (Python 3.13) |
| `scripts/run_all.sh` | the whole pipeline, from the raw download to `paper/main.pdf` |
| `scripts/check_panel.py` | checks the processed panel against `data_proc/MANIFEST.sha256` |
| `src/data.py` | reader for the Qlib binary files and point-in-time index membership |
| `src/build_panel.py` | price cleaning, the 12 characteristics, forward returns, monthly returns (`data_proc/`) |
| `src/model.py` | ranked basis, pooled ridge, blocked cross-validation, block-bootstrap ensemble, per-name and coefficient-space empirical Bayes |
| `src/run_empirical.py` | walk-forward forecasts for one specification (`results/<tag>/predictions.csv.gz`, `ensemble.npz`) |
| `src/analyze.py` | reliability diagnostics, overlapping-tranche portfolios, tests (`results/<tag>/summary_*.json`) |
| `src/portfolio.py` | selection rules, portfolios, Newey-West and block-bootstrap statistics |
| `src/decision.py` | mechanism splits of disagreement, leverage control, CEB and SEL rules, shortlist fragility |
| `src/pairs.py` | pairwise decisions: contrast uncertainty and ranking inversions; disagreement versus premium exposure |
| `src/voi.py` | value of information: long-run-coefficient and realized-premia oracles |
| `src/factors.py` | Fama-French five-factor (plus momentum, reversal, low-volatility) alphas |
| `src/cal.py` | exploratory walk-forward recalibration by disagreement tercile (rule CAL) |
| `src/timeseries.py` | IC term structure, signal persistence, results by year and subperiod |
| `src/premia.py` | Fama-MacBeth premia of the 24 basis functions |
| `src/simulate.py` | controlled experiment with known alphas (regimes A, B, C) |
| `src/data_summary.py` | coverage of index members, panel size, incidence of ended return series |
| `src/figures.py`, `src/tables.py` | figures (`paper/figures/`), LaTeX tables (`paper/tables/`) and number macros (`paper/numbers.tex`) |
| `data_ext/` | Fama-French factors and the one-month T-bill (see its README) |
| `data_proc/` | processed monthly panel and monthly returns, with SHA-256 checksums of their content |
| `results/` | saved results of all runs |
| `paper/` | LaTeX sources (`main.tex`, `numbers.tex`, `tables/`, `figures/`) and the compiled PDF |

## Design

Universe: S&P 500 point-in-time members with clean data. Target: 3-month forward return divided by
trailing volatility. Model: 12 ranked characteristics and their centred squares, pooled ridge with the
penalty chosen by blocked cross-validation inside each training window, expanding window with a 3-month
purge. Ensemble: 64 moving-block bootstrap resamples of the training months (blocks of 12). Portfolios: top-K
equal weight, three overlapping 3-month tranches, 10 basis points per unit traded.

The design was not pre-registered. The first run used raw returns as the target and had no skill; the
switch to volatility-scaled returns is disclosed in the paper and both runs are reported. The second split
of disagreement in `decision.py` (large and volatile premia) was added after the first split was
uninformative, and is labelled as such.

## Data conventions and known limitations

* The Qlib US data come from Yahoo Finance and miss most delisted firms (67% of S&P 500 members are
  covered in 2000, 99% in 2020). All portfolio returns are biased upward, and the direction of the bias on
  the comparison between selection rules is not identified.
* When a stock's price series ends inside a holding month (merger, delisting, symbol change), the position
  earns the return to its last traded price and is held in cash afterwards. This affects 3 of 5,250
  position-months of the ten-stock portfolio. For performance-related delistings the last price
  overstates the proceeds.
* The data end in November 2020. Prices and volumes only; no fundamentals, no risk model, no capacity or
  market-impact analysis.
* Sharpe ratios use returns in excess of the one-month T-bill; turnover is measured against weights after
  price drift.