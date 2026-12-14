#!/bin/bash
# Reproduces every number, table and figure of the paper from the raw data (up to an hour on two cores).
# Requirements: the package versions in requirements.txt (pip install -r requirements.txt); xelatex for the paper.
set -e
cd "$(dirname "$0")/.."

# 1. Raw data: Qlib US daily dataset (450 MB zip, 2000-2020, split- and dividend-adjusted prices).
# The release file is mutable, so the script stops if its checksum differs from the file used in the paper.
QLIB_SHA256=20e3283009784843dcfe690488bf3aa739e64159f1da51a9ec33dd3fb647187f
if [ -z "$QLIB_US_DIR" ]; then
  export QLIB_US_DIR="$PWD/data_raw/qlib_us"
fi
if [ ! -d "$QLIB_US_DIR/features" ]; then
  mkdir -p data_raw
  curl -L -o data_raw/qlib_us.zip \
    "https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_us_1d_latest.zip"
  echo "$QLIB_SHA256  data_raw/qlib_us.zip" | sha256sum -c - || { echo "checksum mismatch: different data"; exit 1; }
  unzip -q data_raw/qlib_us.zip -d "$QLIB_US_DIR"
fi

if [ -f data_raw/qlib_us.zip ]; then
  echo "$QLIB_SHA256  data_raw/qlib_us.zip" | sha256sum -c - || { echo "checksum mismatch: different data"; exit 1; }
fi

# 2. Monthly panel: cleaning, characteristics, forward returns, monthly returns with the delisting convention.
#    The rebuilt panel must match data_proc/MANIFEST.sha256 (hashes of the decompressed CSV content).
python3 src/build_panel.py
python3 scripts/check_panel.py

# 3. Walk-forward ensembles and evaluation. Primary specification first, then the robustness variants.
run() { tag=$1; shift; sel=$1; shift; hold=$1; shift; hz=$1; shift
  python3 src/run_empirical.py "$tag" --horizon "$hz" "$@"
  python3 src/analyze.py "$tag" --select "$sel" --hold "$hold" --horizon "$hz"; }
run vs_primary   sp500     3 3 --target vs
run primary      sp500     3 3 --target raw
run vs_lam_small sp500     3 3 --lam 0.001
run vs_nosq      sp500     3 3 --nosq
run vs_roll60    sp500     3 3 --window 60
run vs_L6        sp500     3 3 --L 6
run vs_L24       sp500     3 3 --L 24
run vs_h1        sp500     1 1
run vs_ndx       nasdaq100 3 3 --universe all

# 4. Decision-aware analysis (mechanism splits, CEB and SEL rules, fragility), premia, simulation,
#    time-series diagnostics, data facts
python3 src/decision.py vs_primary --select sp500
python3 src/decision.py vs_ndx --select nasdaq100
python3 src/pairs.py vs_primary --select sp500
python3 src/pairs.py vs_ndx --select nasdaq100
python3 src/voi.py vs_primary --select sp500
python3 src/voi.py vs_ndx --select nasdaq100
python3 src/factors.py vs_primary --select sp500
python3 src/factors.py vs_ndx --select nasdaq100
python3 src/cal.py vs_primary --select sp500
python3 src/premia.py
python3 src/simulate.py 20
python3 src/timeseries.py vs_primary
python3 src/data_summary.py

# 5. Figures, tables, number macros and the paper
python3 src/figures.py
python3 src/tables.py
cd paper && xelatex -interaction=nonstopmode main.tex >/dev/null && xelatex -interaction=nonstopmode main.tex >/dev/null
echo "paper/main.pdf rebuilt"
