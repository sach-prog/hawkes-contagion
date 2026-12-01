"""
Real-data study: contagion of extreme losses between US and European banks.

Examples
--------
    # download from Yahoo Finance (pip install yfinance)
    python run_real_data.py

    # your own data (e.g. from WRDS/CRSP or Bloomberg): CSV, date column first,
    # one adjusted-price column per asset
    python run_real_data.py --csv prices.csv

    # options
    python run_real_data.py --q 0.025 --start 2000-01-01 --tickers JPM BAC C HSBA.L BARC.L
    python run_real_data.py --subperiod 2007-01-01 2009-12-31   # crisis only
"""
import argparse

from hawkes.data import DEFAULT_TICKERS, download_prices, extreme_loss_events, load_prices_csv
from hawkes.analysis import run_study

from hawkes.data import EUROPE_SUFFIXES


def main(a):
    prices = load_prices_csv(a.csv) if a.csv else download_prices(a.tickers, a.start, a.end)
    if a.subperiod:
        prices = prices.loc[a.subperiod[0]:a.subperiod[1]]
    times, marks, T, cols, dates = extreme_loss_events(prices, q=a.q, expanding=a.expanding,
                                                       timing=a.timing)
    names = [DEFAULT_TICKERS.get(c, c) for c in cols]
    groups = [1 if c.endswith(EUROPE_SUFFIXES) else 0 for c in cols]
    print(f"{len(times)} extreme-loss events across {len(cols)} banks over {T:.0f} trading days "
          f"({dates[0].date()} to {dates[-1].date()})")
    # one decay rate per (target bank, source region): lets a fast same-day
    # cross-Atlantic effect coexist with slower within-region clustering
    beta_groups = None if a.single_decay else groups
    run_study(times, marks, T, names, a.out, groups=groups, dates=dates, beta_groups=beta_groups)
    print(open(f"{a.out}/summary.txt").read())
    print(f"Figures and results.json written to {a.out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--q", type=float, default=0.05, help="loss quantile defining an event")
    ap.add_argument("--expanding", action="store_true", help="no-look-ahead thresholds")
    ap.add_argument("--timing", choices=["close", "day", "jitter"], default="close",
                    help="how events are placed within a trading day (see hawkes/data.py)")
    ap.add_argument("--single-decay", action="store_true",
                    help="one decay rate per target instead of one per (target, source region)")
    ap.add_argument("--subperiod", nargs=2, metavar=("START", "END"))
    ap.add_argument("--out", default="results/real")
    main(ap.parse_args())
