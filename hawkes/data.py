"""
Turn price data into a marked point process of extreme-loss events.

An "event" for asset j is a trading day whose log return falls below the
q-quantile of that asset's returns (e.g. q = 0.05 -> worst 5% of days).
Event times are measured in trading days.

Daily data cannot say exactly when within a day a loss happened, so the
`timing` option sets how events are placed inside each trading day:

* "close" (default): each event sits at its market's closing time, in London
  time as a fraction of the day (Europe ~16:30 -> 0.69, US ~21:00 -> 0.875).
  Losses at banks in the same region on the same day share a timestamp and
  do NOT excite each other (they are treated as a common shock). A European
  loss can excite a same-day US loss; a US loss can excite European losses
  from the next trading day on. This respects the order in which prices are set.
* "day": every event at the end of its trading day. Only next-day-or-later
  effects count as contagion. The most conservative choice.
* "jitter": uniform random time within the day. Same-day co-crashes then
  look like very fast contagion in both directions; kept for comparison only.

"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_TICKERS = {
    # US
    "JPM": "JPMorgan", "BAC": "BankAmerica", "C": "Citigroup", "GS": "Goldman",
    # Europe (local listings)
    "HSBA.L": "HSBC", "BARC.L": "Barclays", "LLOY.L": "Lloyds",
    "BNP.PA": "BNP", "DBK.DE": "DeutscheBk", "SAN.MC": "Santander",
}


def download_prices(tickers=None, start="2005-01-01", end=None) -> pd.DataFrame:
    """Adjusted close prices from Yahoo Finance (needs `pip install yfinance`)."""
    import yfinance as yf

    tickers = list(tickers or DEFAULT_TICKERS)
    df = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    return df[tickers]


def load_prices_csv(path: str) -> pd.DataFrame:
    """CSV with a date column first and one price column per asset."""
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df.sort_index()


EUROPE_SUFFIXES = (".L", ".PA", ".DE", ".MC", ".MI", ".AS", ".BR", ".SW", ".HE", ".ST")


def close_offset(ticker: str) -> float:
    """Approximate closing time as a fraction of the London day."""
    return 0.69 if ticker.endswith(EUROPE_SUFFIXES) else 0.875


def extreme_loss_events(prices: pd.DataFrame, q: float = 0.05,
                        expanding: bool = False, min_history: int = 250,
                        seed: int = 0, timing: str = "close"):
    """
    Returns
    -------
    times : float array, event times in trading days (jittered within day)
    marks : int array, asset index of each event
    T     : float, length of the observation window in trading days
    names : list of column names
    dates : DatetimeIndex mapping integer day -> calendar date

    expanding=True uses only past data to set each day's threshold
    (no look-ahead), which is what you'd use in a forecasting backtest.
    """
    # forward-fill across holidays that differ between exchanges, drop the rest
    prices = prices.ffill().dropna()
    rets = np.log(prices).diff().dropna()
    # days where a market was closed show a zero return after ffill: not events
    if expanding:
        thr = rets.expanding(min_periods=min_history).quantile(q).shift(1)
        hits = (rets < thr) & thr.notna()
    else:
        thr = rets.quantile(q)
        hits = rets.lt(thr, axis=1)

    rng = np.random.default_rng(seed)
    day_idx, asset_idx = np.nonzero(hits.to_numpy())
    if timing == "close":
        offs = np.array([close_offset(c) for c in prices.columns])
        times = day_idx + offs[asset_idx]
    elif timing == "day":
        times = day_idx + 1.0
    elif timing == "jitter":
        times = day_idx + rng.uniform(0, 1, len(day_idx))
    else:
        raise ValueError(f"unknown timing {timing!r}")
    order = np.argsort(times, kind="stable")
    return (times[order], asset_idx[order].astype(np.int64),
            float(len(rets)), list(prices.columns), rets.index)
