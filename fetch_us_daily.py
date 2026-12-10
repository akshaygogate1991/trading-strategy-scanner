"""Daily prices (Yahoo, free, no key) for every stock that was in the S&P 500 since 2005, plus SPY.

Membership comes from github.com/fja05680/sp500 (us_daily/sp500_history.csv: the member list on each
change date). Yahoo often has no data for companies that were taken over or went bust; those are
reported as missing, so the backtest still leans a little towards survivors.

Run:  python fetch_us_daily.py   -> us_daily/prices.pkl  {ticker: DataFrame Open/High/Low/Close/Volume}
"""
from __future__ import annotations

import os
import pickle

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "us_daily")


def tickers() -> list[str]:
    d = pd.read_csv(os.path.join(DIR, "sp500_history.csv"), parse_dates=["date"])
    s = set()
    for t in d[d.date >= "2005-01-01"].tickers:
        s |= set(t.split(","))
    return sorted(x.strip() for x in s if x.strip())


def main() -> None:
    names = tickers() + ["SPY", "QQQ"]
    out, missing = {}, []
    for i in range(0, len(names), 80):
        batch = names[i:i + 80]
        yh = [t.replace(".", "-") for t in batch]
        d = yf.download(yh, start="2004-01-01", auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for t, y in zip(batch, yh):
            try:
                x = d[y].dropna(subset=["Close"])
            except KeyError:
                x = pd.DataFrame()
            if len(x) > 100:
                out[t] = x[["Open", "High", "Low", "Close", "Volume"]]
            else:
                missing.append(t)
        print(f"{min(i + 80, len(names))}/{len(names)} done, {len(out)} with data", flush=True)
    with open(os.path.join(DIR, "prices.pkl"), "wb") as fh:
        pickle.dump(out, fh)
    print(f"saved {len(out)} tickers; no data for {len(missing)} (mostly delisted)")


if __name__ == "__main__":
    main()
