"""US monthly momentum, the same rule as the Indian paper portfolio (momentum_paper.py).

Each month-end: among the stocks in the S&P 500 ON THAT DATE (github.com/fja05680/sp500) that have
Yahoo data, keep those above their 200-day average and buy the N with the best 12-1 month return
(price 1 month ago / price 12 months ago). Equal money, bought at the next open, held to the next
month's rebalance. Only changed holdings pay costs.

  main version   N = 20 with the 200-day filter (the Indian paper portfolio's rule)
  checks         N = 10 / 30, and no 200-day filter; compared with holding SPY and with holding
                 all members equally (rebalanced monthly). Halves: 2006-2015 and 2016 on.
  costs          0.05 % per side (spread + fees). Not included: rupee conversion and remittance
                 (INDmoney etc.) and US tax on dividends.
  bias           about 300 old members have no Yahoo data (mostly taken over or bust), so results
                 lean towards survivors; holding all members has the same lean, so compare with it.

Run:  python us_momentum_test.py   -> logs/us_momentum.txt
"""
from __future__ import annotations

import math
import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COST = 0.0005
SPLIT = pd.Timestamp("2016-01-01")


def load():
    with open(os.path.join(HERE, "us_daily", "prices.pkl"), "rb") as fh:
        p = pickle.load(fh)
    close = pd.DataFrame({t: d["Close"] for t, d in p.items()}).sort_index()
    opn = pd.DataFrame({t: d["Open"] for t, d in p.items()}).reindex(close.index)
    hist = pd.read_csv(os.path.join(HERE, "us_daily", "sp500_history.csv"), parse_dates=["date"]).sort_values("date")
    return close, opn, hist


def members(hist, day):
    row = hist[hist.date <= day].iloc[-1]
    return set(x.strip() for x in row.tickers.split(","))


def run(close, opn, hist, n, filt):
    c = close.ffill(limit=5)
    sma = c.rolling(200, min_periods=200).mean()
    mom = c.shift(21) / c.shift(252) - 1
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    ends = ends[(ends >= "2005-12-01") & (ends < c.index[-1])]
    idx = c.index
    rows, held = [], []
    for i in range(len(ends) - 1):
        day, nxt = ends.iloc[i], ends.iloc[i + 1]
        a, b = idx.get_loc(day) + 1, min(idx.get_loc(nxt) + 1, len(idx) - 1)
        u = [t for t in members(hist, day) if t in c.columns and t not in ("SPY", "QQQ")]
        m = mom.loc[day, u].dropna()
        if filt:
            m = m[c.loc[day, m.index] > sma.loc[day, m.index]]
        pick = m.nlargest(n).index.tolist()
        rets = []
        for t in pick:
            o1, o2 = opn.iloc[a][t], opn.iloc[b][t]
            if not (o1 > 0):
                continue
            if not (o2 > 0):                                   # stopped trading: last close
                last = close[t].iloc[a:b + 1].dropna()
                o2 = last.iloc[-1] if len(last) else o1
            rets.append(o2 / o1 - 1)
        changed = len(set(pick) ^ set(held)) / max(n, 1)
        r = (np.mean(rets) if rets else 0.0) - COST * changed
        rows.append((idx[a], r))
        held = pick
    return pd.Series(dict(rows))


def bench(close, opn, hist):
    c = close.ffill(limit=5)
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    ends = ends[(ends >= "2005-12-01") & (ends < c.index[-1])]
    idx = c.index
    spy, ew = {}, {}
    for i in range(len(ends) - 1):
        day, nxt = ends.iloc[i], ends.iloc[i + 1]
        a, b = idx.get_loc(day) + 1, min(idx.get_loc(nxt) + 1, len(idx) - 1)
        spy[idx[a]] = opn["SPY"].iloc[b] / opn["SPY"].iloc[a] - 1
        u = [t for t in members(hist, day) if t in c.columns and t not in ("SPY", "QQQ")]
        r = (opn[u].iloc[b] / opn[u].iloc[a] - 1).dropna()
        ew[idx[a]] = r.mean()
    return pd.Series(spy), pd.Series(ew)


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"CAGR %": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
            "worst fall %": round((eq / eq.cummax() - 1).min() * 100),
            "Rs 1 lakh became": f"{eq.iloc[-1] * 100000:,.0f}"}


def main():
    close, opn, hist = load()
    spy, ew = bench(close, opn, hist)
    series = {"momentum n20 + 200d (India rule)": run(close, opn, hist, 20, True),
              "momentum n10 + 200d": run(close, opn, hist, 10, True),
              "momentum n30 + 200d": run(close, opn, hist, 30, True),
              "momentum n20, no filter": run(close, opn, hist, 20, False),
              "hold SPY": spy, "hold all members equally": ew}
    lines = [f"US monthly momentum, {spy.index[0].date()} to {spy.index[-1].date()}, costs {COST * 100:.2f} % per side, "
             f"{close.shape[1]} tickers with Yahoo data."]
    rows = []
    for k, r in series.items():
        r = r.reindex(spy.index).fillna(0)
        d = r - spy
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))
        first = r.index < SPLIT
        rows.append({"version": k, **stats(r), "CAGR 2006-15": stats(r[first])["CAGR %"],
                     "CAGR 2016+": stats(r[~first])["CAGR %"], "t vs SPY": round(t, 2)})
    lines += ["", pd.DataFrame(rows).to_string(index=False)]
    yr = pd.DataFrame({k: (1 + v.reindex(spy.index).fillna(0)).groupby(spy.index.year).prod().sub(1).mul(100).round(1)
                       for k, v in series.items() if k in ("momentum n20 + 200d (India rule)", "hold SPY", "hold all members equally")})
    yr["momentum - SPY"] = (yr.iloc[:, 0] - yr["hold SPY"]).round(1)
    lines += ["\nYear by year, % return", yr.to_string()]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "us_momentum.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
