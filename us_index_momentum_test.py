"""US monthly momentum inside ONE index only: Dow 30 members, or Nasdaq-100 members.

Same rule as us_momentum_test.py (12-1 month return, stock above its 200-day average, equal money,
monthly, 0.05 % per side), but each month the choice is only among the stocks that were in that index
ON THAT DATE (github.com/unliftedq/index-constitution: us_daily/dow30_history.csv, nasdaq100_history.csv).

  Dow 30      top 5 and top 10, vs holding DIA and vs holding all Dow members equally
  Nasdaq-100  top 10 and top 20, vs holding QQQ and vs holding all members equally
  bias        some old members have no Yahoo data (Dow 46 of 50 since 2006, Nasdaq 200 of 276),
              so results lean towards survivors; "all members equally" has the same lean.

Run:  python us_index_momentum_test.py   -> logs/us_index_momentum.txt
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
ETFS = ("SPY", "QQQ", "DIA")


def load():
    with open(os.path.join(HERE, "us_daily", "prices.pkl"), "rb") as fh:
        p = pickle.load(fh)
    close = pd.DataFrame({t: d["Close"] for t, d in p.items()}).sort_index()
    opn = pd.DataFrame({t: d["Open"] for t, d in p.items()}).reindex(close.index)
    return close, opn


def history(name):
    h = pd.read_csv(os.path.join(HERE, "us_daily", f"{name}_history.csv"), encoding="utf-8-sig")
    h["in"] = pd.to_datetime(h["opt-in"])
    h["out"] = pd.to_datetime(h["opt-out"]).fillna(pd.Timestamp("2100-01-01"))
    return h


def members(h, day):
    return set(h[(h["in"] <= day) & (h["out"] > day)].symbol)


def month_ends(c):
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    return ends[(ends >= "2006-01-01") & (ends < c.index[-1])]


def period_ret(close, opn, t, a, b):
    o1, o2 = opn.iloc[a][t], opn.iloc[b][t]
    if not (o1 > 0):
        return None
    if not (o2 > 0):                                           # stopped trading: last close
        last = close[t].iloc[a:b + 1].dropna()
        o2 = last.iloc[-1] if len(last) else o1
    return o2 / o1 - 1


def run(close, opn, h, n, etf):
    c = close.ffill(limit=5)
    sma = c.rolling(200, min_periods=200).mean()
    mom = c.shift(21) / c.shift(252) - 1
    ends, idx = month_ends(c), c.index
    mo, ew, et, held = {}, {}, {}, []
    for i in range(len(ends) - 1):
        day, nxt = ends.iloc[i], ends.iloc[i + 1]
        a, b = idx.get_loc(day) + 1, min(idx.get_loc(nxt) + 1, len(idx) - 1)
        u = [t for t in members(h, day) if t in c.columns and t not in ETFS]
        m = mom.loc[day, u].dropna()
        m = m[c.loc[day, m.index] > sma.loc[day, m.index]]
        pick = m.nlargest(n).index.tolist()
        rets = [r for r in (period_ret(close, opn, t, a, b) for t in pick) if r is not None]
        changed = len(set(pick) ^ set(held)) / n
        mo[idx[a]] = (np.mean(rets) if rets else 0.0) - COST * changed
        held = pick
        allr = [r for r in (period_ret(close, opn, t, a, b) for t in u) if r is not None]
        ew[idx[a]] = np.mean(allr)
        et[idx[a]] = opn[etf].iloc[b] / opn[etf].iloc[a] - 1
    return pd.Series(mo), pd.Series(ew), pd.Series(et)


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 12
    return {"CAGR %": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
            "worst fall %": round((eq / eq.cummax() - 1).min() * 100),
            "$1,000 became": f"{eq.iloc[-1] * 1000:,.0f}"}


def report(title, series, etf_name):
    etf = series[f"hold {etf_name}"]
    rows = []
    for k, r in series.items():
        r = r.reindex(etf.index).fillna(0)
        d = r - etf
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std() > 0 else float("nan")
        first = r.index < SPLIT
        rows.append({"version": k, **stats(r), "CAGR 2006-15": stats(r[first])["CAGR %"],
                     "CAGR 2016+": stats(r[~first])["CAGR %"], f"t vs {etf_name}": round(t, 2)})
    yr = pd.DataFrame({k: (1 + v.reindex(etf.index).fillna(0)).groupby(etf.index.year).prod().sub(1).mul(100).round(1)
                       for k, v in series.items()})
    return [f"\n=== {title}, {etf.index[0].date()} to {etf.index[-1].date()}",
            pd.DataFrame(rows).to_string(index=False), "\nYear by year, % return", yr.to_string()]


def main():
    close, opn = load()
    lines = [f"US momentum inside one index (12-1 month, above 200-day average, monthly, costs {COST * 100:.2f} % per side)"]
    dow = history("dow30")
    m5, ew, dia = run(close, opn, dow, 5, "DIA")
    m10, _, _ = run(close, opn, dow, 10, "DIA")
    lines += report("DOW 30 ONLY", {"momentum top 5": m5, "momentum top 10": m10,
                                    "hold all Dow equally": ew, "hold DIA": dia}, "DIA")
    nq = history("nasdaq100")
    n10, ew, qqq = run(close, opn, nq, 10, "QQQ")
    n20, _, _ = run(close, opn, nq, 20, "QQQ")
    lines += report("NASDAQ-100 ONLY", {"momentum top 10": n10, "momentum top 20": n20,
                                        "hold all Nasdaq-100 equally": ew, "hold QQQ": qqq}, "QQQ")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "us_index_momentum.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
