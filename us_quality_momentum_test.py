"""Part A: US momentum + a fundamentals filter. Does dropping "bad" companies help?

Base = us_momentum_test.py's rule: S&P 500 members on that date, above the 200-day average, top 20 by
12-1 month return, equal money, monthly, 0.05 % per side.

Filters (fixed before looking at results), using only 10-K numbers ALREADY FILED on the pick day
(SEC EDGAR filing dates, fetch_edgar.py):
  A1  drop loss-makers           latest yearly net income <= 0
  A2  drop cash burners          latest yearly operating cash flow <= 0
  A3  drop shrinking sales       latest yearly revenue below the year before
  A4  strict                     drop if any of A1-A3 fails
  A5  quality tilt               rank = momentum rank + profit-margin rank (net income / revenue)
Companies SEC can't map (mostly old delisted names) count as "unknown" and are kept: dropping them
would use knowledge of the future (that they later disappeared).

Period: from July 2011 (XBRL filings for all companies) to Oct 2026. Halves 2011-2018 / 2019 on.
5 filters tried, so keep one only if it beats the base in both halves and t vs base >= 2.

Run:  python us_quality_momentum_test.py   -> logs/us_quality_momentum.txt
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd

from us_momentum_test import COST, HERE, load, members, stats

N = 20
START = pd.Timestamp("2011-07-01")
SPLIT = pd.Timestamp("2019-01-01")
ITEMS = ("revenue", "net_income", "op_cash")


class Fund:
    """Point-in-time lookup: latest yearly values filed on or before a day."""

    def __init__(self, path):
        f = pd.read_csv(path, parse_dates=["end", "filed"])
        f = f[f["item"].isin(ITEMS)]
        f = f.sort_values("filed").drop_duplicates(["ticker", "item", "end"])     # first filing of each year
        self.d = {}
        for (t, it), g in f.groupby(["ticker", "item"]):
            g = g.sort_values("end")
            self.d[(t, it)] = (g["end"].to_numpy(), g["filed"].to_numpy(), g["value"].to_numpy())

    def last_two(self, t, item, day):
        x = self.d.get((t, item))
        if x is None:
            return None, None
        end, filed, val = x
        ok = filed <= np.datetime64(day)
        if not ok.any():
            return None, None
        e, v = end[ok], val[ok]
        latest = e.max()
        if (np.datetime64(day) - latest) > np.timedelta64(550, "D"):            # stale: no recent 10-K
            return None, None
        cur = v[e == latest][-1]
        prev = v[(e < latest - np.timedelta64(300, "D")) & (e > latest - np.timedelta64(430, "D"))]
        return cur, (prev[-1] if len(prev) else None)


def run(close, opn, hist, pick):
    c = close.ffill(limit=5)
    sma = c.rolling(200, min_periods=200).mean()
    mom = c.shift(21) / c.shift(252) - 1
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    ends = ends[(ends >= START - pd.Timedelta(days=31)) & (ends < c.index[-1])]
    idx = c.index
    rows, held = {}, []
    for i in range(len(ends) - 1):
        day, nxt = ends.iloc[i], ends.iloc[i + 1]
        a, b = idx.get_loc(day) + 1, min(idx.get_loc(nxt) + 1, len(idx) - 1)
        u = [t for t in members(hist, day) if t in c.columns and t not in ("SPY", "QQQ", "DIA")]
        m = mom.loc[day, u].dropna()
        m = m[c.loc[day, m.index] > sma.loc[day, m.index]].sort_values(ascending=False)
        picks = pick(day, m)
        rets = []
        for t in picks:
            o1, o2 = opn.iloc[a][t], opn.iloc[b][t]
            if not (o1 > 0):
                continue
            if not (o2 > 0):
                last = close[t].iloc[a:b + 1].dropna()
                o2 = last.iloc[-1] if len(last) else o1
            rets.append(o2 / o1 - 1)
        changed = len(set(picks) ^ set(held)) / N
        rows[idx[a]] = (np.mean(rets) if rets else 0.0) * len(rets) / N - COST * changed   # empty slots = cash
        held = picks
    return pd.Series(rows)


def main():
    close, opn, hist = load()
    F = Fund(os.path.join(HERE, "us_daily", "fundamentals.csv"))
    known = {t for t, _ in F.d}

    def ok_factory(test):
        def pick(day, m):
            out = []
            for t in m.index:
                if t in known and not test(t, day):
                    continue
                out.append(t)
                if len(out) == N:
                    break
            return out
        return pick

    def profitable(t, day):
        v, _ = F.last_two(t, "net_income", day)
        return v is None or v > 0

    def cash_ok(t, day):
        v, _ = F.last_two(t, "op_cash", day)
        return v is None or v > 0

    def growing(t, day):
        v, p = F.last_two(t, "revenue", day)
        return v is None or p is None or v >= p

    def tilt(day, m):
        top = m.index[:60]
        margin = {}
        for t in top:
            ni, _ = F.last_two(t, "net_income", day)
            rv, _ = F.last_two(t, "revenue", day)
            if ni is not None and rv:
                margin[t] = ni / rv
        mg = pd.Series(margin).reindex(top)
        score = m[top].rank(pct=True) + mg.rank(pct=True).fillna(0.5)
        return score.sort_values(ascending=False).index[:N].tolist()

    versions = {"base: momentum top 20": lambda d, m: m.index[:N].tolist(),
                "A1 drop loss-makers": ok_factory(profitable),
                "A2 drop negative cash flow": ok_factory(cash_ok),
                "A3 drop shrinking sales": ok_factory(growing),
                "A4 strict (A1+A2+A3)": ok_factory(lambda t, d: profitable(t, d) and cash_ok(t, d) and growing(t, d)),
                "A5 tilt to high profit margin": tilt}
    res = {}
    for k, fn in versions.items():
        res[k] = run(close, opn, hist, fn)
        print(f"  {k}: done", flush=True)
    base = res["base: momentum top 20"]
    idx = base.index
    pos = [opn.index.get_loc(d) for d in idx] + [len(opn) - 1]
    spy = pd.Series([opn["SPY"].iloc[pos[i + 1]] / opn["SPY"].iloc[pos[i]] - 1 for i in range(len(idx))], index=idx)
    res["hold SPY"] = spy
    rows = []
    for k, r in res.items():
        d = r - base
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std() > 0 else float("nan")
        first = r.index < SPLIT
        rows.append({"version": k, **stats(r), "CAGR 2011-18": stats(r[first])["CAGR %"],
                     "CAGR 2019+": stats(r[~first])["CAGR %"], "t vs base": round(t, 2)})
    yr = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod().sub(1).mul(100).round(1) for k, v in res.items()})
    cover = sum(1 for t in close.columns if t in known)
    text = "\n".join([f"Part A: US momentum + fundamentals filter, {idx[0].date()} to {idx[-1].date()}, "
                      f"costs {COST * 100:.2f} % per side; SEC data for {cover} of {close.shape[1]} tickers.",
                      "", pd.DataFrame(rows).to_string(index=False), "\nYear by year, % return", yr.to_string()])
    print(text)
    with open(os.path.join(HERE, "logs", "us_quality_momentum.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
