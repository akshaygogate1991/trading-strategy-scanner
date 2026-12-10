"""Part C: Indian momentum + the same fundamentals filters as Part A. ROUGH check only.

Yahoo gives only the last ~4 yearly results for NSE stocks (no filing dates), so:
  * results for the year to 31 March are assumed known from 1 June (companies must publish within 60
    days of the year end), and Yahoo's numbers are taken as if they were the first published ones;
  * the test can only start in June 2024 (sales growth needs two years: FY24 vs FY23), so it covers
    about 2.5 years. Far too short to prove anything; it can only show a big effect or none.

Base = the paper job's rule (200 most traded, above the 200-day average, top 20 by 12-1, monthly,
Rs 5 lakh, same costs). Filters, as in Part A (stocks with no Yahoo numbers are kept):
  C1 drop loss-makers   C2 drop negative operating cash flow   C3 drop shrinking sales   C4 strict (all)

Run:  python india_fundamentals_test.py     -> logs/india_fundamentals.txt
      (first run downloads swing_data/india_fund.csv from Yahoo, a few minutes)
"""
from __future__ import annotations

import math
import os
import time

import pandas as pd

from momentum_stop_test import CAPITAL, N, PER, UNIVERSE, load
from swing_pit_test import MIN_PRICE
from swing_screener_test import rebalance_days, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "swing_data", "india_fund.csv")
START = pd.Timestamp("2024-06-01")
ROWS = {"revenue": ["Total Revenue", "Operating Revenue"], "net_income": ["Net Income", "Net Income Common Stockholders"],
        "op_cash": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]}


def download(tickers):
    import yfinance as yf
    have = pd.read_csv(CACHE, parse_dates=["end"]) if os.path.exists(CACHE) else pd.DataFrame(
        columns=["ticker", "item", "end", "value"])
    done = set(have.ticker)
    rows = []
    for i, t in enumerate(sorted(set(tickers) - done), 1):
        try:
            tk = yf.Ticker(t)
            for frame in (tk.income_stmt, tk.cashflow):
                if frame is None or frame.empty:
                    continue
                for item, names in ROWS.items():
                    for nm in names:
                        if nm in frame.index:
                            for end, v in frame.loc[nm].dropna().items():
                                rows.append((t, item, pd.Timestamp(end), float(v)))
                            break
        except Exception as e:                                  # noqa: BLE001
            print(f"  {t}: {type(e).__name__}", flush=True)
        rows.append((t, "_checked", pd.NaT, float("nan")))
        time.sleep(0.4)
        if i % 25 == 0:
            print(f"  {i} stocks fetched", flush=True)
    out = pd.concat([have, pd.DataFrame(rows, columns=["ticker", "item", "end", "value"])])
    out.drop_duplicates(["ticker", "item", "end"]).to_csv(CACHE, index=False)
    return out


def main():
    close, raw_close, opn, low, value, nifty = load()
    del low
    months = [d for d in rebalance_days(close)]
    bars = raw_close.notna().cumsum().loc[months]
    recent = raw_close.notna().rolling(5, min_periods=1).max().loc[months]
    liq = value.rolling(126, min_periods=100).median().loc[months]
    sma = close.rolling(200, min_periods=200).mean().loc[months]
    mom = (close.shift(21) / close.shift(252) - 1).loc[months]
    del raw_close, value
    test = [d for d in months if d >= START - pd.Timedelta(days=31)]
    ranked = {}
    for day in test:
        ok = (bars.loc[day] >= 260) & (recent.loc[day] > 0) & (close.loc[day] >= MIN_PRICE)
        u = liq.loc[day][ok].dropna().nlargest(UNIVERSE).index
        above = close.loc[day, u] > sma.loc[day, u]
        ranked[day] = mom.loc[day, u][above].dropna().sort_values(ascending=False)
    need = set().union(*[set(r.index[:60]) for r in ranked.values()])
    print(f"{len(need)} stocks need yearly results", flush=True)
    f = download(need)
    f = f[f["item"] != "_checked"].dropna(subset=["end"])
    f["known"] = f["end"] + pd.Timedelta(days=62)               # 31 March results -> known 1 June
    known_tickers = set(f.ticker)

    def last_two(t, item, day):
        g = f[(f.ticker == t) & (f.item == item) & (f.known <= day)].sort_values("end")
        if g.empty:
            return None, None
        return g.value.iloc[-1], (g.value.iloc[-2] if len(g) > 1 else None)

    def filt(test_fn):
        def pick(day):
            out = []
            for t in ranked[day].index:
                if t in known_tickers and not test_fn(t, day):
                    continue
                out.append(t)
                if len(out) == N:
                    break
            return out
        return pick

    prof = lambda t, d: (lambda v: v[0] is None or v[0] > 0)(last_two(t, "net_income", d))
    cash = lambda t, d: (lambda v: v[0] is None or v[0] > 0)(last_two(t, "op_cash", d))
    grow = lambda t, d: (lambda v: v[0] is None or v[1] is None or v[0] >= v[1])(last_two(t, "revenue", d))
    versions = {"base (paper job)": lambda d: ranked[d].index[:N].tolist(),
                "C1 drop loss-makers": filt(prof), "C2 drop negative cash flow": filt(cash),
                "C3 drop shrinking sales": filt(grow),
                "C4 strict (C1+C2+C3)": filt(lambda t, d: prof(t, d) and cash(t, d) and grow(t, d))}
    rows, base, removed = [], None, {}
    for k, fn in versions.items():
        sim = simulate(fn, close, opn, test, PER)
        r = sim["net"] / CAPITAL
        base = r if base is None else base
        d = r - base
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std() > 0 else float("nan")
        eq = (1 + r).cumprod()
        rows.append({"version": k, "months": len(r), "total %": round((eq.iloc[-1] - 1) * 100, 1),
                     "per year %": round((eq.iloc[-1] ** (12 / len(r)) - 1) * 100, 1),
                     "worst fall %": round((eq / eq.cummax() - 1).min() * 100), "t vs base": round(t, 2),
                     "picks changed vs base / month": round(
                         sum(len(set(fn(dd)) - set(ranked[dd].index[:N])) for dd in test[:-1]) / (len(test) - 1), 1)})
    text = "\n".join([f"Part C: India momentum + fundamentals filter (ROUGH: {test[0].date()} to {test[-2].date()}, "
                      f"Yahoo yearly results, {len(known_tickers)} stocks with numbers)", "",
                      pd.DataFrame(rows).to_string(index=False),
                      "\nOnly ~2.5 years: a difference here is not proof. 'picks changed' shows how often the filter "
                      "actually removed a momentum pick."])
    print(text)
    with open(os.path.join(HERE, "logs", "india_fundamentals.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
