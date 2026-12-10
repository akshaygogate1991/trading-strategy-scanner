"""Instagram reel: buy when price is at the 200 EMA and RSI(10) is above 50. Does it make money?

The reel gives the entry only, shown on daily charts, and no exit or stop. So:

  entries   cross     close moves from below to above the 200 EMA, RSI(10) > 50  (the reel's examples)
            near      close 0-2 % above the 200 EMA, RSI(10) > 50                (the reel's wording)
            cross_all the same cross with no RSI rule                            (what does RSI add?)
            cross_low the same cross with RSI(10) <= 50                          (what does RSI add?)
  exits     ema       first close below the 200 EMA
            20d/60d/120d  hold that many trading days
            s10t20, s5t15  stop 10 % / target 20 %, stop 5 % / target 15 % (stop first if both in one candle)
  trading   signal at the close, bought at the next open; long only; one trade at a time per stock.
  costs     stocks: delivery charges + slippage as in the momentum tests, on Rs 25,000 a stock
            indices: 0.015 % per side (futures), no rollover cost.

  checks    random   the same number of trades per stock on random days above the 200 EMA, same exit.
                     Is the entry itself worth anything, or is it just "owning stocks in an uptrend"?
            hold     long/flat portfolio against simply holding the same stocks (6 % a year on idle money)
            halves   before 2020 and from 2020; a real rule should work in both
            many rows are tried, so look for a t of about 3+ and agreement, not the single best row.

  markets   Nifty, Bank Nifty, Sensex (Yahoo daily, no dividends).
            Nifty 50: today's list, so it contains only survivors (flatters every rule and the hold).
            Top 200: the 200 most traded stocks at each date, so a stock counts only while it was big.
            Companies delisted before today are still missing.

Run:  python ema200_rsi_test.py     -> logs/ema200_rsi.txt
"""
from __future__ import annotations

import math
import os
import pickle

import numpy as np
import pandas as pd

from swing_screener_test import buy_cost, sell_cost

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT = pd.Timestamp("2020-01-01")
PER = 25_000
IDX_COST = 0.00015
CASH = 0.06
NEAR = 0.02
MAX_HOLD = 250                                           # stop/target trades are closed after a year
REPS = 2000
RNG = np.random.default_rng(200)
ENTRIES = ("cross", "near", "cross_all", "cross_low")
EXITS = ("ema", "20d", "60d", "120d", "s10t20", "s5t15")
NIFTY50 = ["RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "AXISBANK", "KOTAKBANK", "BHARTIARTL",
           "ITC", "LT", "HINDUNILVR", "MARUTI", "SUNPHARMA", "TITAN", "ULTRACEMCO", "BAJFINANCE", "BAJAJFINSV",
           "NTPC", "POWERGRID", "ONGC", "COALINDIA", "TATASTEEL", "JSWSTEEL", "HINDALCO", "M&M", "WIPRO", "HCLTECH",
           "TECHM", "DRREDDY", "CIPLA", "ADANIENT", "ADANIPORTS", "GRASIM", "NESTLEIND", "BRITANNIA", "EICHERMOT",
           "HEROMOTOCO", "BPCL", "TATACONSUM", "APOLLOHOSP", "DIVISLAB", "INDUSINDBK", "SBILIFE", "HDFCLIFE",
           "SHRIRAMFIN", "BAJAJ-AUTO", "TRENT", "BEL", "VEDL"]


def rsi(close: pd.Series, n: int = 10) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


class Series:
    """One market's arrays and signals. allowed = days on which it may be bought (warmed up, in the universe)."""

    def __init__(self, df: pd.DataFrame, cb: float, cs: float, allowed: np.ndarray | None = None):
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df = df[(df.Open > 0) & (df.Close > 0)]
        self.dates = df.index
        self.O, self.H, self.L, self.C = (df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))
        self.cb, self.cs = cb, cs
        close = df["Close"]
        self.ema = close.ewm(span=200, adjust=False, min_periods=200).mean().to_numpy()
        r = rsi(close).to_numpy()
        above = self.C > self.ema
        crossed = above & ~np.roll(above, 1) & ~np.isnan(np.roll(self.ema, 1))
        crossed[0] = False
        self.n = len(close)
        ok = np.arange(self.n) >= 260
        if allowed is not None:
            ok &= allowed
        self.ok, self.above = ok, above
        self.sig = {"cross": crossed & (r > 50) & ok,
                    "near": above & (self.C <= self.ema * (1 + NEAR)) & (r > 50) & ok,
                    "cross_all": crossed & ok,
                    "cross_low": crossed & (r <= 50) & ok}
        # index of the first close below the EMA on or after each day
        below = np.where(~above & ~np.isnan(self.ema))[0]
        self.next_below = np.searchsorted(below, np.arange(self.n))
        self.below = below

    def exit_of(self, i: int, kind: str) -> tuple[int, float]:
        """Trade bought at the open of day i: (day it ends, price it ends at)."""
        last = self.n - 1
        if kind == "ema":
            k = self.next_below[i]
            if k < len(self.below) and self.below[k] + 1 <= last:
                j = self.below[k] + 1
                return j, self.O[j]
            return last, self.C[last]
        if kind.endswith("d"):
            j = i + int(kind[:-1])
            return (j, self.O[j]) if j <= last else (last, self.C[last])
        s, t = {"s10t20": (0.10, 0.20), "s5t15": (0.05, 0.15)}[kind]
        stop, target = self.O[i] * (1 - s), self.O[i] * (1 + t)
        end = min(i + MAX_HOLD, last)
        low, high = self.L[i:end + 1], self.H[i:end + 1]
        a = np.argmax(low <= stop) if (low <= stop).any() else 10 ** 9
        b = np.argmax(high >= target) if (high >= target).any() else 10 ** 9
        if a == 10 ** 9 and b == 10 ** 9:
            return end, self.O[end]
        if a <= b:
            k = i + a
            return k, min(self.O[k], stop) if k > i else stop
        k = i + b
        return k, max(self.O[k], target) if k > i else target

    def net(self, i: int, kind: str) -> tuple[int, float, float]:
        j, px = self.exit_of(i, kind)
        return j, px, px / self.O[i] - 1 - self.cb - self.cs

    def trades(self, entry: str, kind: str) -> list[tuple[int, int, float, float]]:
        out, free = [], 0
        for s in np.where(self.sig[entry])[0]:
            i = s + 1
            if i >= self.n or i < free:
                continue
            j, px, r = self.net(i, kind)
            out.append((i, j, px, r))
            free = j + (0 if j > i else 1)
        return out

    def pool(self, kind: str, cache: dict) -> tuple[np.ndarray, np.ndarray]:
        """Net return of a trade bought the day after every allowed day above the EMA."""
        if kind not in cache:
            days = np.where(self.ok & self.above)[0] + 1
            days = days[days < self.n - 1]
            cache[kind] = (days, np.array([self.net(i, kind)[2] for i in days]))
        return cache[kind]

    def daily(self, trades) -> tuple[np.ndarray, np.ndarray]:
        """Daily return of this market while following the trades, and the days invested."""
        ret, pos = np.zeros(self.n), np.zeros(self.n, bool)
        prev = np.roll(self.C, 1)
        for i, j, px, _ in trades:
            pos[i:j + 1] = True
            if i == j:
                ret[i] += px / self.O[i] - 1 - self.cb - self.cs
                continue
            ret[i] += self.C[i] / self.O[i] - 1 - self.cb
            ret[i + 1:j] += self.C[i + 1:j] / prev[i + 1:j] - 1
            ret[j] += px / prev[j] - 1 - self.cs
        return ret, pos


# ---------------------------------------------------------------- markets

def indices() -> dict[str, Series]:
    out = {}
    for name, f in (("NIFTY", "nifty_sheet.csv"), ("BANKNIFTY", "banknifty_daily.csv"), ("SENSEX", "sensex_daily.csv")):
        d = pd.read_csv(os.path.join(HERE, "swing_data", f), parse_dates=["Date"]).set_index("Date").sort_index()
        out[name] = Series(d[["Open", "High", "Low", "Close"]], IDX_COST, IDX_COST)
    return out


def stocks() -> tuple[dict[str, Series], dict[str, Series], dict]:
    with open(os.path.join(HERE, "swing_data", "prices_all.pkl"), "rb") as fh:
        prices = pickle.load(fh)
    prices.pop("^NSEI", None)
    cb, cs = buy_cost(PER) / PER, sell_cost(PER) / PER
    n50 = {t: Series(prices[t + ".NS"], cb, cs) for t in NIFTY50 if t + ".NS" in prices}
    close = pd.DataFrame({t: d["Close"] for t, d in prices.items()}).sort_index()
    value = close * pd.DataFrame({t: d["Volume"] for t, d in prices.items()}).reindex(close.index)
    liq = value.rolling(126, min_periods=100).median()
    liq = liq.where(close >= 20)
    member = liq.rank(axis=1, ascending=False) <= 200
    top = {}
    for t, d in prices.items():
        m = member[t]
        if m.any():
            clean = d.dropna(subset=["Open", "High", "Low", "Close"])
            clean = clean[(clean.Open > 0) & (clean.Close > 0)]
            top[t[:-3]] = Series(clean, cb, cs, m.reindex(clean.index).fillna(False).to_numpy())
    return n50, top, prices


# ---------------------------------------------------------------- scoring

def trade_row(group: dict[str, Series], entry: str, kind: str, caches: dict) -> tuple[dict, dict]:
    all_tr, per = [], {}
    for name, s in group.items():
        tr = s.trades(entry, kind)
        per[name] = tr
        all_tr += [(s.dates[i], s.dates[j], r, j - i) for i, j, _, r in tr]
    t = pd.DataFrame(all_tr, columns=["day", "out", "net", "days"])
    if not len(t):
        return {"entry": entry, "exit": kind, "trades": 0}, per

    def baseline(era) -> tuple[float, float]:
        """Random entries: same count per stock, same era. Returns the average and the share at least as good."""
        total, got, count = np.zeros(REPS), 0.0, 0
        for name, tr in per.items():
            s = group[name]
            rets = [r for i, _, _, r in tr if era(s.dates[i])]
            if not rets:
                continue
            days, pool = s.pool(kind, caches.setdefault(name, {}))
            mask = np.fromiter((era(s.dates[d]) for d in days), bool, len(days))
            if not mask.any():
                continue
            total += RNG.choice(pool[mask], (REPS, len(rets))).sum(axis=1)
            got += sum(rets)
            count += len(rets)
        if not count:
            return float("nan"), float("nan")
        return total.mean() / count * 100, (total >= got).mean() * 100

    rand, share = baseline(lambda d: True)
    r1, _ = baseline(lambda d: d < SPLIT)
    r2, _ = baseline(lambda d: d >= SPLIT)
    first = t.day < SPLIT
    m = t.groupby(t.day.dt.to_period("M")).net.mean()
    tval = m.mean() / (m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 2 and m.std() > 0 else float("nan")
    return {"entry": entry, "exit": kind, "trades": len(t), "days held": round(t.days.mean()),
            "win %": round((t.net > 0).mean() * 100, 1), "avg net %": round(t.net.mean() * 100, 2),
            "t": round(tval, 2), "random avg %": round(rand, 2), "random as good %": round(share),
            "avg <2020": round(t.net[first].mean() * 100, 2) if first.any() else None,
            "rand <2020": round(r1, 2) if r1 == r1 else None,
            "avg 2020+": round(t.net[~first].mean() * 100, 2) if (~first).any() else None,
            "rand 2020+": round(r2, 2) if r2 == r2 else None}, per


def curve_stats(r: pd.Series) -> tuple[float, float]:
    if not len(r):
        return float("nan"), float("nan")
    eq = (1 + r).cumprod()
    years = len(r) / 250
    return (eq.iloc[-1] ** (1 / years) - 1) * 100, (eq / eq.cummax() - 1).min() * 100


def portfolio_row(group: dict[str, Series], per: dict, entry: str, kind: str) -> dict:
    """Equal money in each allowed market each day: follow the rule (idle money earns 6 %) vs just hold it."""
    rule, invested, held = {}, {}, {}
    for name, s in group.items():
        ret, pos = s.daily(per[name])
        prev = np.roll(s.C, 1)
        live = pd.Series(s.ok, index=s.dates).astype(float).replace(0, np.nan)
        rule[name] = pd.Series(ret, index=s.dates) + pd.Series(~pos, index=s.dates) * CASH / 250
        invested[name] = pd.Series(pos, index=s.dates).astype(float)
        hold = pd.Series(s.C / prev - 1, index=s.dates)
        hold.iloc[0] = 0.0
        held[name] = hold * live
        rule[name] = rule[name].where(pos | s.ok)
        invested[name] = invested[name].where(pos | s.ok)
    h = pd.DataFrame(held).mean(axis=1).dropna()
    a = pd.DataFrame(rule).mean(axis=1).reindex(h.index).fillna(0)
    exp = pd.DataFrame(invested).mean(axis=1).reindex(h.index)
    c, d = curve_stats(a)
    hc, hd = curve_stats(h)
    c1, _ = curve_stats(a[a.index < SPLIT])
    h1, _ = curve_stats(h[h.index < SPLIT])
    c2, _ = curve_stats(a[a.index >= SPLIT])
    h2, _ = curve_stats(h[h.index >= SPLIT])
    diff = (a - h).groupby(a.index.to_period("M")).sum()
    tv = diff.mean() / (diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 2 else float("nan")
    return {"entry": entry, "exit": kind, "in market %": round(exp.mean() * 100), "rule CAGR %": round(c, 1),
            "hold CAGR %": round(hc, 1), "rule worst %": round(d), "hold worst %": round(hd),
            "rule <2020": round(c1, 1), "hold <2020": round(h1, 1), "rule 2020+": round(c2, 1),
            "hold 2020+": round(h2, 1), "t vs hold": round(tv, 2)}


def section(title: str, group: dict[str, Series]) -> list[str]:
    caches: dict = {}
    rows, ports = [], []
    for entry in ENTRIES:
        for kind in EXITS:
            row, per = trade_row(group, entry, kind, caches)
            rows.append(row)
            if entry in ("cross", "near") and row["trades"]:
                ports.append(portfolio_row(group, per, entry, kind))
    return [f"\n=== {title} ({len(group)} markets)", "--- each trade, after costs, against random entries with the same exit",
            pd.DataFrame(rows).to_string(index=False), "--- portfolio: follow the rule vs simply hold the same markets",
            pd.DataFrame(ports).to_string(index=False)]


def reel_check(prices: dict, top: dict[str, Series]) -> list[str]:
    """The reel's own examples, and how often its result happens across all signals."""
    out = ["\n=== The reel's examples"]
    s = top.get("SSWL") or Series(prices["SSWL.NS"], 0, 0)
    c = s.C
    full = Series(prices["SSWL.NS"], 0, 0)
    for i in np.where(full.sig["cross"])[0]:
        if i + 1 >= full.n or full.dates[i] < pd.Timestamp("2023-01-01"):
            continue
        ent = full.O[i + 1]
        j = full.exit_of(i + 1, "ema")[0]
        out.append(f"  SSWL {full.dates[i].date()}: bought {ent:.1f}, best close since {full.C[i + 1:].max() / ent * 100 - 100:+.0f} %, "
                   f"now {full.C[-1] / ent * 100 - 100:+.0f} %; exit below EMA {full.dates[j].date()} at "
                   f"{full.net(i + 1, 'ema')[2] * 100:+.1f} %")
    out.append("  MCURE: not in our price data (not checked)." if "MCURE.NS" not in prices else "  MCURE: in the data")
    rows = []
    for name, sr in top.items():
        for i in np.where(sr.sig["cross"])[0] + 1:
            if i >= sr.n - 1:
                continue
            e = sr.O[i]
            hi8, hi250 = sr.H[i:i + 8].max() / e - 1, sr.H[i:i + 250].max() / e - 1
            back = (sr.C[i:i + 20] < sr.ema[i:i + 20]).any()
            rows.append((hi8, hi250, back, sr.net(i, "ema")[2]))
    r = pd.DataFrame(rows, columns=["hi8", "hi250", "back", "net"])
    out += [f"\n=== How often the reel's result happens: {len(r)} cross signals, top 200 stocks",
            f"  +20 % or more at the best price within 8 days:  {(r.hi8 >= .2).mean() * 100:.1f} % of signals",
            f"  +140 % or more at the best price within a year: {(r.hi250 >= 1.4).mean() * 100:.1f} % of signals",
            f"  closed back below the 200 EMA within 20 days:   {r.back.mean() * 100:.1f} % of signals",
            f"  exit below the EMA: {(r.net > 0).mean() * 100:.1f} % made money, median {r.net.median() * 100:+.1f} %, "
            f"average {r.net.mean() * 100:+.1f} %, best 5 % of trades give {r.net[r.net >= r.net.quantile(.95)].sum() / r.net.sum() * 100:.0f} % of the total"]
    return out


def main() -> None:
    n50, top, prices = stocks()
    idx = indices()
    lines = [f"200 EMA + RSI(10) > 50, daily candles. Stocks {min(s.dates[0] for s in n50.values()).date()} to "
             f"{max(s.dates[-1] for s in n50.values()).date()}, costs {(n50['TCS'].cb + n50['TCS'].cs) * 100:.2f} % round trip on stocks, "
             f"{IDX_COST * 200:.3f} % on indices."]
    for name, s in idx.items():
        lines += section(f"{name} {s.dates[0].date()} to {s.dates[-1].date()}", {name: s})
    lines += section("Nifty 50 stocks (today's list)", n50)
    lines += section("Top 200 most traded at each date", top)
    lines += reel_check(prices, top)
    lines += ["\nrandom as good = share of random-entry sets with at least the same total; under 5 % = the entry beats random days above the "
              "200 EMA. t = over entry months. t vs hold = monthly return against holding."]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "ema200_rsi.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
