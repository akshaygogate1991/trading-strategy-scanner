"""A coded version of Goverdhan Gajjala's Bull Flag setup on US small-cap gappers. Does it beat luck?

His real trading is discretionary (news, float, reading the tape); this tests only the mechanical core,
with every number fixed BEFORE looking at results:

  stocks    each day's 10 biggest gap-ups (open >= 15 % above yesterday's close, $1-$20; fetch_gappers.py),
            and only if $1 million or more traded in the first 15 minutes (he needs liquidity)
  chart     5-minute candles built from 1-minute data; 9 and 21 EMA of the day
  setup     impulse: 2 green 5-min candles in a row, the second closing higher on at least as much
            volume, together up >= 4 %;
            flag: then 1-3 candles that make no new high, each on less volume than the 2nd impulse
            candle, giving back no more than half the impulse; 9 EMA above 21 EMA and rising
  entry     buy when price trades above the high of the last flag candle, within the next 2 candles
            (cancelled if price first falls below the flag low); signals 09:45-15:00 only
  stop      the flag low. Risk must be 1-15 % of price.
  exit      half at 2R ("sell part into the push"), the rest when a 5-min candle closes below the
            9 EMA; whatever is left goes at 15:55. Up to 3 trades per stock per day.
  sizing    his rule: risk 0.25 % of the account per trade (also shown at 1 %).
  costs     small caps have wide spreads: 0.10 % per side main, 0.25 % and 0.50 % as checks.

Checks
  random    same stock, same day, same risk %, same exits, but entering at a random 5-minute candle:
            does the pattern matter, or is it just "trade gappers"? (random as good % under 5 = real)
  gappers   plain "buy every gapper at 09:45, sell at 15:55" to show which way gappers drift.
  years     year by year.

Run:  python gajjala_test.py      -> logs/gajjala.txt   (after python fetch_gappers.py)
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COSTS = (0.0010, 0.0025, 0.0050)
REPS = 100
RNG = np.random.default_rng(7)
OPEN, FLAT = 570, 955                              # 09:30, 15:55 (minutes of the day)
FIRST_BIN, LAST_BIN = 3, 66                        # 5-min candles from 09:45 to 15:00
MAX_TRADES = 3


def prepare(g: pd.DataFrame):
    g = g.sort_values("ts")
    mins = (g.ts.dt.hour * 60 + g.ts.dt.minute).to_numpy()
    d = dict(mins=mins, O=g.open.to_numpy(float), H=g.high.to_numpy(float), L=g.low.to_numpy(float),
             C=g.close.to_numpy(float), V=g.volume.to_numpy(float))
    if len(mins) < 60 or (d["C"] * d["V"])[mins < OPEN + 15].sum() < 1e6:
        return None
    b = (mins - OPEN) // 5
    ub, first = np.unique(b, return_index=True)
    last = np.r_[first[1:] - 1, len(b) - 1]
    d.update(bin=b, ub=ub, first=first, last=last,
             O5=d["O"][first], C5=d["C"][last], V5=np.add.reduceat(d["V"], first),
             H5=np.maximum.reduceat(d["H"], first), L5=np.minimum.reduceat(d["L"], first))
    d["E9"] = pd.Series(d["C5"]).ewm(span=9, adjust=False).mean().to_numpy()
    d["E21"] = pd.Series(d["C5"]).ewm(span=21, adjust=False).mean().to_numpy()
    return d


def manage(d, k, entry, stop, entry5):
    """Run the exits from minute k. Returns (gross R, last 5-min index used)."""
    risk = entry - stop
    tgt, left, got = entry + 2 * risk, 1.0, 0.0
    O, H, L, C, mins = d["O"], d["H"], d["L"], d["C"], d["mins"]
    for t in range(k, len(mins)):
        j5 = int(np.searchsorted(d["first"], t, side="right") - 1)
        if mins[t] >= FLAT:
            return got + left * (O[t] - entry) / risk, j5
        if L[t] <= stop:                                       # stop first if both in one minute
            px = min(O[t], stop) if t > k else stop
            px = (px + L[t]) / 2                               # small caps slip through stops: halfway to the low
            return got + left * (px - entry) / risk, j5
        if left == 1.0 and H[t] >= tgt:
            px = tgt if t == k else max(O[t], tgt)
            got += 0.5 * (px - entry) / risk
            left = 0.5
        if t == d["last"][j5] and j5 > entry5 and d["C5"][j5] < d["E9"][j5]:
            return got + left * (C[t] - entry) / risk, j5
    return got + left * (C[-1] - entry) / risk, len(d["ub"]) - 1


def signals(d):
    """Bull flag trades for one stock-day: list of (gross R, risk fraction, entry 5-min index)."""
    O5, H5, L5, C5, V5, E9, E21, ub = (d[x] for x in ("O5", "H5", "L5", "C5", "V5", "E9", "E21", "ub"))
    out, j = [], 2
    while j < len(ub) - 1 and len(out) < MAX_TRADES:
        done = False
        for n in (1, 2, 3):                                     # flag length
            i2 = j - n
            i1 = i2 - 1
            if i1 < 0 or not (FIRST_BIN <= ub[j] <= LAST_BIN):
                continue
            imp = C5[i1] > O5[i1] and C5[i2] > O5[i2] and C5[i2] > C5[i1] and V5[i2] >= V5[i1]
            if not imp or C5[i2] / O5[i1] - 1 < 0.04:
                continue
            fl = slice(i2 + 1, j + 1)
            half = O5[i1] + 0.5 * (H5[i2] - O5[i1])
            if (H5[fl] > H5[i2]).any() or (V5[fl] >= V5[i2]).any() or L5[fl].min() < half:
                continue
            if not (E9[j] > E21[j] and E9[j] > E9[i1]):
                continue
            trig, stop = H5[j], L5[fl].min()
            if not (0.01 <= (trig - stop) / trig <= 0.15):
                continue
            # entry window: the next 2 five-minute candles
            a = d["first"][j + 1]
            z = d["last"][min(j + 2, len(ub) - 1)]
            for t in range(a, z + 1):
                if d["L"][t] < stop and d["H"][t] < trig:
                    break                                       # fell through the flag low first
                if d["H"][t] >= trig:
                    entry = max(d["O"][t], trig)
                    if entry <= stop:
                        break
                    r, jx = manage(d, t, entry, stop, int(np.searchsorted(d["first"], t, side="right") - 1))
                    out.append((r, (entry - stop) / entry, int(np.searchsorted(d["first"], t, side="right") - 1)))
                    j = jx                                      # look again after this trade
                    done = True
                    break
            if done:
                break
        j += 1
    return out


def random_trade(d, risk_frac):
    lo = int(np.searchsorted(d["ub"], FIRST_BIN))
    hi = int(np.searchsorted(d["ub"], LAST_BIN, side="right"))
    if hi <= lo:
        return None
    j5 = int(RNG.integers(lo, hi))
    k = d["first"][j5]
    entry = d["O"][k]
    return manage(d, k, entry, entry * (1 - risk_frac), j5)[0]


def net(r_gross, risk_frac, cost):
    return r_gross - 2 * cost / risk_frac                       # costs in R units


def tstat(x):
    x = np.asarray(x)
    return x.mean() / (x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else float("nan")


def growth(rs, risk):
    return (np.prod(1 + risk * np.asarray(rs)) - 1) * 100


def main():
    files = sorted(glob.glob(os.path.join(HERE, "us_gappers", "min", "*.parquet")))
    if not files:
        raise SystemExit("No us_gappers/min data yet: run python fetch_gappers.py first")
    trades, rand, drift, used = [], [], [], 0
    for f in files:
        day = pd.Timestamp(os.path.basename(f)[:10])
        df = pd.read_parquet(f)
        for sym, g in df.groupby("sym"):
            d = prepare(g)
            if d is None:
                continue
            used += 1
            k = int(np.searchsorted(d["mins"], OPEN + 15))
            e = int(np.searchsorted(d["mins"], FLAT))
            if k < len(d["O"]):
                exit_px = d["O"][e] if e < len(d["O"]) else d["C"][-1]
                drift.append((day, exit_px / d["O"][k] - 1))
            for r, rf, _ in signals(d):
                trades.append((day, sym, r, rf))
                rand.append([random_trade(d, rf) for _ in range(REPS)])
    lines = [f"Coded Bull Flag on US small-cap gappers: {used:,} stock-days with $1m+ traded in the first 15 min, "
             f"{len(files)} trading days."]
    if not trades:
        lines.append("No trades found.")
    else:
        t = pd.DataFrame(trades, columns=["day", "sym", "R", "risk"])
        R = np.array(rand, dtype=float)                         # trades x REPS (gross R)
        rows = []
        for c in COSTS:
            nr = net(t.R.to_numpy(), t.risk.to_numpy(), c)
            rr = np.nan_to_num(R) - (2 * c / t.risk.to_numpy())[:, None]
            rows.append({"cost / side %": c * 100, "trades": len(t), "win %": round((nr > 0).mean() * 100, 1),
                         "avg R": round(nr.mean(), 3), "t": round(tstat(nr), 2), "total R": round(nr.sum(), 1),
                         "random avg R": round(rr.mean(), 3),
                         "random as good %": round((rr.sum(axis=0) >= nr.sum()).mean() * 100),
                         "account % at 0.25 % risk": round(growth(nr, 0.0025), 1),
                         "account % at 1 % risk": round(growth(nr, 0.01), 1)})
        lines += ["", pd.DataFrame(rows).to_string(index=False),
                  f"\nmedian risk per trade {t.risk.median() * 100:.1f} % of price "
                  f"(so 0.10 % cost a side = {2 * 0.001 / t.risk.median():.2f} R a trade)"]
        t["net R"] = net(t.R.to_numpy(), t.risk.to_numpy(), COSTS[0])
        y = t.groupby(t.day.dt.year)["net R"].agg(trades="count", avg_R="mean", total_R="sum")
        y["account % at 0.25 %"] = t.groupby(t.day.dt.year)["net R"].apply(lambda x: growth(x, 0.0025))
        lines += ["\nYear by year (0.10 % cost a side)", y.round(2).to_string()]
    if drift:
        dr = pd.DataFrame(drift, columns=["day", "r"])
        lines += [f"\nBuy every gapper at 09:45, sell 15:55: avg {dr.r.mean() * 100:.2f} % a trade before costs, "
                  f"up on {(dr.r > 0).mean() * 100:.0f} % of days ({len(dr):,} stock-days)."]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "gajjala.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
