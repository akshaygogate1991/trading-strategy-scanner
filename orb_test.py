"""Opening-range breakout (ORB) from github.com/Jakeschincariol/day-trader-skill, moved to Indian hours.

The skill's rule (US): opening range = first 15 minutes; buy when a 5-minute candle CLOSES above the
range high, entries only in the next 45 minutes; stop at the middle of the range; target 1R (2R in
its guide); flat 5 minutes before the close; long only; at most one trade a day here.

India:  range 09:15-09:30, entries until 10:15, flat at 15:25.
        Bought at the open of the minute after the signal candle closes.
        Stop / target checked minute by minute; if both are inside one minute the stop is taken.

Versions (one change at a time from the skill's rule):
  skill 1R / skill 2R      the rule as written
  no target                stop at the middle, otherwise hold to 15:25
  stop at range low        wider stop
  long + short             also sell when a candle closes below the range low
  entries all day          signal allowed until 14:45
  30-min range             range 09:15-09:45, entries until 10:30

Checks
  random   same days, same side, same stop distance and target, but entered at a random 5-minute
           mark in the same entry window. Does waiting for the breakout add anything?
  halves   indices: before / from 2024.  Stocks have only ~6 months, too short to split.
  many versions x markets are tried: a single good row is expected by luck; look for t of 3+
  that holds across markets and halves.

Data    Nifty, Bank Nifty, Sensex index 1-minute, May 2021 - Jul 2026 (index price for futures).
        8 large stocks, 1-minute cash market, Apr - Oct 2026.
Costs   index futures 0.015 % per side; stocks (intraday cash) 0.04 % per side.

Run:  python orb_test.py    -> logs/orb.txt
"""
from __future__ import annotations

import glob
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT = pd.Timestamp("2024-01-01")
REPS = 200
RNG = np.random.default_rng(9)
FLAT = 15 * 60 + 25                                     # minutes since midnight
VERSIONS = {
    "skill 1R": dict(rng=15, until=60, stop="mid", tgt=1.0, side="long"),
    "skill 2R": dict(rng=15, until=60, stop="mid", tgt=2.0, side="long"),
    "no target": dict(rng=15, until=60, stop="mid", tgt=None, side="long"),
    "stop at range low": dict(rng=15, until=60, stop="low", tgt=2.0, side="long"),
    "long + short": dict(rng=15, until=60, stop="mid", tgt=2.0, side="both"),
    "entries all day": dict(rng=15, until=330, stop="mid", tgt=2.0, side="long"),
    "30-min range": dict(rng=30, until=75, stop="mid", tgt=2.0, side="long"),
}


def days_of(m1: pd.DataFrame) -> list[tuple[pd.Timestamp, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Per day: minute-of-day and O, H, L, C arrays (09:15-15:29)."""
    t = m1.index.hour * 60 + m1.index.minute
    m1 = m1[(t >= 555) & (t <= 929)]
    out = []
    for day, g in m1.groupby(m1.index.normalize()):
        if len(g) < 300:
            continue
        mins = (g.index.hour * 60 + g.index.minute).to_numpy()
        out.append((day, mins, *(g[c].to_numpy(float) for c in ("Open", "High", "Low", "Close"))))
    return out


def run_trade(mins, O, H, L, k, side, stop, target):
    """Enter at the open of minute index k; returns exit price."""
    end = np.searchsorted(mins, FLAT)
    if k >= end:
        return None
    lo, hi = L[k:end], H[k:end]
    if side > 0:
        a = lo <= stop
        b = hi >= target if target is not None else np.zeros_like(a)
    else:
        a = hi >= stop
        b = lo <= target if target is not None else np.zeros_like(a)
    ia = np.argmax(a) if a.any() else 10 ** 9
    ib = np.argmax(b) if b.any() else 10 ** 9
    if ia == 10 ** 9 and ib == 10 ** 9:
        return O[end] if end < len(O) else O[-1]
    if ia <= ib:
        j = k + ia
        return (min(O[j], stop) if side > 0 else max(O[j], stop)) if j > k else stop
    j = k + ib
    return (max(O[j], target) if side > 0 else min(O[j], target)) if j > k else target


def plan(mins, O, H, L, C, v):
    """The version's trade for one day: (minute index of entry, side, stop distance in points) or None."""
    r_end = 555 + v["rng"]
    rng = mins < r_end
    if rng.sum() < v["rng"] * 0.8:
        return None, None, None
    hi, lo = H[rng].max(), L[rng].min()
    mid = (hi + lo) / 2
    marks = np.arange(r_end + 5, 555 + v["until"] + 5 + 1, 5)          # 5-minute candle ends
    for e in marks:
        last = np.searchsorted(mins, e) - 1                            # last minute of that candle
        if last < 0 or mins[last] < e - 5:
            continue
        c = C[last]
        side = 1 if c > hi else (-1 if (c < lo and v["side"] == "both") else 0)
        if side:
            k = last + 1
            if k >= len(O):
                return None, None, None
            ent = O[k]
            ref = (mid if v["stop"] == "mid" else (lo if side > 0 else hi))
            dist = (ent - ref) * side
            return (k, side, dist) if dist > 0 else (None, None, None)
    return None, None, None


def random_k(mins, v):
    r_end = 555 + v["rng"]
    marks = np.arange(r_end + 5, 555 + v["until"] + 5 + 1, 5)
    e = RNG.choice(marks)
    return np.searchsorted(mins, e)


def market(name, days, cost, lot):
    rows, rand_tot = [], {}
    for vn, v in VERSIONS.items():
        tr = []
        for day, mins, O, H, L, C in days:
            k, side, dist = plan(mins, O, H, L, C, v)
            if k is None:
                continue
            ent = O[k]
            stop = ent - side * dist
            tgt = ent + side * dist * v["tgt"] if v["tgt"] else None
            px = run_trade(mins, O, H, L, k, side, stop, tgt)
            if px is None:
                continue
            gross = (px - ent) * side
            net = gross - cost * (ent + px)
            tr.append((day, side, ent, dist, net))
        if not tr:
            rows.append({"version": vn, "trades": 0})
            continue
        t = pd.DataFrame(tr, columns=["day", "side", "ent", "dist", "net"])
        # random entries: same day, side, stop distance and R target, random 5-minute mark in the window
        lookup = {d[0]: d for d in days}
        sims = np.zeros(REPS)
        for r in range(REPS):
            s = 0.0
            for day, side, _, dist, _ in tr:
                _, mins, O, H, L, C = lookup[day]
                k = random_k(mins, v)
                if k >= len(O):
                    continue
                ent = O[k]
                stop = ent - side * dist
                tgt = ent + side * dist * v["tgt"] if v["tgt"] else None
                px = run_trade(mins, O, H, L, k, side, stop, tgt)
                if px is not None:
                    s += (px - ent) * side - cost * (ent + px)
            sims[r] = s
        rup = t.net * lot
        tv = t.net.mean() / (t.net.std(ddof=1) / math.sqrt(len(t))) if len(t) > 2 else float("nan")
        first = t.day < SPLIT
        r_mult = t.net / t.dist
        rows.append({"version": vn, "trades": len(t), "win %": round((t.net > 0).mean() * 100, 1),
                     "avg R": round(r_mult.mean(), 3), "avg net %": round((t.net / t.ent).mean() * 100, 3),
                     "t": round(tv, 2), "Rs/lot total": round(rup.sum()),
                     "before 2024": round(rup[first].sum()) if first.any() else None,
                     "2024 on": round(rup[~first].sum()),
                     "random avg Rs": round(sims.mean() * lot), "random as good %": round((sims >= t.net.sum()).mean() * 100)})
    span = f"{days[0][0].date()} to {days[-1][0].date()}, {len(days)} days"
    unit = f"lot {lot}" if lot > 1 else "1 share (Rs columns are per share)"
    return [f"\n=== {name}: {span}, {unit}, cost {cost * 100:.3f} % per side", pd.DataFrame(rows).to_string(index=False)]


def main():
    lots = json.load(open(os.path.join(HERE, "hf_data", "lots.json")))
    lines = ["Opening-range breakout (day-trader-skill rule, Indian hours). Net of costs. "
             "random as good = share of random-time entries (same day, side, stop size, target) with at least the same total; "
             "under 5 % = the breakout timing helps."]
    for sym in ("NIFTY", "BANKNIFTY", "SENSEX"):
        d = pd.read_parquet(os.path.join(HERE, "hf_data", "index", f"{sym}.parquet"))
        d = d.drop_duplicates("timestamp").set_index(pd.to_datetime(d["timestamp"]).dt.tz_localize(None).values).sort_index()
        d = d.rename(columns=str.capitalize)[["Open", "High", "Low", "Close"]]
        lines += market(sym, days_of(d), 0.00015, lots.get(sym, 1))
        print(lines[-1][:200], flush=True)
    for f in sorted(glob.glob(os.path.join(HERE, "nifty_fut_data", "EQ_*_180d.csv"))):
        sym = os.path.basename(f).split("_")[1]
        d = pd.read_csv(f, parse_dates=["ts"]).drop_duplicates("ts").set_index("ts").sort_index()
        lines += market(sym, days_of(d), 0.0004, 1)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "orb.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
