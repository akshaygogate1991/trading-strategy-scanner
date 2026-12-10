"""US day-trading rules with a $100 budget: do any of them make money after costs?

Every trade uses the full $100 (fractional shares), opened and closed the same day. Long only by default,
because a $100 account (and INDmoney) cannot short; long + short is shown separately.

Rules (all from published sources, settings fixed before looking at the data)
  orb15 1R / 2R   day-trader-skill: range 09:30-09:45, buy on the first 5-minute close above it
                  until 10:30, stop at the middle of the range, target 1R / 2R, flat at 15:55.
  orb5            Zarattini, Barbon & Aziz (2023) "Can day trading really be profitable?": first 5-minute
                  candle up -> buy at 09:35, stop at its low, target 10R, else flat at 15:55.
                  (down candle -> short in the long + short version)
  momentum        Gao, Han, Li & Zhou (2018) "Market intraday momentum": if the move from yesterday's close
                  to 10:00 is up, buy at 15:30 and sell at 15:59; (down -> short in long + short).
  open-close      buy at the open, sell at 15:59 every day: the plain benchmark.

Checks
  random   orb15: same days and stop size at a random 5-minute mark in the entry window.
           orb5 / momentum: same days and trade, but a random side (long + short) or random days (long).
  halves   2016-2020 and 2021 on.
  pooled   all symbols together: does a rule work broadly, or only on a lucky few?
Costs      0.02 % per side (spread + slippage); Alpaca charges no commission. INDmoney's real costs
           (currency conversion, remittance) are extra and not included.
Data       Alpaca 1-minute SIP candles, adjusted, from fetch_us_data.py. Today's big stocks only
           (survivors), which flatters long rules.

Run:  python us_day_test.py    -> logs/us_day.txt
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT = pd.Timestamp("2021-01-01")
COST = 0.0002
BUDGET = 100
REPS = 50
RNG = np.random.default_rng(16)
OPEN, FLAT, LAST = 570, 955, 959                         # 09:30, 15:55, 15:59 (minutes of the day)


def load(path):
    files = sorted(glob.glob(os.path.join(path, "*.parquet"))) if os.path.isdir(path) else [path]
    d = pd.concat([pd.read_parquet(f) for f in files])
    d = d.dropna(subset=["open", "high", "low", "close"]).drop_duplicates("ts").sort_values("ts")
    out, prev_close = [], None
    for day, g in d.groupby(d.ts.dt.normalize()):
        mins = (g.ts.dt.hour * 60 + g.ts.dt.minute).to_numpy()
        if len(g) < 370 or mins[0] > OPEN + 2 or mins[-1] < LAST - 2:
            prev_close = float(g.close.iloc[-1])
            continue
        out.append(dict(day=day, mins=mins, O=g.open.to_numpy(float), H=g.high.to_numpy(float),
                        L=g.low.to_numpy(float), C=g.close.to_numpy(float), prev=prev_close))
        prev_close = float(g.close.iloc[-1])
    return out


def at(d, minute):
    """Index of the first candle at or after `minute`."""
    return int(np.searchsorted(d["mins"], minute))


def path_exit(d, k, side, stop, target, end_min=FLAT):
    """Enter at the open of candle k; stop first if both are hit in one minute. Returns the exit price."""
    end = at(d, end_min)
    if k >= end:
        return None
    O, H, L = d["O"], d["H"], d["L"]
    lo, hi = L[k:end], H[k:end]
    a = (lo <= stop) if side > 0 else (hi >= stop)
    b = ((hi >= target) if side > 0 else (lo <= target)) if target is not None else np.zeros_like(a)
    ia = int(np.argmax(a)) if a.any() else None
    ib = int(np.argmax(b)) if b.any() else None
    if ia is None and ib is None:
        return O[end] if end < len(O) else d["C"][-1]
    if ib is None or (ia is not None and ia <= ib):
        j = k + ia
        return (min(O[j], stop) if side > 0 else max(O[j], stop)) if j > k else stop
    j = k + ib
    return (max(O[j], target) if side > 0 else min(O[j], target)) if j > k else target


def ret(entry, exit_, side):
    return (exit_ / entry - 1) * side - 2 * COST


# ---------------------------------------------------------------- rules: return (k, side, stop_dist, target_R) or None

def orb15(d, R, both=False):
    mins, H, L, C = d["mins"], d["H"], d["L"], d["C"]
    r = mins < OPEN + 15
    if r.sum() < 12:
        return None
    hi, lo = H[r].max(), L[r].min()
    mid = (hi + lo) / 2
    for e in range(OPEN + 20, OPEN + 60 + 1, 5):
        last = at(d, e) - 1
        if last < 0 or mins[last] < e - 5:
            continue
        side = 1 if C[last] > hi else (-1 if both and C[last] < lo else 0)
        if side:
            k = last + 1
            dist = (d["O"][k] - mid) * side
            return (k, side, dist, R) if dist > 0 else None
    return None


def orb5(d, both=False):
    k = at(d, OPEN + 5)
    if k < 3 or d["mins"][k] != OPEN + 5:
        return None
    first_o, first_c = d["O"][0], d["C"][k - 1]
    hi, lo = d["H"][:k].max(), d["L"][:k].min()
    side = 1 if first_c > first_o else (-1 if both and first_c < first_o else 0)
    if not side:
        return None
    dist = (d["O"][k] - (lo if side > 0 else hi)) * side
    return (k, side, dist, 10.0) if dist > 0 else None


def momentum(d, both=False):
    if d["prev"] is None:
        return None
    k10, k1530 = at(d, OPEN + 30), at(d, 930)
    if k10 >= len(d["O"]) or k1530 >= len(d["O"]) or d["mins"][k1530] != 930:
        return None
    first = d["O"][k10] / d["prev"] - 1
    side = 1 if first > 0 else (-1 if both and first < 0 else 0)
    return (k1530, side, None, None) if side else None


def open_close(d, both=False):
    return (0, 1, None, None)


RULES = {"orb15 1R": lambda d, b: orb15(d, 1.0, b), "orb15 2R": lambda d, b: orb15(d, 2.0, b),
         "orb5 10R": orb5, "momentum": momentum, "open-close": open_close}


def settle(d, k, side, dist, R):
    entry = d["O"][k]
    if dist is None:                                     # time exit only (momentum, open-close): sell at 15:59 close
        return ret(entry, d["C"][-1], side)
    stop = entry - side * dist
    tgt = entry + side * dist * R
    x = path_exit(d, k, side, stop, tgt)
    return None if x is None else ret(entry, x, side)


def random_once(name, d, k, side, dist, R, both):
    if name.startswith("orb15"):                         # random time, same side and stop size
        k = at(d, RNG.choice(np.arange(OPEN + 20, OPEN + 61, 5)))
        if k >= len(d["O"]):
            return None
        return settle(d, k, side, dist, R)
    if both:                                             # random side, same day and stop size
        return settle(d, k, RNG.choice([-1, 1]), dist, R)
    return None


def long_any_day(name, d):
    """The long trade this rule would make on any day, whatever the signal (for the random-day check)."""
    if name == "momentum":
        k = at(d, 930)
        return ret(d["O"][k], d["C"][-1], 1) if k < len(d["O"]) and d["mins"][k] == 930 else None
    if name == "orb5 10R":
        k = at(d, OPEN + 5)
        if k < 3 or k >= len(d["O"]):
            return None
        dist = d["O"][k] - d["L"][:k].min()
        return settle(d, k, 1, dist, 10.0) if dist > 0 else None
    return ret(d["O"][0], d["C"][-1], 1)                 # open-close


def run(name, days, both):
    rows = []
    for d in days:
        p = RULES[name](d, both)
        if p is None:
            continue
        r = settle(d, *p)
        if r is not None:
            rows.append((d["day"], r, d, p))
    return rows


def summary(name, rows, both, all_days):
    if not rows:
        return {"rule": name, "trades": 0}
    r = np.array([x[1] for x in rows])
    days = pd.DatetimeIndex([x[0] for x in rows])
    first = days < SPLIT
    t = r.mean() / (r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 2 and r.std() > 0 else float("nan")
    # random comparison
    if name.startswith("orb15") or both:
        sims = []
        for _ in range(REPS):
            s = [random_once(name, d, *p, both) for _, _, d, p in rows]
            sims.append(sum(x for x in s if x is not None))
        rand = np.array(sims)
    else:                                                # long only, no stop choice: same number of random days
        pool = np.array([x for x in (long_any_day(name, d) for d in all_days) if x is not None])
        rand = RNG.choice(pool, (REPS, len(r))).sum(axis=1) if len(pool) else np.zeros(REPS)
    years = (days.max() - days.min()).days / 365.25 or 1
    return {"rule": name, "trades": len(r), "win %": round((r > 0).mean() * 100, 1),
            "avg net %": round(r.mean() * 100, 3), "t": round(t, 2),
            "$ total on $100": round(r.sum() * BUDGET, 1), "$ a year": round(r.sum() * BUDGET / years, 1),
            "2016-20 $": round(r[first].sum() * BUDGET, 1), "2021+ $": round(r[~first].sum() * BUDGET, 1),
            "random $": round(rand.mean() * BUDGET, 1), "random as good %": round((rand >= r.sum()).mean() * 100)}


def main():
    files = sorted(p for p in glob.glob(os.path.join(HERE, "us_data", "*")) if os.path.isdir(p))
    if not files:
        raise SystemExit("No us_data/*.parquet yet: run python fetch_us_data.py first")
    lines = [f"US day trading on $100 per trade, net of {COST * 100:.2f} % per side. random as good = share of random "
             "versions (see top of file) with at least the same total; under 5 % = better than luck."]
    pooled = {}
    for f in files:
        sym = os.path.basename(f)
        days = load(f)
        if len(days) < 200:
            continue
        rows = []
        for both in (False, True):
            for name in RULES:
                if both and name == "open-close":
                    continue
                res = run(name, days, both)
                pooled.setdefault((name, both), []).extend((sym, x[0], x[1]) for x in res)
                rows.append({"side": "long+short" if both else "long", **summary(name, res, both, days)})
        lines += [f"\n=== {sym}: {days[0]['day'].date()} to {days[-1]['day'].date()}, {len(days)} days",
                  pd.DataFrame(rows).to_string(index=False)]
        print(lines[-2], flush=True)
    out = []
    for (name, both), xs in pooled.items():
        p = pd.DataFrame(xs, columns=["sym", "day", "r"])
        per = p.groupby("sym").r.sum()
        daily = p.groupby("day").r.mean()
        t = daily.mean() / (daily.std(ddof=1) / math.sqrt(len(daily)))
        first = p.day < SPLIT
        out.append({"rule": name, "side": "long+short" if both else "long", "trades": len(p),
                    "win %": round((p.r > 0).mean() * 100, 1), "avg net %": round(p.r.mean() * 100, 3),
                    "t (by day)": round(t, 2), "symbols positive": f"{(per > 0).sum()}/{len(per)}",
                    "avg 2016-20 %": round(p.r[first].mean() * 100, 3), "avg 2021+ %": round(p.r[~first].mean() * 100, 3)})
    lines += ["\n=== ALL SYMBOLS POOLED", pd.DataFrame(out).to_string(index=False),
              "\nOn $100 a trade, an average of +0.05 % is 5 cents a trade. Many rules x symbols are tried, "
              "so a few will look good by luck; trust only a rule that is positive pooled, in both halves, "
              "and beats random."]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "logs", "us_day.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
