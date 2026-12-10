"""Part B: Qlib-style machine-learning stock ranking vs our plain momentum rule.

Each month-end, for every stock in the universe, 13 price/volume features (the kind Qlib's Alpha158
uses): returns over 1 / 3 / 6-1 / 12-1 / 12 months, 1- and 12-month volatility, worst day of the month,
distance from the 52-week high, price vs 50- and 200-day averages, liquidity, and the share of up days.
Each feature is turned into a rank within that month (0-1), so markets and years are comparable.
Target: next month's return rank.

Model: gradient-boosted trees (scikit-learn HistGradientBoosting, the same family as Qlib's default
LightGBM), settings fixed in advance. Walk-forward: retrained every January on all earlier months only,
first 5 years used for training only. So every tested month is "unseen" by the model.

Versions (top 20, equal money, monthly, same costs as each market's momentum test):
  base  momentum top 20 above the 200-day average (our current rule)
  B1    ML top 20 from the whole universe
  B2    ML top 20 from stocks above the 200-day average (same entry gate as base)
  B3    momentum top 40 above the 200-day average, ML picks the best 20 of them

Markets:  india  200 most traded NSE stocks each month (swing_data/prices_all.pkl), Rs 5 lakh
          us     S&P 500 members on that date (us_daily/prices.pkl)

Run:  python ml_rank_test.py india     -> logs/ml_rank_india.txt
      python ml_rank_test.py us        -> logs/ml_rank_us.txt
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
N = 20
TRAIN_YEARS = 5
FEATS = ["r1", "r3", "r6_1", "r12_1", "r12", "vol1", "vol12", "worst1", "hi", "s50", "s200", "liq", "up"]


def features(c, v, months):
    take = lambda df: df.loc[months].astype("float32")
    F = {"r1": take(c / c.shift(21) - 1), "r3": take(c / c.shift(63) - 1),
         "r6_1": take(c.shift(21) / c.shift(126) - 1), "r12_1": take(c.shift(21) / c.shift(252) - 1),
         "r12": take(c / c.shift(252) - 1)}
    dr = c.pct_change(fill_method=None)
    F["vol1"] = take(dr.rolling(21, min_periods=15).std())
    F["vol12"] = take(dr.rolling(252, min_periods=200).std())
    F["worst1"] = take(dr.rolling(21, min_periods=15).min())
    F["up"] = take((dr > 0).astype("float32").rolling(252, min_periods=200).mean())
    del dr
    F["hi"] = take(c / c.rolling(252, min_periods=200).max())
    F["s50"] = take(c / c.rolling(50, min_periods=50).mean())
    F["s200"] = take(c / c.rolling(200, min_periods=200).mean())
    F["liq"] = take(np.log1p(v.rolling(126, min_periods=100).median()))
    return F


def next_returns(close, opn, months):
    """Return from the open after each month-end to the open after the next month-end."""
    idx = close.index
    out = {}
    for i, day in enumerate(months[:-1]):
        a = idx.get_loc(day) + 1
        b = min(idx.get_loc(months[i + 1]) + 1, len(idx) - 1)
        if a >= len(idx):
            break
        o1, o2 = opn.iloc[a], opn.iloc[b]
        o2 = o2.fillna(close.iloc[b])
        out[day] = (o2 / o1 - 1).where(o1 > 0)
    return pd.DataFrame(out).T


def ml_scores(F, universe, fwd, months):
    """Walk-forward predictions: {month: Series(score)} for the months after the training years."""
    X, Y, M = [], [], []
    for i, day in enumerate(months[:-1]):
        u = universe[day]
        if len(u) < 50:
            continue
        x = pd.DataFrame({f: F[f].loc[day, u] for f in FEATS}).rank(pct=True)
        y = fwd.loc[day, u].rank(pct=True) if day in fwd.index else pd.Series(np.nan, index=u)
        X.append(x.to_numpy(np.float32)); Y.append(y.to_numpy(np.float32)); M.append(np.full(len(u), i))
    X, Y, M = np.vstack(X), np.concatenate(Y), np.concatenate(M)
    first = months[0].year + TRAIN_YEARS
    scores = {}
    for year in range(first, months[-1].year + 1):
        cut = pd.Timestamp(year - 1, 12, 1)                 # target of the training months must be known
        tr = np.array([months[min(i + 1, len(months) - 1)] < cut for i in M]) & ~np.isnan(Y)
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                              min_samples_leaf=200, random_state=0)
        model.fit(X[tr], Y[tr])
        for i, day in enumerate(months[:-1]):
            if day.year != year:
                continue
            sel = M == i
            if sel.any():
                scores[day] = pd.Series(model.predict(X[sel]), index=universe[day])
        print(f"  trained for {year} on {tr.sum():,} stock-months", flush=True)
    return scores


def picks_for(scores, F, universe):
    def base(day):
        u = universe[day]
        ok = F["s200"].loc[day, u] > 1
        return F["r12_1"].loc[day, u][ok].dropna().sort_values(ascending=False).index[:N].tolist()

    def b1(day):
        return scores[day].sort_values(ascending=False).index[:N].tolist()

    def b2(day):
        s = scores[day]
        ok = F["s200"].loc[day, s.index] > 1
        return s[ok.to_numpy()].sort_values(ascending=False).index[:N].tolist()

    def b3(day):
        u = universe[day]
        ok = F["s200"].loc[day, u] > 1
        top = F["r12_1"].loc[day, u][ok].dropna().sort_values(ascending=False).index[:2 * N]
        return scores[day].reindex(top).sort_values(ascending=False).index[:N].tolist()

    return {"base: momentum top 20": base, "B1 ML top 20 (all)": b1,
            "B2 ML top 20 (above 200-day)": b2, "B3 momentum top 40, ML best 20": b3}


def report(name, results, bench, bench_name, split, path):
    base = results["base: momentum top 20"]
    rows = []
    for k, r in {**results, bench_name: bench}.items():
        r = r.reindex(base.index).fillna(0)
        eq = (1 + r).cumprod()
        yrs = len(r) / 12
        d = r - base
        t = d.mean() / (d.std(ddof=1) / math.sqrt(len(d))) if d.std() > 0 else float("nan")
        h1, h2 = r[r.index < split], r[r.index >= split]
        cg = lambda x: ((1 + x).prod() ** (12 / len(x)) - 1) * 100
        rows.append({"version": k, "CAGR %": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1),
                     "worst fall %": round((eq / eq.cummax() - 1).min() * 100),
                     f"CAGR to {split.year - 1}": round(cg(h1), 1), f"CAGR {split.year}+": round(cg(h2), 1),
                     "t vs base": round(t, 2)})
    yr = pd.DataFrame({k: (1 + v.reindex(base.index).fillna(0)).groupby(base.index.year).prod().sub(1).mul(100).round(1)
                       for k, v in {**results, bench_name: bench}.items()})
    text = "\n".join([f"Part B ({name}): ML ranking vs momentum, unseen months {base.index[0].date()} to "
                      f"{base.index[-1].date()}, net of costs",
                      "", pd.DataFrame(rows).to_string(index=False), "\nYear by year, % return", yr.to_string(),
                      "\nKeep an ML version only if it beats the base in both halves and t vs base >= 2."])
    print(text)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def india():
    from momentum_stop_test import CAPITAL, PER, UNIVERSE, load
    from swing_pit_test import MIN_PRICE
    from swing_screener_test import rebalance_days, simulate
    close, raw_close, opn, low, value, nifty = load()
    del low
    months = list(rebalance_days(close))
    bars = raw_close.notna().cumsum().loc[months]
    recent = raw_close.notna().rolling(5, min_periods=1).max().loc[months]
    liq = value.rolling(126, min_periods=100).median().loc[months]
    del raw_close
    universe = {}
    for day in months:
        ok = (bars.loc[day] >= 260) & (recent.loc[day] > 0) & (close.loc[day] >= MIN_PRICE)
        universe[day] = liq.loc[day][ok].dropna().nlargest(UNIVERSE).index.tolist()
    cols = sorted(set().union(*universe.values()))
    close, opn, value = close[cols], opn[cols], value[cols]
    F = features(close, value, months)
    del value
    fwd = next_returns(close, opn, months)
    scores = ml_scores(F, universe, fwd, months)
    test = [d for d in months if d in scores] + [months[-1]]
    results = {}
    for k, fn in picks_for(scores, F, universe).items():
        sim = simulate(fn, close, opn, test, PER)
        results[k] = sim["net"] / CAPITAL
    nc = nifty["Close"]
    bench = pd.Series({d: nc.loc[:test[i + 1]].iloc[-1] / nc.loc[:d].iloc[-1] - 1 for i, d in enumerate(test[:-1])})
    report("India, 200 most traded NSE stocks", results, bench, "hold Nifty 50", pd.Timestamp("2020-01-01"),
           os.path.join(HERE, "logs", "ml_rank_india.txt"))


def us():
    import pickle
    from us_momentum_test import COST, load, members
    close, opn, hist = load()
    with open(os.path.join(HERE, "us_daily", "prices.pkl"), "rb") as fh:
        p = pickle.load(fh)
    value = pd.DataFrame({t: d["Close"] * d["Volume"] for t, d in p.items()}).reindex(close.index)
    del p
    c = close.ffill(limit=5)
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    months = list(ends[(ends >= "2005-12-01") & (ends < c.index[-1])])
    bars = close.notna().cumsum().loc[months]
    universe = {}
    for day in months:
        u = [t for t in members(hist, day) if t in c.columns and t not in ("SPY", "QQQ", "DIA")]
        universe[day] = [t for t in u if bars.at[day, t] >= 260 and pd.notna(c.at[day, t])]
    F = features(c, value, months)
    del value
    fwd = next_returns(close, opn, months)
    scores = ml_scores(F, universe, fwd, months)
    test = [d for d in months if d in scores] + [months[-1]]
    idx = c.index
    results = {}
    for k, fn in picks_for(scores, F, universe).items():
        rows, held = {}, []
        for i, day in enumerate(test[:-1]):
            picks = fn(day)
            r = fwd.loc[day, picks].dropna() if day in fwd.index else pd.Series(dtype=float)
            changed = len(set(picks) ^ set(held)) / N
            rows[idx[idx.get_loc(day) + 1]] = r.sum() / N - COST * changed
            held = picks
        results[k] = pd.Series(rows)
    base_idx = results["base: momentum top 20"].index
    pos = [opn.index.get_loc(d) for d in base_idx] + [len(opn) - 1]
    spy = pd.Series([opn["SPY"].iloc[pos[i + 1]] / opn["SPY"].iloc[pos[i]] - 1 for i in range(len(base_idx))],
                    index=base_idx)
    report("US, S&P 500 members", results, spy, "hold SPY", pd.Timestamp("2019-01-01"),
           os.path.join(HERE, "logs", "ml_rank_us.txt"))


if __name__ == "__main__":
    {"india": india, "us": us}[sys.argv[1] if len(sys.argv) > 1 else "india"]()
