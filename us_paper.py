"""US stocks paper portfolios (no orders - paper only), for the dashboard's US tab.

Four portfolios, $10,000 each, started on the same day so they can be compared:
  ml    ML top 20: the model (us_ml_model.pkl, Part B "B2") ranks this month's S&P 500 members;
        buy the 20 best-ranked that are above their 200-day average
  mom   momentum top 20: best 12-1 month return, above the 200-day average (plain rule)
  spy   hold SPY (S&P 500 ETF), bought once
  qqq   hold QQQ (Nasdaq-100 ETF), bought once
Backtest 2010-2026 (logs/ml_rank_us.txt): ML 16.8 %/yr (worst fall -19 %), momentum 14.3 % (-31 %),
SPY 14.3 % (-23 %). Not a proven edge: this paper run is the check.

Rules as in the backtest: picks from the previous month-end close, bought / sold at the open of the
first US trading day of the month, equal money, fractional shares, 0.05 % per side. Only the stocks
that change are traded. Not included: INDmoney currency conversion and remittance fees, US tax on
dividends (prices are dividend-adjusted).

Run every weekday after the US close (deploy/us-paper.timer, 22:30 UTC). Prices from Yahoo (free).
Files in paper_data/: us_state.json, us_trades.csv, us.json (dashboard snapshot).

  python us_paper.py              # normal run
  python us_paper.py --dry-run    # show this month's picks, save nothing
  python us_paper.py --data paper_data_us_test --allow-stale   # test run on the latest bar
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import date, datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CAPITAL = 10_000.0
N = 20
COST = 0.0005
MAX_MISSING = 0.05
ETFS = {"spy": "SPY", "qqq": "QQQ"}
NAMES = {"ml": "ML top 20", "mom": "Momentum top 20", "spy": "Hold SPY", "qqq": "Hold QQQ"}
FX = "INR=X"
IST = timezone(timedelta(hours=5, minutes=30))


# ---------------------------------------------------------------- data
def yahoo(symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), 100):
        batch = symbols[i:i + 100]
        yh = [s.replace(".", "-") for s in batch]
        d = yf.download(yh, period=period, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for s, y in zip(batch, yh):
            try:
                x = d[y].dropna(subset=["Close"]) if len(yh) > 1 else d.dropna(subset=["Close"])
            except KeyError:
                continue
            if len(x):
                x.index = pd.to_datetime(x.index).tz_localize(None)
                out[s] = x
    return out


def members() -> tuple[list[str], str]:
    m = pd.read_csv(os.path.join(HERE, "us_members.csv"))
    return m["symbol"].tolist(), str(m["as_of"].iloc[0])


# ---------------------------------------------------------------- state
def load_state(data_dir):
    p = os.path.join(data_dir, "us_state.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    return {"start": None, "fx_start": None, "months": [], "signal_day": None, "history": [],
            "port": {k: {"cash": CAPITAL, "holdings": {}} for k in NAMES}, "picks": {}}


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def log_trades(data_dir, rows):
    if not rows:
        return
    p = os.path.join(data_dir, "us_trades.csv")
    new = not os.path.exists(p)
    with open(p, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def rebalance(key, port, picks, opens, today):
    """Sell dropped stocks and buy new ones at today's open, fractional shares, equal money."""
    trades, keep = [], set(picks)
    for t in list(port["holdings"]):
        if t in keep:
            continue
        h = port["holdings"].pop(t)
        px = opens.get(t) or h["last_px"]
        val = h["qty"] * px
        port["cash"] += val * (1 - COST)
        pnl = val * (1 - COST) - h["cost"]
        trades.append(dict(day=today, portfolio=key, ticker=t, side="SELL", qty=round(h["qty"], 4), price=round(px, 2),
                           value=round(val, 2), charges=round(val * COST, 2), pnl=round(pnl, 2),
                           entry_day=h["entry_day"], entry_px=h["entry_px"]))
    held = sum(h["qty"] * (opens.get(t) or h["last_px"]) for t, h in port["holdings"].items())
    target = (port["cash"] + held) / N
    for t in picks:
        if t in port["holdings"] or not opens.get(t):
            continue
        spend = min(target, port["cash"])
        if spend < 1:
            continue
        px = opens[t]
        qty = spend * (1 - COST) / px
        port["cash"] -= spend
        port["holdings"][t] = dict(qty=qty, entry_day=today, entry_px=round(px, 2), cost=spend, last_px=px)
        trades.append(dict(day=today, portfolio=key, ticker=t, side="BUY", qty=round(qty, 4), price=round(px, 2),
                           value=round(spend, 2), charges=round(spend * COST, 2), pnl="", entry_day=today,
                           entry_px=round(px, 2)))
    return trades


def buy_etf(key, port, sym, px, today):
    qty = port["cash"] * (1 - COST) / px
    port["holdings"][sym] = dict(qty=qty, entry_day=today, entry_px=round(px, 2), cost=port["cash"], last_px=px)
    t = dict(day=today, portfolio=key, ticker=sym, side="BUY", qty=round(qty, 4), price=round(px, 2),
             value=round(port["cash"], 2), charges=round(port["cash"] * COST, 2), pnl="", entry_day=today,
             entry_px=round(px, 2))
    port["cash"] = 0.0
    return [t]


# ---------------------------------------------------------------- picks
def choose(frames, day, model):
    """(ml picks, momentum picks, note) from the close of `day`."""
    from us_ml_model import score
    close = pd.DataFrame({t: d["Close"] for t, d in frames.items()}).sort_index().ffill(limit=5)
    value = pd.DataFrame({t: d["Close"] * d["Volume"] for t, d in frames.items()}).reindex(close.index)
    close, value = close.loc[:day], value.loc[:day]
    bars = close.notna().sum()
    uni = [t for t in close.columns if t not in ETFS.values() and t != FX and bars[t] >= 260
           and pd.notna(close.at[day, t])]
    c = close[uni]
    above = c.iloc[-1] > c.rolling(200, min_periods=200).mean().iloc[-1]
    mom = (c.shift(21) / c.shift(252) - 1).iloc[-1]
    mom_picks = mom[above].dropna().sort_values(ascending=False).index[:N].tolist()
    s = score(model, close, value, day, uni)
    ml_picks = s[above.reindex(s.index).fillna(False).to_numpy()].sort_values(ascending=False).index[:N].tolist()
    return ml_picks, mom_picks, f"{len(uni)} stocks ranked"


# ---------------------------------------------------------------- run
def snapshot(state, today, fx, model):
    ports = []
    for k, name in NAMES.items():
        p = state["port"][k]
        hold = []
        for t, h in sorted(p["holdings"].items()):
            val = h["qty"] * h["last_px"]
            hold.append(dict(ticker=t, qty=round(h["qty"], 4), entry_day=h["entry_day"], entry_px=h["entry_px"],
                             last_px=round(h["last_px"], 2), value=round(val, 2), pnl=round(val - h["cost"], 2),
                             pnl_pct=round((val / h["cost"] - 1) * 100, 2) if h["cost"] else None))
        value = p["cash"] + sum(x["value"] for x in hold)
        ports.append(dict(key=k, name=name, value=round(value, 2), cash=round(p["cash"], 2),
                          total_pnl=round(value - CAPITAL, 2), total_pct=round((value / CAPITAL - 1) * 100, 2),
                          value_inr=round(value * fx, 0) if fx else None,
                          holdings=sorted(hold, key=lambda x: -(x["pnl_pct"] or 0))))
    months, prev = {}, None
    for row in state["history"]:
        months[row["day"][:7]] = row
    out_months = []
    for m, row in sorted(months.items()):
        base = prev or {k: CAPITAL for k in NAMES}
        out_months.append(dict(month=m, **{k: round((row[k] / base[k] - 1) * 100, 2) for k in NAMES},
                               values={k: round(row[k], 2) for k in NAMES}))
        prev = row
    return dict(as_of=today, updated=datetime.now(IST).strftime("%Y-%m-%d %H:%M"), capital=CAPITAL,
                start=state["start"], signal_day=state["signal_day"], usd_inr=round(fx, 2) if fx else None,
                fx_start=state["fx_start"], portfolios=ports, months=out_months,
                picks=state["picks"], model_trained=model.get("trained") if model else None,
                members_as_of=members()[1],
                rule="Each month: S&P 500 members above their 200-day average. ML top 20 = the 20 the model "
                     "ranks best; Momentum top 20 = best 12-1 month return. Bought at the first US trading day's "
                     "open, $10,000 each, fractional shares, 0.05 % a side. SPY and QQQ bought once and held.")


def run(data_dir, dry_run=False, allow_stale=False) -> str:
    from us_ml_model import load_model
    os.makedirs(data_dir, exist_ok=True)
    state = load_state(data_dir)
    syms, _ = members()
    held = sorted({t for p in state["port"].values() for t in p["holdings"]})
    ny_today = datetime.now(timezone(timedelta(hours=-5))).date()      # the run is at 22:30 UTC: same NY date in summer too
    need_picks = dry_run or ny_today.strftime("%Y-%m") not in state["months"]
    frames = yahoo(sorted(set((syms if need_picks else held) + list(ETFS.values()) + [FX])),
                   "2y" if need_picks else "1mo")
    spy = frames.get("SPY")
    if spy is None or not len(spy):
        return "no SPY prices from Yahoo; nothing done"
    today = spy.index[-1].date()
    if not dry_run and not allow_stale and today != ny_today:
        return f"{ny_today}: no US bar for today (weekend, holiday or Yahoo not updated yet); nothing done"
    month = today.strftime("%Y-%m")
    fx = float(frames[FX]["Close"].iloc[-1]) if FX in frames else None
    model = load_model()
    msg = []
    if dry_run or month not in state["months"]:
        missing = [s for s in syms if s not in frames]
        if len(missing) > MAX_MISSING * len(syms):
            return f"{today}: {len(missing)} of {len(syms)} stocks came back without prices; not rebalancing, will retry"
        idx = spy.index
        signal = max(d for d in idx if d.date() < today.replace(day=1)) if not dry_run else idx[-1]
        ml, mom, note = choose(frames, signal, model)
        if dry_run:
            return (f"picks from {signal.date()} ({note}):\n  ML:       " + ", ".join(ml)
                    + "\n  Momentum: " + ", ".join(mom))
        opens = {t: float(d["Open"].iloc[-1]) for t, d in frames.items()
                 if d.index[-1].date() == today and d["Open"].iloc[-1] > 0}
        trades = rebalance("ml", state["port"]["ml"], ml, opens, today.isoformat())
        trades += rebalance("mom", state["port"]["mom"], mom, opens, today.isoformat())
        if state["start"] is None:
            for k, sym in ETFS.items():
                trades += buy_etf(k, state["port"][k], sym, opens[sym], today.isoformat())
            state["start"], state["fx_start"] = today.isoformat(), fx
        log_trades(data_dir, trades)
        state["months"].append(month)
        state["signal_day"], state["picks"] = str(signal.date()), {"ml": ml, "mom": mom}
        msg.append(f"rebalanced from the {signal.date()} close: {sum(t['side'] == 'BUY' for t in trades)} buys, "
                   f"{sum(t['side'] == 'SELL' for t in trades)} sells")
    for p in state["port"].values():
        for t, h in p["holdings"].items():
            d = frames.get(t)
            if d is not None and len(d):
                h["last_px"] = float(d["Close"].iloc[-1])
    row = {"day": today.isoformat(), **{k: round(p["cash"] + sum(h["qty"] * h["last_px"] for h in p["holdings"].values()), 2)
                                       for k, p in state["port"].items()}}
    state["history"] = [r for r in state["history"] if r["day"] != row["day"]] + [row]
    write_json(os.path.join(data_dir, "us_state.json"), state)
    snap = snapshot(state, today.isoformat(), fx, model)
    write_json(os.path.join(data_dir, "us.json"), snap)
    msg.append(", ".join(f"{p['name']} ${p['value']:,.0f} ({p['total_pct']:+.2f}%)" for p in snap["portfolios"]))
    return f"{today}: " + "; ".join(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="paper_data")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-stale", action="store_true", help="testing: use the latest bar even if it is not today's")
    a = ap.parse_args()
    print(run(a.data, a.dry_run, a.allow_stale))


if __name__ == "__main__":
    main()
