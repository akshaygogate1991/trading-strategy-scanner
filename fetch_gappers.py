"""Find US small-cap "gappers" and download their 1-minute candles, for gajjala_test.py.

Step 1  every US stock Alpaca knows (active AND delisted, NYSE / Nasdaq / AMEX only, no warrants, units
        or rights): daily candles Dec 2020 - Oct 2026, split-adjusted. Keep the days where the stock
        OPENED at least 15 % above yesterday's close at a price of $1-$20.
        Only the open is used to choose, so nothing from later in the day leaks into the choice.
Step 2  for each trading day, the 10 biggest gappers: their 1-minute candles that day (regular hours).

Keys come from .streamlit/secrets.toml ([alpaca]) and are never printed. Data only: no orders.
Resumable: run it again and finished batches / days are skipped.

Output  us_gappers/daily_hits/batch_NNN.csv   gap days found in each batch of 100 stocks
        us_gappers/candidates.csv             the chosen stock-days
        us_gappers/min/YYYY-MM-DD.parquet     1-minute candles (sym, ts, open, high, low, close, volume)

Run:  python fetch_gappers.py        (about 30-60 minutes; tell Claude when it is finished)
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from fetch_us_data import headers, page_frame

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "us_gappers")
DATA = "https://data.alpaca.markets/v2/stocks/bars"
ASSETS = "https://paper-api.alpaca.markets/v2/assets"
START, END, FIRST_TRADE_DAY = "2020-12-01", "2026-10-31", "2021-01-01"
MIN_GAP, MIN_PRICE, MAX_PRICE, PER_DAY = 0.15, 1.0, 20.0, 10
EXCHANGES = {"NYSE", "NASDAQ", "AMEX"}


def get(h: dict, url: str, params: dict | None = None):
    full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(full, headers=h), timeout=90) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429:                                   # free plan: 200 requests a minute
                time.sleep(15)
                continue
            if e.code in (401, 403):
                raise SystemExit(f"Alpaca refused the keys (HTTP {e.code}); check secrets.toml")
            time.sleep(5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError):
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("Alpaca did not answer after 6 tries")


def symbols(h: dict) -> list[str]:
    out = set()
    for status in ("active", "inactive"):
        for a in get(h, ASSETS, {"status": status, "asset_class": "us_equity"}):
            s = a.get("symbol", "")
            if a.get("exchange") not in EXCHANGES or not s.isalpha():
                continue
            if len(s) >= 5 and s[-1] in "WUR":                  # warrants, units, rights
                continue
            out.add(s)
    return sorted(out)


def scan_batch(h: dict, batch: list[str]) -> pd.DataFrame:
    bars, token = {}, None
    while True:
        p = dict(symbols=",".join(batch), timeframe="1Day", start=START, end=END, feed="sip",
                 adjustment="all", limit=10000, sort="asc")
        if token:
            p["page_token"] = token
        d = get(h, DATA, p)
        for s, rows in (d.get("bars") or {}).items():
            bars.setdefault(s, []).extend((r["t"][:10], r["o"], r["c"]) for r in rows)
        token = d.get("next_page_token")
        if not token:
            break
    hits = []
    for s, rows in bars.items():
        for (_, _, pc), (day, o, _) in zip(rows, rows[1:]):
            if pc > 0 and MIN_PRICE <= o <= MAX_PRICE and o / pc - 1 >= MIN_GAP and day >= FIRST_TRADE_DAY:
                hits.append((day, s, pc, o, o / pc - 1))
    return pd.DataFrame(hits, columns=["day", "sym", "prev_close", "open", "gap"])


def step1(h: dict) -> pd.DataFrame:
    folder = os.path.join(OUT, "daily_hits")
    os.makedirs(folder, exist_ok=True)
    syms = symbols(h)
    print(f"{len(syms)} US stocks (active + delisted)", flush=True)
    for i in range(0, len(syms), 100):
        f = os.path.join(folder, f"batch_{i // 100:03d}.csv")
        if os.path.exists(f):
            continue
        scan_batch(h, syms[i:i + 100]).to_csv(f, index=False)
        print(f"  daily scan {min(i + 100, len(syms))}/{len(syms)}", flush=True)
    # keep tickers as text: a ticker like "NAN" or "NA" would otherwise be read as a missing number
    hits = pd.concat([pd.read_csv(os.path.join(folder, x), dtype={"sym": str, "day": str}, keep_default_na=False)
                      for x in sorted(os.listdir(folder))])
    cand = hits.sort_values(["day", "gap"], ascending=[True, False]).groupby("day").head(PER_DAY)
    cand.to_csv(os.path.join(OUT, "candidates.csv"), index=False)
    print(f"{len(hits):,} gap days found; {len(cand):,} chosen over {cand.day.nunique()} days", flush=True)
    return cand


def step2(h: dict, cand: pd.DataFrame) -> None:
    folder = os.path.join(OUT, "min")
    os.makedirs(folder, exist_ok=True)
    days = sorted(cand.day.unique())
    for n, day in enumerate(days, 1):
        f = os.path.join(folder, f"{day}.parquet")
        if os.path.exists(f):
            continue
        syms = cand[cand.day == day].sym.tolist()
        parts, token = [], None
        while True:
            p = dict(symbols=",".join(syms), timeframe="1Min", start=f"{day}T13:00:00Z", end=f"{day}T21:00:00Z",
                     feed="sip", adjustment="all", limit=10000, sort="asc")
            if token:
                p["page_token"] = token
            d = get(h, DATA, p)
            for s, rows in (d.get("bars") or {}).items():
                x = page_frame(rows)
                if len(x):
                    parts.append(x.assign(sym=s))
            token = d.get("next_page_token")
            if not token:
                break
        df = pd.concat(parts) if parts else pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume", "sym"])
        df.reset_index(drop=True).to_parquet(f, index=False)
        if n % 50 == 0 or n == len(days):
            print(f"  minute data {n}/{len(days)} days", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    h = headers()
    step2(h, step1(h))
    print("done. Tell Claude the gapper download is finished.")


if __name__ == "__main__":
    main()
