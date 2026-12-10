"""Download US 1-minute candles from Alpaca's free data API (SIP feed, split/dividend adjusted).

Keys are read from .streamlit/secrets.toml ([alpaca] key_id / secret_key) and are never printed.
Data only: no orders, no account changes.

Saves us_data/<SYMBOL>/<YYYY-MM>.parquet, one file per month (columns ts in New York time, open, high,
low, close, volume), regular hours 09:30-15:59 only. Resumable: run again and finished months are skipped.

Run:  python fetch_us_data.py              (all symbols, Jan 2016 to yesterday; a few hours)
      python fetch_us_data.py SPY QQQ      (only these)
"""
from __future__ import annotations

import json
import os
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "us_data")
URL = "https://data.alpaca.markets/v2/stocks/bars"
START = "2016-01-01"
# ETFs, then 30 of today's largest, most traded US stocks (today's list: survivors only)
SYMBOLS = ["SPY", "QQQ", "IWM", "DIA",
           "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V",
           "UNH", "XOM", "LLY", "JNJ", "WMT", "MA", "PG", "HD", "COST", "NFLX",
           "AMD", "ORCL", "CRM", "BAC", "KO", "PEP", "ADBE", "INTC", "CSCO", "DIS"]


def headers() -> dict:
    with open(os.path.join(HERE, ".streamlit", "secrets.toml"), "rb") as fh:
        a = tomllib.load(fh).get("alpaca", {})
    if not a.get("key_id") or not a.get("secret_key"):
        raise SystemExit("No [alpaca] key_id / secret_key in .streamlit/secrets.toml")
    return {"APCA-API-KEY-ID": a["key_id"], "APCA-API-SECRET-KEY": a["secret_key"]}


def get(h: dict, params: dict) -> dict:
    url = f"{URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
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


def page_frame(bars: list) -> pd.DataFrame:
    """One page of candles -> regular-hours rows only (keeps memory small)."""
    if not bars:
        return pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"])
    ts = pd.to_datetime([b["t"] for b in bars], utc=True).tz_convert("America/New_York").tz_localize(None)
    df = pd.DataFrame({"ts": ts,
                       "open": [b["o"] for b in bars], "high": [b["h"] for b in bars],
                       "low": [b["l"] for b in bars], "close": [b["c"] for b in bars],
                       "volume": [float(b["v"]) for b in bars]})
    m = df.ts.dt.hour * 60 + df.ts.dt.minute
    return df[(m >= 570) & (m < 960)]


def split_old(sym: str, folder: str) -> None:
    """Older runs saved one big us_data/SYM.parquet: cut it into the monthly files."""
    old = os.path.join(OUT, f"{sym}.parquet")
    if not os.path.exists(old):
        return
    d = pd.read_parquet(old).dropna(subset=["close"])
    for m, g in d.groupby(d.ts.dt.strftime("%Y-%m")):
        g.reset_index(drop=True).to_parquet(os.path.join(folder, f"{m}.parquet"), index=False)
    os.remove(old)
    print(f"  {sym}: split the earlier download into months", flush=True)


def fetch(h: dict, sym: str) -> None:
    """One file per month: us_data/SYM/YYYY-MM.parquet. Finished months are skipped on a re-run
    (the last saved month is fetched again, in case it was only partly done)."""
    folder = os.path.join(OUT, sym)
    os.makedirs(folder, exist_ok=True)
    split_old(sym, folder)
    yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).date()
    have = sorted(f[:7] for f in os.listdir(folder) if f.endswith(".parquet"))
    months = pd.period_range(START[:7], yesterday.strftime("%Y-%m"), freq="M")
    todo = [m for m in months if str(m) not in have[:-1]]
    for m in todo:
        start, end = m.start_time.date(), min(m.end_time.date(), yesterday)
        parts, token = [], None
        while True:
            p = dict(symbols=sym, timeframe="1Min", start=str(start), end=str(end), feed="sip",
                     adjustment="all", limit=5000, sort="asc")
            if token:
                p["page_token"] = token
            d = get(h, p)
            parts.append(page_frame(d.get("bars", {}).get(sym, [])))
            token = d.get("next_page_token")
            del d
            if not token:
                break
        parts = [x for x in parts if len(x)]
        df = pd.concat(parts).drop_duplicates("ts").sort_values("ts") if parts else page_frame([])
        df.reset_index(drop=True).to_parquet(os.path.join(folder, f"{m}.parquet"), index=False)
        if m.month == 12 or m == todo[-1]:
            print(f"  {sym}: saved up to {m} ({len(df):,} candles in that month)", flush=True)
    n = sum(len(pd.read_parquet(os.path.join(folder, f))) for f in os.listdir(folder))
    print(f"{sym}: done, {n:,} candles, {START[:7]} to {months[-1]}", flush=True)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    h = headers()
    for sym in (sys.argv[1:] or SYMBOLS):
        fetch(h, sym.upper())
    print("done. Tell Claude the download is finished.")


if __name__ == "__main__":
    main()
