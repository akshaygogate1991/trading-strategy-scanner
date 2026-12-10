"""Check the free Alpaca paper keys work for US price data. Prints no keys.

Keys are read from .streamlit/secrets.toml (git-ignored):

    [alpaca]
    key_id = "PK..."
    secret_key = "..."

Run:  python alpaca_check.py
It asks for one day of SPY 1-minute candles from both free data feeds and says which work,
and how far back history goes. No orders, no account changes.
"""
from __future__ import annotations

import json
import os
import tomllib
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "https://data.alpaca.markets/v2/stocks/bars"


def keys() -> dict:
    with open(os.path.join(HERE, ".streamlit", "secrets.toml"), "rb") as fh:
        a = tomllib.load(fh).get("alpaca", {})
    if not a.get("key_id") or not a.get("secret_key"):
        raise SystemExit("No [alpaca] key_id / secret_key in .streamlit/secrets.toml")
    return {"APCA-API-KEY-ID": a["key_id"], "APCA-API-SECRET-KEY": a["secret_key"]}


def bars(h: dict, start: str, end: str, feed: str) -> tuple[int, str]:
    q = urllib.parse.urlencode(dict(symbols="SPY", timeframe="1Min", start=start, end=end, feed=feed, limit=10000))
    req = urllib.request.Request(f"{DATA}?{q}", headers=h)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.load(r)
        n = len(d.get("bars", {}).get("SPY", []))
        return n, "ok"
    except urllib.error.HTTPError as e:
        return 0, f"HTTP {e.code}: {e.read()[:120].decode(errors='replace')}"


def main() -> None:
    h = keys()
    for feed in ("iex", "sip"):
        for start, end in (("2026-10-01T13:30:00Z", "2026-10-01T20:00:00Z"),
                           ("2021-03-01T14:30:00Z", "2021-03-01T21:00:00Z"),
                           ("2016-03-01T14:30:00Z", "2016-03-01T21:00:00Z")):
            n, msg = bars(h, start, end, feed)
            print(f"feed {feed:<4} {start[:10]}: {n:>4} one-minute SPY candles ({msg})")
    print("A normal US day has 390 one-minute candles. Paste this output (it contains no keys).")


if __name__ == "__main__":
    main()
