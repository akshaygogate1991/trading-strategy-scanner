"""US company fundamentals from SEC EDGAR (free, no key), each with the date it was FILED.

The filing date is what makes an honest backtest possible: on any past day we only use numbers that
had already been filed by then.

For every ticker in us_daily/prices.pkl that SEC can map to a company (today's ticker list, so some
old, delisted names are missing and simply stay "unknown"), annual 10-K values of:
  revenue, net income, operating cash flow, total assets, total liabilities

Saves us_daily/fundamentals.csv  (ticker, item, end, filed, value)
SEC asks for at most 10 requests a second and a User-Agent naming the client; a generic one is used.

Run:  python fetch_edgar.py      (about 15-25 minutes; resumable)
"""
from __future__ import annotations

import json
import os
import pickle
import time
import urllib.error
import urllib.request

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "us_daily")
PART = os.path.join(DIR, "edgar_parts")
UA = {"User-Agent": "personal-backtest-research research@example.com", "Accept-Encoding": "identity"}
ITEMS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "op_cash": ["NetCashProvidedByUsedInOperatingActivities",
                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
}


def get(url):
    for attempt in range(5):
        try:
            time.sleep(0.12)                                   # stay under 10 requests a second
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):   # dropped connection, bad JSON
            time.sleep(3 * (attempt + 1))
    return None


def annual(facts, item):
    """10-K full-year values: (end, filed, value). Flow items need a ~1-year period."""
    out = []
    for unit in facts.get("units", {}).values():
        for f in unit:
            if f.get("form") not in ("10-K", "10-K/A") or "filed" not in f or "end" not in f:
                continue
            if "start" in f:                                   # flows: keep only ~12-month periods
                days = (pd.Timestamp(f["end"]) - pd.Timestamp(f["start"])).days
                if not 350 <= days <= 380:
                    continue
            out.append((f["end"], f["filed"], float(f["val"])))
    return out


def main():
    os.makedirs(PART, exist_ok=True)
    with open(os.path.join(DIR, "prices.pkl"), "rb") as fh:
        tickers = sorted(t for t in pickle.load(fh) if t not in ("SPY", "QQQ", "DIA"))
    m = get("https://www.sec.gov/files/company_tickers.json") or {}
    cik = {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in m.values()}
    todo = [t for t in tickers if t.replace(".", "-") in cik or t in cik]
    print(f"{len(tickers)} tickers, {len(todo)} found in SEC's current ticker list", flush=True)
    for i, t in enumerate(todo, 1):
        f = os.path.join(PART, f"{t}.csv")
        if os.path.exists(f):
            continue
        c = cik.get(t.replace(".", "-")) or cik[t]
        rows = []
        d = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c}.json")    # one request per company
        gaap = ((d or {}).get("facts") or {}).get("us-gaap") or {}
        del d
        for item, names in ITEMS.items():
            for name in names:
                if name in gaap:
                    rows += [(t, item, e, fl, v) for e, fl, v in annual(gaap[name], item)]
        pd.DataFrame(rows, columns=["ticker", "item", "end", "filed", "value"]).to_csv(f, index=False)
        if i % 50 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} companies", flush=True)
    parts = [pd.read_csv(os.path.join(PART, x)) for x in os.listdir(PART)]
    df = pd.concat([p for p in parts if len(p)]).drop_duplicates()
    df.to_csv(os.path.join(DIR, "fundamentals.csv"), index=False)
    print(f"saved {len(df):,} rows for {df.ticker.nunique()} companies to us_daily/fundamentals.csv")


if __name__ == "__main__":
    main()
