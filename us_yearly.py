"""Year-by-year profit/loss of the US day rules (us_day_test.py), $100 a trade, long only.

Two cost levels:  0.02 % per side (the main test) and 0.005 % per side (near-zero: Alpaca charges no
commission and SPY / QQQ spreads are about 1 cent). Rows: all 34 symbols together, and SPY / QQQ alone.
Values are dollars made in that year if every signal was taken with $100.

Run:  python us_yearly.py   -> logs/us_yearly.txt
"""
from __future__ import annotations

import glob
import os

import pandas as pd

import us_day_test as u

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = ["orb15 1R", "orb15 2R", "orb5 10R", "momentum", "open-close"]


def main():
    rows = []
    for path in sorted(p for p in glob.glob(os.path.join(HERE, "us_data", "*")) if os.path.isdir(p)):
        sym = os.path.basename(path)
        days = u.load(path)
        for name in RULES:
            for day, r, d, p in u.run(name, days, False):
                gross = r + 2 * u.COST
                rows.append((sym, name, day.year, gross))
        print(sym, flush=True)
    t = pd.DataFrame(rows, columns=["sym", "rule", "year", "gross"])
    out = []
    for cost in (0.0002, 0.00005):
        t["net$"] = (t.gross - 2 * cost) * 100
        for label, part in (("all 34", t), ("SPY", t[t.sym == "SPY"]), ("QQQ", t[t.sym == "QQQ"])):
            y = part.pivot_table(index="rule", columns="year", values="net$", aggfunc="sum").reindex(RULES).round(0)
            y["total"] = y.sum(axis=1)
            out += [f"\n=== {label}, cost {cost * 100:.3f} % per side, $ per year ($100 a trade)", y.to_string()]
    text = "\n".join(out)
    print(text)
    with open(os.path.join(HERE, "logs", "us_yearly.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
