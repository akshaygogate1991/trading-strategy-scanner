"""The US machine-learning stock ranker used by us_paper.py (Part B, version B2).

Train on the laptop, where the full point-in-time S&P 500 history is (us_daily/), then push the two
small files; the VPS only loads the model and scores this month's members:

  python us_ml_model.py           trains on every month so far -> us_ml_model.pkl
                                  and writes today's S&P 500 list -> us_members.csv
Retrain once a year (the backtest retrained every January). The dashboard shows the model's age.
The VPS needs the same scikit-learn version as the laptop (deploy/requirements-vps.txt pins it).
"""
from __future__ import annotations

import os
import pickle
from datetime import date

import numpy as np
import pandas as pd

from ml_rank_test import FEATS, features, next_returns

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "us_ml_model.pkl")
MEMBERS = os.path.join(HERE, "us_members.csv")
ETFS = ("SPY", "QQQ", "DIA")


def train() -> str:
    import sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    from us_momentum_test import load, members
    close, opn, hist = load()
    with open(os.path.join(HERE, "us_daily", "prices.pkl"), "rb") as fh:
        p = pickle.load(fh)
    value = pd.DataFrame({t: d["Close"] * d["Volume"] for t, d in p.items()}).reindex(close.index)
    del p
    c = close.ffill(limit=5)
    ends = c.index.to_series().groupby(c.index.to_period("M")).max()
    months = list(ends[(ends >= "2005-12-01") & (ends < c.index[-1])])
    bars = close.notna().cumsum().loc[months]
    F = features(c, value, months)
    fwd = next_returns(close, opn, months)
    X, Y = [], []
    for day in months[:-1]:
        if day not in fwd.index:
            continue
        u = [t for t in members(hist, day) if t in c.columns and t not in ETFS
             and bars.at[day, t] >= 260 and pd.notna(c.at[day, t])]
        if len(u) < 50:
            continue
        X.append(pd.DataFrame({f: F[f].loc[day, u] for f in FEATS}).rank(pct=True).to_numpy(np.float32))
        Y.append(fwd.loc[day, u].rank(pct=True).to_numpy(np.float32))
    X, Y = np.vstack(X), np.concatenate(Y)
    ok = ~np.isnan(Y)
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, random_state=0).fit(X[ok], Y[ok])
    with open(MODEL, "wb") as fh:
        pickle.dump({"model": model, "feats": FEATS, "sklearn": sklearn.__version__,
                     "trained": date.today().isoformat(), "data_to": str(months[-2].date()),
                     "rows": int(ok.sum())}, fh)
    latest = hist.sort_values("date").iloc[-1]
    syms = sorted(x.strip() for x in latest.tickers.split(",") if x.strip())
    pd.DataFrame({"symbol": syms, "as_of": str(latest.date.date())}).to_csv(MEMBERS, index=False)
    return (f"model trained on {ok.sum():,} stock-months up to {months[-2].date()} -> {os.path.basename(MODEL)}; "
            f"{len(syms)} S&P 500 members (list of {latest.date.date()}) -> {os.path.basename(MEMBERS)}")


def load_model() -> dict:
    with open(MODEL, "rb") as fh:
        return pickle.load(fh)


def score(m: dict, close: pd.DataFrame, value: pd.DataFrame, day: pd.Timestamp, universe: list[str]) -> pd.Series:
    """Model score for each stock on `day` (higher = expected to do better next month)."""
    F = features(close[universe], value[universe], [day])
    x = pd.DataFrame({f: F[f].loc[day, universe] for f in m["feats"]}).rank(pct=True)
    return pd.Series(m["model"].predict(x.to_numpy(np.float32)), index=universe)


if __name__ == "__main__":
    print(train())
