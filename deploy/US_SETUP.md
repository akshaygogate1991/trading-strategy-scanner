# US stocks paper tab: setup on the VPS

Four paper portfolios, $10,000 each: ML top 20, momentum top 20, hold SPY, hold QQQ (`us_paper.py`).
Paper only: no broker, no keys, prices from Yahoo. Runs every weekday at 22:30 UTC (04:00 IST),
after the US close. The first run buys; after that it re-prices daily and rebalances on the first US
trading day of each month.

## One-time setup (log in as root: `ssh root@46.225.42.103`)

```bash
su - trader -c "cd ~/trading-strategy && git pull && .venv/bin/pip install -r deploy/requirements-vps.txt"
```

```bash
su - trader -c "cd ~/trading-strategy && .venv/bin/python us_paper.py --dry-run"
```

The dry run must end with two lines of picks ("ML: ..." and "Momentum: ..."). Then:

```bash
cp /home/trader/trading-strategy/deploy/us-paper.service /home/trader/trading-strategy/deploy/us-paper.timer /etc/systemd/system/ && systemctl daemon-reload && systemctl enable --now us-paper.timer && systemctl restart dashboard-api && systemctl list-timers us-paper.timer --no-pager
```

The tab fills after the first run (next weekday 04:00 IST).

## Checks

| What | Command (as root) |
|---|---|
| Last run | `journalctl -u us-paper -n 20 --no-pager` |
| Run now by hand (only after the US close) | `systemctl start us-paper` |

## Once a year (laptop)

Retrain the model and refresh the S&P 500 list, then push and `git pull` on the VPS:

```bash
python fetch_us_daily.py
```

```bash
python us_ml_model.py
```

Refresh `us_daily/sp500_history.csv` from github.com/fja05680/sp500 before retraining, so the members list
is current. The dashboard warns when the model is more than 400 days old.
