# Read-only VPS check: momentum trades, Chota / Directional days, timers. Changes nothing.
# On the VPS:  cd ~/trading-strategy && git pull && bash vps_month_check.sh
cd ~/trading-strategy || exit 1
echo "== momentum summary =="
python3 - <<'PY'
import json
m = json.load(open("paper_data/momentum.json"))
print(f"as of {m['as_of']}: value Rs {m['value']:,.0f}, total {m['total_pnl']:+,.0f} ({m['total_pct']:+.2f}%), "
      f"Nifty {m['nifty_pct']:+.2f}%, started {m['start']}, {len(m['holdings'])} held, cash Rs {m['cash']:,.0f}")
for r in m["months"]:
    print(f"  {r['month']}: portfolio {r['ret_pct']:+.2f}%  nifty {r['nifty_pct']}%")
PY
echo "== momentum trades since 25 Nov (sells = profit booked) =="
awk -F, 'NR==1 || $1>="2026-11-25"' paper_data/momentum_trades.csv
echo "== momentum runs, last 6 days =="
journalctl -u momentum-paper --since "-6 days" --no-pager -o cat | grep -v "^$" | tail -15
echo "== Sensex paper days (daily.csv) =="
cat paper_data/daily.csv | awk -F, 'NR==1 || $1>="2026-11-01"'
echo "== paper trader: expiry / Chota lines since 1 Nov =="
journalctl -u paper-trader --since "2026-11-01" --no-pager -o short-iso \
  | grep -E "watching|EXPIRY|Chota|holiday|already complete|Traceback|Error|SystemExit|No Sensex" | tail -80
echo "== timers =="
systemctl list-timers --all --no-pager | grep -E "paper|momentum|kronos|gold"
