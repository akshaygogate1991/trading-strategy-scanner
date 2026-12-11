"""Read-only JSON feed of the paper trades, for the Vercel dashboard.

Includes the Sensex paper trades (trades.csv, daily.csv, live.json) and the
monthly momentum paper portfolio (momentum.json, momentum_trades.csv) and the gold
holding next to it (gold.json, gold_trades.csv), and the US stock paper portfolios
(us.json, us_trades.csv).

Serves ONE endpoint, /api/dashboard, and only with the right token:
    Authorization: Bearer <token>
The token is read from the file .dashboard_token next to this script (git-ignored,
chmod 600) or from the DASH_TOKEN environment variable.
  GET   reads paper_data/ (never changes it).
  POST  saves the user's own real-money momentum record, real_data/real_momentum.json,
        and nothing else (real_data/ is the only folder systemd lets this service write). The body is checked field by field; the previous version is kept
        as real_momentum.prev.json. Nothing here can trade.

It listens on 127.0.0.1 only. Caddy (deploy/Caddyfile) puts HTTPS in front of it,
and the Vercel function is the only caller.

  python dashboard_api.py                    # 127.0.0.1:8787, data in paper_data/
  python dashboard_api.py --data paper_data_replay --port 8787
"""
import argparse
import csv
import hmac
import json
import os
import re
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))


def load_token():
    tok = os.environ.get("DASH_TOKEN", "").strip()
    path = os.path.join(HERE, ".dashboard_token")
    if not tok and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            tok = fh.read().strip()
    if len(tok) < 24:
        raise SystemExit("Set a token of 24+ characters in .dashboard_token (see deploy/DASHBOARD_SETUP.md)")
    return tok


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        return round(float(x), 2)
    except (TypeError, ValueError):
        return None


def build(data_dir):
    trades = [dict(day=r["day"], strategy=r["strategy"], kind=r["kind"],
                   side="BUY" if num(r["side"]) and num(r["side"]) > 0 else "SELL",
                   strike=num(r["strike"]), qty=int(float(r["qty"])),
                   entry_time=r["entry_time"], entry_px=num(r["entry_px"]),
                   exit_time=r["exit_time"], exit_px=num(r["exit_px"]), reason=r["reason"],
                   premium=num(float(r["entry_px"]) * float(r["qty"])),
                   gross=num(r["gross"]), charges=num(float(r["charges"]) + float(r["slippage"])),
                   net=num(r["net"]))
              for r in read_csv(os.path.join(data_dir, "trades.csv"))]
    daily = [dict(day=r["day"], strategy=r["strategy"], legs=int(r["legs"]), net=num(r["net"]))
             for r in read_csv(os.path.join(data_dir, "daily.csv"))]
    months = defaultdict(lambda: defaultdict(float))
    for r in daily:
        months[r["day"][:7]][r["strategy"]] += r["net"] or 0.0
    monthly = [dict(month=m, by_strategy={k: round(v, 2) for k, v in s.items()},
                    total=round(sum(s.values()), 2), days=len({r["day"] for r in daily if r["day"][:7] == m}))
               for m, s in sorted(months.items())]
    momentum = read_json(os.path.join(data_dir, "momentum.json"))
    if momentum is not None:
        momentum["trades"] = read_csv(os.path.join(data_dir, "momentum_trades.csv"))   # all: the profit book sums every sell
    gold = read_json(os.path.join(data_dir, "gold.json"))
    if gold is not None:
        gold["trades"] = read_csv(os.path.join(data_dir, "gold_trades.csv"))[-50:]
    intraday = read_json(os.path.join(data_dir, "kronos_intraday.json"))
    us = read_json(os.path.join(data_dir, "us.json"))
    if us is not None:
        us["trades"] = read_csv(os.path.join(data_dir, "us_trades.csv"))
    return dict(live=read_json(os.path.join(data_dir, "live.json")), trades=trades[-500:], daily=daily,
                monthly=monthly, total=round(sum(r["net"] or 0.0 for r in daily), 2), momentum=momentum, gold=gold,
                kronos=kronos(data_dir, trades), kronos_intraday=intraday, us=us,
                real=read_json(os.path.join(REAL_DIR, REAL_FILE)) or dict(capital=None, positions=[]))


# ---- the user's real-money momentum record (typed in on the dashboard)
REAL_DIR = os.path.join(HERE, "real_data")     # --real-dir changes it (local tests)
REAL_FILE = "real_momentum.json"
DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TICKER = re.compile(r"^[A-Z0-9&-]{1,20}$")


def clean_real(doc):
    """Return a checked copy of the posted record, or raise ValueError."""
    if not isinstance(doc, dict) or not isinstance(doc.get("positions"), list) or len(doc["positions"]) > 1000:
        raise ValueError("bad record")

    def price(x, may_be_none=False):
        if x is None and may_be_none:
            return None
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 < x < 10_000_000:
            raise ValueError("bad price")
        return round(float(x), 2)

    def day(x, may_be_none=False):
        if x is None and may_be_none:
            return None
        if not isinstance(x, str) or not DAY.match(x):
            raise ValueError("bad date")
        return x

    cap = doc.get("capital")
    out = dict(capital=None if cap is None else price(cap), positions=[])
    for p in doc["positions"]:
        if not isinstance(p, dict) or not isinstance(p.get("ticker"), str) or not TICKER.match(p["ticker"]):
            raise ValueError("bad stock")
        q = p.get("qty")
        if isinstance(q, bool) or not isinstance(q, int) or not 0 < q <= 1_000_000:
            raise ValueError("bad qty")
        r = dict(id=str(p.get("id", ""))[:40], ticker=p["ticker"], qty=q, buy_day=day(p.get("buy_day")),
                 buy_px=price(p.get("buy_px")), sell_day=day(p.get("sell_day"), True),
                 sell_px=price(p.get("sell_px"), True))
        if (r["sell_day"] is None) != (r["sell_px"] is None):
            raise ValueError("sell date and price go together")
        out["positions"].append(r)
    return out


def save_real(doc):
    os.makedirs(REAL_DIR, exist_ok=True)
    path = os.path.join(REAL_DIR, REAL_FILE)
    if os.path.exists(path):
        os.replace(path, os.path.join(REAL_DIR, "real_momentum.prev.json"))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    os.replace(tmp, path)


def kronos(data_dir, trades):
    """Kronos paper futures trades, its signals, and Sensex Directional with Kronos picking the side.

    Side rule for Directional (it sells a call and a put): Kronos BUY -> keep only the
    put legs (a rising market hurts the sold call); SELL -> keep only the call legs;
    no signal -> keep both. Approximate: the overall stop of the real run is not re-simulated.
    """
    snap = read_json(os.path.join(data_dir, "kronos.json"))
    if snap is None:
        return None
    signals = read_csv(os.path.join(data_dir, "kronos_signals.csv"))
    snap["signals"] = signals[-300:]
    snap["trades"] = [dict(r, **{k: num(r[k]) for k in ("entry", "exit", "points", "gross", "charges", "net", "p_up")},
                           qty=int(float(r["qty"])))
                      for r in read_csv(os.path.join(data_dir, "kronos_trades.csv"))][-500:]
    side_by_day = {r["settled"]: r for r in signals if r["sym"] == "SENSEX" and r["settled"]}
    by_day = defaultdict(list)
    for t in trades:
        if t["strategy"] == "Sensex Directional":
            by_day[t["day"]].append(t)
    rows = []
    first = min(side_by_day) if side_by_day else None
    for day in sorted(by_day):
        if first is None or day < first:          # before Kronos started there is nothing to compare
            continue
        sig = side_by_day.get(day)
        side = sig["side"] if sig else "NONE"
        keep = {"BUY": {"PE"}, "SELL": {"CE"}}.get(side, {"CE", "PE"})
        legs = by_day[day]
        rows.append(dict(day=day, side=side if sig else "no signal", p_up=num(sig["p_up"]) if sig else None,
                         original=num(sum(t["net"] or 0 for t in legs)),
                         kronos=num(sum(t["net"] or 0 for t in legs if t["kind"] in keep))))
    snap["directional"] = rows
    return snap


def read_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def make_handler(token, data_dir):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.split("?")[0] != "/api/dashboard":
                return self._send(404, {"error": "not found"})
            given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(given.encode(), token.encode()):
                return self._send(401, {"error": "unauthorized"})
            self._send(200, build(data_dir))

        def do_POST(self):                      # saves the real-money record only (see clean_real)
            if self.path.split("?")[0] != "/api/dashboard":
                return self._send(404, {"error": "not found"})
            given = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(given.encode(), token.encode()):
                return self._send(401, {"error": "unauthorized"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 200_000:
                    raise ValueError("body too large or empty")
                doc = clean_real(json.loads(self.rfile.read(n)))
            except ValueError as e:              # json errors are ValueErrors too
                return self._send(400, {"error": str(e)})
            try:
                save_real(doc)
            except OSError as e:
                return self._send(500, {"error": f"could not write the file on the VPS ({e.strerror})"})
            self._send(200, {"ok": True, "real": doc})

        def log_message(self, fmt, *args):      # no request logs (they would include IPs only, but keep quiet)
            pass

    return Handler


def main():
    global REAL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "paper_data"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--real-dir", default=REAL_DIR)
    a = ap.parse_args()
    REAL_DIR = a.real_dir
    data_dir = a.data if os.path.isabs(a.data) else os.path.join(HERE, a.data)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(load_token(), data_dir))
    print(f"dashboard feed on http://{a.host}:{a.port}/api/dashboard (data: {data_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
