"""
Backtest on Nobitex data, 5-minute timeframe, fixed RR 1:2.

Strategy (based on the Smart Radar bot logic: fractal pivots + trendlines):
  BUY : triangle trendline (resistance) breaks UP  ->  price builds a HIGHER LOW
        -> the low is confirmed as a fractal (2 left / 2 right)  -> enter BUY.
  SELL: triangle trendline (support) breaks DOWN   ->  price builds a LOWER HIGH
        -> the high is confirmed as a fractal                    -> enter SELL.
  Entry = open of the bar after the fractal is confirmed.
  SL    = beyond the confirming fractal (+ small ATR buffer).  TP = RR x risk.
  If SL and TP are hit in the same bar, SL is assumed (conservative).

Usage:
    python backtest_nobitex.py [SYMBOLS] [DAYS] [nobitex|binance]
    python backtest_nobitex.py BTCUSDT,ETHUSDT 90
"""
import sys
import time
import numpy as np
import pandas as pd
import requests

# ------------------------- settings -------------------------
SYMBOLS = ["BTCUSDT"]
DAYS = 90
RESOLUTION = "5"            # 5-minute candles
RR = 2.0

PIVOT_LEFT = 2              # fractal = 2 bars left / 2 bars right
PIVOT_RIGHT = 2
ATR_PERIOD = 14
BREAKOUT_BUFFER_ATR = 0.15  # close must be this far beyond the line
SL_BUFFER_ATR = 0.1         # SL distance beyond the fractal
TRIANGLE_ONLY = True        # require converging trendlines (triangle/wedge)
CONVERGE_RATIO = 0.9        # gap now must be < 90% of the gap at the start
MAX_SETUP_HOURS = 36        # cancel the setup if no entry within this time
MAX_HOLD_BARS = 288         # 288 x 5m = 24h, then close at market
MIN_RISK_ATR = 0.3          # skip trades with silly tiny/huge stops
MIN_RISK_PCT = 0.0          # e.g. 0.5 = skip trades whose stop is < 0.5% of price
MAX_RISK_ATR = 5.0
FEE_PCT = 0.002             # fee per side (0.2%) -> adjust to your Nobitex tier
# -------------------------------------------------------------

BASES = ["https://apiv2.nobitex.ir", "https://api.nobitex.ir"]   # tried in this order
PATH = "/market/udf/history"
HEADERS = {"User-Agent": "Mozilla/5.0 (backtest)"}


# ------------------------- data -------------------------
_base_idx = 0
_empty_logged = 0


def fetch_chunk(symbol, t0, t1):
    global _base_idx
    for attempt in range(3 * len(BASES)):
        base = BASES[_base_idx % len(BASES)]
        try:
            r = requests.get(base + PATH, params={"symbol": symbol, "resolution": RESOLUTION,
                                                  "from": int(t0), "to": int(t1)},
                             headers=HEADERS, timeout=30)
            if r.status_code != 200:
                print(f"  {base} -> HTTP {r.status_code}: {r.text[:120]}")
                _base_idx += 1                      # switch to the other base URL
                time.sleep(2)
                continue
            d = r.json()
            if d.get("s") != "ok" or not d.get("t"):
                global _empty_logged
                if _empty_logged < 3:
                    _empty_logged += 1
                    print(f"  empty chunk {pd.to_datetime(t0, unit='s')} -> response: {str(d)[:150]}")
                return None
            return pd.DataFrame({"t": d["t"], "Open": d["o"], "High": d["h"],
                                 "Low": d["l"], "Close": d["c"], "Volume": d.get("v", [0] * len(d["t"]))})
        except Exception as exc:
            print(f"  {base} -> request error: {exc}")
            _base_idx += 1
            time.sleep(2)
    return None


def fetch_nobitex(symbol, days):
    end = int(time.time())
    start = end - days * 86400
    frames = []
    cur = start
    while cur < end:
        nxt = min(cur + 86400, end)           # 1-day chunks (288 bars)
        part = fetch_chunk(symbol, cur, nxt)
        if part is not None:
            frames.append(part)
        cur = nxt
        time.sleep(0.25)
    if not frames:
        return None
    df = pd.concat(frames).drop_duplicates("t").sort_values("t")
    df.index = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def fetch_binance(symbol, days):
    """Longer history (Binance spot, same USDT pair) - Nobitex only serves ~7 days of 5m."""
    bases = ["https://data-api.binance.vision", "https://api.binance.com"]
    end = int(time.time() * 1000)
    cur = end - days * 86400 * 1000
    rows = []
    bi = 0
    while cur < end:
        ok = False
        for _ in range(2 * len(bases)):
            try:
                r = requests.get(bases[bi % len(bases)] + "/api/v3/klines", headers=HEADERS, timeout=30,
                                 params={"symbol": symbol, "interval": f"{RESOLUTION}m",
                                         "startTime": cur, "limit": 1000})
                if r.status_code != 200:
                    print(f"  {bases[bi % len(bases)]} -> HTTP {r.status_code}: {r.text[:100]}")
                    bi += 1
                    time.sleep(1)
                    continue
                part = r.json()
                ok = True
                break
            except Exception as exc:
                print(f"  request error: {exc}")
                bi += 1
                time.sleep(1)
        if not ok or not part:
            break
        rows += part
        cur = part[-1][0] + 1
        time.sleep(0.15)
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[:, :6]
    df.columns = ["t", "Open", "High", "Low", "Close", "Volume"]
    df.index = pd.to_datetime(df["t"], unit="ms", utc=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df[~df.index.duplicated(keep="last")].dropna()


# ------------------------- logic -------------------------
def atr_series(df):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(),
                    (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(ATR_PERIOD).mean().to_numpy()


def line_at(p1, p2, j):
    slope = (p2["price"] - p1["price"]) / (p2["i"] - p1["i"])
    return p2["price"] + slope * (j - p2["i"])


def simulate(h, l, c, start, side, entry, sl, tp):
    risk = abs(entry - sl)
    end = min(start + MAX_HOLD_BARS, len(c))
    for k in range(start, end):
        if side == "BUY":
            if l[k] <= sl:
                return -1.0, k, "SL"
            if h[k] >= tp:
                return RR, k, "TP"
        else:
            if h[k] >= sl:
                return -1.0, k, "SL"
            if l[k] <= tp:
                return RR, k, "TP"
    k = end - 1
    r = (c[k] - entry) / risk if side == "BUY" else (entry - c[k]) / risk
    return r, k, "TIMEOUT"


def backtest_df(symbol, df):
    o, h, l, c = (df[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    atr = atr_series(df)
    n = len(df)
    bar_minutes = int(RESOLUTION)
    max_setup_bars = int(MAX_SETUP_HOURS * 60 / bar_minutes)

    highs, lows = [], []
    setup = None
    busy_until = -1
    trades = []

    for i in range(PIVOT_LEFT + PIVOT_RIGHT, n - 1):
        # --- confirm the fractal that completes on this bar ---
        p = i - PIVOT_RIGHT
        new_high = new_low = None
        if p - PIVOT_LEFT >= 0:
            wh = h[p - PIVOT_LEFT: p + PIVOT_RIGHT + 1]
            wl = l[p - PIVOT_LEFT: p + PIVOT_RIGHT + 1]
            if h[p] >= wh.max() and np.sum(wh == h[p]) == 1:
                new_high = {"i": p, "price": float(h[p])}
                highs.append(new_high)
            if l[p] <= wl.min() and np.sum(wl == l[p]) == 1:
                new_low = {"i": p, "price": float(l[p])}
                lows.append(new_low)

        if i <= busy_until or not np.isfinite(atr[i]) or atr[i] <= 0:
            setup = None if i <= busy_until else setup
            continue

        # --- step 2/3: wait for higher low / lower high fractal ---
        if setup:
            sig = None
            if i - setup["bi"] > max_setup_bars:
                setup = None
            elif setup["dir"] == "LONG" and new_low and new_low["i"] > setup["bi"]:
                if new_low["price"] > setup["ref"]:            # higher low confirmed
                    sig = ("BUY", new_low["price"] - SL_BUFFER_ATR * atr[i])
                else:                                          # lower low -> setup dead
                    setup = None
            elif setup["dir"] == "SHORT" and new_high and new_high["i"] > setup["bi"]:
                if new_high["price"] < setup["ref"]:           # lower high confirmed
                    sig = ("SELL", new_high["price"] + SL_BUFFER_ATR * atr[i])
                else:
                    setup = None
            if sig:
                side, sl = sig
                setup = None
                entry = o[i + 1]
                risk = entry - sl if side == "BUY" else sl - entry
                if (risk > 0 and MIN_RISK_ATR * atr[i] <= risk <= MAX_RISK_ATR * atr[i]
                        and 100 * risk / entry >= MIN_RISK_PCT):
                    tp = entry + RR * risk if side == "BUY" else entry - RR * risk
                    r, k, why = simulate(h, l, c, i + 1, side, entry, sl, tp)
                    fee_r = 2 * FEE_PCT * entry / risk
                    trades.append({"symbol": symbol, "side": side, "time": df.index[i + 1],
                                   "entry": entry, "sl": sl, "tp": tp, "exit": why,
                                   "bars": k - i, "R_gross": r, "R_net": r - fee_r})
                    busy_until = k
                continue
            if setup:
                continue

        # --- step 1: triangle trendline breakout ---
        if len(highs) < 2 or len(lows) < 2:
            continue
        r1, r2 = highs[-2], highs[-1]
        s1, s2 = lows[-2], lows[-1]
        res_now, res_prev = line_at(r1, r2, i), line_at(r1, r2, i - 1)
        sup_now, sup_prev = line_at(s1, s2, i), line_at(s1, s2, i - 1)

        if TRIANGLE_ONLY:
            a = min(r1["i"], s1["i"])
            gap_start = line_at(r1, r2, a) - line_at(s1, s2, a)
            gap_prev = res_prev - sup_prev
            if gap_start <= 0 or gap_prev <= 0 or gap_prev >= CONVERGE_RATIO * gap_start:
                continue

        buf = BREAKOUT_BUFFER_ATR * atr[i]
        if c[i] > res_now + buf and c[i - 1] <= res_prev + buf:
            setup = {"dir": "LONG", "bi": i, "ref": s2["price"]}
        elif c[i] < sup_now - buf and c[i - 1] >= sup_prev - buf:
            setup = {"dir": "SHORT", "bi": i, "ref": r2["price"]}

    return trades


# ------------------------- report -------------------------
def stats(tr, col):
    if tr.empty:
        return {"trades": 0}
    r = tr[col].to_numpy()
    eq = np.cumsum(r)
    dd = (np.maximum.accumulate(eq) - eq).max()
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": len(r), "win%": round(float(100 * (r > 0).mean()), 1),
            "avgR": round(float(r.mean()), 3), "totalR": round(float(r.sum()), 2),
            "PF": round(float(pos / neg), 2) if neg > 0 else float("inf"),
            "maxDD_R": round(float(dd), 2)}


def report(tr):
    print("\n=== Overall (gross, no fees) ===")
    print(stats(tr, "R_gross"))
    print(f"=== Overall (net, fee {FEE_PCT*100:.2f}% per side) ===")
    print(stats(tr, "R_net"))
    print("\n=== Per symbol (net) ===")
    print(pd.DataFrame({s: stats(g, "R_net") for s, g in tr.groupby("symbol")}).T.to_string())
    print("\n=== Per side (net) ===")
    print(pd.DataFrame({s: stats(g, "R_net") for s, g in tr.groupby("side")}).T.to_string())
    print("\nExit reasons:", tr["exit"].value_counts().to_dict())
    print(f"Break-even win rate at RR 1:{RR:g} (no fees): {100 / (1 + RR):.1f}%")


def main():
    symbols = [s.strip() for s in sys.argv[1].split(",") if s.strip()] if len(sys.argv) > 1 else SYMBOLS
    days = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].strip() else DAYS
    source = sys.argv[3].strip().lower() if len(sys.argv) > 3 and sys.argv[3].strip() else "nobitex"
    all_tr = []
    for sym in symbols:
        print(f"Downloading {sym} ({days} days, {RESOLUTION}m) from {source} ...")
        df = fetch_binance(sym, days) if source == "binance" else fetch_nobitex(sym, days)
        if df is None or len(df) < 200:
            print(f"{sym}: no data (check symbol name or API access)")
            continue
        print(f"{sym}: {len(df)} bars, {df.index[0]} -> {df.index[-1]}")
        tr = backtest_df(sym, df)
        print(f"{sym}: {len(tr)} trades")
        all_tr += tr
    if not all_tr:
        print("No trades.")
        return
    tr = pd.DataFrame(all_tr)
    tr.to_csv("trades_nobitex.csv", index=False)
    report(tr)
    print("\nTrades saved to trades_nobitex.csv")


if __name__ == "__main__":
    main()
