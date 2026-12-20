"""
Backtest on 5-minute candles (Nobitex / Binance data), multi-TP version.

Strategy (fractal + trendline logic of the Smart Radar bot):
  BUY : a zone/trendline (triangle) breaks UP -> price builds a HIGHER LOW -> low confirmed
        as a fractal (2 left / 2 right) -> enter BUY at next bar open.
  SELL: a zone/trendline breaks DOWN  -> price builds a LOWER HIGH -> high confirmed
        as a fractal -> enter SELL.
  TREND FILTER (4h): trend from the last 3 confirmed 4h fractal highs and lows.
        Uptrend   (HH + HL)  -> only BUY after a triangle breakout.
        Downtrend (LH + LL)  -> only SELL after a triangle breakout.
        Sideways / unclear   -> no trade.
  SL  : beyond the whole triangle (below its lowest pivot for BUY, above its highest
        pivot for SELL) + small ATR buffer.   (SL_MODE = "fractal" = old tight stop)
  TPs : TP1..TP5 at 1R, 2R, 3R, 4R, 5R.  Scale-out: 20% of the position at each TP.
  If SL and a TP are touched in the same bar, SL is assumed first (conservative).

Two management variants are reported:
  fixed : SL never moves.
  BE    : after TP1 is hit, SL moves to entry (break-even).

Usage:
    python backtest_nobitex.py [SYMBOLS] [DAYS] [nobitex|binance]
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
TP_LEVELS = [1, 2, 3, 4, 5]  # in R multiples
BE_AFTER_TP = 1             # BE variant: move SL to entry after this TP

TREND_FILTER = True         # use the higher-timeframe trend filter
TREND_TF = "4h"             # timeframe used to judge the trend
TREND_MODE = "strict"       # "strict": 3 highs AND 3 lows all rising/falling
                            # "loose" : last fractal beyond the first one (highs and lows)
TREND_AT_ENTRY = True       # cancel the setup if the trend changed before entry
ALLOW_SIDEWAYS = False      # True = also trade both directions when 4h trend is unclear

PIVOT_LEFT = 2              # fractal = 2 bars left / 2 bars right
PIVOT_RIGHT = 2
ATR_PERIOD = 14
BREAKOUT_BUFFER_ATR = 0.15  # close must be this far beyond the line
SL_MODE = "triangle"        # "triangle" (beyond whole triangle) or "fractal" (tight)
SL_BUFFER_ATR = 0.1         # SL distance beyond the triangle / fractal
BREAKOUT_MODE = "any"       # "any" = trendline OR horizontal zone, "triangle" = trendline only,
                            # "zone" = horizontal S/R zone only
TRIANGLE_ONLY = False       # True = a trendline break counts only if the lines converge
CONVERGE_RATIO = 0.9        # gap now must be < 90% of the gap at the start
MAX_SETUP_HOURS = 36        # cancel the setup if no entry within this time
MAX_HOLD_BARS = 576         # 576 x 5m = 48h, then close the rest at market
MIN_RISK_ATR = 0.3          # skip trades with silly tiny/huge stops
MAX_RISK_ATR = 15.0
MIN_RISK_PCT = 0.0          # e.g. 0.5 = skip trades whose stop is < 0.5% of price
FEE_PCT = 0.002             # fee per side (0.2%) -> adjust to your tier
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


def trend_series(df):
    """Trend per 5m bar from 4h fractals (only fully closed 4h bars -> no look-ahead).
    +1 = uptrend, -1 = downtrend, 0 = sideways/unclear."""
    d4 = df.resample(TREND_TF, label="left", closed="left").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).dropna(subset=["Open", "High", "Low", "Close"])
    h4, l4 = d4["High"].to_numpy(float), d4["Low"].to_numpy(float)
    hi, lo = [], []
    state = np.zeros(len(d4), dtype=int)
    for j in range(len(d4)):
        p = j - PIVOT_RIGHT
        if p - PIVOT_LEFT >= 0:
            wh = h4[p - PIVOT_LEFT: p + PIVOT_RIGHT + 1]
            wl = l4[p - PIVOT_LEFT: p + PIVOT_RIGHT + 1]
            if h4[p] >= wh.max() and np.sum(wh == h4[p]) == 1:
                hi.append(h4[p])
            if l4[p] <= wl.min() and np.sum(wl == l4[p]) == 1:
                lo.append(l4[p])
        if len(hi) >= 3 and len(lo) >= 3:
            a, b, c3 = hi[-3:]
            x, y, z = lo[-3:]
            if TREND_MODE == "strict":
                up, down = (a < b < c3 and x < y < z), (a > b > c3 and x > y > z)
            else:
                up, down = (c3 > a and z > x), (c3 < a and z < x)
            state[j] = 1 if up else (-1 if down else 0)
    ends = d4.index + pd.Timedelta(TREND_TF)
    when = df.index + pd.Timedelta(minutes=int(RESOLUTION))   # bar close time
    pos = ends.searchsorted(when, side="right") - 1
    return np.where(pos >= 0, state[np.clip(pos, 0, None)], 0)


def trend_ok(tr_now, direction):
    """direction: +1 = buy, -1 = sell. Buy only in 4h uptrend, sell only in 4h downtrend."""
    return tr_now == direction or (ALLOW_SIDEWAYS and tr_now == 0)


def line_at(p1, p2, j):
    slope = (p2["price"] - p1["price"]) / (p2["i"] - p1["i"])
    return p2["price"] + slope * (j - p2["i"])


def walk(h, l, c, start, side, entry, sl0, risk, be_after):
    """Returns (levels_reached, exit_index, reason, be_active_at_exit)."""
    n = len(TP_LEVELS)
    buy = side == "BUY"
    tps = [entry + (m * risk if buy else -m * risk) for m in TP_LEVELS]
    sl, reached, be = sl0, 0, False
    end = min(start + MAX_HOLD_BARS, len(c))
    for k in range(start, end):
        if (l[k] <= sl) if buy else (h[k] >= sl):
            return reached, k, "SL", be
        while reached < n and ((h[k] >= tps[reached]) if buy else (l[k] <= tps[reached])):
            reached += 1
            if be_after and reached >= be_after:
                sl, be = entry, True
        if reached == n:
            return reached, k, f"TP{n}", be
    return reached, end - 1, "TIMEOUT", be


def result_r(reached, why, be, side, entry, risk, last_close):
    n = len(TP_LEVELS)
    frac = 1.0 / n
    r = sum(frac * TP_LEVELS[j] for j in range(reached))
    rem = 1.0 - frac * reached
    if why == "SL":
        r += rem * (0.0 if be else -1.0)
    elif why == "TIMEOUT":
        mtm = (last_close - entry) / risk if side == "BUY" else (entry - last_close) / risk
        r += rem * mtm
    return r


def backtest_df(symbol, df):
    o, h, l, c = (df[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    atr = atr_series(df)
    n = len(df)
    trend = trend_series(df) if TREND_FILTER else np.zeros(n, dtype=int)
    if TREND_FILTER:
        print(f"{symbol}: {TREND_TF} trend share -> up {100 * np.mean(trend == 1):.0f}% | "
              f"down {100 * np.mean(trend == -1):.0f}% | sideways {100 * np.mean(trend == 0):.0f}%")
    max_setup_bars = int(MAX_SETUP_HOURS * 60 / int(RESOLUTION))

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
                    base = setup["tri_low"] if SL_MODE == "triangle" else new_low["price"]
                    sig = ("BUY", base - SL_BUFFER_ATR * atr[i])
                else:                                          # lower low -> setup dead
                    setup = None
            elif setup["dir"] == "SHORT" and new_high and new_high["i"] > setup["bi"]:
                if new_high["price"] < setup["ref"]:           # lower high confirmed
                    base = setup["tri_high"] if SL_MODE == "triangle" else new_high["price"]
                    sig = ("SELL", base + SL_BUFFER_ATR * atr[i])
                else:
                    setup = None
            if sig:
                side, sl = sig
                setup = None
                if TREND_FILTER and TREND_AT_ENTRY and not trend_ok(trend[i], 1 if side == "BUY" else -1):
                    continue
                entry = o[i + 1]
                risk = entry - sl if side == "BUY" else sl - entry
                if (risk > 0 and MIN_RISK_ATR * atr[i] <= risk <= MAX_RISK_ATR * atr[i]
                        and 100 * risk / entry >= MIN_RISK_PCT):
                    rf, kf, wf, bf = walk(h, l, c, i + 1, side, entry, sl, risk, 0)
                    rb, kb, wb, bb = walk(h, l, c, i + 1, side, entry, sl, risk, BE_AFTER_TP)
                    r_fixed = result_r(rf, wf, bf, side, entry, risk, c[kf])
                    r_be = result_r(rb, wb, bb, side, entry, risk, c[kb])
                    fee_r = 2 * FEE_PCT * entry / risk
                    trades.append({"symbol": symbol, "side": side, "time": df.index[i + 1],
                                   "entry": entry, "sl": sl, "risk_pct": 100 * risk / entry,
                                   "tp_reached": rf, "exit": wf, "bars": kf - i,
                                   "R_fixed_gross": r_fixed, "R_fixed_net": r_fixed - fee_r,
                                   "R_be_gross": r_be, "R_be_net": r_be - fee_r})
                    busy_until = kf          # one trade at a time (fixed-SL path)
                continue
            if setup:
                continue

        # --- step 1: breakout of a trendline (triangle) or of a horizontal zone ---
        if len(highs) < 2 or len(lows) < 2:
            continue
        buf = BREAKOUT_BUFFER_ATR * atr[i]
        long_b = short_b = False
        tri_low = tri_high = ref_low = ref_high = None

        if BREAKOUT_MODE in ("any", "triangle"):
            r1, r2 = highs[-2], highs[-1]
            s1, s2 = lows[-2], lows[-1]
            res_now, res_prev = line_at(r1, r2, i), line_at(r1, r2, i - 1)
            sup_now, sup_prev = line_at(s1, s2, i), line_at(s1, s2, i - 1)
            line_ok = True
            if TRIANGLE_ONLY:
                a0 = min(r1["i"], s1["i"])
                gap_start = line_at(r1, r2, a0) - line_at(s1, s2, a0)
                gap_prev = res_prev - sup_prev
                line_ok = gap_start > 0 and 0 < gap_prev < CONVERGE_RATIO * gap_start
            if line_ok:
                long_b = c[i] > res_now + buf and c[i - 1] <= res_prev + buf
                short_b = c[i] < sup_now - buf and c[i - 1] >= sup_prev - buf
                tri_low = min(s1["price"], s2["price"])
                tri_high = max(r1["price"], r2["price"])
                ref_low, ref_high = s2["price"], r2["price"]

        if BREAKOUT_MODE in ("any", "zone") and not (long_b or short_b) \
                and len(highs) >= 3 and len(lows) >= 3:
            zres = max(p_["price"] for p_ in highs[-3:])      # resistance zone top
            zsup = min(p_["price"] for p_ in lows[-3:])       # support zone bottom
            if c[i] > zres + buf and c[i - 1] <= zres + buf:
                long_b = True
            elif c[i] < zsup - buf and c[i - 1] >= zsup - buf:
                short_b = True
            if long_b or short_b:
                tri_low = zsup
                tri_high = zres
                ref_low, ref_high = lows[-1]["price"], highs[-1]["price"]

        if long_b and (not TREND_FILTER or trend_ok(trend[i], 1)):
            setup = {"dir": "LONG", "bi": i, "ref": ref_low,
                     "tri_low": tri_low, "tri_high": tri_high}
        elif short_b and (not TREND_FILTER or trend_ok(trend[i], -1)):
            setup = {"dir": "SHORT", "bi": i, "ref": ref_high,
                     "tri_low": tri_low, "tri_high": tri_high}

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
    total = len(tr)
    print(f"\n=== TP / SL counts ({total} trades, SL mode: {SL_MODE}, trend filter: {TREND_FILTER}/{TREND_MODE}) ===")
    for k, m in enumerate(TP_LEVELS, start=1):
        cnt = int((tr["tp_reached"] >= k).sum())
        print(f"TP{k} ({m}R) reached: {cnt:4d}  ({100 * cnt / total:.1f}%)")
    sl_no_tp = int(((tr["exit"] == "SL") & (tr["tp_reached"] == 0)).sum())
    sl_any = int((tr["exit"] == "SL").sum())
    full = int((tr["exit"] == f"TP{len(TP_LEVELS)}").sum())
    tmo = int((tr["exit"] == "TIMEOUT").sum())
    print(f"Stopped out (SL) total: {sl_any}  | SL without any TP: {sl_no_tp} "
          f"({100 * sl_no_tp / total:.1f}%)")
    print(f"All TPs hit: {full} | timeout: {tmo}")
    print("Highest TP reached per trade:",
          {f"TP{k}" if k else "none": int((tr["tp_reached"] == k).sum())
           for k in range(len(TP_LEVELS) + 1)})
    print(f"Median stop distance: {tr['risk_pct'].median():.2f}% of price")

    print("\n=== Fixed SL, 20% scale-out at each TP (gross) ===")
    print(stats(tr, "R_fixed_gross"))
    print(f"=== Fixed SL (net, fee {FEE_PCT * 100:.2f}% per side) ===")
    print(stats(tr, "R_fixed_net"))
    print(f"\n=== SL to break-even after TP{BE_AFTER_TP} (gross) ===")
    print(stats(tr, "R_be_gross"))
    print("=== Break-even variant (net) ===")
    print(stats(tr, "R_be_net"))
    print("\n=== Per side (fixed SL, net) ===")
    print(pd.DataFrame({s: stats(g, "R_fixed_net") for s, g in tr.groupby("side")}).T.to_string())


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
