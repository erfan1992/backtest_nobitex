"""
Compare several symbols and several trend-filter modes in ONE table.
Needs backtest_nobitex.py in the same folder (it reuses its logic).

Usage:
    python backtest_compare.py [SYMBOLS] [DAYS] [binance|nobitex]
    python backtest_compare.py BTCUSDT,ETHUSDT,SOLUSDT 90 binance
"""
import sys
import numpy as np
import pandas as pd
import backtest_nobitex as bt

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
FEES = [0.002, 0.0005]      # per side: 0.20% and 0.05%

CONFIGS = [
    ("no trend filter",        dict(TREND_FILTER=False)),
    ("4h strict",              dict(TREND_FILTER=True, TREND_MODE="strict", ALLOW_SIDEWAYS=False)),
    ("4h loose",               dict(TREND_FILTER=True, TREND_MODE="loose", ALLOW_SIDEWAYS=False)),
    ("4h strict + sideways ok", dict(TREND_FILTER=True, TREND_MODE="strict", ALLOW_SIDEWAYS=True)),
]
KEYS = sorted({k for _, c in CONFIGS for k in c})
ORIG = {k: getattr(bt, k) for k in KEYS}


def pf(r):
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return round(float(pos / neg), 2) if neg > 0 else float("inf")


def net_r(tr, col, fee):
    return tr[col] - 2 * fee / (tr["risk_pct"] / 100.0)


def summarize(tr):
    n = len(tr)
    if n == 0:
        return {"trades": 0}
    row = {"trades": n,
           "TP1%": round(100 * (tr["tp_reached"] >= 1).mean(), 1),
           "TP5%": round(100 * (tr["tp_reached"] >= 5).mean(), 1),
           "SL%": round(100 * (tr["exit"] == "SL").mean(), 1),
           "gross_R": round(float(tr["R_fixed_gross"].sum()), 1),
           "gross_PF": pf(tr["R_fixed_gross"].to_numpy()),
           "BE_gross_R": round(float(tr["R_be_gross"].sum()), 1)}
    for fee in FEES:
        row[f"net_R@{fee * 100:g}%"] = round(float(net_r(tr, "R_fixed_gross", fee).sum()), 1)
    return row


def run_config(sym, df, cfg):
    for k, v in cfg.items():
        setattr(bt, k, v)
    try:
        return pd.DataFrame(bt.backtest_df(sym, df))
    finally:
        for k in KEYS:
            setattr(bt, k, ORIG[k])


def main():
    symbols = [s.strip() for s in sys.argv[1].split(",") if s.strip()] if len(sys.argv) > 1 else DEFAULT_SYMBOLS
    days = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].strip() else bt.DAYS
    source = sys.argv[3].strip().lower() if len(sys.argv) > 3 and sys.argv[3].strip() else "binance"

    rows, pooled = [], {name: [] for name, _ in CONFIGS}
    for sym in symbols:
        print(f"Downloading {sym} ({days} days) from {source} ...", flush=True)
        df = bt.fetch_binance(sym, days) if source == "binance" else bt.fetch_nobitex(sym, days)
        if df is None or len(df) < 500:
            print(f"{sym}: no data, skipped")
            continue
        for name, cfg in CONFIGS:
            tr = run_config(sym, df, cfg)
            pooled[name].append(tr)
            rows.append({"symbol": sym, "config": name, **summarize(tr)})
            print(f"  {sym} | {name}: {len(tr)} trades", flush=True)

    if not rows:
        print("No results.")
        return
    table = pd.DataFrame(rows)
    table.to_csv("compare.csv", index=False)

    print("\n=== Per symbol and config (fixed SL, 20% scale-out at TP1..TP5) ===")
    print(table.to_string(index=False))

    tot = []
    for name, _ in CONFIGS:
        frames = [f for f in pooled[name] if len(f)]
        tot.append({"config": name, **(summarize(pd.concat(frames)) if frames else {"trades": 0})})
    print("\n=== All symbols pooled ===")
    print(pd.DataFrame(tot).to_string(index=False))
    print("\nR = multiples of the risk per trade. net_R@x% = after fee x% per side.")
    print("Saved: compare.csv")


if __name__ == "__main__":
    main()
