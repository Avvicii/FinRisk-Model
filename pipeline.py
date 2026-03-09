"""
Financial Data Pipeline with Anomaly Detection
===============================================
Pulls equity data, cleans it, detects price/volume anomalies,
and outputs a structured CSV report + chart.

Usage:
    python pipeline.py --ticker RELIANCE.NS
    python pipeline.py --tickers RELIANCE.NS TCS.NS INFY.NS
    python pipeline.py --ticker RELIANCE.NS --window 30 --threshold 2.5
"""

import os
import sys
import logging
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import yfinance as yf


# ─────────────────────────────────────────────
# 0. SETUP — directories & logging
# ─────────────────────────────────────────────

DIRS = ["data", "output", "logs"]
for d in DIRS:
    os.makedirs(d, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler("logs/cleaning_log.txt"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. DATA INGESTION
# ─────────────────────────────────────────────

def ingest(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance and save raw CSV."""
    log.info(f"[{ticker}] Downloading {period} of OHLCV data...")

    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol.")

    # Flatten MultiIndex columns if present (yfinance sometimes returns them)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    raw_path = f"data/raw_{ticker.replace('.', '_')}.csv"
    df.to_csv(raw_path)
    log.info(f"[{ticker}] Raw data saved → {raw_path}  ({len(df)} rows)")
    return df


# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────

def clean(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Clean the raw dataframe and log every transformation."""
    log.info(f"[{ticker}] Starting data cleaning...")
    original_len = len(df)

    # 2a. Remove duplicate index entries
    dupes = df.index.duplicated().sum()
    if dupes:
        df = df[~df.index.duplicated(keep="first")]
        log.info(f"[{ticker}] Removed {dupes} duplicate row(s).")

    # 2b. Drop rows with any null OHLCV value
    nulls_before = df.isnull().sum().sum()
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    nulls_after = df.isnull().sum().sum()
    if nulls_before:
        log.info(f"[{ticker}] Dropped {nulls_before - nulls_after} null value(s).")

    # 2c. Enforce correct data types
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].astype(float)
    df["Volume"] = df["Volume"].astype(int)
    log.info(f"[{ticker}] Enforced dtypes: OHLC→float, Volume→int.")

    # 2d. Sanity check: High >= Low, Close within [Low, High]
    bad_hl = (df["High"] < df["Low"]).sum()
    if bad_hl:
        df = df[df["High"] >= df["Low"]]
        log.warning(f"[{ticker}] Removed {bad_hl} row(s) where High < Low.")

    bad_close = ((df["Close"] < df["Low"]) | (df["Close"] > df["High"])).sum()
    if bad_close:
        df = df[(df["Close"] >= df["Low"]) & (df["Close"] <= df["High"])]
        log.warning(f"[{ticker}] Removed {bad_close} row(s) where Close outside [Low, High].")

    # 2e. Sort by date ascending
    df = df.sort_index(ascending=True)

    rows_removed = original_len - len(df)
    log.info(
        f"[{ticker}] Cleaning complete. "
        f"{rows_removed} row(s) removed. {len(df)} clean rows remain."
    )

    clean_path = f"data/clean_{ticker.replace('.', '_')}.csv"
    df.to_csv(clean_path)
    log.info(f"[{ticker}] Clean data saved → {clean_path}")
    return df


# ─────────────────────────────────────────────
# 3. ANOMALY DETECTION
# ─────────────────────────────────────────────

def detect_anomalies(
    df: pd.DataFrame,
    ticker: str,
    window: int = 20,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Flag anomalies using rolling z-score on Close price and volume spikes.

    Parameters
    ----------
    window    : Rolling window size (trading days)
    threshold : Z-score threshold to flag price anomaly
    """
    log.info(
        f"[{ticker}] Running anomaly detection "
        f"(window={window}, z-threshold={threshold})..."
    )

    df = df.copy()

    # ── Price anomaly (rolling z-score) ──────────────────────────────────
    df["rolling_mean"] = df["Close"].rolling(window).mean()
    df["rolling_std"]  = df["Close"].rolling(window).std()
    df["z_score"] = (df["Close"] - df["rolling_mean"]) / df["rolling_std"]
    df["price_anomaly"] = df["z_score"].abs() > threshold

    # ── Volume spike (> 2× rolling average volume) ───────────────────────
    df["vol_mean"] = df["Volume"].rolling(window).mean()
    df["volume_spike"] = df["Volume"] > 2 * df["vol_mean"]

    # ── Daily return ──────────────────────────────────────────────────────
    df["daily_return_pct"] = df["Close"].pct_change() * 100

    # ── Combined flag ─────────────────────────────────────────────────────
    df["flagged"] = df["price_anomaly"] | df["volume_spike"]

    n_price  = df["price_anomaly"].sum()
    n_volume = df["volume_spike"].sum()
    n_both   = (df["price_anomaly"] & df["volume_spike"]).sum()
    log.info(
        f"[{ticker}] Anomalies found — "
        f"price: {n_price}, volume spikes: {n_volume}, both: {n_both}"
    )
    return df


# ─────────────────────────────────────────────
# 4. REPORT OUTPUT
# ─────────────────────────────────────────────

def export_report(df: pd.DataFrame, ticker: str) -> None:
    """Save flagged rows to CSV report."""
    flagged = df[df["flagged"]].copy()
    flagged = flagged[[
        "Open", "High", "Low", "Close", "Volume",
        "z_score", "daily_return_pct",
        "price_anomaly", "volume_spike",
    ]].round(4)

    report_path = f"output/anomalies_{ticker.replace('.', '_')}.csv"
    flagged.to_csv(report_path)
    log.info(f"[{ticker}] Anomaly report saved → {report_path}  ({len(flagged)} flagged rows)")


def export_chart(df: pd.DataFrame, ticker: str) -> None:
    """Plot close price with anomaly markers and save as PNG."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"{ticker} — Price Anomaly & Volume Spike Detection", fontsize=14, fontweight="bold")

    # ── Top panel: price ──────────────────────────────────────────────────
    ax1.plot(df.index, df["Close"], color="#2c3e50", linewidth=1.2, label="Close Price")
    ax1.plot(df.index, df["rolling_mean"], color="#3498db", linewidth=1,
             linestyle="--", alpha=0.7, label=f"{df['rolling_mean'].name} (rolling mean)")

    price_flags = df[df["price_anomaly"]]
    ax1.scatter(price_flags.index, price_flags["Close"],
                color="#e74c3c", zorder=5, s=50, label="Price Anomaly (|z| > threshold)")

    both_flags = df[df["price_anomaly"] & df["volume_spike"]]
    ax1.scatter(both_flags.index, both_flags["Close"],
                color="#8e44ad", zorder=6, s=80, marker="*", label="Price + Volume Anomaly")

    ax1.set_ylabel("Price (₹)", fontsize=10)
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # ── Bottom panel: volume ───────────────────────────────────────────────
    colors = ["#e74c3c" if spike else "#95a5a6" for spike in df["volume_spike"]]
    ax2.bar(df.index, df["Volume"], color=colors, width=1, label="Volume")
    ax2.plot(df.index, df["vol_mean"], color="#e67e22", linewidth=1.2,
             linestyle="--", label="Rolling avg volume")

    ax2.set_ylabel("Volume", fontsize=10)
    ax2.set_xlabel("Date", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.xticks(rotation=45)

    plt.tight_layout()
    chart_path = f"output/chart_{ticker.replace('.', '_')}.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"[{ticker}] Chart saved → {chart_path}")


# ─────────────────────────────────────────────
# 5. SUMMARY
# ─────────────────────────────────────────────

def print_summary(df: pd.DataFrame, ticker: str) -> None:
    """Print a quick analyst-style summary to stdout."""
    flagged = df[df["flagged"]]
    close   = df["Close"]

    print("\n" + "═" * 55)
    print(f"  SUMMARY  |  {ticker}")
    print("═" * 55)
    print(f"  Period          : {df.index[0].date()} → {df.index[-1].date()}")
    print(f"  Trading days    : {len(df)}")
    print(f"  Start price     : ₹{close.iloc[0]:,.2f}")
    print(f"  End price       : ₹{close.iloc[-1]:,.2f}")
    print(f"  Period return   : {((close.iloc[-1]/close.iloc[0])-1)*100:+.2f}%")
    print(f"  Max drawdown    : {((close / close.cummax()) - 1).min()*100:.2f}%")
    print(f"  Flagged events  : {len(flagged)}")
    print(f"    ↳ Price anomalies : {df['price_anomaly'].sum()}")
    print(f"    ↳ Volume spikes   : {df['volume_spike'].sum()}")
    print("═" * 55 + "\n")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def run_pipeline(ticker: str, window: int, threshold: float) -> None:
    """End-to-end pipeline for a single ticker."""
    try:
        raw_df      = ingest(ticker)
        clean_df    = clean(raw_df, ticker)
        analyzed_df = detect_anomalies(clean_df, ticker, window, threshold)
        export_report(analyzed_df, ticker)
        export_chart(analyzed_df, ticker)
        print_summary(analyzed_df, ticker)
    except Exception as e:
        log.error(f"[{ticker}] Pipeline failed: {e}")


def parse_args():
    parser = argparse.ArgumentParser(description="Financial Data Pipeline & Anomaly Detector")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ticker",  type=str,           help="Single ticker, e.g. RELIANCE.NS")
    group.add_argument("--tickers", type=str, nargs="+", help="Multiple tickers, e.g. RELIANCE.NS TCS.NS")
    parser.add_argument("--window",    type=int,   default=20,  help="Rolling window (default: 20)")
    parser.add_argument("--threshold", type=float, default=3.0, help="Z-score threshold (default: 3.0)")
    parser.add_argument("--period",    type=str,   default="1y",
                        help="Data period: 1mo 3mo 6mo 1y 2y 5y (default: 1y)")
    return parser.parse_args()


if __name__ == "__main__":
    args    = parse_args()
    tickers = [args.ticker] if args.ticker else args.tickers

    log.info(f"Pipeline started — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"Tickers: {tickers} | Window: {args.window} | Threshold: {args.threshold}")

    for ticker in tickers:
        run_pipeline(ticker.upper(), args.window, args.threshold)

    log.info("All done.")
