import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf

ET = ZoneInfo("America/New_York")

# 核心指數
INDEX_TICKERS = ["SPY", "QQQ", "FFTY", "^GSPC"]

# 中性廣度基準籃子（30隻跨板塊代表股，不含 day_gainers，避免選股偏差）
NEUTRAL_BREADTH_BASKET = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "BRK-B", "JPM", "V", "UNH",
    "JNJ", "WMT", "PG", "MA", "HD", "XOM", "CVX", "LLY", "ABBV", "MRK",
    "COST", "PEP", "KO", "CAT", "DE", "HON", "GE", "NEE", "DIS", "CRM"
]

# Martin Luk 五層漏斗預設觀察名單（可自行增減）
WATCHLIST_TICKERS = [
    "NVDA", "PLTR", "APP", "META", "TSLA", "CRWD", "AVGO", "NFLX", "ANET", "VST",
    "CEG", "GEV", "AXON", "RKLB", "HOOD", "COIN", "MSTR", "SHOP", "PANW", "NOW",
    "MELI", "SPOT", "DUOL", "TOST", "RDDT", "SOFI", "AFRM", "ALAB", "CLS", "FIX"
]


def calc_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def safe_float(val, digits=2):
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), digits)


def fetch_history(tickers, period="9mo"):
    df = yf.download(
        tickers=tickers,
        period=period,
        interval="1d",
        auto_adjust=True,  # 使用復權價 AdjClose，消除除息誤差
        group_by="ticker",
        progress=False,
        threads=True,
    )
    return df


def extract_ticker_df(bulk_df, ticker, single=False):
    if single:
        sub = bulk_df.copy()
    else:
        if ticker not in bulk_df.columns.get_level_values(0):
            return pd.DataFrame()
        sub = bulk_df[ticker].copy()
    sub = sub.dropna(subset=["Close"])
    return sub


def analyze_indices(bulk_df):
    results = {}
    latest_date = None

    for t in INDEX_TICKERS:
        df = extract_ticker_df(bulk_df, t)
        if len(df) < 55:
            continue
        close = df["Close"]
        ema20 = calc_ema(close, 20)
        ema21 = calc_ema(close, 21)
        sma50 = close.rolling(50).mean()

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        chg_pct = (last_close / prev_close - 1.0) * 100.0
        dt_str = df.index[-1].strftime("%Y-%m-%d")
        latest_date = dt_str

        # 20 EMA 斜率（對比 3 日前）
        slope_up = bool(ema20.iloc[-1] >= ema20.iloc[-4])

        key = "SPX" if t == "^GSPC" else t
        results[key] = {
            "price": safe_float(last_close),
            "changePct": safe_float(chg_pct),
            "ema20": safe_float(ema20.iloc[-1]),
            "ema21": safe_float(ema21.iloc[-1]),
            "sma50": safe_float(sma50.iloc[-1]),
            "above20Ema": bool(last_close >= ema20.iloc[-1]),
            "ema20Slope": "rising" if slope_up else "falling",
            "date": dt_str,
        }

    return results, latest_date


def analyze_neutral_breadth(bulk_df):
    up4 = 0
    down4 = 0
    above40 = 0
    qtr_up25 = 0
    qtr_down25 = 0
    valid = 0

    for t in NEUTRAL_BREADTH_BASKET:
        df = extract_ticker_df(bulk_df, t)
        if len(df) < 65:
            continue
        close = df["Close"]
        valid += 1

        daily_ret = (close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0
        if daily_ret >= 4.0:
            up4 += 1
        elif daily_ret <= -4.0:
            down4 += 1

        sma40 = close.rolling(40).mean().iloc[-1]
        if close.iloc[-1] >= sma40:
            above40 += 1

        qtr_ret = (close.iloc[-1] / close.iloc[-64] - 1.0) * 100.0
        if qtr_ret >= 25.0:
            qtr_up25 += 1
        elif qtr_ret <= -25.0:
            qtr_down25 += 1

    t2108_est = round((above40 / valid) * 100.0, 1) if valid > 0 else 0.0
    ratio = round(up4 / down4, 2) if down4 > 0 else float(up4)

    return {
        "mode": "neutral_basket",
        "sampleSize": valid,
        "up4": up4,
        "down4": down4,
        "ratio": ratio,
        "t2108": t2108_est,
        "qtrUp25": qtr_up25,
        "qtrDown25": qtr_down25,
    }


def analyze_watchlist(bulk_df):
    rows = []
    counts = {"leading": 0, "mediocre": 0, "lagging": 0, "aPlus": 0}

    for t in WATCHLIST_TICKERS:
        df = extract_ticker_df(bulk_df, t)
        if len(df) < 65:
            continue

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        vol = df["Volume"]

        ema9 = calc_ema(close, 9)
        ema21 = calc_ema(close, 21)
        ema50 = calc_ema(close, 50)

        last_c = float(close.iloc[-1])
        prev_c = float(close.iloc[-2])
        chg_pct = (last_c / prev_c - 1.0) * 100.0

        # Layer 1: 14日 ADR% 及 1M / 3M 升幅
        daily_range_pct = ((high / low) - 1.0) * 100.0
        adr14 = float(daily_range_pct.tail(14).mean())
        ret_1m = (last_c / float(close.iloc[-22]) - 1.0) * 100.0