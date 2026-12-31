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
        ret_3m = (last_c / float(close.iloc[-64]) - 1.0) * 100.0

        # Layer 2: 三大掃描器標籤
        scanners = []
        avg_vol20 = float(vol.tail(20).mean())
        if float(df["Open"].iloc[-1]) > prev_c * 1.02 and float(vol.iloc[-1]) > avg_vol20 * 1.3:
            scanners.append("Gap-Up")
        if ret_1m >= 15.0 or ret_3m >= 35.0:
            scanners.append("Leader")
        if float(daily_range_pct.tail(5).mean()) < adr14 * 0.75:
            scanners.append("Potent")

        # Layer 3: VCP / 內包日結構
        is_inside = bool(high.iloc[-1] <= high.iloc[-2] and low.iloc[-1] >= low.iloc[-2])
        is_vcp_tight = bool(float(daily_range_pct.tail(5).mean()) <= adr14 * 0.8)
        if is_inside and is_vcp_tight:
            structure = "Inside + VCP"
        elif is_inside:
            structure = "Inside Day"
        elif is_vcp_tight:
            structure = "VCP Tight"
        else:
            structure = "Normal"

        # Layer 4: Leading / Mediocre / Lagging
        e9, e21, e50 = float(ema9.iloc[-1]), float(ema21.iloc[-1]), float(ema50.iloc[-1])
        if last_c > e50 and e9 > e21 > e50:
            tier = "leading"
        elif last_c < e50 and e9 < e21 < e50:
            tier = "lagging"
        else:
            tier = "mediocre"

        is_a_plus = bool(tier == "leading" and adr14 >= 5.0 and (ret_1m >= 10.0 or ret_3m >= 25.0))
        counts[tier] += 1
        if is_a_plus:
            counts["aPlus"] += 1

        rows.append({
            "ticker": t,
            "price": safe_float(last_c),
            "changePct": safe_float(chg_pct),
            "adr14": safe_float(adr14),
            "ret1m": safe_float(ret_1m),
            "ret3m": safe_float(ret_3m),
            "ema9": safe_float(e9),
            "ema21": safe_float(e21),
            "ema50": safe_float(e50),
            "tier": tier,
            "scanners": scanners,
            "structure": structure,
            "isAPlus": is_a_plus,
            "date": df.index[-1].strftime("%Y-%m-%d"),
            "source": "LIVE",
        })

    rows.sort(key=lambda x: (x["isAPlus"], x["tier"] == "leading", x["ret1m"] or -999), reverse=True)
    return {"summary": counts, "total": len(rows), "items": rows}


def main():
    all_tickers = sorted(set(INDEX_TICKERS + NEUTRAL_BREADTH_BASKET + WATCHLIST_TICKERS))
    print(f"Downloading data for {len(all_tickers)} tickers...")
    bulk_df = fetch_history(all_tickers)

    indices, market_date = analyze_indices(bulk_df)
    breadth = analyze_neutral_breadth(bulk_df)
    watchlist = analyze_watchlist(bulk_df)

    now_et = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")
    payload = {
        "updatedAtEt": now_et,
        "updatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "marketDate": market_date,
        "source": "GitHub Actions · yfinance (AdjClose)",
        "indices": indices,
        "breadth": breadth,
        "watchlist": watchlist,
    }

    with open("dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Successfully generated dashboard_data.json for market date {market_date} at {now_et}")


if __name__ == "__main__":
    main()
