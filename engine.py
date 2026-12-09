import json
import os
from datetime import datetime, timezone

import feedparser
import pandas as pd
import requests
import yfinance as yf

# --- CONFIGURATION ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

ASSETS = {
    "XAUUSD": {"ticker": "GC=F", "name": "Or (XAUUSD)", "decimals": 2},
    "NAS100": {"ticker": "NQ=F", "name": "Nasdaq 100", "decimals": 1},
    "BTCUSD": {"ticker": "BTC-USD", "name": "Bitcoin (BTCUSD)", "decimals": 0},
}

MACRO_TICKERS = {
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "VIX": "^VIX",
}


def get_macro_context():
    macro = {}
    for key, ticker in MACRO_TICKERS.items():
        try:
            df = yf.download(ticker, period="5d", interval="1h", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            last = float(df["Close"].iloc[-1])
            prev_day = float(df["Close"].iloc[-24]) if len(df) >= 24 else float(df["Close"].iloc[0])
            chg = ((last - prev_day) / prev_day) * 100
            macro[key] = {"price": round(last, 3), "change_24h": round(chg, 2)}
        except Exception:
            macro[key] = {"price": 0, "change_24h": 0}
    return macro


def get_news_and_calendar():
    headlines = []
    rss_urls = [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F,NQ=F,BTC-USD&region=US&lang=en-US",
        "https://www.investing.com/rss/news_285.rss",
        "https://www.investing.com/rss/news_14.rss",
    ]
    for url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:8]:
                headlines.append({
                    "title": entry.title,
                    "published": entry.get("published", ""),
                    "source": "Macro/Market",
                })
        except Exception:
            pass

    high_impact_events = []
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=10)
        if r.status_code == 200:
            for ev in r.json():
                if ev.get("impact") == "High" and ev.get("country") in ("USD", "EUR"):
                    high_impact_events.append({
                        "title": ev.get("title"),
                        "country": ev.get("country"),
                        "date": ev.get("date"),
                        "forecast": ev.get("forecast", ""),
                        "previous": ev.get("previous", ""),
                    })
    except Exception:
        pass

    return headlines[:12], high_impact_events[:10]


def analyze_technicals(ticker, decimals):
    df_h4 = yf.download(ticker, period="30d", interval="4h", progress=False)
    df_h1 = yf.download(ticker, period="10d", interval="1h", progress=False)
    df_m15 = yf.download(ticker, period="3d", interval="15m", progress=False)

    for df in [df_h4, df_h1, df_m15]:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    current_price = float(df_m15["Close"].iloc[-1])

    recent_h4 = df_h4.tail(30)
    swing_high = float(recent_h4["High"].max())
    swing_low = float(recent_h4["Low"].min())
    idx_high = recent_h4["High"].idxmax()
    idx_low = recent_h4["Low"].idxmin()

    tr = pd.concat([
        df_h1["High"] - df_h1["Low"],
        (df_h1["High"] - df_h1["Close"].shift()).abs(),
        (df_h1["Low"] - df_h1["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    atr_h1 = float(tr.rolling(14).mean().iloc[-1])

    rng = swing_high - swing_low
    if idx_low < idx_high:
        trend_h4 = "BULLISH"
        ote_618 = swing_high - (rng * 0.618)
        ote_705 = swing_high - (rng * 0.705)
        ote_786 = swing_high - (rng * 0.786)
        sl_ref = swing_low - (atr_h1 * 0.5)
        tp1_ref = swing
