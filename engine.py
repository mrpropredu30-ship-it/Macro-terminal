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
        tp1_ref = swing_high
        tp2_ref = swing_high + (rng * 0.272)
    else:
        trend_h4 = "BEARISH"
        ote_618 = swing_low + (rng * 0.618)
        ote_705 = swing_low + (rng * 0.705)
        ote_786 = swing_low + (rng * 0.786)
        sl_ref = swing_high + (atr_h1 * 0.5)
        tp1_ref = swing_low
        tp2_ref = swing_low - (rng * 0.272)

    fvg_zone = "Aucun FVG récent"
    for i in range(len(df_h1) - 3, 2, -1):
        c1_high = float(df_h1["High"].iloc[i - 2])
        c1_low = float(df_h1["Low"].iloc[i - 2])
        c3_high = float(df_h1["High"].iloc[i])
        c3_low = float(df_h1["Low"].iloc[i])
        if c3_low > c1_high:
            fvg_zone = f"FVG Haussier H1 [{round(c1_high, decimals)} - {round(c3_low, decimals)}]"
            break
        elif c3_high < c1_low:
            fvg_zone = f"FVG Baissier H1 [{round(c3_high, decimals)} - {round(c1_low, decimals)}]"
            break

    sparkline = [round(float(x), decimals) for x in df_h1["Close"].tail(40).tolist()]

    return {
        "price": round(current_price, decimals),
        "trend_h4": trend_h4,
        "swing_high_h4": round(swing_high, decimals),
        "swing_low_h4": round(swing_low, decimals),
        "ote_618": round(ote_618, decimals),
        "ote_705": round(ote_705, decimals),
        "ote_786": round(ote_786, decimals),
        "fvg_h1": fvg_zone,
        "sl_ref": round(sl_ref, decimals),
        "tp1_ref": round(tp1_ref, decimals),
        "tp2_ref": round(tp2_ref, decimals),
        "sparkline": sparkline,
    }


def generate_ai_synthesis(macro, headlines, events, tech):
    api_key = os.environ.get("CLE_API_GEMINI") or os.environ.get("GEMINI_API_KEY") or GEMINI_API_KEY
    if not api_key:
        return {
            "status": "no_api_key",
            "summary": "Clé API Gemini non configurée : données techniques et macro publiées.",
        }

    prompt = (
        "Analyse macro et technique concise en français pour XAUUSD, NAS100 et BTCUSD : "
        + json.dumps(
            {"macro": macro, "headlines": headlines, "events": events, "tech": tech},
            ensure_ascii=False,
        )
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]
    last_error = "Erreur synthèse IA lors de l'appel API"

    for model_name in models:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return {"status": "ok", "model": model_name, "summary": text}
            try:
                err_msg = resp.json().get("error", {}).get("message", "")
            except Exception:
                err_msg = ""
            last_error = f"Erreur synthèse IA (HTTP {resp.status_code} sur {model_name}) : {err_msg}".strip()
        except Exception as e:
            last_error = f"Erreur synthèse IA ({model_name}) : {e}"

    return {"status": "error", "summary": last_error}


def main():
    macro = {}
    headlines = []
    events = []
    tech = {}

    if os.path.exists("data.json"):
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                existing = json.load(f)
            macro = existing.get("macro", macro)
            headlines = existing.get("headlines", headlines)
            events = existing.get("events", events)
            tech = existing.get("tech", tech)
        except Exception:
            pass

    try:
        macro = get_macro_context()
    except Exception:
        pass

    try:
        headlines, events = get_news_and_calendar()
    except Exception:
        pass

    for sym, cfg in ASSETS.items():
        try:
            tech[sym] = analyze_technicals(cfg["ticker"], cfg["decimals"])
        except Exception as e:
            tech[sym] = {"error": str(e)}

    synthesis = generate_ai_synthesis(macro, headlines, events, tech)

    output = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "macro": macro,
        "headlines": headlines,
        "events": events,
        "tech": tech,
        "ai_synthesis": synthesis,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
