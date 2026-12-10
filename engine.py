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
    "EURUSD": {"ticker": "EURUSD=X", "name": "Euro / Dollar", "decimals": 5},
    "GBPUSD": {"ticker": "GBPUSD=X", "name": "Livre / Dollar", "decimals": 5},
    "USDJPY": {"ticker": "USDJPY=X", "name": "Dollar / Yen", "decimals": 3},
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


def get_trend_from_df(df, lookback=45):
    if df is None or df.empty:
        return "BULLISH"
    recent = df.tail(lookback)
    high_val = float(recent["High"].max())
    low_val = float(recent["Low"].min())
    idx_high = recent["High"].idxmax()
    idx_low = recent["Low"].idxmin()
    if high_val == low_val:
        return "BULLISH"
    return "BULLISH" if idx_low < idx_high else "BEARISH"


def compute_atr(df, period=14, fallback=1.0):
    if df is None or len(df) < 2:
        return fallback
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    val = float(tr.rolling(period).mean().iloc[-1])
    if not pd.notna(val) or val <= 0:
        return fallback
    return val


def find_order_block(df, direction, decimals, atr=None):
    """Détecte un Order Block marqué et profond avant une impulsion significative."""
    if df is None or len(df) < 8:
        return None

    sub = df.tail(80).reset_index(drop=True)
    highs = sub["High"].astype(float).tolist()
    lows = sub["Low"].astype(float).tolist()
    opens = sub["Open"].astype(float).tolist()
    closes = sub["Close"].astype(float).tolist()

    if atr is None or atr <= 0:
        span_all = max(highs) - min(lows)
        atr = max(span_all * 0.03, 10 ** (-decimals))

    min_impulse = max(atr * 0.9, 10 ** (-decimals) * 4)

    fallback_ob = None
    start_idx = max(1, len(sub) - 45)

    if direction == "BULLISH":
        for i in range(len(sub) - 3, start_idx, -1):
            is_bear_candle = closes[i] < opens[i]
            candle_range = highs[i] - lows[i]
            impulsive_move = (
                (highs[i + 1] - lows[i] >= min_impulse and closes[i + 1] > highs[i])
                or (i + 2 < len(sub) and (highs[i + 2] - lows[i] >= min_impulse and closes[i + 2] > highs[i]))
            )
            if is_bear_candle and impulsive_move and candle_range >= atr * 0.25:
                ob_candidate = {
                    "type": "OB Haussier",
                    "low": round(lows[i], decimals),
                    "high": round(highs[i], decimals),
                }
                if fallback_ob is None:
                    fallback_ob = ob_candidate
                if (highs[i + 1] - lows[i]) >= atr * 1.35 or (
                    i + 2 < len(sub) and (highs[i + 2] - lows[i]) >= atr * 1.35
                ):
                    return ob_candidate

        if fallback_ob is not None:
            return fallback_ob

        deep_slice = sub.tail(45)
        min_i = int(deep_slice["Low"].astype(float).idxmin())
        return {
            "type": "OB Haussier",
            "low": round(lows[min_i], decimals),
            "high": round(highs[min_i], decimals),
        }

    else:
        for i in range(len(sub) - 3, start_idx, -1):
            is_bull_candle = closes[i] > opens[i]
            candle_range = highs[i] - lows[i]
            impulsive_move = (
                (highs[i] - lows[i + 1] >= min_impulse and closes[i + 1] < lows[i])
                or (i + 2 < len(sub) and (highs[i] - lows[i + 2] >= min_impulse and closes[i + 2] < lows[i]))
            )
            if is_bull_candle and impulsive_move and candle_range >= atr * 0.25:
                ob_candidate = {
                    "type": "OB Baissier",
                    "low": round(lows[i], decimals),
                    "high": round(highs[i], decimals),
                }
                if fallback_ob is None:
                    fallback_ob = ob_candidate
                if (highs[i] - lows[i + 1]) >= atr * 1.35 or (
                    i + 2 < len(sub) and (highs[i] - lows[i + 2]) >= atr * 1.35
                ):
                    return ob_candidate

        if fallback_ob is not None:
            return fallback_ob

        deep_slice = sub.tail(45)
        max_i = int(deep_slice["High"].astype(float).idxmax())
        return {
            "type": "OB Baissier",
            "low": round(lows[max_i], decimals),
            "high": round(highs[max_i], decimals),
        }


def find_liquidity_levels(df_htf, df_ltf, current_price, decimals, atr_ltf=None):
    """Extrait des pools de liquidité profonds au-dessus et en-dessous du prix actuel."""
    candidates_high = []
    candidates_low = []

    if df_htf is not None and len(df_htf) >= 4:
        recent_htf = df_htf.tail(60)
        for h in recent_htf["High"].astype(float).tolist():
            if h > current_price:
                candidates_high.append(round(h, decimals))
        for l in recent_htf["Low"].astype(float).tolist():
            if l < current_price:
                candidates_low.append(round(l, decimals))

    if df_ltf is not None and len(df_ltf) >= 4:
        recent_ltf = df_ltf.tail(90)
        for h in recent_ltf["High"].astype(float).tolist():
            if h > current_price:
                candidates_high.append(round(h, decimals))
        for l in recent_ltf["Low"].astype(float).tolist():
            if l < current_price:
                candidates_low.append(round(l, decimals))

    atr_tol = (atr_ltf * 0.45) if (atr_ltf and atr_ltf > 0) else 0
    tol = max(current_price * 0.0025, atr_tol, 10 ** (-decimals) * 3)

    def cluster(levels, reverse=False):
        sorted_lvls = sorted(set(levels), reverse=reverse)
        out = []
        for lvl in sorted_lvls:
            if not out or abs(lvl - out[-1]) > tol:
                out.append(lvl)
            if len(out) >= 3:
                break
        return out

    liq_above = cluster(candidates_high, reverse=False)
    liq_below = cluster(candidates_low, reverse=True)

    return liq_above, liq_below


def score_setup(sym, bias, htf_trend, ltf_trend, price, ob_low, ob_high, sl_ref, tp1_ref, macro):
    """Calcule un indice de confiance sur 100 spécifique à un setup HTF/LTF."""
    score = 0

    if htf_trend == ltf_trend == bias:
        score += 30
    elif htf_trend == bias or ltf_trend == bias:
        score += 18
    else:
        score += 8

    low_c = min(float(ob_low), float(ob_high))
    high_c = max(float(ob_low), float(ob_high))
    span = max(high_c - low_c, abs(price) * 0.0015, 1e-6)
    buffer = span * 0.75

    if low_c <= price <= high_c:
        score += 30
    elif (low_c - buffer) <= price <= (high_c + buffer):
        score += 18
    else:
        score += 8

    risk = abs(price - float(sl_ref))
    reward = abs(float(tp1_ref) - price)
    if risk > 0 and reward > 0:
        rr = reward / risk
        if rr >= 2.0:
            score += 20
        elif rr >= 1.2:
            score += 14
        elif rr >= 0.7:
            score += 8
        else:
            score += 4

    dxy_chg = float((macro or {}).get("DXY", {}).get("change_24h", 0) or 0)
    if abs(dxy_chg) < 0.05:
        score += 10
    elif sym in ("XAUUSD", "EURUSD", "GBPUSD"):
        if (bias == "BULLISH" and dxy_chg < 0) or (bias == "BEARISH" and dxy_chg > 0):
            score += 20
        else:
            score += 5
    elif sym == "USDJPY":
        if (bias == "BULLISH" and dxy_chg > 0) or (bias == "BEARISH" and dxy_chg < 0):
            score += 20
        else:
            score += 5
    else:
        score += 12

    return max(0, min(100, int(round(score))))


def compute_mtf_setup(sym, df_htf, df_ltf, htf_label, ltf_label, decimals, macro):
    """Calcule un setup Liquidité + Order Block profonds + score de confiance sur paire HTF/LTF."""
    if df_htf is None or df_ltf is None or df_htf.empty or df_ltf.empty:
        return {"error": f"Données {htf_label}/{ltf_label} indisponibles"}

    current_price = float(df_ltf["Close"].iloc[-1])

    recent_htf = df_htf.tail(60)
    swing_high = float(recent_htf["High"].max())
    swing_low = float(recent_htf["Low"].min())
    idx_high = recent_htf["High"].idxmax()
    idx_low = recent_htf["Low"].idxmin()

    direction = "BULLISH" if idx_low < idx_high else "BEARISH"
    htf_trend = direction
    ltf_trend = get_trend_from_df(df_ltf, lookback=50)

    atr_ltf = compute_atr(df_ltf, period=14, fallback=max((swing_high - swing_low) * 0.03, 10 ** (-decimals)))
    ob = find_order_block(df_ltf, direction, decimals, atr=atr_ltf)
    liq_above, liq_below = find_liquidity_levels(df_htf, df_ltf, current_price, decimals, atr_ltf=atr_ltf)

    min_step = max(atr_ltf * 0.4, 10 ** (-decimals) * 3)

    if direction == "BULLISH":
        ob_low = ob["low"] if ob else round(current_price - atr_ltf * 2.0, decimals)
        ob_high = ob["high"] if ob else round(current_price - atr_ltf * 0.6, decimals)
        low_clean = round(min(ob_low, ob_high), decimals)
        high_clean = round(max(ob_low, ob_high), decimals)

        valid_above = [lvl for lvl in liq_above if lvl > current_price + min_step]
        tp1_candidate = valid_above[0] if valid_above else round(max(current_price + atr_ltf * 2.0, swing_high), decimals)
        tp2_candidate = valid_above[1] if len(valid_above) > 1 else round(max(tp1_candidate + atr_ltf * 1.8, swing_high), decimals)

        entry_ref = min(high_clean, round(tp1_candidate - min_step, decimals))
        if entry_ref <= low_clean:
            entry_ref = round(min(current_price, tp1_candidate - min_step), decimals)
        entry_ref = round(entry_ref, decimals)

        sl_ref = round(min(low_clean, entry_ref) - atr_ltf * 1.4, decimals)
        tp1_ref = round(max(tp1_candidate, entry_ref + min_step), decimals)
        tp2_ref = round(max(tp2_candidate, tp1_ref + min_step), decimals)
    else:
        ob_low = ob["low"] if ob else round(current_price + atr_ltf * 0.6, decimals)
        ob_high = ob["high"] if ob else round(current_price + atr_ltf * 2.0, decimals)
        low_clean = round(min(ob_low, ob_high), decimals)
        high_clean = round(max(ob_low, ob_high), decimals)

        valid_below = [lvl for lvl in liq_below if lvl < current_price - min_step]
        tp1_candidate = valid_below[0] if valid_below else round(min(current_price - atr_ltf * 2.0, swing_low), decimals)
        tp2_candidate = valid_below[1] if len(valid_below) > 1 else round(min(tp1_candidate - atr_ltf * 1.8, swing_low), decimals)

        entry_ref = max(low_clean, round(tp1_candidate + min_step, decimals))
        if entry_ref >= high_clean:
            entry_ref = round(max(current_price, tp1_candidate + min_step), decimals)
        entry_ref = round(entry_ref, decimals)

        sl_ref = round(max(high_clean, entry_ref) + atr_ltf * 1.4, decimals)
        tp1_ref = round(min(tp1_candidate, entry_ref - min_step), decimals)
        tp2_ref = round(min(tp2_candidate, tp1_ref - min_step), decimals)

    confidence = score_setup(
        sym=sym,
        bias=direction,
        htf_trend=htf_trend,
        ltf_trend=ltf_trend,
        price=current_price,
        ob_low=low_clean,
        ob_high=high_clean,
        sl_ref=sl_ref,
        tp1_ref=tp1_ref,
        macro=macro,
    )

    return {
        "pair": f"{htf_label}/{ltf_label}",
        "price": round(current_price, decimals),
        "bias": direction,
        "confidence_score": confidence,
        "ob": {
            "type": ob["type"] if ob else ("OB Haussier" if direction == "BULLISH" else "OB Baissier"),
            "low": low_clean,
            "high": high_clean,
        },
        "liq_above": liq_above,
        "liq_below": liq_below,
        "entry_ref": entry_ref,
        "sl_ref": sl_ref,
        "tp1_ref": tp1_ref,
        "tp2_ref": tp2_ref,
    }


def analyze_technicals(sym, ticker, decimals, macro):
    df_h4 = yf.download(ticker, period="60d", interval="4h", progress=False)
    df_h1 = yf.download(ticker, period="20d", interval="1h", progress=False)
    df_m15 = yf.download(ticker, period="10d", interval="15m", progress=False)
    df_m5 = yf.download(ticker, period="5d", interval="5m", progress=False)

    for df in [df_h4, df_h1, df_m15, df_m5]:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    current_price = float(df_m15["Close"].iloc[-1])

    recent_h4 = df_h4.tail(60)
    swing_high = float(recent_h4["High"].max())
    swing_low = float(recent_h4["Low"].min())
    idx_high = recent_h4["High"].idxmax()
    idx_low = recent_h4["Low"].idxmin()

    atr_h1 = compute_atr(df_h1, period=14, fallback=max((swing_high - swing_low) * 0.03, 10 ** (-decimals)))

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

    setup_h4_m15 = compute_mtf_setup(sym, df_h4, df_m15, "H4", "M15", decimals, macro)
    setup_h1_m5 = compute_mtf_setup(sym, df_h1, df_m5, "H1", "M5", decimals, macro)

    score_h4 = setup_h4_m15.get("confidence_score") if isinstance(setup_h4_m15, dict) else None
    score_h1 = setup_h1_m5.get("confidence_score") if isinstance(setup_h1_m5, dict) else None
    valid_scores = [s for s in (score_h4, score_h1) if isinstance(s, (int, float))]
    confidence_score = int(round(sum(valid_scores) / len(valid_scores))) if valid_scores else 50

    return {
        "price": round(current_price, decimals),
        "trend_h4": trend_h4,
        "confidence_score": confidence_score,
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
        "mtf_setups": {
            "H4_M15": setup_h4_m15,
            "H1_M5": setup_h1_m5,
        },
    }


def generate_ai_synthesis(macro, headlines, events, tech):
    api_key = os.environ.get("CLE_API_GEMINI") or os.environ.get("GEMINI_API_KEY") or GEMINI_API_KEY
    if not api_key:
        return {
            "status": "no_api_key",
            "summary": "Clé API Gemini non configurée : données techniques et macro publiées.",
        }

    prompt = (
        "Analyse macro et technique concise en français pour XAUUSD, NAS100, BTCUSD, EURUSD, GBPUSD et USDJPY : "
        + json.dumps(
            {"macro": macro, "headlines": headlines, "events": events, "tech": tech},
            ensure_ascii=False,
        )
    )
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    models = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-3.5-flash",
        "gemini-2.5-flash",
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
            tech[sym] = analyze_technicals(sym, cfg["ticker"], cfg["decimals"], macro)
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
