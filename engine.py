import calendar
import json
import os
import time
from datetime import datetime, timedelta, timezone

import feedparser
import numpy as np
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

NEWS_MAX_AGE_HOURS = 48

M15_CACHE = {}
M5_CACHE = {}
ASSET_CCY = {
    "XAUUSD": ["USD"],
    "NAS100": ["USD"],
    "BTCUSD": ["USD"],
    "EURUSD": ["EUR", "USD"],
    "GBPUSD": ["GBP", "USD"],
    "USDJPY": ["USD", "JPY"],
}


def dl(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def get_macro_context():
    macro = {}
    for key, ticker in MACRO_TICKERS.items():
        try:
            df = dl(ticker, "5d", "1h")
            if len(df) == 0:
                macro[key] = {"price": 0, "change_24h": 0}
                continue
            last = float(df["Close"].iloc[-1])
            prev_day = float(df["Close"].iloc[-24]) if len(df) >= 24 else float(df["Close"].iloc[0])
            chg = ((last - prev_day) / prev_day) * 100 if prev_day else 0.0
            macro[key] = {"price": round(last, 3), "change_24h": round(chg, 2)}
        except Exception as e:
            print(f"[WARN] Macro {key} ({ticker}) : {e}")
            macro[key] = {"price": 0, "change_24h": 0}
    return macro


def parse_entry_date(entry):
    """Renvoie la date de publication en UTC, ou None si illisible."""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)
    raw = entry.get("published", "")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass
    return None


def parse_event_date(raw_date):
    """Parse une date d'événement économique en UTC, ou None si illisible."""
    if not raw_date:
        return None
    s = str(raw_date).strip()
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%m-%d-%Y %I:%M%p"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass
    return None


def get_news_and_calendar():
    headlines = []
    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(hours=NEWS_MAX_AGE_HOURS)
    seen_titles = set()
    rss_urls = [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F,NQ=F,BTC-USD&region=US&lang=en-US",
        "https://www.investing.com/rss/news_285.rss",
        "https://www.investing.com/rss/news_14.rss",
    ]
    for url in rss_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:15]:
                pub = parse_entry_date(entry)
                title = entry.get("title", "").strip()
                if pub is None or pub < cutoff or not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                headlines.append({
                    "title": title,
                    "published": pub.strftime("%d/%m %H:%M UTC"),
                    "_ts": pub.timestamp(),
                    "source": "Macro/Market",
                })
        except Exception as e:
            print(f"[WARN] Flux RSS {url} : {e}")

    high_impact_events = []
    event_cutoff = now_utc - timedelta(hours=1)
    try:
        r = requests.get("https://nfs.faireconomy.media/ff_calendar_thisweek.json", timeout=10)
        if r.status_code == 200:
            for ev in r.json():
                ev_time = parse_event_date(ev.get("date"))
                if ev_time and ev_time < event_cutoff:
                    continue
                if ev.get("impact") == "High" and ev.get("country") in ("USD", "EUR", "GBP", "JPY"):
                    high_impact_events.append({
                        "title": ev.get("title"),
                        "country": ev.get("country"),
                        "date": ev.get("date"),
                        "forecast": ev.get("forecast", ""),
                        "previous": ev.get("previous", ""),
                    })
        else:
            print(f"[WARN] Calendrier éco HTTP {r.status_code}")
    except Exception as e:
        print(f"[WARN] Calendrier éco : {e}")

    headlines.sort(key=lambda h: h["_ts"], reverse=True)
    for h in headlines:
        h.pop("_ts", None)
    return headlines[:12], high_impact_events[:15]


def get_trend_from_df(df, lookback=30):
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
    """Détecte le dernier Order Block cohérent avec la tendance."""
    if df is None or len(df) < 6:
        return None

    sub = df.tail(50).reset_index(drop=True)
    highs = sub["High"].astype(float).tolist()
    lows = sub["Low"].astype(float).tolist()
    opens = sub["Open"].astype(float).tolist()
    closes = sub["Close"].astype(float).tolist()

    if atr is None or atr <= 0:
        span_all = max(highs) - min(lows)
        atr = max(span_all * 0.03, 10 ** (-decimals))

    if direction == "BULLISH":
        for i in range(len(sub) - 3, 1, -1):
            is_bear_candle = closes[i] < opens[i]
            impulsive_move = (highs[i + 1] > highs[i] and closes[i + 1] > highs[i]) or (
                i + 2 < len(sub) and closes[i + 2] > highs[i]
            )
            if is_bear_candle and impulsive_move:
                return {
                    "type": "OB Haussier",
                    "low": round(lows[i], decimals),
                    "high": round(highs[i], decimals),
                }
        idx = max(0, len(sub) - 20)
        min_i = idx + min(range(len(sub[idx:])), key=lambda k: lows[idx + k])
        return {
            "type": "OB Haussier",
            "low": round(lows[min_i], decimals),
            "high": round(highs[min_i], decimals),
        }

    else:
        for i in range(len(sub) - 3, 1, -1):
            is_bull_candle = closes[i] > opens[i]
            impulsive_move = (lows[i + 1] < lows[i] and closes[i + 1] < lows[i]) or (
                i + 2 < len(sub) and closes[i + 2] < lows[i]
            )
            if is_bull_candle and impulsive_move:
                return {
                    "type": "OB Baissier",
                    "low": round(lows[i], decimals),
                    "high": round(highs[i], decimals),
                }
        idx = max(0, len(sub) - 20)
        max_i = idx + max(range(len(sub[idx:])), key=lambda k: highs[idx + k])
        return {
            "type": "OB Baissier",
            "low": round(lows[max_i], decimals),
            "high": round(highs[max_i], decimals),
        }


def find_liquidity_levels(df_htf, df_ltf, current_price, decimals, atr_ltf=None):
    """Extrait les niveaux de liquidité au-dessus et en-dessous du prix actuel."""
    candidates_high = []
    candidates_low = []

    if df_htf is not None and len(df_htf) >= 4:
        recent_htf = df_htf.tail(35)
        for h in recent_htf["High"].astype(float).tolist():
            if h > current_price:
                candidates_high.append(round(h, decimals))
        for l in recent_htf["Low"].astype(float).tolist():
            if l < current_price:
                candidates_low.append(round(l, decimals))

    if df_ltf is not None and len(df_ltf) >= 4:
        recent_ltf = df_ltf.tail(50)
        for h in recent_ltf["High"].astype(float).tolist():
            if h > current_price:
                candidates_high.append(round(h, decimals))
        for l in recent_ltf["Low"].astype(float).tolist():
            if l < current_price:
                candidates_low.append(round(l, decimals))

    atr_tol = (atr_ltf * 0.35) if (atr_ltf and atr_ltf > 0) else 0
    tol = max(current_price * 0.0018, atr_tol, 10 ** (-decimals) * 2)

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


def score_setup(sym, bias, htf_trend, ltf_trend, entry_ref, ob_low, ob_high, sl_ref, tp1_ref, macro):
    """Calcule un indice de confiance sur 100 à partir de entry_ref."""
    score = 0

    if htf_trend == ltf_trend == bias:
        score += 30
    elif htf_trend == bias or ltf_trend == bias:
        score += 18
    else:
        score += 8

    entry = float(entry_ref)
    low_c = min(float(ob_low), float(ob_high))
    high_c = max(float(ob_low), float(ob_high))
    span = max(high_c - low_c, abs(entry) * 0.0015, 1e-6)
    buffer = span * 0.75

    if low_c <= entry <= high_c:
        score += 30
    elif (low_c - buffer) <= entry <= (high_c + buffer):
        score += 18
    else:
        score += 8

    risk = abs(entry - float(sl_ref))
    reward = abs(float(tp1_ref) - entry)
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


def compute_mtf_setup(sym, df_htf, df_ltf, htf_label, ltf_label, decimals, macro, anchor):
    """Calcule le setup H4/M15 aligné sur le biais et la structure de référence de l'actif."""
    if df_htf is None or df_ltf is None or df_htf.empty or df_ltf.empty:
        return {"error": f"Données {htf_label}/{ltf_label} indisponibles"}

    current_price = float(anchor["price"])
    direction = anchor["trend_h4"]
    htf_trend = direction
    ltf_trend = get_trend_from_df(df_ltf, lookback=30)

    atr_ltf = compute_atr(
        df_ltf,
        period=14,
        fallback=max((anchor["swing_high_h4"] - anchor["swing_low_h4"]) * 0.03, 10 ** (-decimals)),
    )
    ob = find_order_block(df_ltf, direction, decimals, atr=atr_ltf)
    liq_above, liq_below = find_liquidity_levels(df_htf, df_ltf, current_price, decimals, atr_ltf=atr_ltf)

    min_step = max(atr_ltf * 0.35, 10 ** (-decimals) * 3)

    if direction == "BULLISH":
        ote_low = min(anchor["ote_618"], anchor["ote_786"])
        ote_high = max(anchor["ote_618"], anchor["ote_786"])
        ob_low = ob["low"] if ob else ote_low
        ob_high = ob["high"] if ob else ote_high
        low_clean = round(min(ob_low, ob_high), decimals)
        high_clean = round(max(ob_low, ob_high), decimals)

        valid_above = [lvl for lvl in liq_above if lvl > current_price + min_step]
        tp1_target = (
            float(anchor["tp1_ref"])
            if float(anchor["tp1_ref"]) > current_price + min_step
            else (valid_above[0] if valid_above else round(current_price + atr_ltf * 1.5, decimals))
        )
        tp2_target = (
            float(anchor["tp2_ref"])
            if float(anchor["tp2_ref"]) > tp1_target + min_step
            else (valid_above[1] if len(valid_above) > 1 else round(tp1_target + atr_ltf * 1.2, decimals))
        )

        entry_candidate = (
            anchor["ote_705"]
            if (min_step < tp1_target - anchor["ote_705"])
            else min(high_clean, tp1_target - min_step)
        )
        entry_ref = round(min(entry_candidate, tp1_target - min_step), decimals)
        if entry_ref <= 0:
            entry_ref = round(min(current_price, tp1_target - min_step), decimals)

        sl_candidate = (
            float(anchor["sl_ref"])
            if float(anchor["sl_ref"]) < entry_ref
            else round(min(low_clean, entry_ref) - atr_ltf * 1.2, decimals)
        )
        sl_ref = round(min(sl_candidate, entry_ref - min_step), decimals)
        tp1_ref = round(max(tp1_target, entry_ref + min_step), decimals)
        tp2_ref = round(max(tp2_target, tp1_ref + min_step), decimals)
    else:
        ote_low = min(anchor["ote_618"], anchor["ote_786"])
        ote_high = max(anchor["ote_618"], anchor["ote_786"])
        ob_low = ob["low"] if ob else ote_low
        ob_high = ob["high"] if ob else ote_high
        low_clean = round(min(ob_low, ob_high), decimals)
        high_clean = round(max(ob_low, ob_high), decimals)

        valid_below = [lvl for lvl in liq_below if lvl < current_price - min_step]
        tp1_target = (
            float(anchor["tp1_ref"])
            if float(anchor["tp1_ref"]) < current_price - min_step
            else (valid_below[0] if valid_below else round(current_price - atr_ltf * 1.5, decimals))
        )
        tp2_target = (
            float(anchor["tp2_ref"])
            if float(anchor["tp2_ref"]) < tp1_target - min_step
            else (valid_below[1] if len(valid_below) > 1 else round(tp1_target - atr_ltf * 1.2, decimals))
        )

        entry_candidate = (
            anchor["ote_705"]
            if (min_step < anchor["ote_705"] - tp1_target)
            else max(low_clean, tp1_target + min_step)
        )
        entry_ref = round(max(entry_candidate, tp1_target + min_step), decimals)

        sl_candidate = (
            float(anchor["sl_ref"])
            if float(anchor["sl_ref"]) > entry_ref
            else round(max(high_clean, entry_ref) + atr_ltf * 1.2, decimals)
        )
        sl_ref = round(max(sl_candidate, entry_ref + min_step), decimals)
        tp1_ref = round(min(tp1_target, entry_ref - min_step), decimals)
        tp2_ref = round(min(tp2_target, tp1_ref - min_step), decimals)

    confidence = score_setup(
        sym=sym,
        bias=direction,
        htf_trend=htf_trend,
        ltf_trend=ltf_trend,
        entry_ref=entry_ref,
        ob_low=low_clean,
        ob_high=high_clean,
        sl_ref=sl_ref,
        tp1_ref=tp1_ref,
        macro=macro,
    )

    risk = abs(entry_ref - sl_ref)
    rr_tp1 = round(abs(tp1_ref - entry_ref) / risk, 2) if risk > 0 else None
    distance_pct = round((entry_ref - current_price) / current_price * 100, 2) if current_price else None

    setup_id = f"{direction}_{anchor['swing_high_h4']}_{anchor['swing_low_h4']}"

    return {
        "setup_id": setup_id,
        "pair": f"{htf_label}/{ltf_label}",
        "price": round(current_price, decimals),
        "rr_tp1": rr_tp1,
        "distance_entry_pct": distance_pct,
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


def resample_ohlc(df, rule):
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in df.columns:
        agg["Volume"] = "sum"
    try:
        out = df.resample(rule).agg(agg)
    except (ValueError, KeyError):
        out = df.resample(rule.replace("ME", "M")).agg(agg)
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def atr_series(df, period=14):
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - df["Close"].shift()).abs(),
        (df["Low"] - df["Close"].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def rsi_series(close, period=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = up / dn.replace(0, 1e-12)
    return 100 - 100 / (1 + rs)


def find_swings(df, k=2):
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    highs, lows = [], []
    for i in range(k, len(df) - k):
        if H[i] == H[i - k:i + k + 1].max() and H[i] > H[i - k:i].max():
            highs.append(i)
        if L[i] == L[i - k:i + k + 1].min() and L[i] < L[i - k:i].min():
            lows.append(i)
    return highs, lows


def detect_structure(df, k=2):
    """Suit les cassures de swing (clôture) : BOS = continuation, CHoCH = retournement."""
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    C = df["Close"].to_numpy(dtype=float)
    sh, sl = find_swings(df, k)
    conf_h = {i + k: i for i in sh}
    conf_l = {i + k: i for i in sl}
    trend, last_sh, last_sl, events = None, None, None, []
    for i in range(len(df)):
        if i in conf_h:
            last_sh = [conf_h[i], False]
        if i in conf_l:
            last_sl = [conf_l[i], False]
        if last_sh and not last_sh[1] and C[i] > H[last_sh[0]]:
            j0 = last_sh[0]
            o = j0 + int(np.argmin(L[j0:i + 1]))
            events.append({
                "kind": "CHoCH" if trend == "BEARISH" else "BOS",
                "dir": "BULLISH",
                "level": H[j0],
                "i": i,
                "origin_i": o,
            })
            trend = "BULLISH"
            last_sh[1] = True
        if last_sl and not last_sl[1] and C[i] < L[last_sl[0]]:
            j0 = last_sl[0]
            o = j0 + int(np.argmax(H[j0:i + 1]))
            events.append({
                "kind": "CHoCH" if trend == "BULLISH" else "BOS",
                "dir": "BEARISH",
                "level": L[j0],
                "i": i,
                "origin_i": o,
            })
            trend = "BEARISH"
            last_sl[1] = True
    return trend, events, sh, sl


def tf_read(df):
    """Lecture d'une unité de temps : structure, élan, RSI, volatilité, position vs moyenne 200."""
    if df is None or len(df) < 20:
        return None
    H = df["High"].to_numpy(dtype=float)
    L = df["Low"].to_numpy(dtype=float)
    C = df["Close"].to_numpy(dtype=float)
    sh, sl = find_swings(df, 2)
    struct = "Range"
    if len(sh) >= 2 and len(sl) >= 2:
        hh = H[sh[-1]] > H[sh[-2]]
        hl = L[sl[-1]] > L[sl[-2]]
        if hh and hl:
            struct = "Haussière"
        elif not hh and not hl:
            struct = "Baissière"
    atr = atr_series(df, 14)
    a14 = float(atr.iloc[-1])
    if not np.isfinite(a14) or a14 <= 0:
        return None
    a5 = float(atr_series(df, 5).iloc[-1])
    if struct == "Range" and np.isfinite(a5) and a5 < 0.65 * a14:
        struct = "Compression"
    mom = (C[-1] - C[-6]) / a14
    prev = (C[-6] - C[-11]) / a14
    if mom > 0.3:
        elan = "Haussier fort" if (mom >= 1 and mom >= prev * 0.8) else ("Haussier, s'essouffle" if mom < prev else "Haussier")
    elif mom < -0.3:
        elan = "Baissier fort" if (mom <= -1 and mom <= prev * 0.8) else ("Baissier, s'essouffle" if mom > prev else "Baissier")
    else:
        elan = "Neutre"
    rsi = float(rsi_series(df["Close"]).iloc[-1])
    base = float(atr.tail(100).mean())
    ratio = a14 / base if (np.isfinite(base) and base > 0) else 1
    vol = "Élevée" if ratio > 1.25 else ("Faible" if ratio < 0.8 else "Normale")
    ma = None
    if len(df) >= 200:
        m = float(df["Close"].rolling(200).mean().iloc[-1])
        if np.isfinite(m):
            ma = "Au-dessus" if C[-1] > m else "En dessous"
    return {
        "structure": struct,
        "elan": elan,
        "rsi": round(rsi, 1) if np.isfinite(rsi) else None,
        "volatilite": vol,
        "ma200": ma,
    }


def volume_profile(df_part, bins=40):
    if df_part is None or len(df_part) < 5:
        return None
    H = df_part["High"].to_numpy(dtype=float)
    L = df_part["Low"].to_numpy(dtype=float)
    lo, hi = float(L.min()), float(H.max())
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return None
    vol = df_part["Volume"].to_numpy(dtype=float) if "Volume" in df_part.columns else np.ones(len(df_part))
    if not np.isfinite(vol).all() or vol.sum() <= 0:
        vol = np.ones(len(df_part))
    edges = np.linspace(lo, hi, bins + 1)
    w = np.zeros(bins)
    for h, l, v in zip(H, L, vol):
        a = max(0, min(bins - 1, int(np.searchsorted(edges, l, side="right")) - 1))
        b = max(0, min(bins - 1, int(np.searchsorted(edges, h, side="right")) - 1))
        w[a:b + 1] += v / (b - a + 1)
    p = int(np.argmax(w))
    a, b, total = p, p, w[p]
    while total < w.sum() * 0.7 and (a > 0 or b < bins - 1):
        left = w[a - 1] if a > 0 else -1
        right = w[b + 1] if b < bins - 1 else -1
        if right >= left:
            b += 1
            total += w[b]
        else:
            a -= 1
            total += w[a]
    return {"poc": float((edges[p] + edges[p + 1]) / 2), "val": float(edges[a]), "vah": float(edges[b + 1])}


def ohlc_tail(df, ts_fn, r_fn, n=90):
    if df is None or df.empty:
        return []
    sub = df.tail(n)
    return [
        [ts_fn(i), r_fn(o), r_fn(h), r_fn(l), r_fn(c)]
        for i, o, h, l, c in zip(sub.index, sub["Open"], sub["High"], sub["Low"], sub["Close"])
    ]


def build_structure(sym, decimals, df_h4, df_h1, df_m15, df_d, price):
    def r(x):
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        return round(x, decimals) if np.isfinite(x) else None

    def ts(idx):
        try:
            t = pd.Timestamp(idx)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            return t.isoformat()
        except Exception:
            return None

    if df_h4 is None or df_d is None or len(df_h4) < 30 or len(df_d) < 30:
        raise ValueError("Historique insuffisant pour la structure")

    H = df_h4["High"].to_numpy(dtype=float)
    L = df_h4["Low"].to_numpy(dtype=float)
    atr4 = float(atr_series(df_h4).iloc[-1])
    if not np.isfinite(atr4) or atr4 <= 0:
        atr4 = max(float(np.max(H[-30:]) - np.min(L[-30:])) * 0.03, 10 ** (-decimals))

    trend, events, sh, sl = detect_structure(df_h4)

    if events:
        e = events[-1]
        o = e["origin_i"]
        if e["dir"] == "BULLISH":
            leg_lo, leg_hi = float(L[o]), float(H[o:].max())
        else:
            leg_hi, leg_lo = float(H[o]), float(L[o:].min())
        signal = {
            "kind": e["kind"],
            "dir": e["dir"],
            "level": r(e["level"]),
            "time": ts(df_h4.index[e["i"]]),
        }
    else:
        tail = df_h4.tail(30)
        leg_lo, leg_hi = float(tail["Low"].min()), float(tail["High"].max())
        trend = get_trend_from_df(df_h4, 30)
        signal = None

    rng = max(leg_hi - leg_lo, 1e-9)
    bull = trend == "BULLISH"
    pos = (price - leg_lo) / rng
    ote = (leg_hi - 0.79 * rng, leg_hi - 0.62 * rng) if bull else (leg_lo + 0.62 * rng, leg_lo + 0.79 * rng)

    tol = max(atr4 * 0.5, price * 0.0008)
    pts = sorted([(float(H[i]), i) for i in sh] + [(float(L[i]), i) for i in sl])
    clusters = []
    for p, i in pts:
        if clusters and p - clusters[-1]["hi"] <= tol and p - clusters[-1]["lo"] <= tol * 2:
            c = clusters[-1]
            c["hi"] = p
            c["n"] += 1
            c["last"] = max(c["last"], i)
        else:
            clusters.append({"lo": p, "hi": p, "n": 1, "last": i})

    zones = []
    for c in clusters:
        if c["n"] < 2:
            continue
        lo, hi = c["lo"] - tol * 0.25, c["hi"] + tol * 0.25
        kind = "resistance" if lo > price else ("support" if hi < price else "en_cours")
        zones.append({
            "type": kind,
            "low": r(lo),
            "high": r(hi),
            "reactions": c["n"],
            "last_touch": ts(df_h4.index[c["last"]]),
        })
    res = sorted([z for z in zones if z["type"] == "resistance"], key=lambda z: z["low"])[:3]
    sup = sorted([z for z in zones if z["type"] == "support"], key=lambda z: -z["high"])[:3]
    cur_z = [z for z in zones if z["type"] == "en_cours"][:1]

    def fvgs(df, label, atr_val):
        if df is None or len(df) < 5:
            return []
        Hh = df["High"].to_numpy(dtype=float)
        Ll = df["Low"].to_numpy(dtype=float)
        out = []
        start = max(2, len(df) - 150)
        for i in range(start, len(df)):
            if Ll[i] > Hh[i - 2] and Ll[i] - Hh[i - 2] >= atr_val * 0.15:
                lo, hi = float(Hh[i - 2]), float(Ll[i])
                later = Ll[i + 1:]
                if len(later) and later.min() <= lo:
                    continue
                out.append({
                    "type": "fvg_haussier",
                    "tf": label,
                    "low": r(lo),
                    "high": r(hi),
                    "time": ts(df.index[i - 1]),
                })
            if Hh[i] < Ll[i - 2] and Ll[i - 2] - Hh[i] >= atr_val * 0.15:
                lo, hi = float(Hh[i]), float(Ll[i - 2])
                later = Hh[i + 1:]
                if len(later) and later.max() >= hi:
                    continue
                out.append({
                    "type": "fvg_baissier",
                    "tf": label,
                    "low": r(lo),
                    "high": r(hi),
                    "time": ts(df.index[i - 1]),
                })
        out.sort(key=lambda z: abs((z["low"] + z["high"]) / 2 - price))
        return out[:3]

    atr1 = float(atr_series(df_h1).iloc[-1]) if (df_h1 is not None and len(df_h1) > 20) else atr4 / 2
    if not np.isfinite(atr1) or atr1 <= 0:
        atr1 = atr4 / 2
    fvg_list = fvgs(df_h4, "H4", atr4) + fvgs(df_h1, "H1", atr1)
    ob = find_order_block(df_h4, trend or "BULLISH", decimals, atr=atr4)
    ob_list = (
        [{
            "type": "ob_haussier" if "Haussier" in ob["type"] else "ob_baissier",
            "tf": "H4",
            "low": ob["low"],
            "high": ob["high"],
        }]
        if ob
        else []
    )

    today = datetime.now(timezone.utc).date()
    d_done = df_d if df_d.index[-1].date() < today else df_d.iloc[:-1]
    prev_d = d_done.iloc[-1]
    wk = resample_ohlc(df_d, "W-SUN" if sym == "BTCUSD" else "W-FRI")
    wk_in_progress = wk.index[-1].date() >= today
    prev_w = wk.iloc[-2] if wk_in_progress and len(wk) > 1 else wk.iloc[-1]
    cur_w = wk.iloc[-1] if wk_in_progress else None
    prev_w_label = (wk.index[-2] if wk_in_progress and len(wk) > 1 else wk.index[-1]).date()
    mo = resample_ohlc(df_d, "ME")
    prev_m = mo.iloc[-2] if len(mo) > 1 else mo.iloc[-1]

    liq = [
        ("Haut de la veille", prev_d["High"]),
        ("Bas de la veille", prev_d["Low"]),
        ("Haut sem. préc.", prev_w["High"]),
        ("Bas sem. préc.", prev_w["Low"]),
        ("Haut du mois préc.", prev_m["High"]),
        ("Bas du mois préc.", prev_m["Low"]),
    ]
    for i in sh[-12:]:
        if H[i + 1:].size == 0 or H[i + 1:].max() < H[i]:
            liq.append((f"Sommet H4 du {df_h4.index[i].strftime('%d/%m')}", H[i]))
    for i in sl[-12:]:
        if L[i + 1:].size == 0 or L[i + 1:].min() > L[i]:
            liq.append((f"Creux H4 du {df_h4.index[i].strftime('%d/%m')}", L[i]))
    hs = sorted(H[sh[-12:]]) if sh else []
    for a, b in zip(hs, hs[1:]):
        if b - a <= tol * 0.4 and b > price:
            liq.append(("Sommets égaux H4", (a + b) / 2))
    ls_ = sorted(L[sl[-12:]]) if sl else []
    for a, b in zip(ls_, ls_[1:]):
        if b - a <= tol * 0.4 and a < price:
            liq.append(("Creux égaux H4", (a + b) / 2))

    above = sorted([(n, float(p)) for n, p in liq if float(p) > price], key=lambda x: x[1])
    below = sorted([(n, float(p)) for n, p in liq if float(p) < price], key=lambda x: -x[1])

    def dedupe(items):
        out = []
        for n, p in items:
            if not any(abs(p - q) <= tol * 0.2 for _, q in out):
                out.append((n, p))
        return out[:4]

    liquidity = {
        "above": [{"label": n, "price": r(p)} for n, p in dedupe(above)],
        "below": [{"label": n, "price": r(p)} for n, p in dedupe(below)],
    }

    def piv(row):
        h, l, c = float(row["High"]), float(row["Low"]), float(row["Close"])
        p = (h + l + c) / 3
        return {
            "R2": r(p + (h - l)),
            "R1": r(2 * p - l),
            "P": r(p),
            "S1": r(2 * p - h),
            "S2": r(p - (h - l)),
        }

    reperes = {
        "pivots_semaine": piv(prev_w),
        "pivots_jour": piv(prev_d),
        "plage_20": [r(d_done["Low"].tail(20).min()), r(d_done["High"].tail(20).max())],
        "plage_60": [r(d_done["Low"].tail(60).min()), r(d_done["High"].tail(60).max())],
        "nwog": None,
        "profil": None,
    }
    if sym != "BTCUSD" and cur_w is not None:
        a, b = float(prev_w["Close"]), float(cur_w["Open"])
        if abs(a - b) > 10 ** (-decimals):
            reperes["nwog"] = [r(min(a, b)), r(max(a, b))]

    if df_h1 is not None and len(df_h1) > 20:
        dates = np.array(df_h1.index.date)
        prev_mask = (dates > prev_w_label - timedelta(days=7)) & (dates <= prev_w_label)
        cur_mask = dates > prev_w_label
        vp_prev = volume_profile(df_h1[prev_mask])
        vp_cur = volume_profile(df_h1[cur_mask])
        if vp_prev:
            cur_part = df_h1[cur_mask]
            naked = bool(len(cur_part)) and not (
                float(cur_part["Low"].min()) <= vp_prev["poc"] <= float(cur_part["High"].max())
            )
            if price > vp_prev["vah"]:
                lecture = "Prix au-dessus de la zone de valeur précédente : le marché a quitté l'équilibre par le haut."
            elif price < vp_prev["val"]:
                lecture = "Prix sous la zone de valeur précédente : le marché a quitté l'équilibre par le bas."
            else:
                lecture = "Prix dans la zone de valeur précédente : marché en équilibre, retours vers le POC probables."
            reperes["profil"] = {
                "val_prec": [r(vp_prev["val"]), r(vp_prev["vah"])],
                "poc_prec": r(vp_prev["poc"]),
                "val_cours": [r(vp_cur["val"]), r(vp_cur["vah"])] if vp_cur else None,
                "poc_cours": r(vp_cur["poc"]) if vp_cur else None,
                "poc_nu": r(vp_prev["poc"]) if naked else None,
                "lecture": lecture,
            }

    wk_rule = "W-SUN" if sym == "BTCUSD" else "W-FRI"
    mtf = []
    for label, df_tf in (
        ("Mensuel", resample_ohlc(df_d, "ME")),
        ("Hebdomadaire", resample_ohlc(df_d, wk_rule)),
        ("Journalier", df_d),
        ("4 h", df_h4),
        ("1 h", df_h1),
        ("15 min", df_m15),
    ):
        try:
            read = tf_read(df_tf)
        except Exception:
            read = None
        if read:
            read["tf"] = label
            mtf.append(read)

    groups = {}
    for m in mtf:
        groups.setdefault(m["structure"], []).append(m["tf"].lower())
    names = {
        "Haussière": "tendance haussière",
        "Baissière": "tendance baissière",
        "Range": "range",
        "Compression": "compression",
    }
    mtf_text = ", ".join(f"{names[k]} en {', '.join(v)}" for k, v in groups.items())
    mtf_text = (mtf_text[:1].upper() + mtf_text[1:] + ".") if mtf_text else ""

    def pc(x):
        return f"{(x - price) / price * 100:+.2f} %"

    zone_txt = "moitié basse (discount)" if pos < 0.5 else "moitié haute (premium)"
    summary = f"Structure {'haussière' if bull else 'baissière'} en 4 h. Le prix est dans la {zone_txt} de la jambe en cours"
    if res:
        summary += f" ; résistance la plus proche {r(res[0]['low'])} – {r(res[0]['high'])} ({pc(res[0]['low'])})"
    if sup:
        summary += f", support {r(sup[0]['low'])} – {r(sup[0]['high'])} ({pc(sup[0]['high'])})"
    summary += "."

    return {
        "price": r(price),
        "trend": trend or "BULLISH",
        "signal": signal,
        "summary": summary,
        "leg": {
            "low": r(leg_lo),
            "high": r(leg_hi),
            "eq": r(leg_lo + rng / 2),
            "pos": round(pos * 100, 1),
            "ote": [r(min(ote)), r(max(ote))],
            "in_ote": bool(min(ote) <= price <= max(ote)),
        },
        "zones": {"resistances": res, "supports": sup, "en_cours": cur_z},
        "fvg": fvg_list,
        "ob": ob_list,
        "liquidity": liquidity,
        "reperes": reperes,
        "mtf": mtf,
        "mtf_text": mtf_text,
        "ohlc_h4": ohlc_tail(df_h4, ts, r, 90),
        "ohlc_h1": ohlc_tail(df_h1, ts, r, 90),
        "ohlc_m15": ohlc_tail(df_m15, ts, r, 90),
    }


def analyze_technicals(sym, ticker, decimals, macro):
    df_h4 = dl(ticker, "60d", "4h")
    df_h1 = dl(ticker, "30d", "1h")
    df_m15 = dl(ticker, "5d", "15m")

    if df_m15.empty:
        raise ValueError(f"Aucune donnée M15 pour {sym}")

    current_price = float(df_m15["Close"].iloc[-1])

    recent_h4 = df_h4.tail(30)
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

    anchor = {
        "price": round(current_price, decimals),
        "trend_h4": trend_h4,
        "swing_high_h4": round(swing_high, decimals),
        "swing_low_h4": round(swing_low, decimals),
        "ote_618": round(ote_618, decimals),
        "ote_705": round(ote_705, decimals),
        "ote_786": round(ote_786, decimals),
        "sl_ref": round(sl_ref, decimals),
        "tp1_ref": round(tp1_ref, decimals),
        "tp2_ref": round(tp2_ref, decimals),
    }

    setup_h4_m15 = compute_mtf_setup(sym, df_h4, df_m15, "H4", "M15", decimals, macro, anchor)
    confidence_score = (
        int(setup_h4_m15["confidence_score"])
        if isinstance(setup_h4_m15, dict) and isinstance(setup_h4_m15.get("confidence_score"), (int, float))
        else 50
    )

    M15_CACHE[sym] = df_m15
    try:
        df_m5 = dl(ticker, "5d", "5m")
        if df_m5 is not None and not df_m5.empty:
            M5_CACHE[sym] = df_m5
    except Exception as e:
        print(f"[WARN] Téléchargement M5 {sym} : {e}")

    try:
        df_d = dl(ticker, "2y", "1d")
        structure = build_structure(sym, decimals, df_h4, df_h1, df_m15, df_d, current_price)
    except Exception as e:
        structure = {"error": str(e)}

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
        },
        "structure": structure,
    }


def _to_utc_ts(idx_val):
    t = pd.Timestamp(idx_val)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def _evaluate_trade_on_bars(trade, df_bars, now_utc):
    """Évalue un trade sur les bougies 5m (ou M15) depuis last_eval_at."""
    if df_bars is None or df_bars.empty:
        return trade

    bias = trade.get("bias", "BULLISH")
    entry = float(trade["entry"])
    sl = float(trade["sl"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])

    last_eval_str = trade.get("last_eval_at") or trade.get("created_at")
    try:
        since_ts = _to_utc_ts(last_eval_str)
    except Exception:
        since_ts = _to_utc_ts(df_bars.index[0])

    idx_utc = pd.DatetimeIndex([_to_utc_ts(x) for x in df_bars.index])
    # Recouvrement de 10 min : la bougie en cours lors de la dernière évaluation est rejouée en entier
    mask = idx_utc >= (since_ts - timedelta(minutes=10))
    sub = df_bars.loc[mask]
    sub_times = idx_utc[mask]

    if sub.empty:
        return trade

    status = trade.get("status", "pending")
    result = trade.get("result")
    entered_at = trade.get("entered_at")
    tp1_at = trade.get("tp1_at")
    closed_at = trade.get("closed_at")

    for bar_time, row in zip(sub_times, sub.itertuples(index=False)):
        bh = float(row.High)
        bl = float(row.Low)
        iso_t = bar_time.isoformat()

        if status == "closed":
            break

        if status == "pending":
            # Si TP1 est touché avant l'entrée, le setup est manqué
            if bias == "BULLISH" and bh >= tp1:
                status = "closed"
                result = "MANQUE"
                closed_at = iso_t
                break
            if bias == "BEARISH" and bl <= tp1:
                status = "closed"
                result = "MANQUE"
                closed_at = iso_t
                break

            # Vérifie si l'entrée est touchée
            if bl <= entry <= bh:
                status = "entered"
                entered_at = iso_t
                # Dans la même bougie : si SL et TP1 sont tous deux touchés, SL prioritaire
                if bias == "BULLISH":
                    if bl <= sl and bh >= tp1:
                        status = "closed"
                        result = "SL"
                        closed_at = iso_t
                        break
                    if bl <= sl:
                        status = "closed"
                        result = "SL"
                        closed_at = iso_t
                        break
                    if bh >= tp2:
                        tp1_at = tp1_at or iso_t
                        status = "closed"
                        result = "TP2"
                        closed_at = iso_t
                        break
                    if bh >= tp1:
                        status = "tp1"
                        tp1_at = iso_t
                else:
                    if bh >= sl and bl <= tp1:
                        status = "closed"
                        result = "SL"
                        closed_at = iso_t
                        break
                    if bh >= sl:
                        status = "closed"
                        result = "SL"
                        closed_at = iso_t
                        break
                    if bl <= tp2:
                        tp1_at = tp1_at or iso_t
                        status = "closed"
                        result = "TP2"
                        closed_at = iso_t
                        break
                    if bl <= tp1:
                        status = "tp1"
                        tp1_at = iso_t

        elif status == "entered":
            if bias == "BULLISH":
                if bl <= sl and bh >= tp1:
                    status = "closed"
                    result = "SL"
                    closed_at = iso_t
                    break
                if bl <= sl:
                    status = "closed"
                    result = "SL"
                    closed_at = iso_t
                    break
                if bh >= tp2:
                    tp1_at = tp1_at or iso_t
                    status = "closed"
                    result = "TP2"
                    closed_at = iso_t
                    break
                if bh >= tp1:
                    status = "tp1"
                    tp1_at = iso_t
            else:
                if bh >= sl and bl <= tp1:
                    status = "closed"
                    result = "SL"
                    closed_at = iso_t
                    break
                if bh >= sl:
                    status = "closed"
                    result = "SL"
                    closed_at = iso_t
                    break
                if bl <= tp2:
                    tp1_at = tp1_at or iso_t
                    status = "closed"
                    result = "TP2"
                    closed_at = iso_t
                    break
                if bl <= tp1:
                    status = "tp1"
                    tp1_at = iso_t

        elif status == "tp1":
            if bias == "BULLISH":
                if bh >= tp2:
                    status = "closed"
                    result = "TP2"
                    closed_at = iso_t
                    break
                if bl <= sl:
                    status = "closed"
                    result = "TP1_SL"
                    closed_at = iso_t
                    break
            else:
                if bl <= tp2:
                    status = "closed"
                    result = "TP2"
                    closed_at = iso_t
                    break
                if bh >= sl:
                    status = "closed"
                    result = "TP1_SL"
                    closed_at = iso_t
                    break

    # Expiration après 72h si toujours en attente ou entré sans issue
    try:
        created_dt = _to_utc_ts(trade.get("created_at"))
        if status in ("pending", "entered") and (now_utc - created_dt) > timedelta(hours=72):
            closed_at = now_utc.isoformat()
            if status == "pending":
                status = "closed"
                result = "EXPIRE"
            else:
                status = "closed"
                result = "TP1" if tp1_at else "EXPIRE_ENTRE"
    except Exception:
        pass

    trade["status"] = status
    trade["result"] = result
    trade["entered_at"] = entered_at
    trade["tp1_at"] = tp1_at
    trade["closed_at"] = closed_at
    trade["last_eval_at"] = now_utc.isoformat()
    return trade


def compute_trade_stats(trade_log, score_band=70):
    """Calcule les statistiques globales, par actif et par bande de score."""
    def empty_bucket():
        return {"wins": 0, "losses": 0, "tp2": 0, "pending": 0, "open": 0, "pct": None}

    def finalize_bucket(b):
        done = b["wins"] + b["losses"]
        b["pct"] = round((b["wins"] / done) * 100) if done > 0 else None
        return b

    total = empty_bucket()
    per_sym = {sym: empty_bucket() for sym in ASSETS.keys()}
    by_score = {"high": empty_bucket(), "low": empty_bucket()}

    win_results = {"TP1", "TP2", "TP1_SL"}
    loss_results = {"SL"}

    for _, t in (trade_log or {}).items():
        if not isinstance(t, dict):
            continue
        sym = t.get("sym") or "AUTRE"
        if sym not in per_sym:
            per_sym[sym] = empty_bucket()

        sc = t.get("confidence_score")
        try:
            sc_num = float(sc)
        except (TypeError, ValueError):
            sc_num = 50.0
        score_bucket_key = "high" if sc_num >= score_band else "low"

        status = t.get("status", "pending")
        res = t.get("result")

        buckets = [total, per_sym[sym], by_score[score_bucket_key]]
        for b in buckets:
            if status == "pending":
                b["pending"] += 1
            elif status in ("entered", "tp1"):
                b["open"] += 1
            elif status == "closed":
                if res in win_results:
                    b["wins"] += 1
                    if res == "TP2":
                        b["tp2"] += 1
                elif res in loss_results:
                    b["losses"] += 1

    finalize_bucket(total)
    for k in per_sym:
        finalize_bucket(per_sym[k])
    finalize_bucket(by_score["high"])
    finalize_bucket(by_score["low"])

    return {
        "total": total,
        "per_sym": per_sym,
        "by_score": by_score,
        "score_band": score_band,
    }


def update_trade_log(existing, tech):
    """Enregistre et met à jour automatiquement les setups H4_M15."""
    log = dict(existing.get("trade_log", {}) or {}) if isinstance(existing, dict) else {}
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()

    for sym, data in (tech or {}).items():
        if not isinstance(data, dict) or data.get("error"):
            continue
        setup = (data.get("mtf_setups") or {}).get("H4_M15")
        if not isinstance(setup, dict) or setup.get("error"):
            continue

        sid = setup.get("setup_id")
        entry = setup.get("entry_ref")
        sl = setup.get("sl_ref")
        tp1 = setup.get("tp1_ref")
        tp2 = setup.get("tp2_ref")
        if not sid or entry is None or sl is None or tp1 is None or tp2 is None:
            continue

        key = f"{sym}__{sid}"

        if key not in log:
            # Marque comme remplacé les anciens trades encore ouverts/en attente sur le même actif
            for old_k, old_t in log.items():
                if old_k != key and old_t.get("sym") == sym and old_t.get("status") in ("pending", "entered"):
                    old_t["status"] = "closed"
                    old_t["result"] = "REMPLACE"
                    old_t["closed_at"] = now_iso

            log[key] = {
                "sym": sym,
                "setup_id": sid,
                "bias": setup.get("bias") or data.get("trend_h4") or "BULLISH",
                "confidence_score": setup.get("confidence_score", data.get("confidence_score", 50)),
                "entry": float(entry),
                "sl": float(sl),
                "tp1": float(tp1),
                "tp2": float(tp2),
                "status": "pending",
                "result": None,
                "created_at": now_iso,
                "entered_at": None,
                "tp1_at": None,
                "closed_at": None,
                "last_eval_at": now_iso,
            }

    for k, trade in list(log.items()):
        if not isinstance(trade, dict):
            continue
        sym = trade.get("sym")
        if trade.get("status") in ("pending", "entered", "tp1"):
            bars = M5_CACHE.get(sym)
            if bars is None or bars.empty:
                bars = M15_CACHE.get(sym)
            log[k] = _evaluate_trade_on_bars(trade, bars, now_utc)

    # Garde les 250 entrées les plus récentes
    if len(log) > 250:
        sorted_items = sorted(
            log.items(),
            key=lambda kv: kv[1].get("created_at", "") if isinstance(kv[1], dict) else "",
        )
        log = dict(sorted_items[-250:])

    stats = compute_trade_stats(log, score_band=70)
    return log, stats


def update_event_stats(existing, events):
    """Mesure le mouvement en 15 min de chaque actif à la publication des news."""
    log = list(existing.get("event_log", []) or [])
    stats = dict(existing.get("event_stats", {}) or {})
    known = {(e.get("title"), e.get("date")) for e in log}
    for ev in events or []:
        if (ev.get("title"), ev.get("date")) not in known and ev.get("date"):
            log.append({
                "title": ev.get("title"),
                "country": ev.get("country"),
                "date": ev.get("date"),
                "done": [],
            })
    now = datetime.now(timezone.utc)
    for entry in log:
        t = parse_event_date(entry.get("date"))
        if t is None or t > now - timedelta(minutes=20):
            continue
        for sym, df in M15_CACHE.items():
            if sym in entry["done"]:
                continue
            if str(entry.get("country", "")).upper() not in ASSET_CCY.get(sym, []):
                entry["done"].append(sym)
                continue
            if df is None or df.empty:
                continue
            idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
            if t < idx[0]:
                entry["done"].append(sym)
                continue
            pos = idx.searchsorted(pd.Timestamp(t), side="right") - 1
            if pos < 0 or idx[pos] + timedelta(minutes=15) <= pd.Timestamp(t):
                if t < idx[-1]:
                    entry["done"].append(sym)
                continue
            o, c = float(df["Open"].iloc[pos]), float(df["Close"].iloc[pos])
            if o:
                key = f"{entry.get('country')}|{entry.get('title')}"
                stats.setdefault(sym, {}).setdefault(key, []).append(round(abs(c - o) / o * 100, 3))
                stats[sym][key] = stats[sym][key][-40:]
            entry["done"].append(sym)
    cutoff = now - timedelta(days=70)
    log = [e for e in log if (parse_event_date(e.get("date")) or now) > cutoff]
    return log[-300:], stats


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
        "gemini-3.5-flash",
    ]
    first_error = None
    last_error = "Erreur synthèse IA lors de l'appel API"

    for model_name in models:
        for attempt in range(3):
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
                if resp.status_code in (429, 503) and attempt < 2:
                    time.sleep(6)
                    continue
                try:
                    err_msg = resp.json().get("error", {}).get("message", "")
                except Exception:
                    err_msg = ""
                err_text = f"Erreur synthèse IA (HTTP {resp.status_code} sur {model_name}) : {err_msg}".strip()
                print(f"[WARN] {err_text}")
                if first_error is None:
                    first_error = err_text
                last_error = err_text
                break
            except Exception as e:
                if attempt == 0:
                    time.sleep(3)
                    continue
                err_text = f"Erreur synthèse IA ({model_name}) : {e}"
                print(f"[WARN] {err_text}")
                if first_error is None:
                    first_error = err_text
                last_error = err_text
                break

    return {"status": "error", "summary": first_error or last_error}


def main():
    macro = {}
    headlines = []
    events = []
    tech = {}
    existing = {}

    if os.path.exists("data.json"):
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                existing = json.load(f)
            macro = existing.get("macro", macro)
            headlines = existing.get("headlines", headlines)
            events = existing.get("events", events)
            tech = existing.get("tech", tech)
        except Exception as e:
            print(f"[WARN] Lecture data.json : {e}")
            existing = {}

    try:
        macro = get_macro_context()
    except Exception as e:
        print(f"[WARN] Macro : {e}")

    try:
        headlines, events = get_news_and_calendar()
    except Exception as e:
        print(f"[WARN] News/calendrier : {e}")

    for sym, cfg in ASSETS.items():
        try:
            tech[sym] = analyze_technicals(sym, cfg["ticker"], cfg["decimals"], macro)
        except Exception as e:
            print(f"[WARN] Analyse {sym} : {e}")
            tech[sym] = {"error": str(e)}

    tech_for_ai = {s: {k: v for k, v in (d or {}).items() if k != "structure"} for s, d in tech.items()}
    synthesis = generate_ai_synthesis(macro, headlines, events, tech_for_ai)

    # Si Gemini est en panne, on garde la dernière bonne analyse au lieu de l'écraser par l'erreur
    prev_ai = existing.get("ai_synthesis", {}) if isinstance(existing, dict) else {}
    if synthesis.get("status") != "ok" and prev_ai.get("summary"):
        last_ok = prev_ai.get("last_ok_at") or (existing.get("updated_at") if prev_ai.get("status") == "ok" else None)
        if prev_ai.get("status") == "ok" or prev_ai.get("last_ok_at"):
            stamp = ""
            try:
                stamp = datetime.fromisoformat(last_ok).astimezone(timezone(timedelta(hours=1))).strftime("%d/%m %H:%M")
            except Exception:
                pass
            summary_old = prev_ai["summary"]
            marker = "⚠️ IA indisponible (surcharge Google), dernière analyse"
            if not summary_old.startswith(marker):
                summary_old = f"{marker}{' de ' + stamp if stamp else ''} :\n\n" + summary_old
            synthesis = {
                "status": "stale",
                "model": "ancienne analyse",
                "last_ok_at": last_ok,
                "summary": summary_old,
            }
    elif synthesis.get("status") == "ok":
        synthesis["last_ok_at"] = datetime.now(timezone.utc).isoformat()

    try:
        event_log, event_stats = update_event_stats(existing if isinstance(existing, dict) else {}, events)
    except Exception as e:
        print(f"[WARN] Stats événements : {e}")
        event_log = existing.get("event_log", []) if isinstance(existing, dict) else []
        event_stats = existing.get("event_stats", {}) if isinstance(existing, dict) else {}

    try:
        trade_log, trade_stats = update_trade_log(existing if isinstance(existing, dict) else {}, tech)
    except Exception as e:
        print(f"[WARN] Suivi des trades : {e}")
        trade_log = existing.get("trade_log", {}) if isinstance(existing, dict) else {}
        trade_stats = existing.get("trade_stats", {}) if isinstance(existing, dict) else {}

    output = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "macro": macro,
        "headlines": headlines,
        "events": events,
        "tech": tech,
        "ai_synthesis": synthesis,
        "event_log": event_log,
        "event_stats": event_stats,
        "trade_log": trade_log,
        "trade_stats": trade_stats,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print("data.json mis à jour :", output["updated_at"])


if __name__ == "__main__":
    main()
