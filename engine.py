import calendar
import json
import os
import re
from datetime import datetime, timedelta, timezone

try:
    import feedparser
except ImportError:
    feedparser = None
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

# Dates de décision (dernier jour de la réunion). À compléter quand les banques publient la suite.
CENTRAL_BANKS = {
    "FED": {
        "name": "Federal Reserve",
        "ccy": "USD",
        "meetings": [
            "2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28",
            "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"
        ],
    },
    "ECB": {
        "name": "Banque centrale européenne",
        "ccy": "EUR",
        "meetings": ["2026-12-17", "2027-02-04", "2027-03-18", "2027-04-29"],
    },
    "BOE": {
        "name": "Bank of England",
        "ccy": "GBP",
        "meetings": [
            "2026-12-17", "2027-02-04", "2027-03-18", "2027-04-29",
            "2027-06-17", "2027-07-29", "2027-09-16"
        ],
    },
    "BOJ": {
        "name": "Bank of Japan",
        "ccy": "JPY",
        "meetings": ["2026-12-18", "2027-01-22"],
    },
}

ASSET_CCY = {
    "XAUUSD": ["USD"],
    "NAS100": ["USD"],
    "BTCUSD": ["USD"],
    "EURUSD": ["EUR", "USD"],
    "GBPUSD": ["GBP", "USD"],
    "USDJPY": ["USD", "JPY"],
}

WIN_RESULTS = {"TP1", "TP2", "TP1_SL"}
LOSS_RESULTS = {"SL"}
NON_TRIGGERED_RESULTS = {"MANQUE", "EXPIRE", "REMPLACE"}
NEWS_MAX_AGE_HOURS = 48
M15_CACHE = {}
M5_CACHE = {}


def next_meeting_date(code, now_utc=None):
    """Prochaine réunion à venir (aujourd'hui inclus), ou 'à confirmer' si la liste est épuisée."""
    today = (now_utc or datetime.now(timezone.utc)).date().isoformat()
    for d in sorted(CENTRAL_BANKS.get(code, {}).get("meetings", [])):
        if d >= today:
            return d
    return "à confirmer"


def _kw_in(text, words):
    """Vrai si un des mots apparaît comme mot entier (pluriel simple accepté), pas au milieu d'un autre mot."""
    low = str(text or "").lower()
    for w in words:
        if re.search(r"(?<![a-z0-9à-ÿ])" + re.escape(w) + r"s?(?![a-z0-9à-ÿ])", low):
            return True
    return False


def _to_utc_ts(val):
    """Convertit un timestamp ou chaîne date en pd.Timestamp UTC."""
    if isinstance(val, pd.Timestamp):
        t = val
    else:
        t = pd.Timestamp(val)
    if t.tzinfo is None:
        return t.tz_localize("UTC")
    return t.tz_convert("UTC")


def dl(ticker, period, interval):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    return df[cols].dropna(subset=["Open", "High", "Low", "Close"])


def get_macro_context():
    macro = {}
    for key, ticker in MACRO_TICKERS.items():
        try:
            df = dl(ticker, "5d", "1h")
            if df is None or df.empty or "Close" not in df.columns:
                macro[key] = {"price": 0.0, "change_24h": 0.0}
                continue
            closes = df["Close"].dropna()
            if closes.empty:
                macro[key] = {"price": 0.0, "change_24h": 0.0}
                continue
            last = float(closes.iloc[-1])
            idx_utc = pd.to_datetime(closes.index, utc=True)
            target_time = idx_utc[-1] - pd.Timedelta(hours=24)
            pos_24h = int(np.argmin(np.abs((idx_utc - target_time).total_seconds())))
            prev_day = float(closes.iloc[pos_24h]) if len(closes) > 1 else last
            chg = ((last - prev_day) / prev_day) * 100.0 if prev_day else 0.0
            macro[key] = {"price": round(last, 3), "change_24h": round(chg, 2)}
        except Exception as e:
            print(f"[WARN] Macro {key} ({ticker}) : {e}")
            macro[key] = {"price": 0.0, "change_24h": 0.0}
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
            if feedparser is None:
                continue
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

    headlines.sort(key=lambda h: h.get("_ts", 0.0), reverse=True)
    for h in headlines:
        h.pop("_ts", None)
    return headlines[:12], high_impact_events[:15]


def get_central_banks_context(events=None, headlines=None, now_utc=None):
    """Synthétise le suivi des grandes banques centrales (Fed, BCE, BoE, BoJ)."""
    now = now_utc or datetime.now(timezone.utc)
    cb_keywords = {
        "FED": ("fed", "fomc", "powell", "warsh", "waller", "federal reserve"),
        "ECB": ("ecb", "bce", "lagarde", "nagel", "guindos", "european central bank", "banque centrale européenne"),
        "BOE": ("boe", "bank of england", "bailey", "pill", "banque d'angleterre"),
        "BOJ": ("boj", "bank of japan", "ueda", "banque du japon"),
    }
    summary = {}
    for code, meta in CENTRAL_BANKS.items():
        related_events = []
        for ev in events or []:
            if not isinstance(ev, dict):
                continue
            ccy = str(ev.get("country") or "").upper()
            title = str(ev.get("title") or "")
            low_title = title.lower()
            if ccy == meta["ccy"] or _kw_in(low_title, cb_keywords[code]):
                ev_dt = parse_event_date(ev.get("date"))
                delta_h = round((now - ev_dt).total_seconds() / 3600.0, 2) if ev_dt else None
                related_events.append({
                    "title": title,
                    "country": ccy,
                    "date": ev.get("date"),
                    "hours_since_event": delta_h,
                })
        related_headlines = []
        for h in headlines or []:
            if not isinstance(h, dict):
                continue
            title = str(h.get("title") or "").strip()
            low_title = title.lower()
            if title and _kw_in(low_title, cb_keywords[code]):
                related_headlines.append(title)
        summary[code] = {
            "name": meta["name"],
            "ccy": meta["ccy"],
            "next_meeting": next_meeting_date(code, now),
            "recent_or_upcoming_events": related_events[:3],
            "recent_headlines": related_headlines[:3],
        }
    return summary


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
    if pd.isna(val) or not np.isfinite(val) or val <= 0:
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
            impulsive_move = (
                (highs[i + 1] > highs[i] and closes[i + 1] > highs[i])
                or (i + 2 < len(sub) and closes[i + 2] > highs[i])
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
            impulsive_move = (
                (lows[i + 1] < lows[i] and closes[i + 1] < lows[i])
                or (i + 2 < len(sub) and closes[i + 2] < lows[i])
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


def score_setup(
    sym, bias, htf_trend, ltf_trend, entry_ref, ob_low, ob_high,
    sl_ref, tp1_ref, macro, adaptive_delta=0
):
    """Calcule un indice de confiance sur 100 à partir de entry_ref + ajustement adaptatif borné."""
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

    macro_dict = macro if isinstance(macro, dict) else {}
    dxy_info = macro_dict.get("DXY") if isinstance(macro_dict.get("DXY"), dict) else {}
    dxy_chg = float(dxy_info.get("change_24h") or 0.0)

    if abs(dxy_chg) < 0.05:
        score += 10
    elif sym in ("XAUUSD", "EURUSD", "GBPUSD", "NAS100", "BTCUSD"):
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

    try:
        delta = int(round(float(adaptive_delta or 0)))
    except (TypeError, ValueError):
        delta = 0
    delta = max(-10, min(10, delta))
    return max(0, min(100, int(round(score + delta))))


def _detect_price_confluences(price, structure_data, decimals=2):
    """Détecte si un niveau de prix se trouve dans ou près d'un FVG/EVG, OB, zone de liquidité, S/R ou OTE."""
    confluences = []
    if not isinstance(structure_data, dict) or structure_data.get("error"):
        return confluences
    try:
        p = float(price)
    except (TypeError, ValueError):
        return confluences
    tol = max(abs(p) * 0.0012, 10 ** (-decimals) * 4)

    def in_range(lo, hi, extra_tol=0.0):
        try:
            a, b = float(lo), float(hi)
            return (min(a, b) - extra_tol) <= p <= (max(a, b) + extra_tol)
        except (TypeError, ValueError):
            return False

    leg = structure_data.get("leg") if isinstance(structure_data.get("leg"), dict) else {}
    ote = leg.get("ote")
    if isinstance(ote, (list, tuple)) and len(ote) == 2 and in_range(ote[0], ote[1], tol * 0.25):
        confluences.append("OTE")

    for item in structure_data.get("fvg") or []:
        if isinstance(item, dict) and in_range(item.get("low"), item.get("high"), tol * 0.35):
            tf_lbl = str(item.get("tf") or "").upper()
            tag = f"FVG_{tf_lbl}" if tf_lbl else "FVG"
            if tag not in confluences:
                confluences.append(tag)

    for item in structure_data.get("ob") or []:
        if isinstance(item, dict) and in_range(item.get("low"), item.get("high"), tol * 0.35):
            tf_lbl = str(item.get("tf") or "").upper()
            tag = f"OB_{tf_lbl}" if tf_lbl else "OB"
            if tag not in confluences:
                confluences.append(tag)

    zones = structure_data.get("zones") if isinstance(structure_data.get("zones"), dict) else {}
    for z in zones.get("supports") or []:
        if isinstance(z, dict) and in_range(z.get("low"), z.get("high"), tol * 0.35):
            if "SUPPORT" not in confluences:
                confluences.append("SUPPORT")
    for z in zones.get("resistances") or []:
        if isinstance(z, dict) and in_range(z.get("low"), z.get("high"), tol * 0.35):
            if "RESISTANCE" not in confluences:
                confluences.append("RESISTANCE")

    liq = structure_data.get("liquidity") if isinstance(structure_data.get("liquidity"), dict) else {}
    for item in liq.get("above") or []:
        if isinstance(item, dict):
            try:
                if abs(p - float(item.get("price"))) <= tol and "LIQ_ABOVE" not in confluences:
                    confluences.append("LIQ_ABOVE")
            except (TypeError, ValueError):
                pass
    for item in liq.get("below") or []:
        if isinstance(item, dict):
            try:
                if abs(p - float(item.get("price"))) <= tol and "LIQ_BELOW" not in confluences:
                    confluences.append("LIQ_BELOW")
            except (TypeError, ValueError):
                pass
    return confluences


def _extract_geopolitical_and_macro_themes(headlines):
    """Détecte les thèmes géopolitiques, banques centrales et macro dans les titres récents."""
    theme_keywords = {
        "GEOPOLITIQUE": (
            "war", "geopolitics", "geopolitical", "geopolitique", "conflict", "attack",
            "strike", "sanction", "tariff", "china", "iran", "israel", "russia", "ukraine",
            "taiwan", "middle east", "guerre", "tension", "droits de douane", "sanctions",
        ),
        "BANQUES_CENTRALES": (
            "fed", "fomc", "federal reserve", "powell", "warsh", "waller", "ecb", "bce",
            "lagarde", "nagel", "boe", "bank of england", "bailey", "pill", "boj",
            "bank of japan", "ueda", "rate", "rates", "yield", "treasury", "banque centrale", "taux",
        ),
        "INFLATION_EMPLOI": (
            "cpi", "pce", "inflation", "nfp", "payroll", "unemployment", "jobs",
            "gdp", "emploi", "chômage",
        ),
        "ENERGIE_MATIERES": ("oil", "crude", "opec", "gold", "silver", "pétrole"),
        "CRYPTO_TECH": ("bitcoin", "btc", "crypto", "etf", "nasdaq", "tech", "ai"),
    }
    matched_themes = []
    sample_titles = []
    for h in headlines or []:
        if not isinstance(h, dict):
            continue
        title = str(h.get("title") or "").strip()
        if not title:
            continue
        if len(sample_titles) < 4:
            sample_titles.append(title)
        low_t = title.lower()
        for theme, words in theme_keywords.items():
            if theme not in matched_themes and _kw_in(low_t, words):
                matched_themes.append(theme)
    return matched_themes, sample_titles


def _build_macro_event_snapshot(sym, headlines, events, now_utc, central_banks=None):
    """Résume les événements économiques, banques centrales et thèmes géopolitiques autour d'un mouvement."""
    themes, sample_headlines = _extract_geopolitical_and_macro_themes(headlines)
    relevant_ccy = set(ASSET_CCY.get(sym, []))
    recent_or_upcoming_events = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        ccy = str(ev.get("country") or "").upper()
        if relevant_ccy and ccy and ccy not in relevant_ccy:
            continue
        ev_dt = parse_event_date(ev.get("date"))
        delta_hours = None
        if ev_dt is not None:
            delta_hours = round((now_utc - ev_dt).total_seconds() / 3600.0, 2)
            if abs(delta_hours) > 12.0:
                continue
        recent_or_upcoming_events.append({
            "title": ev.get("title"),
            "country": ccy,
            "date": ev.get("date"),
            "hours_since_event": delta_hours,
        })
    recent_or_upcoming_events.sort(
        key=lambda x: abs(x["hours_since_event"]) if isinstance(x.get("hours_since_event"), (int, float)) else 999
    )
    relevant_cbs = {}
    if isinstance(central_banks, dict):
        for code, info in central_banks.items():
            if not isinstance(info, dict):
                continue
            if not relevant_ccy or info.get("ccy") in relevant_ccy:
                if info.get("recent_or_upcoming_events") or info.get("recent_headlines"):
                    relevant_cbs[code] = {
                        "ccy": info.get("ccy"),
                        "next_meeting": info.get("next_meeting"),
                        "events": info.get("recent_or_upcoming_events", [])[:2],
                        "headlines": info.get("recent_headlines", [])[:2],
                    }
    return {
        "themes": themes,
        "headlines_sample": sample_headlines,
        "events_window": recent_or_upcoming_events[:4],
        "central_banks": relevant_cbs,
    }


def _compute_zone_bounds(anchor, ob, decimals):
    ote_low = min(float(anchor["ote_618"]), float(anchor["ote_786"]))
    ote_high = max(float(anchor["ote_618"]), float(anchor["ote_786"]))
    ob_low = float(ob["low"]) if ob else ote_low
    ob_high = float(ob["high"]) if ob else ote_high
    return round(min(ob_low, ob_high), decimals), round(max(ob_low, ob_high), decimals)


def compute_mtf_setup(
    sym, df_htf, df_ltf, htf_label, ltf_label, decimals,
    macro, anchor, adaptive_delta=0, structure_data=None
):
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
    low_clean, high_clean = _compute_zone_bounds(anchor, ob, decimals)

    if direction == "BULLISH":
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
            float(anchor["ote_705"])
            if (min_step < tp1_target - float(anchor["ote_705"]))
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
            float(anchor["ote_705"])
            if (min_step < float(anchor["ote_705"]) - tp1_target)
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

    score_kwargs = dict(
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
    raw_score = score_setup(**score_kwargs, adaptive_delta=0)
    confidence = score_setup(**score_kwargs, adaptive_delta=adaptive_delta)

    risk = abs(entry_ref - sl_ref)
    rr_tp1 = round(abs(tp1_ref - entry_ref) / risk, 2) if risk > 0 else None
    distance_pct = round((entry_ref - current_price) / current_price * 100, 2) if current_price else None
    entry_confluences = _detect_price_confluences(entry_ref, structure_data, decimals=decimals)
    setup_id = f"{direction}_{anchor['swing_high_h4']}_{anchor['swing_low_h4']}"

    return {
        "setup_id": setup_id,
        "pair": f"{htf_label}/{ltf_label}",
        "price": round(current_price, decimals),
        "rr_tp1": rr_tp1,
        "distance_entry_pct": distance_pct,
        "bias": direction,
        "confidence_score": confidence,
        "raw_confidence_score": raw_score,
        "adaptive_delta": int(confidence - raw_score),
        "entry_confluences": entry_confluences,
        "ob": {
            "type": ob["type"] if ob else ("OB Haussier" if direction == "BULLISH" else "OB Baissier"),
            "low": low_clean,
            "high": high_clean,
            "liq_above": liq_above,
            "liq_below": liq_below,
            "entry_ref": entry_ref,
            "sl_ref": sl_ref,
            "tp1_ref": tp1_ref,
            "tp2_ref": tp2_ref,
        },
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
    ratio = a14 / base if (np.isfinite(base) and base > 0) else 1.0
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
    return {
        "poc": float((edges[p] + edges[p + 1]) / 2),
        "val": float(edges[a]),
        "vah": float(edges[b + 1]),
    }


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
            return _to_utc_ts(idx).isoformat()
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
            "kind": kind,
            "lo": r(lo),
            "hi": r(hi),
            "n": c["n"],
            "age": len(df_h4) - 1 - c["last"],
        })
    zones.sort(key=lambda z: abs(((z["lo"] + z["hi"]) / 2) - price))

    fvgs = []
    for lbl, df_x, max_n in [("H4", df_h4, 20), ("H1", df_h1, 20)]:
        if df_x is None or len(df_x) < 4:
            continue
        hx = df_x["High"].to_numpy(dtype=float)
        lx = df_x["Low"].to_numpy(dtype=float)
        found = []
        for i in range(1, len(df_x) - 1):
            if lx[i + 1] > hx[i - 1]:
                lo, hi = float(hx[i - 1]), float(lx[i + 1])
                if hi - lo > tol * 0.25:
                    found.append({"tf": lbl, "dir": "bull", "lo": r(lo), "hi": r(hi), "age": len(df_x) - 1 - i})
            if hx[i + 1] < lx[i - 1]:
                lo, hi = float(hx[i + 1]), float(lx[i - 1])
                if hi - lo > tol * 0.25:
                    found.append({"tf": lbl, "dir": "bear", "lo": r(lo), "hi": r(hi), "age": len(df_x) - 1 - i})
        fvgs.extend(found[-max_n:])

    ob4 = find_order_block(df_h4, trend, decimals, atr=atr4)
    ob4_out = {"dir": trend, "lo": r(ob4["low"]), "hi": r(ob4["high"])} if ob4 else None

    liq_a, liq_b = find_liquidity_levels(df_h4, df_m15, price, decimals, atr_ltf=atr4)

    def dedupe(levels, reverse=False):
        out = []
        for x in sorted(set(levels), reverse=reverse):
            if x is not None and (not out or abs(x - out[-1]) > tol):
                out.append(r(x))
        return out[:5]

    liq = {"above": dedupe(liq_a, False), "below": dedupe(liq_b, True)}

    d_done = df_d.iloc[:-1] if len(df_d) > 1 else df_d
    wk_rule = "W-SUN" if sym == "BTCUSD" else "W-FRI"
    wk = resample_ohlc(df_d, wk_rule)
    mo = resample_ohlc(df_d, "ME")

    def piv(row):
        h, l, c = float(row["High"]), float(row["Low"]), float(row["Close"])
        p = (h + l + c) / 3
        return {
            "p": r(p),
            "r1": r(2 * p - l),
            "s1": r(2 * p - h),
            "r2": r(p + (h - l)),
            "s2": r(p - (h - l)),
        }

    pivots = {
        "w": piv(wk.iloc[-2]) if len(wk) > 1 else None,
        "d": piv(d_done.iloc[-1]) if len(d_done) >= 1 else None,
    }

    ranges = {
        "d20": {"hi": r(d_done["High"].tail(20).max()), "lo": r(d_done["Low"].tail(20).min())},
        "d60": {"hi": r(d_done["High"].tail(60).max()), "lo": r(d_done["Low"].tail(60).min())},
    }

    nwog = None
    if sym != "BTCUSD" and len(wk) >= 2:
        prev_c = float(wk["Close"].iloc[-2])
        cur_o = float(wk["Open"].iloc[-1])
        if abs(cur_o - prev_c) > tol * 0.25:
            nwog = {"lo": r(min(prev_c, cur_o)), "hi": r(max(prev_c, cur_o))}

    vp_prev = volume_profile(wk.iloc[-2:-1]) if len(wk) >= 2 else None
    vp_cur = volume_profile(wk.iloc[-1:]) if len(wk) >= 1 else None
    vp = {"prev": vp_prev, "cur": vp_cur}

    naked = []
    if vp_prev and len(wk) >= 2:
        poc = vp_prev["poc"]
        cur_sub = wk.iloc[-1:]
        if float(cur_sub["Low"].min()) > poc or float(cur_sub["High"].max()) < poc:
            naked.append({"tf": "W", "poc": r(poc)})

    return {
        "sym": sym,
        "price": r(price),
        "trend": trend,
        "signal": signal,
        "leg": {
            "dir": trend,
            "lo": r(leg_lo),
            "hi": r(leg_hi),
            "pos": round(pos, 2),
            "ote": [r(ote[0]), r(ote[1])],
        },
        "zones": zones[:6],
        "fvg": fvgs[-12:],
        "ob": [ob4_out] if ob4_out else [],
        "liquidity": liq,
        "pivots": pivots,
        "ranges": ranges,
        "nwog": nwog,
        "vp": vp,
        "naked": naked,
        "ohlc": ohlc_tail(df_m15, ts, r, 90),
    }


def _evaluate_trade_on_bars(trade, df_bars, now_utc):
    """Évalue un setup sur les bougies 5m (ou M15) et qualifie son déclenchement et son issue."""
    if df_bars is None or df_bars.empty:
        return trade
    bias = trade.get("bias", "BULLISH")
    sign = 1.0 if bias == "BULLISH" else -1.0
    entry = float(trade["entry"])
    sl = float(trade["sl"])
    tp1 = float(trade["tp1"])
    tp2 = float(trade["tp2"])

    last_eval_str = trade.get("last_eval_at") or trade.get("created_at")
    try:
        since_ts = _to_utc_ts(last_eval_str)
    except Exception:
        since_ts = _to_utc_ts(df_bars.index[0])

    idx_utc = pd.to_datetime(df_bars.index, utc=True)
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

    for bar_time, bh, bl in zip(sub_times, sub["High"].to_numpy(dtype=float), sub["Low"].to_numpy(dtype=float)):
        if status == "closed":
            break
        iso_t = bar_time.isoformat()
        fav_px = bh if sign > 0 else bl
        adv_px = bl if sign > 0 else bh

        if status == "pending":
            if (fav_px - tp1) * sign >= 0:
                status, result, closed_at = "closed", "MANQUE", iso_t
                break
            if bl <= entry <= bh:
                status, entered_at = "entered", iso_t
                hit_sl = ((sl - adv_px) * sign >= 0)
                hit_tp2 = ((fav_px - tp2) * sign >= 0)
                hit_tp1 = ((fav_px - tp1) * sign >= 0)
                if hit_sl:
                    status, result, closed_at = "closed", "SL", iso_t
                    break
                if hit_tp2:
                    tp1_at = tp1_at or iso_t
                    status, result, closed_at = "closed", "TP2", iso_t
                    break
                if hit_tp1:
                    status, tp1_at = "tp1", iso_t

        elif status == "entered":
            hit_sl = ((sl - adv_px) * sign >= 0)
            hit_tp2 = ((fav_px - tp2) * sign >= 0)
            hit_tp1 = ((fav_px - tp1) * sign >= 0)
            if hit_sl:
                status, result, closed_at = "closed", "SL", iso_t
                break
            if hit_tp2:
                tp1_at = tp1_at or iso_t
                status, result, closed_at = "closed", "TP2", iso_t
                break
            if hit_tp1:
                status, tp1_at = "tp1", iso_t

        elif status == "tp1":
            hit_tp2 = ((fav_px - tp2) * sign >= 0)
            hit_sl = ((sl - adv_px) * sign >= 0)
            if hit_tp2:
                status, result, closed_at = "closed", "TP2", iso_t
                break
            if hit_sl:
                status, result, closed_at = "closed", "TP1_SL", iso_t
                break

    try:
        created_dt = _to_utc_ts(trade.get("created_at"))
        if status in ("pending", "entered") and (now_utc - created_dt) > timedelta(hours=72):
            closed_at = now_utc.isoformat()
            if status == "pending":
                status, result = "closed", "EXPIRE"
            else:
                status, result = "closed", "TP1" if tp1_at else "EXPIRE_ENTRE"
    except Exception:
        pass

    triggered = bool(entered_at) or status in ("entered", "tp1") or (
        status == "closed" and result not in NON_TRIGGERED_RESULTS and result is not None
    )
    if result in WIN_RESULTS:
        outcome = "GAGNANT"
    elif result in LOSS_RESULTS:
        outcome = "PERDANT"
    elif status == "closed":
        outcome = "NON_ABOUTI"
    else:
        outcome = "EN_COURS"

    trade.update({
        "status": status,
        "result": result,
        "triggered": triggered,
        "outcome": outcome,
        "entered_at": entered_at,
        "tp1_at": tp1_at,
        "closed_at": closed_at,
        "last_eval_at": now_utc.isoformat(),
    })
    return trade


def compute_trade_stats(log, score_band=70):
    """Calcule les statistiques globales, par symbole et par bande de score."""
    trades = list(log.values()) if isinstance(log, dict) else list(log or [])
    total = len(trades)
    closed = [t for t in trades if t.get("status") == "closed"]
    wins = [t for t in closed if t.get("result") in WIN_RESULTS]
    losses = [t for t in closed if t.get("result") in LOSS_RESULTS]
    done = len(wins) + len(losses)
    winrate = round((len(wins) / done) * 100, 1) if done > 0 else None

    by_sym = {}
    for sym in ASSETS:
        st = [t for t in closed if t.get("sym") == sym]
        w = sum(1 for t in st if t.get("result") in WIN_RESULTS)
        l = sum(1 for t in st if t.get("result") in LOSS_RESULTS)
        d = w + l
        by_sym[sym] = {
            "wins": w,
            "losses": l,
            "done": d,
            "pct": round((w / d) * 100, 1) if d > 0 else None,
        }

    high_band = [t for t in closed if (t.get("confidence_score") or 0) >= score_band]
    hb_w = sum(1 for t in high_band if t.get("result") in WIN_RESULTS)
    hb_l = sum(1 for t in high_band if t.get("result") in LOSS_RESULTS)
    hb_d = hb_w + hb_l

    return {
        "total_logged": total,
        "closed_count": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "winrate_pct": winrate,
        "by_symbol": by_sym,
        f"score_gte_{score_band}": {
            "wins": hb_w,
            "losses": hb_l,
            "done": hb_d,
            "pct": round((hb_w / hb_d) * 100, 1) if hb_d > 0 else None,
        },
    }


def compute_adaptive_deltas(log):
    """Calcule un ajustement borné [-10, +10] par actif à partir des trades clôturés."""
    deltas = {sym: 0 for sym in ASSETS}
    trades = list(log.values()) if isinstance(log, dict) else list(log or [])
    closed = [t for t in trades if t.get("status") == "closed"]
    global_done = sum(1 for t in closed if t.get("result") in (WIN_RESULTS | LOSS_RESULTS))
    if global_done < 8:
        return deltas

    for sym in ASSETS:
        st = [t for t in closed if t.get("sym") == sym and t.get("result") in (WIN_RESULTS | LOSS_RESULTS)]
        done = len(st)
        if done < 5:
            continue
        wins = sum(1 for t in st if t.get("result") in WIN_RESULTS)
        wr = wins / done
        raw_delta = (wr - 0.5) * 25.0
        weight = min(1.0, done / 20.0)
        deltas[sym] = int(max(-10, min(10, round(raw_delta * weight))))
    return deltas


def _finalize_pct_buckets(buckets_dict):
    for _, b in (buckets_dict or {}).items():
        done = b.get("wins", 0) + b.get("losses", 0)
        b["pct"] = round((b["wins"] / done) * 100) if done > 0 else None


def compute_confluence_stats(log):
    """Statistiques de réussite par confluence d'entrée."""
    stats = {}
    trades = list(log.values()) if isinstance(log, dict) else list(log or [])
    for t in trades:
        if t.get("status") != "closed" or t.get("result") not in (WIN_RESULTS | LOSS_RESULTS):
            continue
        is_win = t.get("result") in WIN_RESULTS
        for c in t.get("entry_confluences") or []:
            b = stats.setdefault(c, {"wins": 0, "losses": 0, "pct": None})
            if is_win:
                b["wins"] += 1
            else:
                b["losses"] += 1
    _finalize_pct_buckets(stats)
    return stats


def compute_macro_event_stats(log):
    """Statistiques de réussite par thème macro, banque centrale et fenêtre événementielle ±12h."""
    by_theme = {}
    by_central_bank = {}
    by_event_window = {
        "PROCHE_EVENT_12H": {"wins": 0, "losses": 0, "pct": None},
        "HORS_FENETRE_EVENT": {"wins": 0, "losses": 0, "pct": None},
    }
    trades = list(log.values()) if isinstance(log, dict) else list(log or [])
    for t in trades:
        if t.get("status") != "closed" or t.get("result") not in (WIN_RESULTS | LOSS_RESULTS):
            continue
        is_win = t.get("result") in WIN_RESULTS
        ctx = t.get("entry_context") if isinstance(t.get("entry_context"), dict) else {}
        macro_snap = ctx.get("macro_snapshot") if isinstance(ctx.get("macro_snapshot"), dict) else {}

        for th in macro_snap.get("themes") or []:
            b = by_theme.setdefault(th, {"wins": 0, "losses": 0, "pct": None})
            if is_win:
                b["wins"] += 1
            else:
                b["losses"] += 1

        for cb in (macro_snap.get("central_banks") or {}).keys():
            b = by_central_bank.setdefault(cb, {"wins": 0, "losses": 0, "pct": None})
            if is_win:
                b["wins"] += 1
            else:
                b["losses"] += 1

        ev_win = macro_snap.get("events_window")
        win_key = "PROCHE_EVENT_12H" if (isinstance(ev_win, list) and len(ev_win) > 0) else "HORS_FENETRE_EVENT"
        if is_win:
            by_event_window[win_key]["wins"] += 1
        else:
            by_event_window[win_key]["losses"] += 1

    for bucket_group in (by_theme, by_central_bank, by_event_window):
        _finalize_pct_buckets(bucket_group)

    return {
        "by_theme": by_theme,
        "by_central_bank": by_central_bank,
        "by_event_window": by_event_window,
    }


def build_correction_notes(stats, conf_stats, macro_stats):
    """Génère des notes de correction synthétiques à partir des statistiques."""
    notes = []
    wr = stats.get("winrate_pct")
    if wr is not None and stats.get("wins", 0) + stats.get("losses", 0) >= 10:
        if wr < 45:
            notes.append(f"Winrate global bas ({wr}%) : renforcer la sélectivité sur les confluences et le RR.")
        elif wr > 60:
            notes.append(f"Winrate global solide ({wr}%) : maintenir la discipline de risque et éviter la sur-taille.")

    for sym, s_info in (stats.get("by_symbol") or {}).items():
        if s_info.get("done", 0) >= 6 and s_info.get("pct") is not None and s_info["pct"] < 40:
            notes.append(f"{sym} en sous-performance ({s_info['pct']}% sur {s_info['done']} trades) : filtrer les entrées à contre-tendance.")

    ev_win = (macro_stats or {}).get("by_event_window", {}).get("PROCHE_EVENT_12H", {})
    if ev_win.get("wins", 0) + ev_win.get("losses", 0) >= 5 and ev_win.get("pct") is not None and ev_win["pct"] < 45:
        notes.append(f"Fragilité dans la fenêtre ±12h d'un événement ({ev_win['pct']}%) : réduire l'exposition ou attendre la digestion.")

    return notes[:5]


def compute_improvement_suggestions(log, stats, conf_stats, macro_stats):
    """Formule des propositions d'amélioration informatives à discuter avant toute modification du code."""
    suggestions = []
    trades = list(log.values()) if isinstance(log, dict) else list(log or [])
    closed = [t for t in trades if t.get("status") == "closed"]
    non_trig = [t for t in closed if t.get("result") in NON_TRIGGERED_RESULTS]

    if len(closed) >= 10 and (len(non_trig) / max(len(closed), 1)) >= 0.45:
        suggestions.append({
            "area": "execution_levels",
            "observation": f"{len(non_trig)}/{len(closed)} setups clôturés sans entrée effective (MANQUE/EXPIRE/REMPLACE).",
            "proposal": "À discuter : analyser si entry_ref (OTE 0.705) est parfois trop éloigné du prix courant ou si le délai de 72h mérite un ajustement.",
        })

    for sym, s_info in (stats.get("by_symbol") or {}).items():
        if s_info.get("done", 0) >= 6 and s_info.get("pct") is not None and s_info["pct"] < 42:
            suggestions.append({
                "area": f"asset_{sym.lower()}",
                "observation": f"{sym} affiche {s_info['pct']}% de réussite sur {s_info['done']} trades clôturés.",
                "proposal": f"À discuter : examiner les entrées {sym} selon le régime de marché ou l'alignement H1/M15 avant de changer une règle.",
            })

    for conf_name, c_info in (conf_stats or {}).items():
        done_c = (c_info.get("wins", 0) + c_info.get("losses", 0))
        if done_c >= 6 and c_info.get("pct") is not None and c_info["pct"] < 40:
            suggestions.append({
                "area": "confluence_weighting",
                "observation": f"La confluence {conf_name} ressort à {c_info['pct']}% sur {done_c} trades.",
                "proposal": f"À discuter : vérifier si {conf_name} est utilisée dans des zones trop larges ou bruyantes.",
            })

    ev_win = (macro_stats or {}).get("by_event_window", {}).get("PROCHE_EVENT_12H", {})
    done_ev = ev_win.get("wins", 0) + ev_win.get("losses", 0)
    if done_ev >= 5 and ev_win.get("pct") is not None and ev_win["pct"] < 45:
        suggestions.append({
            "area": "macro_event_window",
            "observation": f"Fenêtre ±12h d'événement à {ev_win['pct']}% de réussite sur {done_ev} trades.",
            "proposal": "À discuter : étudier un marquage distinct des annonces majeures (CPI, NFP, banques centrales) dans le rapport.",
        })

    return suggestions[:6]


def detect_market_regime(macro, technicals):
    """Classifie l'environnement de marché actuel."""
    macro_d = macro if isinstance(macro, dict) else {}
    vix_info = macro_d.get("VIX") if isinstance(macro_d.get("VIX"), dict) else {}
    vix_px = float(vix_info.get("price") or 0.0)
    vix_chg = float(vix_info.get("change_24h") or 0.0)

    if vix_px >= 28.0 or vix_chg >= 15.0:
        return "Aversion au risque / Stress"

    bull_c, bear_c, high_vol_c, range_c = 0, 0, 0, 0
    for _, t_data in (technicals or {}).items():
        if not isinstance(t_data, dict):
            continue
        for tf_key in ("4 h", "1 h"):
            tf_info = t_data.get(tf_key)
            if not isinstance(tf_info, dict):
                continue
            st = tf_info.get("structure")
            if st == "Haussière":
                bull_c += 1
            elif st == "Baissière":
                bear_c += 1
            elif st in ("Range", "Compression"):
                range_c += 1
            if tf_info.get("volatilite") == "Élevée":
                high_vol_c += 1

    if high_vol_c >= 4:
        return "Expansion / Forte volatilité"
    if bull_c >= 5 and bear_c <= 1:
        return "Tendance haussière dominante"
    if bear_c >= 5 and bull_c <= 1:
        return "Tendance baissière dominante"
    if range_c >= 5:
        return "Consolidation / Range"
    return "Transition / Mixte"


def _build_entry_context(sym, setup, macro, regime, headlines, events, now_utc, central_banks=None):
    """Construit l'instantané contextuel associé à l'enregistrement ou à l'entrée d'un setup."""
    return {
        "regime": regime,
        "confidence_score": setup.get("confidence_score"),
        "raw_confidence_score": setup.get("raw_confidence_score"),
        "adaptive_delta": setup.get("adaptive_delta"),
        "rr_tp1": setup.get("rr_tp1"),
        "macro": macro,
        "macro_snapshot": _build_macro_event_snapshot(sym, headlines, events, now_utc, central_banks=central_banks),
    }


def update_trade_log(log, setups_by_sym, bars_5m_by_sym, macro, regime, headlines, events, now_utc, central_banks=None):
    """Met à jour le journal des trades, évalue les positions et conserve les 250 entrées récentes."""
    if not isinstance(log, dict):
        log = {}
    now_iso = now_utc.isoformat()

    for sym, s_info in (setups_by_sym or {}).items():
        if not isinstance(s_info, dict) or s_info.get("error"):
            continue
        new_id = f"{sym}_{s_info.get('setup_id')}"
        ob = s_info.get("ob") or {}
        for existing_id, existing_tr in list(log.items()):
            if existing_tr.get("sym") == sym and existing_tr.get("status") in ("pending", "entered", "tp1") and existing_id != new_id:
                existing_tr["status"] = "closed"
                existing_tr["result"] = "REMPLACE"
                existing_tr["outcome"] = "NON_ABOUTI"
                existing_tr["closed_at"] = now_iso
                existing_tr["last_eval_at"] = now_iso

        if new_id not in log:
            log[new_id] = {
                "id": new_id,
                "sym": sym,
                "setup_id": s_info.get("setup_id"),
                "pair": s_info.get("pair"),
                "bias": s_info.get("bias"),
                "entry": ob.get("entry_ref"),
                "sl": ob.get("sl_ref"),
                "tp1": ob.get("tp1_ref"),
                "tp2": ob.get("tp2_ref"),
                "rr_tp1": s_info.get("rr_tp1"),
                "confidence_score": s_info.get("confidence_score"),
                "raw_confidence_score": s_info.get("raw_confidence_score"),
                "adaptive_delta": s_info.get("adaptive_delta"),
                "entry_confluences": s_info.get("entry_confluences", []),
                "status": "pending",
                "result": None,
                "triggered": False,
                "outcome": "EN_COURS",
                "created_at": now_iso,
                "entered_at": None,
                "tp1_at": None,
                "closed_at": None,
                "last_eval_at": None,
                "entry_context": _build_entry_context(sym, s_info, macro, regime, headlines, events, now_utc, central_banks=central_banks),
            }

    for tr_id, tr in list(log.items()):
        if tr.get("status") != "closed":
            sym = tr.get("sym")
            _evaluate_trade_on_bars(tr, (bars_5m_by_sym or {}).get(sym), now_utc)

    if len(log) > 250:
        sorted_items = sorted(log.items(), key=lambda kv: kv[1].get("created_at") or "")
        log = dict(sorted_items[-250:])
    return log


def update_event_stats(event_stats, events, now_utc):
    """Enregistre et met à jour l'historique léger des événements macro à fort impact."""
    if not isinstance(event_stats, dict):
        event_stats = {"events": {}}
    ev_map = event_stats.setdefault("events", {})
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        title = str(ev.get("title") or "").strip()
        country = str(ev.get("country") or "").strip().upper()
        dt_str = str(ev.get("date") or "").strip()
        if not title:
            continue
        key = f"{country}_{title}_{dt_str}"
        ev_dt = parse_event_date(dt_str)
        delta_h = round((now_utc - ev_dt).total_seconds() / 3600.0, 2) if ev_dt else None
        entry = ev_map.setdefault(key, {
            "title": title,
            "country": country,
            "date": dt_str,
            "forecast": ev.get("forecast", ""),
            "previous": ev.get("previous", ""),
            "first_seen_at": now_utc.isoformat(),
        })
        entry["last_seen_at"] = now_utc.isoformat()
        entry["hours_since_event"] = delta_h
    if len(ev_map) > 300:
        sorted_ev = sorted(ev_map.items(), key=lambda kv: kv[1].get("last_seen_at") or "")
        event_stats["events"] = dict(sorted_ev[-300:])
    return event_stats


def analyze_technicals(sym, asset_cfg, macro, adaptive_delta=0):
    """Analyse multi-timeframe complète d'un actif et calcul du setup H4/M15."""
    ticker = asset_cfg["ticker"]
    decimals = asset_cfg["decimals"]
    df_h4 = dl(ticker, "60d", "4h")
    df_h1 = dl(ticker, "30d", "1h")
    df_m15 = dl(ticker, "10d", "15m")
    df_m5 = dl(ticker, "5d", "5m")
    df_d = dl(ticker, "180d", "1d")

    if df_h4.empty or df_m15.empty:
        return {
            "sym": sym,
            "error": "Données marché insuffisantes",
            "setup": {"error": "Données marché insuffisantes"},
            "bars_5m": df_m5,
        }

    price = float(df_m15["Close"].iloc[-1])
    structure = build_structure(sym, decimals, df_h4, df_h1, df_m15, df_d, price)
    anchor = {
        "price": price,
        "trend_h4": structure["trend"],
        "swing_high_h4": structure["leg"]["hi"],
        "swing_low_h4": structure["leg"]["lo"],
        "ote_618": structure["leg"]["ote"][0],
        "ote_705": round((structure["leg"]["ote"][0] + structure["leg"]["ote"][1]) / 2, decimals),
        "ote_786": structure["leg"]["ote"][1],
        "sl_ref": structure["leg"]["lo"] if structure["trend"] == "BULLISH" else structure["leg"]["hi"],
        "tp1_ref": structure["liquidity"]["above"][0] if (structure["trend"] == "BULLISH" and structure["liquidity"]["above"]) else (structure["liquidity"]["below"][0] if structure["liquidity"]["below"] else price),
        "tp2_ref": structure["liquidity"]["above"][1] if (structure["trend"] == "BULLISH" and len(structure["liquidity"]["above"]) > 1) else (structure["liquidity"]["below"][1] if len(structure["liquidity"]["below"]) > 1 else price),
    }
    setup = compute_mtf_setup(
        sym=sym,
        df_htf=df_h4,
        df_ltf=df_m15,
        htf_label="H4",
        ltf_label="M15",
        decimals=decimals,
        macro=macro,
        anchor=anchor,
        adaptive_delta=adaptive_delta,
        structure_data=structure,
    )
    tf_summary = {
        "Journalier": tf_read(df_d),
        "4 h": tf_read(df_h4),
        "1 h": tf_read(df_h1),
        "15 min": tf_read(df_m15),
    }
    return {
        "sym": sym,
        "name": asset_cfg["name"],
        "price": round(price, decimals),
        "structure": structure,
        "setup": setup,
        "timeframes": tf_summary,
        "bars_5m": df_m5,
    }


def build_english_report(payload):
    """Generates a structured English report from the engine output dictionary."""
    gen_at = payload.get("generated_at", "")
    regime = payload.get("regime", "N/A")
    macro = payload.get("macro") or {}
    setups = payload.get("setups") or {}
    stats = payload.get("stats") or {}
    notes = payload.get("correction_notes") or []
    suggestions = payload.get("improvement_suggestions") or []
    cb_ctx = payload.get("central_banks") or {}

    lines = [
        "=== QUANT / MACRO-TECHNICAL ENGINE REPORT (EN) ==="
        f"Generated At (UTC): {gen_at}"
        f"Market Regime: {regime}"
        ""
        "[Macro Context]"
    ]
    for k in ("DXY", "US10Y", "VIX"):
        info = macro.get(k) if isinstance(macro.get(k), dict) else {}
        lines.append(f"  - {k}: price={info.get('price', 0.0)} | 24h={info.get('change_24h', 0.0)}%")

    lines.append("")
    lines.append("[Central Banks Next Meetings]")
    for code, cb in cb_ctx.items():
        if isinstance(cb, dict):
            lines.append(f"  - {code} ({cb.get('ccy', '')}): next_meeting={cb.get('next_meeting', 'N/A')}")

    lines.append("")
    lines.append("[Setups]")
    if not setups:
        lines.append("  - No active setups generated.")
    else:
        for sym, s in setups.items():
            if not isinstance(s, dict):
                continue
            ob = s.get("ob") or {}
            confs = ", ".join(s.get("entry_confluences") or []) or "none"
            lines.append(
                f"  - {sym} ({s.get('bias', 'N/A')}): entry={ob.get('entry_ref')} | "
                f"sl={ob.get('sl_ref')} | tp1={ob.get('tp1_ref')} | tp2={ob.get('tp2_ref')} | "
                f"RR1={s.get('rr_tp1')} | score={s.get('confidence_score')} (delta={s.get('adaptive_delta', 0):+d}) | conf=[{confs}]"
            )

    lines.append("")
    lines.append("[Performance Summary]")
    lines.append(
        f"  - Logged={stats.get('total_logged', 0)} | Closed={stats.get('closed_count', 0)} | "
        f"Wins={stats.get('wins', 0)} | Losses={stats.get('losses', 0)} | Winrate={stats.get('winrate_pct')}%"
    )

    lines.append("")
    lines.append("[Correction Notes]")
    if notes:
        for n in notes:
            lines.append(f"  - {n}")
    else:
        lines.append("  - None.")

    lines.append("")
    lines.append("[Improvement Suggestions — Review Before Any Code Change]")
    if suggestions:
        for sug in suggestions:
            lines.append(f"  - [{sug.get('area', 'general')}] {sug.get('observation', '')} -> {sug.get('proposal', '')}")
    else:
        lines.append("  - No new suggestions at this stage.")

    return "\n".join(lines)




def build_html_dashboard(payload, improvement_history=None):
    """Génère un rapport HTML avec un onglet dédié 'Améliorations' regroupant toutes les pistes notées par le moteur."""
    gen_at = str(payload.get("generated_at", ""))
    regime = str(payload.get("regime", "N/A"))
    stats = payload.get("stats") or {}
    notes = payload.get("correction_notes") or []
    suggestions = payload.get("improvement_suggestions") or []
    history_list = list(improvement_history or [])
    setups = payload.get("setups") or {}
    macro = payload.get("macro") or {}
    en_report = str(payload.get("english_report") or "")

    setup_rows = []
    for sym, s in setups.items():
        if not isinstance(s, dict):
            continue
        ob = s.get("ob") or {}
        confs = ", ".join(s.get("entry_confluences") or []) or "-"
        setup_rows.append(
            f"<tr><td><strong>{sym}</strong></td><td>{s.get('bias', '-')}</td>"
            f"<td>{ob.get('entry_ref', '-')}</td><td>{ob.get('sl_ref', '-')}</td>"
            f"<td>{ob.get('tp1_ref', '-')}</td><td>{s.get('rr_tp1', '-')}</td>"
            f"<td>{s.get('confidence_score', '-')} ({s.get('adaptive_delta', 0):+d})</td>"
            f"<td>{confs}</td></tr>"
        )
    setups_html = "".join(setup_rows) or "<tr><td colspan='8'>Aucun setup actif</td></tr>"

    current_sug_items = "".join(
        f"<li><strong>[{sug.get('area', 'general')}]</strong> {sug.get('observation', '')} — <em>{sug.get('proposal', '')}</em></li>"
        for sug in suggestions
    ) or "<li>Aucune nouvelle suggestion sur ce run.</li>"

    history_rows = "".join(
        f"<tr><td>{h.get('noted_at', '-')}</td><td><strong>{h.get('area', '-')}</strong></td>"
        f"<td>{h.get('observation', '-')}</td><td>{h.get('proposal', '-')}</td></tr>"
        for h in reversed(history_list[-100:])
    ) or "<tr><td colspan='4'>Aucune amélioration notée pour le moment.</td></tr>"

    notes_html = "".join(f"<li>{n}</li>" for n in notes) or "<li>Aucune note d'alerte particulière.</li>"

    dxy = (macro.get("DXY") or {}).get("price", 0.0)
    us10y = (macro.get("US10Y") or {}).get("price", 0.0)
    vix = (macro.get("VIX") or {}).get("price", 0.0)

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8" />
  <title>Terminal Macro-Technique — Rapport & Améliorations</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
    .top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
    .tabs {{ display: flex; gap: 8px; margin-bottom: 16px; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
    .tab-btn {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-weight: bold; }}
    .tab-btn.active {{ background: #2563eb; color: #ffffff; border-color: #3b82f6; }}
    .tab-panel {{ display: none; background: #1e293b; padding: 16px; border-radius: 8px; border: 1px solid #334155; }}
    .tab-panel.active {{ display: block; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
    th, td {{ border: 1px solid #334155; padding: 8px; text-align: left; }}
    th {{ background: #0f172a; }}
    pre {{ background: #0f172a; padding: 12px; border-radius: 6px; white-space: pre-wrap; font-size: 12px; }}
    .pill {{ background: #0f172a; padding: 6px 10px; border-radius: 6px; font-size: 12px; margin-right: 8px; display: inline-block; }}
  </style>
</head>
<body>
  <div class="top">
    <div>
      <h2 style="margin:0;">Terminal Macro-Technique</h2>
      <small>Généré (UTC) : {gen_at} — Régime : <strong>{regime}</strong></small>
    </div>
    <div>
      <span class="pill">DXY: {dxy}</span>
      <span class="pill">US10Y: {us10y}</span>
      <span class="pill">VIX: {vix}</span>
      <span class="pill">Winrate: {stats.get('winrate_pct', 'N/A')}%</span>
    </div>
  </div>

  <div class="tabs">
    <button class="tab-btn active" onclick="openTab('rapport', this)">Rapport</button>
    <button class="tab-btn" onclick="openTab('ameliorations', this)">Améliorations ({len(history_list)})</button>
    <button class="tab-btn" onclick="openTab('english', this)">English Report</button>
  </div>

  <div id="rapport" class="tab-panel active">
    <h3>Setups actifs</h3>
    <table>
      <thead>
        <tr><th>Actif</th><th>Biais</th><th>Entry</th><th>SL</th><th>TP1</th><th>RR1</th><th>Score</th><th>Confluences</th></tr>
      </thead>
      <tbody>{setups_html}</tbody>
    </table>
    <h3 style="margin-top:18px;">Notes de suivi</h3>
    <ul>{notes_html}</ul>
  </div>

  <div id="ameliorations" class="tab-panel">
    <div style="background:#0f172a;border-left:4px solid #f59e0b;padding:12px;border-radius:6px;margin-bottom:14px;">
      <strong>Alertes pistes d'amélioration :</strong>
      {" " + str(len(payload.get("new_improvement_suggestions") or [])) + " nouvelle(s) piste(s) détectée(s) sur ce run pour discussion." if payload.get("has_new_improvement_alerts") else " Aucune nouvelle alerte déclenchée sur ce run."}
    </div>
    <h3>Alertes et pistes repérées sur ce run</h3>
    <ul>{current_sug_items}</ul>
    <h3 style="margin-top:18px;">Carnet cumulé des améliorations notées</h3>
    <table>
      <thead>
        <tr><th>Date (UTC)</th><th>Domaine</th><th>Constat chiffré</th><th>Proposition à discuter</th></tr>
      </thead>
      <tbody>{history_rows}</tbody>
    </table>
  </div>

  <div id="english" class="tab-panel">
    <h3>Structured English Report</h3>
    <pre>{en_report}</pre>
  </div>

  <script>
    function openTab(id, btn) {{
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.getElementById(id).classList.add('active');
      if (btn) btn.classList.add('active');
    }}
  </script>
</body>
</html>
"""


def generate_ai_synthesis(payload):
    """Synthèse optionnelle via Gemini API si GEMINI_API_KEY est configurée."""
    if not GEMINI_API_KEY:
        return None
    try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
        prompt = (
            "Tu es un analyste quantitatif et macro-technique. Résume en français de façon concise, structurée et factuelle "
            "les opportunités, risques, régimes de marché et statistiques clés à partir de ce JSON :\n"
            + json.dumps(payload, ensure_ascii=False, default=str)[:12000]
        )
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
            return txt or None
    except Exception as e:
        print(f"[WARN] Synthèse Gemini : {e}")
    return None




def build_improvement_alert_message(new_suggestions, now_utc=None):
    """Formate une alerte lisible lorsque le terminal repère de nouvelles pistes d'amélioration à discuter."""
    if not new_suggestions:
        return None
    dt_str = (now_utc or datetime.now(timezone.utc)).strftime("%d/%m/%Y %H:%M UTC")
    lines = [
        f"🔔 ALERTE AMÉLIORATIONS À DISCUTER ({dt_str})",
        "Le terminal a repéré des pistes potentielles pour améliorer les résultats (aucune règle modifiée automatiquement) :",
        "",
    ]
    for idx, sug in enumerate(new_suggestions, 1):
        area = sug.get("area", "general")
        obs = sug.get("observation", "")
        prop = sug.get("proposal", "")
        lines.append(f"{idx}. [{area}] {obs}")
        if prop:
            lines.append(f"   → {prop}")
    lines.append("")
    lines.append("À revoir ensemble avant tout changement dans le code.")
    return "\n".join(lines)


def send_telegram_alert(text):
    """Envoie un message Telegram si TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_ID sont définis."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID or not text:
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": text[:4000]}, timeout=15)
        return resp.status_code == 200
    except Exception as e:
        print(f"[WARN] Telegram : {e}")
        return False


def run_engine(state_path="engine_state.json", report_path="engine_report.json", english_report_path="engine_report_en.txt", data_json_path="data.json"):
    """Orchestre la collecte, l'analyse multi-actifs, le suivi des trades, les stats, les suggestions et les rapports."""
    now_utc = datetime.now(timezone.utc)
    state = {}
    if os.path.exists(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as f:
                state = json.load(f) or {}
        except Exception as e:
            print(f"[WARN] Lecture état {state_path} : {e}")
            state = {}

    trade_log = state.get("trade_log") if isinstance(state.get("trade_log"), dict) else {}
    event_stats = state.get("event_stats") if isinstance(state.get("event_stats"), dict) else {"events": {}}
    adaptive_deltas = compute_adaptive_deltas(trade_log)

    macro = get_macro_context()
    headlines, events = get_news_and_calendar()
    cb_ctx = get_central_banks_context(events=events, headlines=headlines, now_utc=now_utc)

    technicals = {}
    setups_by_sym = {}
    bars_5m_by_sym = {}
    for sym, cfg in ASSETS.items():
        try:
            res = analyze_technicals(sym, cfg, macro, adaptive_delta=adaptive_deltas.get(sym, 0))
            technicals[sym] = {k: v for k, v in res.items() if k != "bars_5m"}
            if isinstance(res.get("setup"), dict) and not res["setup"].get("error"):
                setups_by_sym[sym] = res["setup"]
            if isinstance(res.get("bars_5m"), pd.DataFrame) and not res["bars_5m"].empty:
                bars_5m_by_sym[sym] = res["bars_5m"]
        except Exception as e:
            print(f"[WARN] Analyse {sym} : {e}")
            technicals[sym] = {"sym": sym, "error": str(e)}

    regime = detect_market_regime(macro, technicals)
    trade_log = update_trade_log(
        log=trade_log,
        setups_by_sym=setups_by_sym,
        bars_5m_by_sym=bars_5m_by_sym,
        macro=macro,
        regime=regime,
        headlines=headlines,
        events=events,
        now_utc=now_utc,
        central_banks=cb_ctx,
    )
    event_stats = update_event_stats(event_stats, events, now_utc)
    adaptive_deltas = compute_adaptive_deltas(trade_log)

    stats = compute_trade_stats(trade_log)
    conf_stats = compute_confluence_stats(trade_log)
    macro_stats = compute_macro_event_stats(trade_log)
    correction_notes = build_correction_notes(stats, conf_stats, macro_stats)
    improvement_suggestions = compute_improvement_suggestions(trade_log, stats, conf_stats, macro_stats)

    payload = {
        "generated_at": now_utc.isoformat(),
        "regime": regime,
        "macro": macro,
        "central_banks": cb_ctx,
        "adaptive_deltas": adaptive_deltas,
        "setups": setups_by_sym,
        "stats": stats,
        "confluence_stats": conf_stats,
        "macro_event_stats": macro_stats,
        "correction_notes": correction_notes,
        "improvement_suggestions": improvement_suggestions,
        "headlines_count": len(headlines),
        "high_impact_events_count": len(events),
    }
    english_report = build_english_report(payload)
    payload["english_report"] = english_report

    ai_summary = generate_ai_synthesis(payload)
    if ai_summary:
        payload["ai_synthesis"] = ai_summary

    improvement_history = state.get("improvement_history") if isinstance(state.get("improvement_history"), list) else []
    seen_sigs = {
        f"{item.get('area')}|{item.get('observation')}|{item.get('proposal')}"
        for item in improvement_history if isinstance(item, dict)
    }
    new_suggestions = []
    for sug in improvement_suggestions:
        sig = f"{sug.get('area')}|{sug.get('observation')}|{sug.get('proposal')}"
        if sig not in seen_sigs:
            seen_sigs.add(sig)
            item_entry = {
                "noted_at": now_utc.isoformat(),
                "area": sug.get("area", "general"),
                "observation": sug.get("observation", ""),
                "proposal": sug.get("proposal", ""),
            }
            improvement_history.append(item_entry)
            new_suggestions.append(item_entry)
    improvement_history = improvement_history[-200:]
    improvement_alert_msg = build_improvement_alert_message(new_suggestions, now_utc=now_utc)
    payload["improvement_history"] = improvement_history
    payload["new_improvement_suggestions"] = new_suggestions
    payload["has_new_improvement_alerts"] = bool(new_suggestions)
    payload["improvement_alert_message"] = improvement_alert_msg

    html_report_path = os.path.splitext(report_path)[0] + ".html"
    html_report = build_html_dashboard(payload, improvement_history=improvement_history)

    try:
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({
                "trade_log": trade_log,
                "event_stats": event_stats,
                "improvement_history": improvement_history,
            }, f, ensure_ascii=False, indent=2, default=str)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        existing_data = {}
        if data_json_path and os.path.exists(data_json_path):
            try:
                with open(data_json_path, "r", encoding="utf-8") as df:
                    loaded_d = json.load(df)
                    if isinstance(loaded_d, dict):
                        existing_data = loaded_d
            except Exception:
                existing_data = {}
        existing_data.update({
                                "updated_at": datetime.now(timezone.utc).isoformat(),


            "generated_at": payload.get("generated_at"),
            "regime": payload.get("regime"),
            "macro": payload.get("macro"),
            "central_banks": payload.get("central_banks"),
            "adaptive_deltas": payload.get("adaptive_deltas"),
            "setups": payload.get("setups"),
            "stats": payload.get("stats"),
            "confluence_stats": payload.get("confluence_stats"),
            "macro_event_stats": payload.get("macro_event_stats"),
            "correction_notes": payload.get("correction_notes"),
            "improvement_suggestions": payload.get("improvement_suggestions"),
            "improvement_history": payload.get("improvement_history"),
            "new_improvement_suggestions": payload.get("new_improvement_suggestions"),
            "has_new_improvement_alerts": payload.get("has_new_improvement_alerts"),
            "improvement_alert_message": payload.get("improvement_alert_message"),
        })
        if "ai_synthesis" in payload:
            existing_data["ai_synthesis"] = payload["ai_synthesis"]
        if data_json_path:
            with open(data_json_path, "w", encoding="utf-8") as df:
                json.dump(existing_data, df, ensure_ascii=False, indent=2, default=str)
        with open(english_report_path, "w", encoding="utf-8") as f:
            f.write(english_report + "\n")
        with open(html_report_path, "w", encoding="utf-8") as f:
            f.write(html_report)
    except Exception as e:
        print(f"[WARN] Écriture fichiers : {e}")

    if ai_summary:
        send_telegram_alert(ai_summary)
    if improvement_alert_msg:
        send_telegram_alert(improvement_alert_msg)
    return payload


if __name__ == "__main__":
    out = run_engine()
    print(json.dumps({
        "regime": out["regime"],
        "stats": out["stats"],
        "correction_notes": out["correction_notes"],
        "improvement_suggestions": out["improvement_suggestions"],
    }, ensure_ascii=False, indent=2))
