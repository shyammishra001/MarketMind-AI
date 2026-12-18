"""
catalyst_scanner.py — Advanced Top Gainer/Loser Catalyst & Tight-SL Formula Engine
Tracks why a stock moved (News, Big Deal, Order Win, Block Deal, Earnings, Volume Spike),
confirms momentum across timeframes, and calculates a realistic tight Stop Loss (₹1–₹10 max)
with high Risk-Reward targets.
"""
import xml.etree.ElementTree as ET
import requests
import numpy as np
import pandas as pd


CATALYST_KEYWORDS = {
    "BIG_DEAL": ["deal", "order", "contract", "bagged", "project", "win", "award", "acquisition", "merger", "mou", "partnership"],
    "EARNINGS": ["q1", "q2", "q3", "q4", "profit", "revenue", "earnings", "ebitda", "margin", "guidance", "result", "beat", "miss"],
    "BLOCK_BULK": ["block deal", "bulk deal", "stake", "promoter", "fii", "dii", "bought", "sold"],
    "RATING": ["upgrade", "downgrade", "target price", "buy rating", "sell rating", "outperform", "underperform"],
    "REGULATORY": ["sebi", "rbi", "usfda", "penalty", "notice", "approval", "ban", "fine"],
}

POSITIVE_TRIGGERS = [
    "surge", "jump", "gain", "rally", "profit", "buy", "upgrade", "high", "win", "beat",
    "rise", "bagged", "approval", "strong", "boost", "record", "outperform", "order"
]

NEGATIVE_TRIGGERS = [
    "fall", "drop", "slump", "loss", "sell", "downgrade", "low", "miss", "cut", "decline",
    "warn", "penalty", "notice", "ban", "weak", "crash", "underperform", "fine"
]


def fetch_stock_catalysts(symbol, max_items=8):
    """Fetch recent news headlines from Yahoo Finance RSS and classify the move catalyst."""
    url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}.NS&region=IN&lang=en-IN"
    catalysts = []
    net_score = 0
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200:
            return {"sentiment": "Neutral", "score": 0, "tags": [], "headlines": []}
        root = ET.fromstring(resp.content)
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            tl = title.lower()
            pos = sum(1 for w in POSITIVE_TRIGGERS if w in tl)
            neg = sum(1 for w in NEGATIVE_TRIGGERS if w in tl)
            net_score += (pos - neg)
            matched_tags = [tag for tag, kws in CATALYST_KEYWORDS.items() if any(k in tl for k in kws)]
            catalysts.append({
                "title": title,
                "tags": matched_tags or ["GENERAL"],
                "bias": "Bullish" if pos > neg else ("Bearish" if neg > pos else "Neutral"),
            })
    except Exception:
        return {"sentiment": "Neutral", "score": 0, "tags": [], "headlines": []}

    all_tags = sorted({t for c in catalysts for t in c["tags"] if t != "GENERAL"})
    sentiment = "Positive" if net_score > 0 else ("Negative" if net_score < 0 else "Neutral")
    return {
        "sentiment": sentiment,
        "score": net_score,
        "tags": all_tags,
        "headlines": catalysts,
    }


def calculate_tight_sl_max_target(entry_price, direction="Bullish", atr=None, min_sl=1.0, max_sl=10.0, rr_t1=3.0, rr_t2=5.0):
    """
    Calculate a realistic tight Stop Loss (clamped between ₹1 and ₹10, and never below
    a sensible noise buffer or above 25% of an option premium) and maximize targets (1:3 / 1:5).
    """
    entry = float(entry_price)
    if entry <= 0:
        return None

    # Base risk from ATR if provided, else 10% of entry price
    raw_risk = (float(atr) * 0.45) if (atr and atr > 0) else (entry * 0.10)

    # Keep SL realistic: between min_sl (₹1) and max_sl (₹10), and max 25% of premium for low-priced options
    cap_by_pct = max(0.5, entry * 0.25)
    risk = float(np.clip(raw_risk, min(min_sl, cap_by_pct), min(max_sl, cap_by_pct)))
    risk = round(risk, 2)

    if direction == "Bullish":
        sl = round(max(0.05, entry - risk), 2)
        t1 = round(entry + risk * rr_t1, 2)
        t2 = round(entry + risk * rr_t2, 2)
    else:
        # For option buying (PE), entry is still the option premium (long-only buyer)
        sl = round(max(0.05, entry - risk), 2)
        t1 = round(entry + risk * rr_t1, 2)
        t2 = round(entry + risk * rr_t2, 2)

    return {
        "entry": round(entry, 2),
        "risk_points": risk,
        "stop_loss": sl,
        "target1": t1,
        "target2": t2,
        "rr_ratio_t1": f"1:{rr_t1:g}",
        "rr_ratio_t2": f"1:{rr_t2:g}",
    }


def score_gainer_loser_setup(df, catalyst_info):
    """
    Score a stock using:
    1) Volume Surge (vs 20-day avg)
    2) Price Change % & Gap %
    3) Trend alignment (EMA9 vs EMA21)
    4) Catalyst / News confirmation (Big Deal, Earnings, Block Deal, etc.)
    """
    if df is None or len(df) < 25:
        return None
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    close = float(latest["Close"])
    prev_close = float(prev["Close"])
    chg_pct = ((close - prev_close) / prev_close) * 100.0
    vol_ratio = float(latest.get("VolumeRatio", 1.0) or 1.0)
    atr_val = float(latest.get("ATR", close * 0.015) or (close * 0.015))
    ema9 = float(latest.get("EMA9", close) or close)
    ema21 = float(latest.get("EMA21", close) or close)

    score = 50.0
    reasons = []

    if vol_ratio >= 1.5:
        score += 18
        reasons.append(f"Volume Surge ({vol_ratio:.1f}x)")
    elif vol_ratio >= 1.0:
        score += 6

    if abs(chg_pct) >= 1.5:
        score += 12
        reasons.append(f"Strong Move ({chg_pct:+.1f}%)")

    if chg_pct > 0 and ema9 > ema21:
        score += 10
        direction = "Bullish"
        reasons.append("Uptrend EMA9>EMA21")
    elif chg_pct < 0 and ema9 < ema21:
        score += 10
        direction = "Bearish"
        reasons.append("Downtrend EMA9<EMA21")
    else:
        direction = "Bullish" if ema9 >= ema21 else "Bearish"

    cat_score = catalyst_info.get("score", 0)
    tags = catalyst_info.get("tags", [])
    if tags:
        score += 10
        reasons.append(f"Catalyst: {', '.join(tags)}")
    if (direction == "Bullish" and cat_score > 0) or (direction == "Bearish" and cat_score < 0):
        score += 10
        reasons.append("News Aligned")

    final_score = float(np.clip(score, 0.0, 99.0))
    return {
        "score": round(final_score, 1),
        "direction": direction,
        "change_pct": round(chg_pct, 1),
        "vol_ratio": round(vol_ratio, 1),
        "atr": round(atr_val, 2),
        "reasons": " | ".join(reasons) if reasons else "Technical Setup",
        "catalyst_tags": tags,
        "news_sentiment": catalyst_info.get("sentiment", "Neutral"),
    }
