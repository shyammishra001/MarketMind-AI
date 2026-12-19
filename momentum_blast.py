"""
momentum_blast.py — Institutional 100% Percentage-Normalized Momentum Blast Engine
(Zero Fixed-Rupee / Fixed-Point Distortion across ₹100 vs ₹211 vs ₹5,000 stocks!)

Key RA Upgrades:
1. Volatility-Normalized % Move Thresholds:
   - Computes each stock's own intraday 5-min ATR% (average 5-min bar range as % of price).
   - A 15-min breakout threshold scales automatically to that stock's normal volatility:
     `strong_15m_pct = clamp(1.8 * atr5m_pct, 0.35%, 1.25%)`
     `moderate_15m_pct = clamp(1.1 * atr5m_pct, 0.20%, 0.75%)`
   - Never demands impossible rupee moves on ₹200 stocks (e.g. SWIGGY/TATASTEEL) and never
     triggers on tiny noise in high-beta stocks!
2. All scoring weights expressed cleanly as % Contribution (Total = 100% Confidence Score):
   - 25% Weight: 15-Min OI Spurt % + Volatility-Normalized 15-Min Price Move %
   - 25% Weight: Option Chain Pressure (ATM + 2 OTM Strikes + Short Covering / Long Unwinding <= -5%)
   - 20% Weight: 5-Min Volume Shock (>= 2.5x 20-bar avg)
   - 15% Weight: VWAP + ORB / 30-Min Breakout Structure + Candle Body %
   - 10% Weight: Live Intraday Sector Breadth % Alignment (>= +0.30% / <= -0.30%)
   - 05% Weight: ATM IV Stability / Expansion Check
3. Hard Institutional Trap Filters:
   - Exhaustion Trap (> 5.5% already moved today)
   - High-Volume Rejection Wick Trap (> 50% wick = fake breakout)
   - Daily Support / Resistance Wall Trap (within 0.5% ahead)
   - Call OI + Price + IV Rising PE Trap
   - Single-Strike Low-Volume Hedging Trap
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


IST = ZoneInfo("Asia/Kolkata")

SECTOR_MAP = {
    "HDFCBANK": "BANK", "ICICIBANK": "BANK", "SBIN": "BANK", "AXISBANK": "BANK",
    "KOTAKBANK": "BANK", "INDUSINDBK": "BANK", "BANKBARODA": "BANK", "PNB": "BANK",
    "CANBK": "BANK", "FEDERALBNK": "BANK", "IDFCFIRSTB": "BANK", "AUBANK": "BANK",
    "TCS": "IT", "INFY": "IT", "WIPRO": "IT", "HCLTECH": "IT", "TECHM": "IT",
    "LTIM": "IT", "PERSISTENT": "IT", "COFORGE": "IT", "MPHASIS": "IT",
    "TATAMOTORS": "AUTO", "M&M": "AUTO", "MARUTI": "AUTO", "BAJAJ-AUTO": "AUTO",
    "HEROMOTOCO": "AUTO", "EICHERMOT": "AUTO", "TVSMOTOR": "AUTO", "ASHOKLEY": "AUTO",
    "TATASTEEL": "METAL", "JSWSTEEL": "METAL", "HINDALCO": "METAL", "VEDL": "METAL",
    "NMDC": "METAL", "SAIL": "METAL", "JINDALSTEL": "METAL", "NATIONALUM": "METAL",
    "SUNPHARMA": "PHARMA", "DRREDDY": "PHARMA", "CIPLA": "PHARMA", "DIVISLAB": "PHARMA",
    "LUPIN": "PHARMA", "AUROPHARMA": "PHARMA", "BIOCON": "PHARMA", "ALKEM": "PHARMA",
    "RELIANCE": "ENERGY", "ONGC": "ENERGY", "NTPC": "ENERGY", "POWERGRID": "ENERGY",
    "COALINDIA": "ENERGY", "BPCL": "ENERGY", "IOC": "ENERGY", "GAIL": "ENERGY", "TATAPOWER": "ENERGY",
    "ITC": "FMCG", "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "BRITANNIA": "FMCG",
    "TATACONSUM": "FMCG", "DABUR": "FMCG", "MARICO": "FMCG", "GODREJCP": "FMCG",
    "BAJFINANCE": "FINANCE", "BAJAJFINSV": "FINANCE", "JIOFIN": "FINANCE", "CHOLAFIN": "FINANCE",
    "SHRIRAMFIN": "FINANCE", "PFC": "FINANCE", "RECLTD": "FINANCE", "MUTHOOTFIN": "FINANCE",
    "LT": "INFRA", "ADANIENT": "INFRA", "ADANIPORTS": "INFRA", "ULTRACEMCO": "INFRA",
    "GRASIM": "INFRA", "AMBUJACEM": "INFRA", "DLF": "INFRA", "BHEL": "INFRA", "HAL": "INFRA", "BEL": "INFRA",
    "SWIGGY": "TECH", "ZOMATO": "TECH", "ETERNAL": "TECH", "NAUKRI": "TECH", "PAYTM": "TECH",
}


def get_stock_sector(symbol):
    return SECTOR_MAP.get(str(symbol or "").upper().strip(), "OTHER")


def is_in_momentum_window(dt=None):
    """Best NSE Intraday Momentum Windows: 9:30–11:30 AM IST & 1:30–2:45 PM IST."""
    t = (dt or datetime.now(IST)).time()
    morning = (t.hour == 9 and t.minute >= 30) or (t.hour == 10) or (t.hour == 11 and t.minute <= 30)
    afternoon = (t.hour == 13 and t.minute >= 30) or (t.hour == 14 and t.minute <= 45)
    return morning or afternoon


def compute_intraday_features(df_5m):
    """
    Compute 100% percentage-based live 5-minute intraday metrics:
    VWAP, ORB (9:15–9:30), Prev 30m High/Low, 5m Volume Shock, 15m Return %,
    Day Change %, 5m ATR% (volatility scale), and Candle Wick %.
    """
    if df_5m is None or df_5m.empty or len(df_5m) < 6:
        return None

    df = df_5m.copy().sort_values("Time").reset_index(drop=True)
    df["TradeDate"] = df["Time"].dt.date

    latest_date = df["TradeDate"].iloc[-1]
    today_df = df[df["TradeDate"] == latest_date].copy().reset_index(drop=True)
    if today_df.empty:
        return None

    # 20-bar average 5-minute volume
    df["AvgVol20"] = df["Volume"].shift(1).rolling(20, min_periods=5).mean()
    latest_global = df.iloc[-1]
    avg_vol20 = (
        float(latest_global["AvgVol20"])
        if pd.notna(latest_global["AvgVol20"]) and latest_global["AvgVol20"] > 0
        else float(df["Volume"].mean() or 1.0)
    )

    # 5-minute ATR% (average bar range as % of close over last 14 bars) — pure percentage volatility!
    bar_range_pct = ((df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)) * 100.0
    atr5m_pct = float(bar_range_pct.tail(14).mean())
    if pd.isna(atr5m_pct) or atr5m_pct <= 0:
        atr5m_pct = 0.25

    # Intraday VWAP for latest session
    tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3.0
    cum_vol = today_df["Volume"].cumsum().replace(0, np.nan)
    today_df["VWAP"] = (tp * today_df["Volume"]).cumsum() / cum_vol

    last = today_df.iloc[-1]
    close = float(last["Close"])
    open_p = float(last["Open"])
    high = float(last["High"])
    low = float(last["Low"])
    vol = float(last["Volume"])
    vwap = float(last["VWAP"]) if pd.notna(last["VWAP"]) else close

    day_open = float(today_df.iloc[0]["Open"])
    day_chg_pct = ((close - day_open) / day_open) * 100.0 if day_open > 0 else 0.0
    vwap_dist_pct = ((close - vwap) / vwap) * 100.0 if vwap > 0 else 0.0

    # 15-min % move (3 bars back on 5m chart)
    ref_15m = float(df.iloc[-4]["Close"]) if len(df) >= 4 else float(today_df.iloc[0]["Open"])
    ret_15m_pct = ((close - ref_15m) / ref_15m) * 100.0 if ref_15m > 0 else 0.0

    # Opening Range High/Low (first 3 bars = 9:15-9:30)
    or_slice = today_df.iloc[:min(3, len(today_df))]
    or_high = float(or_slice["High"].max())
    or_low = float(or_slice["Low"].min())

    # Previous 30-min High/Low
    if len(today_df) >= 2:
        prev_slice = today_df.iloc[max(0, len(today_df) - 7):len(today_df) - 1]
        prev30_high = float(prev_slice["High"].max())
        prev30_low = float(prev_slice["Low"].min())
    else:
        prev30_high = or_high
        prev30_low = or_low

    rng = max(high - low, 1e-6)
    upper_wick_pct = ((high - max(open_p, close)) / rng) * 100.0
    lower_wick_pct = ((min(open_p, close) - low) / rng) * 100.0
    body_pct = (abs(close - open_p) / rng) * 100.0
    vol_ratio_5m = vol / avg_vol20 if avg_vol20 > 0 else 1.0

    # Volatility-normalized % thresholds for THIS specific stock
    strong_15m_thr = float(np.clip(1.8 * atr5m_pct, 0.35, 1.25))
    mod_15m_thr = float(np.clip(1.1 * atr5m_pct, 0.20, 0.75))

    return {
        "time": last["Time"],
        "close": round(close, 2),
        "open": round(open_p, 2),
        "high": round(high, 2),
        "low": round(low, 2),
        "vwap": round(vwap, 2),
        "vwap_dist_pct": round(vwap_dist_pct, 2),
        "or_high": round(or_high, 2),
        "or_low": round(or_low, 2),
        "prev30_high": round(prev30_high, 2),
        "prev30_low": round(prev30_low, 2),
        "day_chg_pct": round(day_chg_pct, 2),
        "ret_15m_pct": round(ret_15m_pct, 2),
        "atr5m_pct": round(atr5m_pct, 2),
        "strong_15m_thr_pct": round(strong_15m_thr, 2),
        "mod_15m_thr_pct": round(mod_15m_thr, 2),
        "vol_ratio_5m": round(vol_ratio_5m, 2),
        "upper_wick_pct": round(upper_wick_pct, 1),
        "lower_wick_pct": round(lower_wick_pct, 1),
        "body_pct": round(body_pct, 1),
    }


def quick_intraday_rank_score(feat):
    """
    Fast pre-scorer used on ALL 200+ F&O stocks' LIVE 5-minute candles to surface
    stocks ACTUALLY moving RIGHT NOW today (not yesterday's stale movers!).
    Returns (score, preliminary_direction) or (None, None) if trapped/exhausted/dead.
    """
    if not feat:
        return None, None
    # Exhaustion Filter (> 5.5% already moved today -> skip immediately!)
    if abs(feat["day_chg_pct"]) > 5.5:
        return None, None

    ret15 = feat["ret_15m_pct"]
    day_c = feat["day_chg_pct"]
    vol5 = feat["vol_ratio_5m"]
    c = feat["close"]
    vwap = feat["vwap"]
    s_thr = feat["strong_15m_thr_pct"]
    m_thr = feat["mod_15m_thr_pct"]

    # Bullish intraday pulse
    b_sc = 0.0
    if ret15 >= s_thr: b_sc += 30
    elif ret15 >= m_thr: b_sc += 18
    elif ret15 > 0.1: b_sc += 8
    if c > vwap: b_sc += 18
    if c > feat["or_high"] or c > feat["prev30_high"]: b_sc += 15
    if vol5 >= 2.5: b_sc += 25
    elif vol5 >= 1.5: b_sc += 15
    elif vol5 >= 1.0: b_sc += 6
    if day_c > 0.4: b_sc += 12
    if feat["upper_wick_pct"] > 50.0: b_sc -= 35

    # Bearish intraday pulse
    s_sc = 0.0
    if ret15 <= -s_thr: s_sc += 30
    elif ret15 <= -m_thr: s_sc += 18
    elif ret15 < -0.1: s_sc += 8
    if c < vwap: s_sc += 18
    if c < feat["or_low"] or c < feat["prev30_low"]: s_sc += 15
    if vol5 >= 2.5: s_sc += 25
    elif vol5 >= 1.5: s_sc += 15
    elif vol5 >= 1.0: s_sc += 6
    if day_c < -0.4: s_sc += 12
    if feat["lower_wick_pct"] > 50.0: s_sc -= 35

    if b_sc >= s_sc:
        return round(b_sc, 1), "Bullish"
    return round(s_sc, 1), "Bearish"


def evaluate_momentum_blast(
    symbol,
    intraday_feat,
    daily_row,
    daily_pred,
    oi_summary=None,
    prev_oi_snap=None,
    sector_chg_pct=0.0,
):
    """
    Evaluate 100% Percentage-Normalized Momentum Blast (Bullish CE vs Bearish PE) + Hard Traps
    and blend into Adaptive Hybrid Confidence %.
    """
    if intraday_feat is None:
        return {
            "blast_direction": daily_pred.get("direction", "Sideways"),
            "blast_score_pct": 0.0,
            "hybrid_score_pct": round(float(daily_pred.get("probability", 0.0)), 1),
            "tier": "Daily Only",
            "traps": [],
            "is_trapped": False,
            "breakdown": {},
            "spot_sl": daily_pred.get("stop_loss"),
            "spot_sl_pct": 0.0,
            "time_stop": "20–30 min mein follow-through na mile to exit karein.",
        }

    close = intraday_feat["close"]
    vwap = intraday_feat["vwap"]
    ret_15m = intraday_feat["ret_15m_pct"]
    day_chg = intraday_feat["day_chg_pct"]
    vol_r5 = intraday_feat["vol_ratio_5m"]
    up_wick = intraday_feat["upper_wick_pct"]
    dn_wick = intraday_feat["lower_wick_pct"]
    s_thr = intraday_feat["strong_15m_thr_pct"]
    m_thr = intraday_feat["mod_15m_thr_pct"]

    ce_oi_chg_pct = None
    pe_oi_chg_pct = None
    tot_oi_chg_pct = None
    ce_iv_rising = True
    pe_iv_rising = True

    if oi_summary and oi_summary.get("valid"):
        if prev_oi_snap:
            if prev_oi_snap["total_ce_oi"] > 0:
                ce_oi_chg_pct = ((oi_summary["total_ce_oi"] - prev_oi_snap["total_ce_oi"]) / prev_oi_snap["total_ce_oi"]) * 100.0
            if prev_oi_snap["total_pe_oi"] > 0:
                pe_oi_chg_pct = ((oi_summary["total_pe_oi"] - prev_oi_snap["total_pe_oi"]) / prev_oi_snap["total_pe_oi"]) * 100.0
            prev_tot = prev_oi_snap["total_ce_oi"] + prev_oi_snap["total_pe_oi"]
            cur_tot = oi_summary["total_ce_oi"] + oi_summary["total_pe_oi"]
            if prev_tot > 0:
                tot_oi_chg_pct = ((cur_tot - prev_tot) / prev_tot) * 100.0
            if prev_oi_snap["atm_ce_iv"] > 0:
                ce_iv_rising = oi_summary["atm_ce_iv"] >= (prev_oi_snap["atm_ce_iv"] * 0.98)
            if prev_oi_snap["atm_pe_iv"] > 0:
                pe_iv_rising = oi_summary["atm_pe_iv"] >= (prev_oi_snap["atm_pe_iv"] * 0.98)
        else:
            # Official INDstocks Option Chain provides `previous_oi` -> real day OI change even on 1st scan!
            ce_oi_chg_pct = oi_summary.get("ce_oi_chg_day_pct")
            pe_oi_chg_pct = oi_summary.get("pe_oi_chg_day_pct")
            if ce_oi_chg_pct is not None and pe_oi_chg_pct is not None:
                tot_oi_chg_pct = (ce_oi_chg_pct + pe_oi_chg_pct) / 2.0

    pcr_oi = oi_summary.get("pcr_oi", 1.0) if oi_summary else 1.0

    # ------------------------------------------------------------------
    # A. BULLISH BLAST SCORE (100% Weight Scale — Volatility-Normalized %)
    # ------------------------------------------------------------------
    b_oi_w = 0.0
    if tot_oi_chg_pct is not None:
        if tot_oi_chg_pct >= 2.5 and ret_15m >= s_thr:
            b_oi_w = 25.0
        elif tot_oi_chg_pct >= 1.2 and ret_15m >= m_thr:
            b_oi_w = 17.0
        elif ret_15m >= s_thr:
            b_oi_w = 13.0
    else:
        if ret_15m >= s_thr and day_chg >= 0.7:
            b_oi_w = 21.0
        elif ret_15m >= m_thr and day_chg >= 0.3:
            b_oi_w = 15.0
        elif day_chg >= 0.5:
            b_oi_w = 10.0

    b_oc_w = 0.0
    short_covering_bonus = False
    if oi_summary and oi_summary.get("valid"):
        if pe_oi_chg_pct is not None and ce_oi_chg_pct is not None:
            if pe_oi_chg_pct > 0 and (ce_oi_chg_pct <= 0 or pe_oi_chg_pct >= 1.8 * max(ce_oi_chg_pct, 0.1)):
                b_oc_w = 20.0
            if ce_oi_chg_pct <= -5.0 and ret_15m >= m_thr:
                b_oc_w = 25.0
                short_covering_bonus = True
        else:
            if pcr_oi >= 1.8:
                b_oc_w = 25.0
            elif pcr_oi >= 1.25:
                b_oc_w = 18.0
            elif pcr_oi >= 1.0:
                b_oc_w = 10.0

    b_vol_w = 20.0 if vol_r5 >= 2.5 else (14.0 if vol_r5 >= 1.6 else (8.0 if vol_r5 >= 1.1 else 0.0))

    b_struct_w = 0.0
    if close > vwap:
        b_struct_w += 7.0
    if close > intraday_feat["or_high"] or close > intraday_feat["prev30_high"]:
        b_struct_w += 5.0
    if up_wick < 35.0 and close >= intraday_feat["open"]:
        b_struct_w += 3.0

    b_sec_w = 10.0 if sector_chg_pct >= 0.30 else (5.0 if sector_chg_pct > 0 else 0.0)
    b_iv_w = 5.0 if ce_iv_rising else 0.0

    bull_blast_pct = round(b_oi_w + b_oc_w + b_vol_w + b_struct_w + b_sec_w + b_iv_w, 1)

    # ------------------------------------------------------------------
    # B. BEARISH CRASH SCORE (100% Weight Scale — Volatility-Normalized %)
    # ------------------------------------------------------------------
    s_oi_w = 0.0
    if tot_oi_chg_pct is not None:
        if tot_oi_chg_pct >= 2.5 and ret_15m <= -s_thr:
            s_oi_w = 25.0
        elif tot_oi_chg_pct >= 1.2 and ret_15m <= -m_thr:
            s_oi_w = 17.0
        elif ret_15m <= -s_thr:
            s_oi_w = 13.0
    else:
        if ret_15m <= -s_thr and day_chg <= -0.7:
            s_oi_w = 21.0
        elif ret_15m <= -m_thr and day_chg <= -0.3:
            s_oi_w = 15.0
        elif day_chg <= -0.5:
            s_oi_w = 10.0

    s_oc_w = 0.0
    long_unwinding_bonus = False
    if oi_summary and oi_summary.get("valid"):
        if pe_oi_chg_pct is not None and ce_oi_chg_pct is not None:
            if ce_oi_chg_pct > 0 and (pe_oi_chg_pct <= 0 or ce_oi_chg_pct >= 1.8 * max(pe_oi_chg_pct, 0.1)):
                s_oc_w = 20.0
            if pe_oi_chg_pct <= -5.0 and ret_15m <= -m_thr:
                s_oc_w = 25.0
                long_unwinding_bonus = True
        else:
            inv_pcr = (1.0 / pcr_oi) if pcr_oi > 0 else 1.0
            if inv_pcr >= 1.8:
                s_oc_w = 25.0
            elif inv_pcr >= 1.25:
                s_oc_w = 18.0
            elif inv_pcr >= 1.0:
                s_oc_w = 10.0

    s_vol_w = 20.0 if vol_r5 >= 2.5 else (14.0 if vol_r5 >= 1.6 else (8.0 if vol_r5 >= 1.1 else 0.0))

    s_struct_w = 0.0
    if close < vwap:
        s_struct_w += 7.0
    if close < intraday_feat["or_low"] or close < intraday_feat["prev30_low"]:
        s_struct_w += 5.0
    if dn_wick < 35.0 and close <= intraday_feat["open"]:
        s_struct_w += 3.0

    s_sec_w = 10.0 if sector_chg_pct <= -0.30 else (5.0 if sector_chg_pct < 0 else 0.0)
    s_iv_w = 5.0 if pe_iv_rising else 0.0

    bear_blast_pct = round(s_oi_w + s_oc_w + s_vol_w + s_struct_w + s_sec_w + s_iv_w, 1)

    if bull_blast_pct >= bear_blast_pct:
        blast_dir = "Bullish"
        blast_score_pct = bull_blast_pct
        breakdown = {
            f"1. 15m OI & Price Move % (Target ≥ +{s_thr:.2f}% | Max 25%)": b_oi_w,
            "2. Option Chain Pressure ATM+2 OTM (Max 25%)": b_oc_w,
            "3. 5m Volume Shock ≥ 2.5x (Max 20%)": b_vol_w,
            "4. VWAP & ORB/30m Breakout Structure (Max 15%)": b_struct_w,
            "5. Live Sector Breadth ≥ +0.30% (Max 10%)": b_sec_w,
            "6. ATM IV Expansion / Stability (Max 5%)": b_iv_w,
        }
        spot_sl = round(min(intraday_feat["low"], vwap), 2)
        spot_sl_pct = round(((close - spot_sl) / close) * 100.0, 2) if close > 0 else 0.0
    else:
        blast_dir = "Bearish"
        blast_score_pct = bear_blast_pct
        breakdown = {
            f"1. 15m OI & Price Move % (Target ≤ -{s_thr:.2f}% | Max 25%)": s_oi_w,
            "2. Option Chain Pressure ATM+2 OTM (Max 25%)": s_oc_w,
            "3. 5m Volume Shock ≥ 2.5x (Max 20%)": s_vol_w,
            "4. VWAP & ORB/30m Breakdown Structure (Max 15%)": s_struct_w,
            "5. Live Sector Breadth ≤ -0.30% (Max 10%)": s_sec_w,
            "6. ATM IV Expansion / Stability (Max 5%)": s_iv_w,
        }
        spot_sl = round(max(intraday_feat["high"], vwap), 2)
        spot_sl_pct = round(((spot_sl - close) / close) * 100.0, 2) if close > 0 else 0.0

    # ------------------------------------------------------------------
    # C. HARD TRAP / NO-TRADE RULES (All Percentage-Based!)
    # ------------------------------------------------------------------
    traps = []
    if abs(day_chg) > 5.5:
        traps.append(f"Exhaustion Trap: Stock aaj pehle hi {day_chg:+.1f}% move kar chuka hai (>5.5%).")

    if blast_dir == "Bearish" and ret_15m >= m_thr and ce_iv_rising and (ce_oi_chg_pct is None or ce_oi_chg_pct > 0):
        traps.append("PE Trap: Price % aur IV dono upar hain — yahan PE na kharidein.")

    if vol_r5 >= 1.8:
        if blast_dir == "Bullish" and up_wick > 50.0:
            traps.append(f"Fake Breakout Trap: High volume par {up_wick:.0f}% upper rejection wick hai.")
        elif blast_dir == "Bearish" and dn_wick > 50.0:
            traps.append(f"Fake Breakdown Trap: High volume par {dn_wick:.0f}% lower rejection wick hai.")

    if daily_row is not None:
        r1 = daily_row.get("Resistance1")
        s1 = daily_row.get("Support1")
        prev_h = daily_row.get("High")
        prev_l = daily_row.get("Low")
        if blast_dir == "Bullish":
            for lvl_name, lvl in [("Daily R1", r1), ("Prev Day High", prev_h)]:
                if pd.notna(lvl) and float(lvl) > close:
                    dist_pct = ((float(lvl) - close) / close) * 100.0
                    if dist_pct <= 0.5:
                        traps.append(f"Resistance Wall Trap: {lvl_name} (₹{float(lvl):.1f}) sirf +{dist_pct:.2f}% upar hai.")
                        break
        else:
            for lvl_name, lvl in [("Daily S1", s1), ("Prev Day Low", prev_l)]:
                if pd.notna(lvl) and float(lvl) < close:
                    dist_pct = ((close - float(lvl)) / close) * 100.0
                    if dist_pct <= 0.5:
                        traps.append(f"Support Wall Trap: {lvl_name} (₹{float(lvl):.1f}) sirf -{dist_pct:.2f}% neeche hai.")
                        break

    if oi_summary and oi_summary.get("valid") and vol_r5 < 1.0:
        if oi_summary["ce_oi_concentration"] > 0.85 or oi_summary["pe_oi_concentration"] > 0.85:
            traps.append("Hedging Trap: Bina volume ke sirf ek strike par OI concentrate hai.")

    is_trapped = len(traps) > 0

    # ------------------------------------------------------------------
    # D. ADAPTIVE HYBRID CONFIDENCE % (65% Live Intraday Blast + 35% Daily Trend)
    # ------------------------------------------------------------------
    daily_dir = daily_pred.get("direction", "Sideways")
    daily_prob = float(daily_pred.get("probability", 50.0))
    aligned = (blast_dir == daily_dir)

    if aligned:
        hybrid_score_pct = round(min(96.0, 0.65 * blast_score_pct + 0.35 * daily_prob + 8.0), 1)
    else:
        hybrid_score_pct = round(min(88.0, 0.72 * blast_score_pct + 0.28 * (100.0 - daily_prob)), 1)

    in_window = is_in_momentum_window(intraday_feat.get("time"))

    if is_trapped:
        tier = "⛔ TRAP / AVOID"
        hybrid_score_pct = round(min(hybrid_score_pct, 35.0), 1)
    elif blast_score_pct >= 80.0:
        tier = "🔥 STRICT BLAST (A+)"
    elif blast_score_pct >= 68.0 or (hybrid_score_pct >= 72.0 and aligned):
        tier = "🔥 BLAST HYBRID (A)"
    elif hybrid_score_pct >= 58.0:
        tier = "⚡ ACTIVE HYBRID (B)"
    else:
        tier = "⚪ WATCHLIST (C)"

    return {
        "blast_direction": blast_dir,
        "blast_score_pct": blast_score_pct,
        "bull_blast_pct": bull_blast_pct,
        "bear_blast_pct": bear_blast_pct,
        "hybrid_score_pct": hybrid_score_pct,
        "tier": tier,
        "aligned_with_daily": aligned,
        "in_window": in_window,
        "short_covering_bonus": short_covering_bonus,
        "long_unwinding_bonus": long_unwinding_bonus,
        "traps": traps,
        "is_trapped": is_trapped,
        "breakdown": breakdown,
        "spot_sl": spot_sl,
        "spot_sl_pct": spot_sl_pct,
        "vwap": vwap,
        "vwap_dist_pct": intraday_feat["vwap_dist_pct"],
        "vol_ratio_5m": vol_r5,
        "ret_15m_pct": ret_15m,
        "strong_15m_thr_pct": s_thr,
        "day_chg_pct": day_chg,
        "pcr_oi": pcr_oi,
        "sector": get_stock_sector(symbol),
        "sector_chg_pct": round(sector_chg_pct, 2),
        "time_stop": "Entry ke 20–30 min mein follow-through na mile to turant exit karein.",
    }


def backtest_strategies_last_week(stock_5m_map, stock_daily_map):
    """
    REAL 1-Week Strategy Backtest Comparator using volatility-normalized % thresholds
    on actual INDstocks 5-minute + daily data.
    """
    trades = []
    for sym, df_5m in stock_5m_map.items():
        if df_5m is None or len(df_5m) < 40:
            continue
        df = df_5m.copy().sort_values("Time").reset_index(drop=True)
        df["TradeDate"] = df["Time"].dt.date
        df["AvgVol20"] = df["Volume"].shift(1).rolling(20, min_periods=5).mean()
        df["VolRatio"] = df["Volume"] / df["AvgVol20"].replace(0, np.nan)
        df["Ret15m"] = (df["Close"] / df["Close"].shift(3) - 1) * 100.0
        df["BarRangePct"] = ((df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)) * 100.0
        df["ATR5mPct"] = df["BarRangePct"].shift(1).rolling(14, min_periods=5).mean().fillna(0.25)
        df["TP"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
        df["CumPV"] = (df["TP"] * df["Volume"]).groupby(df["TradeDate"]).cumsum()
        df["CumV"] = df["Volume"].groupby(df["TradeDate"]).cumsum().replace(0, np.nan)
        df["VWAP"] = df["CumPV"] / df["CumV"]
        df["DayOpen"] = df.groupby("TradeDate")["Open"].transform("first")
        df["DayChg"] = (df["Close"] / df["DayOpen"] - 1) * 100.0
        df["BarIdx"] = df.groupby("TradeDate").cumcount()

        or_h = df[df["BarIdx"] < 3].groupby("TradeDate")["High"].max()
        or_l = df[df["BarIdx"] < 3].groupby("TradeDate")["Low"].min()
        df["ORH"] = df["TradeDate"].map(or_h)
        df["ORL"] = df["TradeDate"].map(or_l)
        df["Prev30H"] = df["High"].shift(1).rolling(6).max()
        df["Prev30L"] = df["Low"].shift(1).rolling(6).min()
        df["Fwd30m"] = (df.groupby("TradeDate")["Close"].shift(-6) / df["Close"] - 1) * 100.0
        df["Fwd60m"] = (df.groupby("TradeDate")["Close"].shift(-12) / df["Close"] - 1) * 100.0

        daily_info = stock_daily_map.get(sym) or {}
        daily_dir = daily_info.get("direction", "Sideways")
        last_bar_fired = {}

        for i, row in df.iterrows():
            if row["BarIdx"] < 3 or pd.isna(row["Fwd30m"]) or pd.isna(row["VolRatio"]):
                continue
            ts = row["Time"]
            in_win = is_in_momentum_window(ts)
            rng = max(float(row["High"]) - float(row["Low"]), 1e-6)
            up_w = ((float(row["High"]) - max(float(row["Open"]), float(row["Close"]))) / rng) * 100.0
            dn_w = ((min(float(row["Open"]), float(row["Close"])) - float(row["Low"])) / rng) * 100.0

            vol_r = float(row["VolRatio"])
            ret15 = float(row["Ret15m"]) if pd.notna(row["Ret15m"]) else 0.0
            day_c = float(row["DayChg"]) if pd.notna(row["DayChg"]) else 0.0
            c = float(row["Close"])
            vwap = float(row["VWAP"]) if pd.notna(row["VWAP"]) else c
            atr5 = float(row["ATR5mPct"])
            s_thr = float(np.clip(1.8 * atr5, 0.35, 1.25))
            m_thr = float(np.clip(1.1 * atr5, 0.20, 0.75))

            bull_w = 0.0
            if ret15 >= s_thr and day_c >= 0.6: bull_w += 35.0
            elif ret15 >= m_thr: bull_w += 20.0
            if vol_r >= 2.5: bull_w += 30.0
            elif vol_r >= 1.6: bull_w += 18.0
            if c > vwap and (c > float(row["ORH"]) or c > float(row["Prev30H"])) and up_w < 35.0:
                bull_w += 25.0
            elif c > vwap:
                bull_w += 12.0
            if in_win: bull_w += 10.0

            bear_w = 0.0
            if ret15 <= -s_thr and day_c <= -0.6: bear_w += 35.0
            elif ret15 <= -m_thr: bear_w += 20.0
            if vol_r >= 2.5: bear_w += 30.0
            elif vol_r >= 1.6: bear_w += 18.0
            if c < vwap and (c < float(row["ORL"]) or c < float(row["Prev30L"])) and dn_w < 35.0:
                bear_w += 25.0
            elif c < vwap:
                bear_w += 12.0
            if in_win: bear_w += 10.0

            exhausted = abs(day_c) > 5.5
            bull_trap = exhausted or (up_w > 50.0)
            bear_trap = exhausted or (dn_w > 50.0)

            fwd30 = float(row["Fwd30m"])
            fwd60 = float(row["Fwd60m"]) if pd.notna(row["Fwd60m"]) else fwd30

            if row["BarIdx"] == 4 and daily_dir in ("Bullish", "Bearish"):
                sign = 1.0 if daily_dir == "Bullish" else -1.0
                trades.append({
                    "Strategy": "1. Old Daily Engine",
                    "Symbol": sym,
                    "Time": ts,
                    "Direction": daily_dir,
                    "Move30m%": round(sign * fwd30, 2),
                    "Move60m%": round(sign * fwd60, 2),
                    "Win30m": (sign * fwd30) > 0.25,
                })

            for s_dir, w_pct, trap, sign in [
                ("Bullish", bull_w, bull_trap, 1.0),
                ("Bearish", bear_w, bear_trap, -1.0),
            ]:
                key_s = ("Strict", sym, row["TradeDate"], s_dir)
                if in_win and not trap and w_pct >= 80.0 and (i - last_bar_fired.get(key_s, -99) >= 12):
                    last_bar_fired[key_s] = i
                    trades.append({
                        "Strategy": "2. Strict Blast (≥80%)",
                        "Symbol": sym,
                        "Time": ts,
                        "Direction": s_dir,
                        "Move30m%": round(sign * fwd30, 2),
                        "Move60m%": round(sign * fwd60, 2),
                        "Win30m": (sign * fwd30) > 0.25,
                    })

                h_pct = w_pct + (12.0 if daily_dir == s_dir else 0.0)
                key_h = ("Hybrid", sym, row["TradeDate"], s_dir)
                if not trap and h_pct >= 65.0 and (i - last_bar_fired.get(key_h, -99) >= 12):
                    last_bar_fired[key_h] = i
                    trades.append({
                        "Strategy": "3. Adaptive Hybrid (Recommended)",
                        "Symbol": sym,
                        "Time": ts,
                        "Direction": s_dir,
                        "Move30m%": round(sign * fwd30, 2),
                        "Move60m%": round(sign * fwd60, 2),
                        "Win30m": (sign * fwd30) > 0.25,
                    })

    if not trades:
        return pd.DataFrame(), pd.DataFrame()

    tdf = pd.DataFrame(trades)
    summary = (
        tdf.groupby("Strategy")
        .agg(
            Total_Signals=("Win30m", "count"),
            Win_Rate_30m_Pct=("Win30m", lambda x: round(x.mean() * 100.0, 1)),
            Avg_30m_Move_Pct=("Move30m%", lambda x: round(x.mean(), 2)),
            Avg_60m_Move_Pct=("Move60m%", lambda x: round(x.mean(), 2)),
        )
        .reset_index()
    )
    return summary, tdf
