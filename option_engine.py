import math
import pandas as pd
import numpy as np


# Approximate NSE F&O lot sizes for popular high-liquidity momentum stocks
# (Used as fallback when F&O master CSV does not provide LOT_SIZE)
DEFAULT_LOT_SIZES = {
    "RELIANCE": 250,
    "TCS": 175,
    "INFY": 400,
    "HDFCBANK": 550,
    "ICICIBANK": 700,
    "SBIN": 750,
    "AXISBANK": 625,
    "KOTAKBANK": 400,
    "LT": 150,
    "ITC": 1600,
    "BHARTIARTL": 475,
    "HINDUNILVR": 300,
    "BAJFINANCE": 125,
    "MARUTI": 50,
    "TATAMOTORS": 550,
    "TATASTEEL": 5500,
    "SUNPHARMA": 350,
    "M&M": 350,
    "WIPRO": 1500,
    "HCLTECH": 350,
    "NTPC": 1500,
    "POWERGRID": 1800,
    "ONGC": 1925,
    "COALINDIA": 2100,
    "ADANIENT": 300,
    "ADANIPORTS": 400,
    "TITAN": 175,
    "JSWSTEEL": 675,
    "INDUSINDBK": 500,
    "DRREDDY": 125,
}

# Default watchlist of high-liquidity NSE F&O stocks for auto-scanning
TOP_FNO_WATCHLIST = [
    "RELIANCE",
    "HDFCBANK",
    "ICICIBANK",
    "SBIN",
    "INFY",
    "TCS",
    "AXISBANK",
    "TATAMOTORS",
    "TATASTEEL",
    "BAJFINANCE",
    "ITC",
    "LT",
    "BHARTIARTL",
    "SUNPHARMA",
    "M&M",
]


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_option_estimate(spot, strike, t_years=10/365, r=0.068, sigma=0.28, opt_type="CE"):
    """Black-Scholes approximation for option premium & delta."""
    if spot <= 0 or strike <= 0 or t_years <= 0:
        intrinsic = max(0.0, spot - strike) if opt_type == "CE" else max(0.0, strike - spot)
        delta = 1.0 if (opt_type == "CE" and spot > strike) else (-1.0 if (opt_type == "PE" and spot < strike) else 0.0)
        return intrinsic, abs(delta)

    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * t_years) / (sigma * math.sqrt(t_years))
    d2 = d1 - sigma * math.sqrt(t_years)

    if opt_type == "CE":
        price = spot * _norm_cdf(d1) - strike * math.exp(-r * t_years) * _norm_cdf(d2)
        delta = _norm_cdf(d1)
    else:
        price = strike * math.exp(-r * t_years) * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0

    return max(0.5, float(price)), abs(float(delta))


def strike_step(spot):
    """Standard NSE stock option strike interval based on spot price."""
    if spot < 100:
        return 2.5
    elif spot < 250:
        return 5
    elif spot < 500:
        return 10
    elif spot < 1000:
        return 20
    elif spot < 2500:
        return 20
    elif spot < 5000:
        return 50
    else:
        return 100


def build_option_chain_recommendation(
    symbol,
    spot,
    direction,
    capital,
    atr=None,
    min_delta=0.30,
    sl_ratio=0.30,
    tp_ratio=0.60,
    lot_size=None,
    days_to_expiry=10,
):
    """
    Find the best CE/PE option strike for the given stock, direction & capital.
    Applies a >= min_delta (default 0.30) filter and calculates Entry, Stop Loss,
    Target 1, Target 2, and affordable lot count.
    """
    opt_type = "CE" if direction == "Bullish" else "PE"
    step = strike_step(spot)
    atm_strike = round(spot / step) * step

    lot = lot_size or DEFAULT_LOT_SIZES.get(symbol.upper(), 250)
    t_years = max(1, days_to_expiry) / 365.0

    # Derive approximate IV from ATR% if available
    if atr and spot > 0:
        daily_vol = atr / spot
        sigma = float(np.clip(daily_vol * math.sqrt(252), 0.18, 0.55))
    else:
        sigma = 0.28

    # Generate 7 strikes around ATM (-3 to +3 steps)
    chain_rows = []
    for i in range(-3, 4):
        k = atm_strike + i * step
        if k <= 0:
            continue
        prem, delta = bs_option_estimate(spot, k, t_years=t_years, sigma=sigma, opt_type=opt_type)
        prem = round(prem, 2)
        delta = round(delta, 2)
        lot_cost = round(prem * lot, 2)
        affordable = lot_cost <= capital if capital > 0 else False

        sl = round(prem * (1.0 - sl_ratio), 2)
        target1 = round(prem * (1.0 + tp_ratio), 2)
        target2 = round(prem * (1.0 + tp_ratio * 1.5), 2)

        tag = "ATM" if k == atm_strike else ("ITM" if (opt_type == "CE" and k < spot) or (opt_type == "PE" and k > spot) else "OTM")

        chain_rows.append({
            "Strike": f"{k:g} {opt_type}",
            "StrikeNum": k,
            "Type": opt_type,
            "Moneyness": tag,
            "Est. Premium (₹)": prem,
            "Est. Delta": delta,
            "Lot Size": lot,
            "1 Lot Cost (₹)": lot_cost,
            "Entry (₹)": prem,
            "Stop Loss (₹)": sl,
            "Target 1 (₹)": target1,
            "Target 2 (₹)": target2,
            "Affordable": affordable,
        })

    chain_df = pd.DataFrame(chain_rows)

    # Filter for delta >= min_delta (default 0.30)
    eligible = chain_df[chain_df["Est. Delta"] >= min_delta].copy()
    if eligible.empty:
        eligible = chain_df.copy()

    # Prefer affordable strikes first, closest to ATM with good delta (0.35 - 0.55)
    affordable_eligible = eligible[eligible["Affordable"] == True].copy()

    if not affordable_eligible.empty:
        affordable_eligible["Score"] = (affordable_eligible["Est. Delta"] - 0.45).abs()
        best = affordable_eligible.sort_values("Score").iloc[0].to_dict()
        fits_capital = True
    else:
        # If capital is smaller than 1 full lot cost, pick lowest-cost strike with delta >= min_delta
        best = eligible.sort_values("1 Lot Cost (₹)").iloc[0].to_dict()
        fits_capital = False

    max_lots = int(capital // best["1 Lot Cost (₹)"]) if best["1 Lot Cost (₹)"] > 0 else 0
    if not fits_capital:
        max_lots = 0

    best["FitsCapital"] = fits_capital
    best["MaxLots"] = max_lots
    best["TotalCost"] = round(max_lots * best["1 Lot Cost (₹)"], 2)
    best["EstIVPct"] = round(sigma * 100, 1)

    return best, chain_df
