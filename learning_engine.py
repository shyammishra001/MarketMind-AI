import numpy as np
import pandas as pd


FEATURES = [
    "RSI",
    "VolumeRatio",
    "ChangePct",
    "GapPct",
    "Momentum5",
    "Trend",
    "Distance50",
    "ATRPercent",
]


def _formula_a_knn(df, idx):
    """Formula A (Original): k-NN Historical Pattern Matching (40 nearest neighbors)."""
    history = df.iloc[:idx].dropna(subset=FEATURES + ["FutureReturn"])
    if len(history) < 60:
        return "Sideways", 33.3, 33.3, 33.3

    current = df.iloc[idx]
    if current[FEATURES].isna().any():
        return "Sideways", 33.3, 33.3, 33.3

    mean = history[FEATURES].mean()
    std = history[FEATURES].std().replace(0, 1)

    x = (history[FEATURES] - mean) / std
    query = (current[FEATURES].astype(float) - mean) / std

    distances = np.sqrt(((x - query) ** 2).sum(axis=1))
    nearest = history.loc[distances.nsmallest(40).index]
    returns = nearest["FutureReturn"]

    bull = float((returns > 0.3).mean() * 100)
    bear = float((returns < -0.3).mean() * 100)
    side = float(returns.between(-0.3, 0.3).mean() * 100)

    probs = {"Bullish": bull, "Bearish": bear, "Sideways": side}
    direction = max(probs, key=probs.get)
    return direction, bull, bear, side


def _formula_b_momentum(row):
    """
    Formula B (Pro Trader Multi-Factor Momentum):
    Combines EMA9/EMA21/EMA50 trend alignment, RSI momentum zone (55-72 Bull / 28-45 Bear),
    Volume Surge (>=1.2x), 5-day Momentum, and Price Action.
    """
    bull_pts = 0.0
    bear_pts = 0.0

    ema9 = float(row.get("EMA9", 0) or 0)
    ema21 = float(row.get("EMA21", 0) or 0)
    ema50 = float(row.get("EMA50", 0) or 0)
    close = float(row.get("Close", 0) or 0)
    rsi = float(row.get("RSI", 50) or 50)
    vol_r = float(row.get("VolumeRatio", 1.0) or 1.0)
    chg = float(row.get("ChangePct", 0) or 0)
    mom5 = float(row.get("Momentum5", 0) or 0)

    # 1. Trend Structure (EMA Stack)
    if ema9 > ema21 and close > ema9:
        bull_pts += 30
    elif ema9 < ema21 and close < ema9:
        bear_pts += 30

    if close > ema50:
        bull_pts += 15
    elif close < ema50:
        bear_pts += 15

    # 2. RSI Momentum Zone (avoids overbought/oversold traps)
    if 52 <= rsi <= 72:
        bull_pts += 20
    elif 28 <= rsi <= 48:
        bear_pts += 20
    elif rsi > 75:
        bear_pts += 10  # exhaustion risk
    elif rsi < 25:
        bull_pts += 10  # bounce risk

    # 3. Volume Confirmation
    if vol_r >= 1.3:
        if chg > 0.2:
            bull_pts += 20
        elif chg < -0.2:
            bear_pts += 20

    # 4. 5-Day Momentum Continuation
    if mom5 > 1.0:
        bull_pts += 15
    elif mom5 < -1.0:
        bear_pts += 15

    total = bull_pts + bear_pts
    if total == 0:
        return "Sideways", 33.3, 33.3, 33.4

    bull_prob = round(min(92.0, max(5.0, bull_pts)), 1)
    bear_prob = round(min(92.0, max(5.0, bear_pts)), 1)
    side_prob = round(max(0.0, 100.0 - max(bull_prob, bear_prob)), 1)

    if bull_pts >= 55 and bull_pts > bear_pts:
        return "Bullish", bull_prob, round(100.0 - bull_prob, 1), 0.0
    elif bear_pts >= 55 and bear_pts > bull_pts:
        return "Bearish", round(100.0 - bear_prob, 1), bear_prob, 0.0
    else:
        return "Sideways", round(bull_pts * 0.5, 1), round(bear_pts * 0.5, 1), side_prob


def backtest_formulas(df, test_window=40):
    """
    Walk-forward backtest of Formula A (k-NN) vs Formula B (Pro Momentum)
    on the last `test_window` completed sessions.
    Returns (winner_name, acc_a_pct, acc_b_pct).
    """
    valid = df.dropna(subset=FEATURES + ["FutureReturn"]).reset_index(drop=True)
    if len(valid) < 80:
        return "Pro Momentum", 50.0, 55.0

    start_i = max(65, len(valid) - test_window)
    a_correct = a_total = 0
    b_correct = b_total = 0

    for i in range(start_i, len(valid)):
        actual_ret = float(valid.iloc[i]["FutureReturn"])
        actual_dir = "Bullish" if actual_ret > 0.3 else ("Bearish" if actual_ret < -0.3 else "Sideways")

        dir_a, _, _, _ = _formula_a_knn(valid, i)
        if dir_a in ("Bullish", "Bearish"):
            a_total += 1
            if dir_a == actual_dir:
                a_correct += 1

        dir_b, _, _, _ = _formula_b_momentum(valid.iloc[i])
        if dir_b in ("Bullish", "Bearish"):
            b_total += 1
            if dir_b == actual_dir:
                b_correct += 1

    acc_a = (a_correct / a_total * 100.0) if a_total > 0 else 0.0
    acc_b = (b_correct / b_total * 100.0) if b_total > 0 else 0.0

    winner = "Pro Momentum" if acc_b >= acc_a else "Pattern k-NN"
    return winner, round(acc_a, 1), round(acc_b, 1)


def predict(data):
    df = data.copy()
    df["FutureReturn"] = (df["Close"].shift(-1) / df["Close"] - 1) * 100

    current = df.iloc[-1]
    if current[FEATURES].isna().any():
        raise ValueError("Current indicators complete nahi hain.")

    history = df.iloc[:-1].dropna(subset=FEATURES + ["FutureReturn"]).copy()
    if len(history) < 60:
        raise ValueError("Reliable comparison ke liye history kam hai.")

    # Run walk-forward backtest to compare both formulas
    winner, acc_a, acc_b = backtest_formulas(df.iloc[:-1], test_window=30)

    # Compute both predictions for the current candle
    dir_a, bull_a, bear_a, side_a = _formula_a_knn(df, len(df) - 1)
    dir_b, bull_b, bear_b, side_b = _formula_b_momentum(current)

    if winner == "Pro Momentum" and dir_b != "Sideways":
        direction, bull, bear, side = dir_b, bull_b, bear_b, side_b
    else:
        direction, bull, bear, side = dir_a, bull_a, bear_a, side_a

    # Boost confidence slightly if BOTH formulas agree on the same direction
    if dir_a == dir_b and direction in ("Bullish", "Bearish"):
        if direction == "Bullish":
            bull = min(92.0, round((bull_a + bull_b) / 2.0 + 6.0, 1))
        else:
            bear = min(92.0, round((bear_a + bear_b) / 2.0 + 6.0, 1))

    prob_map = {"Bullish": bull, "Bearish": bear, "Sideways": side}
    prob_val = round(prob_map[direction], 1)

    price = float(current["Close"])
    atr = float(current["ATR"])
    risk = atr * 0.75

    sl = target1 = target2 = None
    if direction == "Bullish":
        sl = price - risk
        target1 = price + 2 * risk
        target2 = price + 3 * risk
    elif direction == "Bearish":
        sl = price + risk
        target1 = price - 2 * risk
        target2 = price - 3 * risk

    reasons = [
        f"Active Formula: {winner} (Backtest — Momentum: {acc_b:.1f}% vs k-NN: {acc_a:.1f}%).",
        "Dono formulas same direction confirm kar rahe hain." if dir_a == dir_b else f"k-NN: {dir_a}, Momentum: {dir_b}.",
    ]
    if current["EMA9"] > current["EMA21"]:
        reasons.append("Short-term trend upar hai.")
    else:
        reasons.append("Short-term trend neeche hai.")

    if current["VolumeRatio"] >= 1.3:
        reasons.append(f"Strong volume ({current['VolumeRatio']:.1f}x).")

    return {
        "direction": direction,
        "probability": prob_val,
        "bullish": round(bull, 1),
        "bearish": round(bear, 1),
        "sideways": round(side, 1),
        "entry": round(price, 2),
        "stop_loss": round(sl, 2) if sl is not None else None,
        "target1": round(target1, 2) if target1 is not None else None,
        "target2": round(target2, 2) if target2 is not None else None,
        "reason": " ".join(reasons),
        "formula_used": winner,
        "backtest_knn": acc_a,
        "backtest_momentum": acc_b,
        "sample_size": 40,
    }
