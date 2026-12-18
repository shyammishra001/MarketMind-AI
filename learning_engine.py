import numpy as np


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


def predict(data):
    df = data.copy()

    # Only historical rows with known outcomes are used.
    df["FutureReturn"] = (
        df["Close"].shift(-1) / df["Close"] - 1
    ) * 100

    current = df.iloc[-1]

    if current[FEATURES].isna().any():
        raise ValueError(
            "Current indicators complete nahi hain."
        )

    history = df.iloc[:-1].dropna(
        subset=FEATURES + ["FutureReturn"]
    ).copy()

    if len(history) < 60:
        raise ValueError(
            "Reliable comparison ke liye history kam hai."
        )

    # Standardize using historical observations only.
    mean = history[FEATURES].mean()
    std = history[FEATURES].std().replace(0, 1)

    x = (history[FEATURES] - mean) / std
    query = (current[FEATURES].astype(float) - mean) / std

    distances = np.sqrt(
        ((x - query) ** 2).sum(axis=1)
    )

    nearest = history.loc[
        distances.nsmallest(40).index
    ]

    returns = nearest["FutureReturn"]

    # A +/- 0.3% band defines sideways movement.
    probabilities = {
        "Bullish": float((returns > 0.3).mean() * 100),
        "Bearish": float((returns < -0.3).mean() * 100),
        "Sideways": float(
            returns.between(-0.3, 0.3).mean() * 100
        ),
    }

    direction = max(probabilities, key=probabilities.get)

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

    reasons = []

    if current["EMA9"] > current["EMA21"]:
        reasons.append(
            "Short-term trend upar ki taraf hai."
        )
    else:
        reasons.append(
            "Short-term trend neeche ki taraf hai."
        )

    if current["VolumeRatio"] >= 1.5:
        reasons.append(
            "Normal se kaafi zyada volume aaya hai."
        )
    else:
        reasons.append(
            "Strong volume confirmation nahi mila."
        )

    if current["RSI"] > 70:
        reasons.append(
            "RSI high hai, profit booking ka risk hai."
        )
    elif current["RSI"] < 30:
        reasons.append(
            "RSI low hai, recovery ho sakti hai."
        )
    else:
        reasons.append(
            "RSI extreme zone mein nahi hai."
        )

    reasons.append(
        f"Pichhle {len(nearest)} similar patterns mein "
        f"{direction} result "
        f"{probabilities[direction]:.1f}% baar aaya."
    )

    return {
        "direction": direction,
        "probability": round(probabilities[direction], 2),
        "bullish": round(probabilities["Bullish"], 2),
        "bearish": round(probabilities["Bearish"], 2),
        "sideways": round(probabilities["Sideways"], 2),
        "entry": round(price, 2),
        "stop_loss": round(sl, 2) if sl is not None else None,
        "target1": (
            round(target1, 2) if target1 is not None else None
        ),
        "target2": (
            round(target2, 2) if target2 is not None else None
        ),
        "reason": " ".join(reasons),
        "sample_size": len(nearest),
    }
