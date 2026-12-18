import numpy as np


def add_indicators(data):
    df = data.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # Exponential moving averages.
    df["EMA9"] = close.ewm(
        span=9, adjust=False
    ).mean()

    df["EMA21"] = close.ewm(
        span=21, adjust=False
    ).mean()

    df["EMA50"] = close.ewm(
        span=50, adjust=False
    ).mean()

    # Wilder-style RSI.
    delta = close.diff()

    gain = delta.clip(lower=0).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    loss = (-delta.clip(upper=0)).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    df["RSI"] = 100 * gain / (gain + loss)

    # Compare today's volume with previous sessions only.
    average_volume = volume.shift(1).rolling(20).mean()

    df["VolumeRatio"] = volume / average_volume.replace(
        0, np.nan
    )

    df["ChangePct"] = close.pct_change() * 100

    df["GapPct"] = (
        df["Open"] / close.shift(1) - 1
    ) * 100

    df["Momentum5"] = close.pct_change(5) * 100

    df["Trend"] = (
        df["EMA9"] / df["EMA21"] - 1
    ) * 100

    df["Distance50"] = (
        close / df["EMA50"] - 1
    ) * 100

    # True range and average true range.
    ranges = np.maximum.reduce([
        (high - low).to_numpy(),
        (high - close.shift(1)).abs().to_numpy(),
        (low - close.shift(1)).abs().to_numpy(),
    ])

    import pandas as pd

    df["ATR"] = pd.Series(
        ranges, index=df.index
    ).rolling(14).mean()

    df["ATRPercent"] = df["ATR"] / close * 100

    # Pivot and CPR levels for the following session.
    df["Pivot"] = (high + low + close) / 3

    midpoint = (high + low) / 2
    other = 2 * df["Pivot"] - midpoint

    df["CPRLow"] = np.minimum(midpoint, other)
    df["CPRHigh"] = np.maximum(midpoint, other)

    df["Support1"] = 2 * df["Pivot"] - high
    df["Resistance1"] = 2 * df["Pivot"] - low

    df["Support2"] = df["Pivot"] - (high - low)
    df["Resistance2"] = df["Pivot"] + (high - low)

    df["High52"] = high.rolling(252).max()
    df["Low52"] = low.rolling(252).min()

    df["HighDistance"] = (
        close / df["High52"] - 1
    ) * 100

    df["LowDistance"] = (
        close / df["Low52"] - 1
    ) * 100

    return df.replace([np.inf, -np.inf], np.nan)
