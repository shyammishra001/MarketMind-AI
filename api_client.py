from datetime import datetime, timedelta
from io import BytesIO
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_URL = "https://api.indstocks.com"
IST = ZoneInfo("Asia/Kolkata")


class MarketDataError(Exception):
    """A safe, user-facing market data error."""


def request_data(token, endpoint, params=None):
    try:
        response = requests.get(
            BASE_URL + endpoint,
            headers={"Authorization": token},
            params=params,
            timeout=25,
            allow_redirects=False,
        )
    except requests.RequestException:
        raise MarketDataError(
            "Market server connect nahi ho raha hai."
        )

    if response.status_code in (401, 403):
        raise MarketDataError(
            "Token invalid hai, expire ho gaya hai, "
            "ya access available nahi hai."
        )

    if response.status_code == 429:
        raise MarketDataError(
            "API request limit complete ho gayi hai. "
            "Thodi der baad try karein."
        )

    if response.status_code != 200:
        raise MarketDataError(
            "Market data abhi available nahi hai."
        )

    return response


def validate_token(token):
    response = request_data(token, "/user/profile")

    try:
        payload = response.json()
    except ValueError:
        raise MarketDataError("Login response valid nahi hai.")

    if not payload.get("data"):
        raise MarketDataError("Token verify nahi hua.")

    return True


def instrument_master(token):
    response = request_data(
        token,
        "/market/instruments",
        {"source": "equity"},
    )

    try:
        df = pd.read_csv(
            BytesIO(response.content),
            dtype=str,
            low_memory=False,
        )

        df.columns = df.columns.str.strip().str.upper()

        required = {
            "EXCH",
            "SECURITY_ID",
            "TRADING_SYMBOL",
        }

        if not required.issubset(df.columns):
            raise ValueError

        df = df.dropna(subset=list(required)).copy()

        df["EXCH"] = df["EXCH"].str.strip().str.upper()
        df = df[df["EXCH"].isin(["NSE", "BSE"])].copy()

        df["SECURITY_ID"] = (
            df["SECURITY_ID"].str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )

        df = df[df["SECURITY_ID"].str.fullmatch(r"\d+")]
        df["CODE"] = df["EXCH"] + "_" + df["SECURITY_ID"]

        if "CUSTOM_SYMBOL" in df:
            name = df["CUSTOM_SYMBOL"].fillna("")
        else:
            name = df["TRADING_SYMBOL"]

        df["LABEL"] = (
            df["TRADING_SYMBOL"]
            + " | "
            + name
            + " | "
            + df["EXCH"]
            + " | "
            + df["SECURITY_ID"]
        )

        df = df.drop_duplicates("CODE")

        if df.empty:
            raise ValueError

        return df.sort_values("TRADING_SYMBOL")

    except (ValueError, KeyError, pd.errors.ParserError):
        raise MarketDataError(
            "Stock master list sahi format mein nahi mili."
        )


def fno_master(token):
    """Fetch F&O instruments master for live Option Chain lookup."""
    try:
        response = request_data(
            token,
            "/market/instruments",
            {"source": "fno"},
        )
        df = pd.read_csv(
            BytesIO(response.content),
            dtype=str,
            low_memory=False,
        )
        df.columns = df.columns.str.strip().str.upper()
        return df
    except Exception:
        return pd.DataFrame()


def candles(token, code, start, end, interval="1day"):
    response = request_data(
        token,
        f"/market/historical/{interval}",
        {
            "scrip-codes": code,
            "start_time": int(start.timestamp() * 1000),
            "end_time": int(end.timestamp() * 1000),
        },
    )

    try:
        payload = response.json()

        if payload.get("success") is False:
            raise ValueError

        rows = payload["data"][code]["candles"]

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)

        df = df.rename(
            columns={
                "ts": "Time",
                "o": "Open",
                "h": "High",
                "l": "Low",
                "c": "Close",
                "v": "Volume",
            }
        )

        fields = ["Open", "High", "Low", "Close", "Volume"]

        for field in fields:
            df[field] = pd.to_numeric(
                df[field], errors="coerce"
            )

        df["Time"] = pd.to_datetime(
            df["Time"], unit="s", utc=True
        ).dt.tz_convert(IST)

        df = df.dropna(subset=fields + ["Time"])

        return (
            df[["Time"] + fields]
            .sort_values("Time")
            .drop_duplicates("Time")
            .reset_index(drop=True)
        )

    except (ValueError, KeyError, TypeError):
        raise MarketDataError(
            "Is stock ka historical data nahi mila."
        )


def historical_data(token, code):
    end = datetime.now(IST)
    start = end - timedelta(days=730)

    frames = []

    while start < end:
        stop = min(start + timedelta(days=180), end)
        part = candles(token, code, start, stop)

        if not part.empty:
            frames.append(part)

        start = stop

    if not frames:
        raise MarketDataError("Historical prices nahi mile.")

    df = (
        pd.concat(frames)
        .drop_duplicates("Time")
        .sort_values("Time")
        .reset_index(drop=True)
    )

    df = df[df["Time"].dt.date < end.date()].copy()

    if len(df) < 100:
        raise MarketDataError(
            "Prediction ke liye enough history nahi hai."
        )

    return df.reset_index(drop=True)


def latest_minute(token, code):
    now = datetime.now(IST)

    df = candles(
        token,
        code,
        now - timedelta(days=1),
        now,
        "1minute",
    )

    if df.empty:
        raise MarketDataError(
            "Recent market price available nahi hai."
        )

    return df.iloc[-1]


def fetch_option_chain_quotes(token, option_codes):
    """Batch fetch LTP / quotes for option contracts if supported by INDstocks."""
    if not option_codes:
        return {}
    try:
        # INDstocks supports comma-separated scrip-codes for historical/latest or quote endpoint
        results = {}
        now = datetime.now(IST)
        for code in option_codes[:10]:
            try:
                c = candles(token, code, now - timedelta(days=2), now, "1minute")
                if not c.empty:
                    results[code] = float(c.iloc[-1]["Close"])
            except Exception:
                continue
        return results
    except Exception:
        return {}


def get_live_option_ltp(token, fno_df, symbol, strike, opt_type):
    """
    Match the exact active option contract in INDstocks F&O master CSV
    and fetch its LIVE 1-minute LTP (instead of theoretical Black-Scholes).
    Returns (live_price, expiry_str, lot_size, code) or (None, None, None, None).
    """
    if fno_df is None or fno_df.empty:
        return None, None, None, None

    try:
        df = fno_df.copy()
        sym_col = next((c for c in ["UNDERLYING_SYMBOL", "TRADING_SYMBOL", "SYMBOL", "CUSTOM_SYMBOL"] if c in df.columns), None)
        if not sym_col:
            return None, None, None, None

        # Match underlying symbol
        sub = df[df[sym_col].fillna("").str.upper().str.contains(symbol.upper(), regex=False)].copy()
        if sub.empty:
            return None, None, None, None

        # Filter by option type (CE / PE)
        opt_col = next((c for c in ["OPTION_TYPE", "INSTRUMENT_NAME", "TRADING_SYMBOL"] if c in sub.columns), None)
        if opt_col:
            sub = sub[sub[opt_col].fillna("").str.upper().str.endswith(opt_type) | sub[opt_col].fillna("").str.upper().str.contains(f" {opt_type}", regex=False)]

        # Filter by strike price
        strike_col = next((c for c in ["STRIKE_PRICE", "STRIKE"] if c in sub.columns), None)
        if strike_col:
            sub["_STRIKE_NUM"] = pd.to_numeric(sub[strike_col], errors="coerce")
            sub = sub[(sub["_STRIKE_NUM"] - float(strike)).abs() < 0.5]
        elif "TRADING_SYMBOL" in sub.columns:
            strike_str = f"{float(strike):g}"
            sub = sub[sub["TRADING_SYMBOL"].fillna("").str.contains(strike_str, regex=False)]

        if sub.empty:
            return None, None, None, None

        # Pick nearest upcoming expiry
        exp_col = next((c for c in ["EXPIRY_DATE", "EXPIRY"] if c in sub.columns), None)
        if exp_col:
            sub["_EXP"] = pd.to_datetime(sub[exp_col], errors="coerce")
            today = pd.Timestamp(datetime.now(IST).date())
            future_sub = sub[sub["_EXP"] >= today].sort_values("_EXP")
            if not future_sub.empty:
                sub = future_sub

        row = sub.iloc[0]
        exch = str(row.get("EXCH", "NFO")).strip().upper()
        if exch == "NSE":
            exch = "NFO"
        sec_id = str(row.get("SECURITY_ID", "")).strip().replace(".0", "")
        code = f"{exch}_{sec_id}"

        lot_col = next((c for c in ["LOT_SIZE", "BOARD_LOT_QUANTITY", "LOT"] if c in row.index), None)
        lot_size = int(float(row[lot_col])) if lot_col and pd.notna(row[lot_col]) else None
        expiry_str = str(row.get(exp_col, "")) if exp_col else ""

        now = datetime.now(IST)
        # Try 1minute candle first, fallback to 1day
        try:
            c = candles(token, code, now - timedelta(days=3), now, "1minute")
            if not c.empty:
                return float(c.iloc[-1]["Close"]), expiry_str, lot_size, code
        except Exception:
            pass

        try:
            c = candles(token, code, now - timedelta(days=10), now, "1day")
            if not c.empty:
                return float(c.iloc[-1]["Close"]), expiry_str, lot_size, code
        except Exception:
            pass

        return None, expiry_str, lot_size, code
    except Exception:
        return None, None, None, None


def intraday_momentum_check(token, code):
    """
    Fetch LIVE 5-minute intraday candles to verify if the stock actually has
    active movement RIGHT NOW for the remaining session today.
    Returns dict with live_spot, move_pct_15m, vol_spike, trend_now.
    """
    try:
        now = datetime.now(IST)
        df = candles(token, code, now - timedelta(days=2), now, "5minute")
        if df.empty or len(df) < 5:
            return None
        latest = df.iloc[-1]
        prev3 = df.iloc[-4]
        live_spot = float(latest["Close"])
        move_15m = ((live_spot - float(prev3["Close"])) / float(prev3["Close"])) * 100.0
        avg_vol = float(df["Volume"].iloc[-20:-1].mean()) if len(df) >= 6 else float(df["Volume"].mean())
        vol_spike = (float(latest["Volume"]) / avg_vol) if avg_vol > 0 else 1.0
        trend_now = "Bullish" if move_15m > 0.1 else ("Bearish" if move_15m < -0.1 else "Sideways")
        return {
            "live_spot": round(live_spot, 2),
            "move_15m_pct": round(move_15m, 2),
            "intraday_vol_spike": round(vol_spike, 2),
            "trend_now": trend_now,
            "last_candle_time": latest["Time"].strftime("%d %b %I:%M %p"),
        }
    except Exception:
        return None
