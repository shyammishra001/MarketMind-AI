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
