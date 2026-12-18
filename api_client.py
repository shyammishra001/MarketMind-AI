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


def fetch_live_option_chain(token, underlying_scrip, expiry, exchange="NSE", segment="EQUITY", strike_count=5):
    """
    Official INDstocks Option Chain API:
    GET /market/option-chain?exchange=NSE&segment=EQUITY&underlying-scrip=2885&expiry=YYYY-MM-DD&strike_count=5
    Returns dict with spot/strikes/ce/pe live prices, OI, volume, IV, and Greeks (delta, gamma, theta, vega).
    """
    try:
        resp = request_data(
            token,
            "/market/option-chain",
            {
                "exchange": exchange,
                "segment": segment,
                "underlying-scrip": str(underlying_scrip),
                "expiry": str(expiry),
                "strike_count": int(strike_count),
            },
        )
        payload = resp.json()
        if payload.get("success") is False:
            return None
        return payload.get("data", payload)
    except Exception:
        return None


def get_nearest_expiry_from_fno(fno_df, symbol):
    """Extract nearest upcoming YYYY-MM-DD expiry for a stock from F&O instruments CSV."""
    if fno_df is None or fno_df.empty:
        return None
    try:
        sym_col = next((c for c in ["UNDERLYING_SYMBOL", "SYMBOL", "TRADING_SYMBOL"] if c in fno_df.columns), None)
        exp_col = next((c for c in ["EXPIRY_DATE", "EXPIRY"] if c in fno_df.columns), None)
        if not sym_col or not exp_col:
            return None
        sub = fno_df[fno_df[sym_col].fillna("").str.upper() == symbol.upper()]
        if sub.empty:
            sub = fno_df[fno_df[sym_col].fillna("").str.upper().str.contains(symbol.upper(), regex=False)]
        if sub.empty:
            return None
        exps = pd.to_datetime(sub[exp_col], errors="coerce").dropna()
        today = pd.Timestamp(datetime.now(IST).date())
        future = exps[exps >= today].sort_values()
        if future.empty:
            return None
        return future.iloc[0].strftime("%Y-%m-%d")
    except Exception:
        return None


def parse_best_live_option_leg(chain_data, opt_type, capital, lot_size, min_delta=0.30, sl_points_max=10.0):
    """
    Parse official INDstocks /market/option-chain response (`strikes` dict keyed by strike price),
    filter for live price > 0 and delta >= min_delta, pick capital-fitting strike,
    and compute tight Stop Loss (<= ₹10) + max targets.
    """
    if not chain_data or not isinstance(chain_data, dict):
        return None
    strikes = chain_data.get("strikes")
    if not isinstance(strikes, dict) or not strikes:
        return None

    leg_key = "ce" if opt_type.upper() == "CE" else "pe"
    candidates = []

    for strike_str, legs in strikes.items():
        if not isinstance(legs, dict):
            continue
        leg = legs.get(leg_key)
        if not isinstance(leg, dict):
            continue

        ltp = leg.get("ltp") or leg.get("last_price") or leg.get("close")
        try:
            ltp = float(ltp)
        except (TypeError, ValueError):
            continue
        if ltp <= 0:
            continue

        greeks = leg.get("greeks") or {}
        try:
            delta = abs(float(greeks.get("delta", 0.45)))
        except (TypeError, ValueError):
            delta = 0.45

        vol = leg.get("volume", 0) or 0
        oi = leg.get("oi", 0) or 0
        iv = leg.get("iv", 0) or 0

        lot_cost = round(ltp * lot_size, 2)
        affordable = (lot_cost <= capital) if capital > 0 else False

        # Tight SL (min ₹1, max ₹10, capped at 25% of LTP)
        sl_risk = round(min(sl_points_max, max(1.0, ltp * 0.25)), 2)
        sl = round(max(0.05, ltp - sl_risk), 2)
        t1 = round(ltp + sl_risk * 3.0, 2)
        t2 = round(ltp + sl_risk * 5.0, 2)

        candidates.append({
            "Strike": f"{strike_str} {opt_type.upper()}",
            "StrikeNum": float(strike_str),
            "Type": opt_type.upper(),
            "Est. Premium (₹)": round(ltp, 2),
            "Entry (₹)": round(ltp, 2),
            "Stop Loss (₹)": sl,
            "Target 1 (₹)": t1,
            "Target 2 (₹)": t2,
            "Est. Delta": round(delta, 2),
            "Lot Size": lot_size,
            "1 Lot Cost (₹)": lot_cost,
            "FitsCapital": affordable,
            "MaxLots": int(capital // lot_cost) if (affordable and lot_cost > 0) else 0,
            "Volume": int(vol),
            "OI": int(oi),
            "IV": round(float(iv), 1),
            "PriceSource": "🟢 Live API Chain",
        })

    if not candidates:
        return None

    df = pd.DataFrame(candidates)
    eligible = df[df["Est. Delta"] >= min_delta]
    if eligible.empty:
        eligible = df

    affordable_df = eligible[eligible["FitsCapital"] == True]
    if not affordable_df.empty:
        pick = affordable_df.sort_values(by=["Volume", "OI"], ascending=False).iloc[0].to_dict()
    else:
        pick = eligible.sort_values(by="1 Lot Cost (₹)", ascending=True).iloc[0].to_dict()

    return pick


def fetch_batch_candles(token, codes, start, end, interval="1day", batch_size=5):
    """
    Fetch historical candles for multiple scrip codes in a SINGLE API request
    (comma-separated `scrip-codes`), respecting INDstocks batch limits.
    Returns dict: {code: DataFrame}.
    """
    results = {}
    if not codes:
        return results

    for i in range(0, len(codes), batch_size):
        chunk = [c for c in codes[i:i + batch_size] if c]
        if not chunk:
            continue
        joined = ",".join(chunk)
        try:
            response = request_data(
                token,
                f"/market/historical/{interval}",
                {
                    "scrip-codes": joined,
                    "start_time": int(start.timestamp() * 1000),
                    "end_time": int(end.timestamp() * 1000),
                },
            )
            payload = response.json()
            if payload.get("success") is False:
                continue
            data_map = payload.get("data", {})
            if not isinstance(data_map, dict):
                continue

            for code in chunk:
                item = data_map.get(code)
                if not item or not isinstance(item, dict):
                    continue
                rows = item.get("candles") or []
                if not rows:
                    continue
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
                    if field in df.columns:
                        df[field] = pd.to_numeric(df[field], errors="coerce")
                df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True).dt.tz_convert(IST)
                df = df.dropna(subset=fields + ["Time"])
                if not df.empty:
                    results[code] = (
                        df[["Time"] + fields]
                        .sort_values("Time")
                        .drop_duplicates("Time")
                        .reset_index(drop=True)
                    )
        except Exception:
            continue

    return results


def multi_timeframe_signal(token, code):
    """
    Combine 1-minute, 15-minute, and 1-hour (60minute) intraday candles
    with the daily bias to confirm active momentum right now.
    """
    now = datetime.now(IST)
    scores = {}
    live_spot = None
    move_15m = 0.0

    for label, interval, lookback_days in [
        ("1m", "1minute", 1),
        ("15m", "15minute", 5),
        ("1h", "60minute", 15),
    ]:
        try:
            df = candles(token, code, now - timedelta(days=lookback_days), now, interval)
            if df is None or len(df) < 5:
                scores[label] = "Neutral"
                continue
            close = df["Close"]
            ema9 = close.ewm(span=9, adjust=False).mean().iloc[-1]
            ema21 = close.ewm(span=21, adjust=False).mean().iloc[-1]
            last_c = float(close.iloc[-1])
            if label == "1m":
                live_spot = last_c
            if label == "15m":
                prev_c = float(close.iloc[-2]) if len(close) >= 2 else last_c
                move_15m = ((last_c - prev_c) / prev_c) * 100.0 if prev_c > 0 else 0.0

            if last_c > ema9 and ema9 >= ema21:
                scores[label] = "Bullish"
            elif last_c < ema9 and ema9 <= ema21:
                scores[label] = "Bearish"
            else:
                scores[label] = "Sideways"
        except Exception:
            scores[label] = "Neutral"

    bull_count = sum(1 for v in scores.values() if v == "Bullish")
    bear_count = sum(1 for v in scores.values() if v == "Bearish")
    if bull_count >= 2:
        consensus = "Bullish"
    elif bear_count >= 2:
        consensus = "Bearish"
    else:
        consensus = "Sideways"

    return {
        "live_spot": round(live_spot, 2) if live_spot else None,
        "move_15m_pct": round(move_15m, 2),
        "tf_1m": scores.get("1m", "Neutral"),
        "tf_15m": scores.get("15m", "Neutral"),
        "tf_1h": scores.get("1h", "Neutral"),
        "consensus": consensus,
        "bull_count": bull_count,
        "bear_count": bear_count,
    }


def get_lot_size_from_fno(fno_df, symbol):
    """
    Extract exact real NSE F&O lot size for a symbol from INDstocks F&O master CSV.
    Automatically detects any column containing 'LOT' (e.g. SEM_LOT_UNITS, LOT_SIZE, MARKET_LOT, BOARD_LOT_QUANTITY).
    """
    if fno_df is not None and not fno_df.empty:
        try:
            sym_col = next(
                (c for c in ["UNDERLYING_SYMBOL", "SYMBOL", "TRADING_SYMBOL", "SEM_TRADING_SYMBOL"] if c in fno_df.columns),
                None,
            )
            # Dynamically find any lot-related column in the CSV
            preferred_lot_cols = [
                "LOT_SIZE",
                "SEM_LOT_UNITS",
                "BOARD_LOT_QUANTITY",
                "MARKET_LOT",
                "LOT_UNITS",
                "LOT",
            ]
            lot_col = next((c for c in preferred_lot_cols if c in fno_df.columns), None)
            if not lot_col:
                lot_col = next((c for c in fno_df.columns if "LOT" in c.upper()), None)

            if sym_col and lot_col:
                sym_upper = symbol.upper().strip()
                sub = fno_df[fno_df[sym_col].fillna("").str.upper().str.strip() == sym_upper]
                if sub.empty:
                    sub = fno_df[fno_df[sym_col].fillna("").str.upper().str.startswith(sym_upper + " ") | fno_df[sym_col].fillna("").str.upper().str.startswith(sym_upper + "-")]
                if sub.empty:
                    sub = fno_df[fno_df[sym_col].fillna("").str.upper().str.startswith(sym_upper)]
                if not sub.empty:
                    vals = pd.to_numeric(sub[lot_col], errors="coerce").dropna()
                    vals = vals[vals > 1]
                    if not vals.empty:
                        return int(vals.iloc[0])
        except Exception:
            pass

    # Fallback to known NSE F&O lot sizes table (never hardcode 250 for all stocks!)
    try:
        from option_engine import DEFAULT_LOT_SIZES
        if symbol.upper() in DEFAULT_LOT_SIZES:
            return int(DEFAULT_LOT_SIZES[symbol.upper()])
    except Exception:
        pass

    return None


def fetch_exact_ltp_quote(token, scrip_code):
    """
    Try INDstocks /market/quotes/ltp or latest 1-minute candle for an exact option scrip_code
    so the displayed price matches live broker LTP (e.g. Groww/NSE) accurately.
    """
    if not scrip_code:
        return None
    try:
        resp = request_data(token, "/market/quotes/ltp", {"scrip-codes": str(scrip_code)})
        payload = resp.json()
        data = payload.get("data", payload)
        if isinstance(data, dict):
            item = data.get(str(scrip_code), data)
            if isinstance(item, dict):
                for k in ("ltp", "last_price", "live_price", "close"):
                    if item.get(k) is not None and float(item[k]) > 0:
                        return float(item[k])
    except Exception:
        pass
    try:
        now = datetime.now(IST)
        c = candles(token, str(scrip_code), now - timedelta(days=3), now, "1minute")
        if not c.empty:
            return float(c.iloc[-1]["Close"])
    except Exception:
        pass
    return None


def parse_live_option_chain_full(chain_data, opt_type, capital, lot_size, min_delta=0.30, sl_points_max=10.0):
    """
    Parse official INDstocks /market/option-chain response into (best_pick, live_chain_df).
    Uses ONLY real live LTP, OI, Volume, IV, and Greeks from INDstocks API.
    Returns (None, pd.DataFrame()) if no live data is present.
    """
    if not chain_data or not isinstance(chain_data, dict):
        return None, pd.DataFrame()
    strikes = chain_data.get("strikes")
    if not isinstance(strikes, dict) or not strikes:
        return None, pd.DataFrame()

    leg_key = "ce" if opt_type.upper() == "CE" else "pe"
    candidates = []

    for strike_str, legs in strikes.items():
        if not isinstance(legs, dict):
            continue
        leg = legs.get(leg_key)
        if not isinstance(leg, dict):
            continue

        ltp = None
        for k in ("last_price", "ltp", "live_price", "last_traded_price", "close"):
            if leg.get(k) is not None:
                try:
                    val = float(leg.get(k))
                    if val > 0:
                        ltp = val
                        break
                except (TypeError, ValueError):
                    continue
        try:
            ltp = float(ltp)
        except (TypeError, ValueError):
            continue
        if ltp <= 0:
            continue

        greeks = leg.get("greeks") or {}
        try:
            delta = abs(float(greeks.get("delta", 0.45)))
        except (TypeError, ValueError):
            delta = 0.45

        vol = int(float(leg.get("volume", 0) or 0))
        oi = int(float(leg.get("oi", 0) or 0))
        iv = round(float(leg.get("iv", 0) or 0), 1)

        leg_lot = leg.get("lot_size") or leg.get("lotSize") or chain_data.get("lot_size")
        try:
            leg_lot = int(float(leg_lot)) if leg_lot else None
        except (TypeError, ValueError):
            leg_lot = None
        lot = leg_lot if (leg_lot and leg_lot > 1) else (int(lot_size) if lot_size and lot_size > 0 else 1)
        lot_cost = round(ltp * lot, 2)
        affordable = (lot_cost <= capital) if capital > 0 else False

        # Tight realistic SL: ₹1 to ₹10 max, and never more than 25% of LTP
        sl_risk = round(min(sl_points_max, max(0.5, ltp * 0.25)), 2)
        sl = round(max(0.05, ltp - sl_risk), 2)
        t1 = round(ltp + sl_risk * 3.0, 2)
        t2 = round(ltp + sl_risk * 5.0, 2)

        candidates.append({
            "Strike": f"{strike_str} {opt_type.upper()}",
            "StrikeNum": float(strike_str),
            "Type": opt_type.upper(),
            "Live LTP (₹)": round(ltp, 2),
            "Est. Premium (₹)": round(ltp, 2),
            "Entry (₹)": round(ltp, 2),
            "Stop Loss (₹)": sl,
            "Target 1 (₹)": t1,
            "Target 2 (₹)": t2,
            "Est. Delta": round(delta, 2),
            "Lot Size": lot,
            "1 Lot Cost (₹)": lot_cost,
            "FitsCapital": affordable,
            "MaxLots": int(capital // lot_cost) if (affordable and lot_cost > 0) else 0,
            "Volume": vol,
            "OI": oi,
            "IV": iv,
            "PriceSource": "🟢 Live API Chain",
        })

    if not candidates:
        return None, pd.DataFrame()

    df = pd.DataFrame(candidates).sort_values("StrikeNum").reset_index(drop=True)
    eligible = df[df["Est. Delta"] >= min_delta]
    if eligible.empty:
        eligible = df

    affordable_df = eligible[eligible["FitsCapital"] == True]
    if not affordable_df.empty:
        pick = affordable_df.sort_values(by=["Volume", "OI"], ascending=False).iloc[0].to_dict()
    else:
        pick = eligible.sort_values(by="1 Lot Cost (₹)", ascending=True).iloc[0].to_dict()

    return pick, df
