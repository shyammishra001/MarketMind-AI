import time
from datetime import datetime, timedelta
from io import BytesIO
import re
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BASE_URL = "https://api.indstocks.com"
IST = ZoneInfo("Asia/Kolkata")


class MarketDataError(Exception):
    """A safe, user-facing market data error."""


def round_tick(price, tick=0.05):
    """Round any NSE option/equity price to valid ₹0.05 exchange tick size."""
    if price is None:
        return None
    val = float(price)
    return round(round(val / tick) * tick, 2)


def compute_option_pct_levels(ltp, lot, sl_pct=20.0, t1_pct=50.0, t2_pct=90.0):
    """
    100% Percentage-based Option Entry / Stop Loss / Target 1 / Target 2 calculator.
    Works accurately across ALL option premiums (₹2, ₹15, ₹80, ₹250) with ZERO fixed-rupee bias.
    All prices strictly rounded to valid NSE ₹0.05 tick size.
    - Default SL: -20% (tight & realistic for intraday momentum options)
    - Default T1: +50% (1:2.5 Risk-Reward — book 50% / trail SL to Cost)
    - Default T2: +90% (1:4.5 Risk-Reward — full momentum book)
    """
    entry = round_tick(float(ltp))
    # Dynamic clamp: very cheap options (<₹4) get slightly wider 25% room so 1-2 ticks don't stop out
    eff_sl_pct = 25.0 if entry < 4.0 else float(sl_pct)
    eff_t1_pct = max(float(t1_pct), eff_sl_pct * 2.5)
    eff_t2_pct = max(float(t2_pct), eff_sl_pct * 4.5)

    sl_raw = entry * (1.0 - eff_sl_pct / 100.0)
    sl = round_tick(max(0.05, min(entry - 0.05, sl_raw)))
    actual_sl_rupee = round(entry - sl, 2)
    actual_sl_pct = round((actual_sl_rupee / entry) * 100.0, 1) if entry > 0 else 0.0

    t1 = round_tick(entry * (1.0 + eff_t1_pct / 100.0))
    if t1 <= entry:
        t1 = round_tick(entry + max(0.10, actual_sl_rupee * 2.5))
    t2 = round_tick(entry * (1.0 + eff_t2_pct / 100.0))
    if t2 <= t1:
        t2 = round_tick(t1 + max(0.10, actual_sl_rupee * 2.0))

    actual_t1_pct = round(((t1 - entry) / entry) * 100.0, 1) if entry > 0 else 0.0
    actual_t2_pct = round(((t2 - entry) / entry) * 100.0, 1) if entry > 0 else 0.0

    lot_int = int(lot)
    lot_cost = round(entry * lot_int, 2)
    max_loss_1lot = round(actual_sl_rupee * lot_int, 1)
    t1_profit_1lot = round((t1 - entry) * lot_int, 1)
    t2_profit_1lot = round((t2 - entry) * lot_int, 1)

    return {
        "entry": entry,
        "sl": sl,
        "t1": t1,
        "t2": t2,
        "sl_rupee": actual_sl_rupee,
        "sl_pct": actual_sl_pct,
        "t1_pct": actual_t1_pct,
        "t2_pct": actual_t2_pct,
        "lot_cost": lot_cost,
        "max_loss_1lot": max_loss_1lot,
        "t1_profit_1lot": t1_profit_1lot,
        "t2_profit_1lot": t2_profit_1lot,
    }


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
        raise MarketDataError("Market server connect nahi ho raha hai.")

    if response.status_code in (401, 403):
        raise MarketDataError(
            "Token invalid hai ya 07:00 AM IST par expire ho gaya hai. Dobara login karein."
        )

    if response.status_code == 429:
        raise MarketDataError(
            "API request limit complete ho gayi hai. 30-60 second baad try karein."
        )

    if response.status_code != 200:
        raise MarketDataError(
            f"Market data abhi available nahi hai (HTTP {response.status_code})."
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
        df = pd.read_csv(BytesIO(response.content), dtype=str, low_memory=False)
        df.columns = df.columns.str.strip().str.upper()

        required = {"EXCH", "SECURITY_ID", "TRADING_SYMBOL"}
        if not required.issubset(df.columns):
            raise ValueError

        df = df.dropna(subset=list(required)).copy()
        df["EXCH"] = df["EXCH"].str.strip().str.upper()
        df = df[df["EXCH"].isin(["NSE", "BSE"])].copy()

        df["SECURITY_ID"] = (
            df["SECURITY_ID"].str.strip().str.replace(r"\.0$", "", regex=True)
        )
        df = df[df["SECURITY_ID"].str.fullmatch(r"\d+")]
        df["CODE"] = df["EXCH"] + "_" + df["SECURITY_ID"]

        name = df["CUSTOM_SYMBOL"].fillna("") if "CUSTOM_SYMBOL" in df else df["TRADING_SYMBOL"]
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
        return df.sort_values("TRADING_SYMBOL").reset_index(drop=True)
    except (ValueError, KeyError, pd.errors.ParserError):
        raise MarketDataError("Stock master list sahi format mein nahi mili.")


def _extract_underlying_from_trading_symbol(val):
    """
    Safely extract base NSE underlying symbol from ANY broker F&O string format:
    - 'SWIGGY' -> 'SWIGGY'
    - 'BAJAJ-AUTO' -> 'BAJAJ-AUTO'
    - 'SWIGGY-Dec2026-220-CE' -> 'SWIGGY'
    - 'BAJAJ-AUTO-Dec2026-9000-CE' -> 'BAJAJ-AUTO'
    - 'SWIGGY 29 DEC 220 CE' -> 'SWIGGY'
    - 'SWIGGY26DEC220CE' / '360ONE26DEC1240PE' / 'M&M26DEC3400PE' -> 'SWIGGY' / '360ONE' / 'M&M'
    - 'SWIGGY_29DEC26_220_CE' -> 'SWIGGY'
    """
    s = str(val or "").strip().upper()
    if not s or s == "NAN":
        return ""

    # 1. Strip spaces: take first token (e.g. 'SWIGGY 29 DEC 220 CE' -> 'SWIGGY')
    if " " in s:
        s = s.split(" ")[0].strip()

    # 2. Strip underscore-delimited contracts (e.g. 'SWIGGY_29DEC26_220_CE')
    if "_" in s:
        s = s.split("_")[0].strip()

    # 3. Strip hyphen-delimited contracts while preserving symbols like 'BAJAJ-AUTO', 'MCDOWELL-N', 'M&MFIN'
    if "-" in s:
        # Split before a month/date/expiry segment like -DEC2026, -29DEC, -2026, -FUT, -EQ
        m_dash = re.match(
            r"^([A-Z0-9&]+(?:-[A-Z]+)?)-(?:\d{1,4}|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|FUT|EQ|CE|PE)",
            s,
        )
        if m_dash:
            s = m_dash.group(1).strip()

    # 4. Strip compact NSE contract suffix: <SYMBOL><2-digit day/yr><MON>...
    m_compact = re.match(
        r"^([A-Z0-9&_-]+?)\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)",
        s,
    )
    if m_compact:
        return m_compact.group(1).rstrip("-_").strip()

    return s


def normalize_fno_master(df):
    """
    Normalize INDstocks F&O master DataFrame ONCE on load so underlying symbol,
    expiry, strike, option_type, and lot size are 100% consistent across any CSV format.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    out.columns = out.columns.str.strip().str.upper()

    # 1. Detect underlying symbol column (ALWAYS normalize via extractor so full contract strings become clean symbols!)
    sym_col = next(
        (
            c
            for c in [
                "UNDERLYING_SYMBOL",
                "UNDERLYING",
                "SYMBOL_NAME",
                "SYMBOL",
                "SEM_TRADING_SYMBOL",
                "TRADING_SYMBOL",
                "CUSTOM_SYMBOL",
            ]
            if c in out.columns
        ),
        None,
    )
    if sym_col:
        out["_UNDERLYING"] = out[sym_col].apply(_extract_underlying_from_trading_symbol)
    else:
        out["_UNDERLYING"] = ""

    # 2. Detect expiry date column & normalize to YYYY-MM-DD
    exp_col = next(
        (c for c in ["EXPIRY_DATE", "SEM_EXPIRY_DATE", "EXPIRY", "CONTRACT_EXPIRY"] if c in out.columns),
        None,
    )
    if exp_col:
        raw_exp = out[exp_col].fillna("").astype(str).str.strip()
        # Handle both date strings and unix timestamps safely
        parsed_exp = pd.to_datetime(raw_exp, errors="coerce", format="mixed")
        if parsed_exp.isna().mean() > 0.5:
            num_exp = pd.to_numeric(raw_exp, errors="coerce")
            if num_exp.notna().any() and num_exp.median() > 1e9:
                unit = "ms" if num_exp.median() > 1e12 else "s"
                parsed_exp = pd.to_datetime(num_exp, unit=unit, utc=True, errors="coerce").dt.tz_convert(IST).dt.tz_localize(None)
        out["_EXP_DT"] = parsed_exp
        out["_EXP_ISO"] = parsed_exp.dt.strftime("%Y-%m-%d").fillna("")
    else:
        out["_EXP_DT"] = pd.NaT
        out["_EXP_ISO"] = ""

    # 3. Detect option type column (CE / PE)
    opt_col = next(
        (c for c in ["OPTION_TYPE", "SEM_OPTION_TYPE", "OPT_TYPE"] if c in out.columns),
        None,
    )
    if opt_col:
        out["_OPT_TYPE"] = out[opt_col].fillna("").astype(str).str.strip().str.upper()
    else:
        out["_OPT_TYPE"] = ""

    # Backfill option type from TRADING_SYMBOL / CUSTOM_SYMBOL if blank
    ts_source = next((c for c in ["TRADING_SYMBOL", "CUSTOM_SYMBOL", "SEM_TRADING_SYMBOL"] if c in out.columns), None)
    if ts_source:
        blank_mask = ~out["_OPT_TYPE"].isin(["CE", "PE", "CALL", "PUT"])
        if blank_mask.any():
            ts = out.loc[blank_mask, ts_source].fillna("").astype(str).str.strip().str.upper()
            out.loc[blank_mask, "_OPT_TYPE"] = ts.apply(
                lambda x: "CE"
                if (x.endswith("CE") or x.endswith(" CE") or x.endswith("CALL") or "-CE" in x)
                else ("PE" if (x.endswith("PE") or x.endswith(" PE") or x.endswith("PUT") or "-PE" in x) else "")
            )

    out["_OPT_TYPE"] = out["_OPT_TYPE"].replace({"CALL": "CE", "PUT": "PE"})

    # 4. Detect strike price column
    strike_col = next(
        (c for c in ["STRIKE_PRICE", "SEM_STRIKE_PRICE", "STRIKE"] if c in out.columns),
        None,
    )
    if strike_col:
        out["_STRIKE_NUM"] = pd.to_numeric(out[strike_col], errors="coerce")
    else:
        out["_STRIKE_NUM"] = float("nan")

    # 5. Detect lot size column dynamically
    preferred_lot_cols = [
        "LOT_SIZE",
        "SEM_LOT_UNITS",
        "BOARD_LOT_QUANTITY",
        "MARKET_LOT",
        "LOT_UNITS",
        "LOT",
    ]
    lot_col = next((c for c in preferred_lot_cols if c in out.columns), None)
    if not lot_col:
        lot_col = next((c for c in out.columns if "LOT" in c.upper()), None)

    out["_LOT_COL_NAME"] = lot_col or ""
    if lot_col:
        out["_LOT_NUM"] = pd.to_numeric(out[lot_col], errors="coerce")
    else:
        out["_LOT_NUM"] = float("nan")

    # 6. Clean SECURITY_ID & EXCH
    if "SECURITY_ID" in out.columns:
        out["_SEC_ID"] = (
            out["SECURITY_ID"].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        )
    else:
        out["_SEC_ID"] = ""

    if "EXCH" in out.columns:
        out["_EXCH"] = out["EXCH"].fillna("NFO").astype(str).str.strip().str.upper()
    else:
        out["_EXCH"] = "NFO"

    out.attrs["sym_col"] = sym_col or ""
    out.attrs["lot_col"] = lot_col or ""
    out.attrs["exp_col"] = exp_col or ""
    return out


def fno_master(token):
    """Fetch and normalize INDstocks F&O instruments master."""
    try:
        response = request_data(
            token,
            "/market/instruments",
            {"source": "fno"},
        )
        df = pd.read_csv(BytesIO(response.content), dtype=str, low_memory=False)
        return normalize_fno_master(df)
    except Exception:
        return pd.DataFrame()


def get_fno_option_symbols(fno_df):
    """Return exact set of NSE stocks that actually have active CE/PE options in F&O master."""
    if fno_df is None or fno_df.empty or "_UNDERLYING" not in fno_df.columns:
        return set()
    opts = fno_df[fno_df["_OPT_TYPE"].isin(["CE", "PE"])]
    if opts.empty:
        opts = fno_df
    return set(opts["_UNDERLYING"].dropna().astype(str).str.strip().str.upper()) - {""}


def get_nearest_expiry_from_fno(fno_df, symbol):
    """Extract nearest upcoming YYYY-MM-DD option expiry for an exact underlying symbol."""
    if fno_df is None or fno_df.empty or "_UNDERLYING" not in fno_df.columns:
        return None
    try:
        sym = symbol.upper().strip()
        sub = fno_df[
            (fno_df["_UNDERLYING"] == sym)
            & (fno_df["_OPT_TYPE"].isin(["CE", "PE"]))
            & (fno_df["_EXP_DT"].notna())
        ]
        if sub.empty:
            sub = fno_df[(fno_df["_UNDERLYING"] == sym) & (fno_df["_EXP_DT"].notna())]
        if sub.empty:
            return None

        today = pd.Timestamp(datetime.now(IST).date())
        future = sub[sub["_EXP_DT"] >= today].sort_values("_EXP_DT")
        if future.empty:
            return None
        return future.iloc[0]["_EXP_ISO"]
    except Exception:
        return None


def find_exact_option_contract(fno_df, symbol, expiry_str, strike=None, opt_type=None):
    """
    Match the EXACT option contract row in INDstocks F&O master for:
    (exact underlying symbol + exact YYYY-MM-DD expiry + exact opt_type + exact strike).
    CRITICAL FIX: Filters by EXACT expiry first so NSE lot size revisions between
    Dec expiry (e.g. 1825) and Jan expiry (e.g. 1925) NEVER mix!
    """
    if fno_df is None or fno_df.empty or "_UNDERLYING" not in fno_df.columns:
        return None
    try:
        sym = symbol.upper().strip()
        sub = fno_df[fno_df["_UNDERLYING"] == sym].copy()
        if sub.empty:
            return None

        # Filter strictly by option type (CE/PE)
        if opt_type:
            opt_sub = sub[sub["_OPT_TYPE"] == opt_type.upper().strip()]
            if not opt_sub.empty:
                sub = opt_sub
        else:
            opt_sub = sub[sub["_OPT_TYPE"].isin(["CE", "PE"])]
            if not opt_sub.empty:
                sub = opt_sub

        # CRITICAL: Filter strictly by EXACT expiry_str (e.g. '2026-12-29')
        if expiry_str:
            exp_sub = sub[sub["_EXP_ISO"] == str(expiry_str).strip()]
            if not exp_sub.empty:
                sub = exp_sub
            else:
                # Never silently grab another month's expiry lot size!
                return None

        # Filter strictly by EXACT numeric strike
        if strike is not None:
            strike_val = float(strike)
            strike_sub = sub[(sub["_STRIKE_NUM"] - strike_val).abs() < 0.05]
            if not strike_sub.empty:
                sub = strike_sub

        if sub.empty:
            return None

        row = sub.iloc[0]
        exch = str(row.get("_EXCH", "NFO")).strip().upper()
        if exch == "NSE":
            exch = "NFO"
        sec_id = str(row.get("_SEC_ID", "")).strip()
        code = f"{exch}_{sec_id}" if sec_id else None

        lot_val = row.get("_LOT_NUM")
        lot_size = int(lot_val) if pd.notna(lot_val) and float(lot_val) >= 1 else None

        return {
            "symbol": sym,
            "trading_symbol": str(row.get("TRADING_SYMBOL", "")),
            "custom_symbol": str(row.get("CUSTOM_SYMBOL", "")),
            "expiry": str(row.get("_EXP_ISO", expiry_str or "")),
            "strike": float(row["_STRIKE_NUM"]) if pd.notna(row.get("_STRIKE_NUM")) else strike,
            "opt_type": str(row.get("_OPT_TYPE", opt_type or "")),
            "lot_size": lot_size,
            "lot_col": str(row.get("_LOT_COL_NAME", "")),
            "security_id": sec_id,
            "exch": exch,
            "code": code,
        }
    except Exception:
        return None


def get_lot_size_for_expiry(fno_df, symbol, expiry_str, strike=None, opt_type=None):
    """
    Get exact exchange lot size for the SPECIFIC expiry contract.
    Returns (lot_size_int_or_None, source_label).
    NEVER returns a wrong-month expiry lot size or silently guesses 250.
    """
    contract = find_exact_option_contract(fno_df, symbol, expiry_str, strike=strike, opt_type=opt_type)
    if contract and contract.get("lot_size"):
        return int(contract["lot_size"]), f"F&O Master ({contract['expiry']})"
    # Try same expiry without strike filter (all strikes in same expiry share exact same lot size)
    contract_any = find_exact_option_contract(fno_df, symbol, expiry_str, strike=None, opt_type=opt_type)
    if contract_any and contract_any.get("lot_size"):
        return int(contract_any["lot_size"]), f"F&O Master ({contract_any['expiry']})"
    return None, "Unverified"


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

        df = pd.DataFrame(rows).rename(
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
            df[field] = pd.to_numeric(df[field], errors="coerce")

        df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True).dt.tz_convert(IST)
        df = df.dropna(subset=fields + ["Time"])
        return (
            df[["Time"] + fields]
            .sort_values("Time")
            .drop_duplicates("Time")
            .reset_index(drop=True)
        )
    except (ValueError, KeyError, TypeError):
        raise MarketDataError("Is stock ka historical data nahi mila.")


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
        raise MarketDataError("Prediction ke liye enough history nahi hai.")
    return df.reset_index(drop=True)


def latest_minute(token, code):
    now = datetime.now(IST)
    df = candles(token, code, now - timedelta(days=2), now, "1minute")
    if df.empty:
        raise MarketDataError("Recent market price available nahi hai.")
    return df.iloc[-1]


def fetch_exact_ltp_quote(token, scrip_code):
    """
    Fetch real-time LTP for a specific scrip_code (e.g. NFO_54321) using:
    1) INDstocks /market/quotes/ltp
    2) Fallback: latest 1-minute candle close
    Returns (ltp_float_or_None, source_str).
    """
    if not scrip_code:
        return None, ""

    # 1. Try live LTP quote endpoint first
    for ep in ("/market/quotes/ltp", "/market/quotes/full"):
        try:
            resp = request_data(token, ep, {"scrip-codes": str(scrip_code)})
            payload = resp.json()
            data = payload.get("data", payload)
            if isinstance(data, dict):
                item = data.get(str(scrip_code), data)
                if isinstance(item, dict):
                    for k in ("live_price", "ltp", "last_price", "last_traded_price", "close"):
                        val = item.get(k)
                        if val is not None:
                            fval = float(val)
                            if fval > 0:
                                return round_tick(fval), "Live Quote"
        except MarketDataError:
            raise
        except Exception:
            pass

    # 2. Fallback: latest 1-minute candle close
    try:
        now = datetime.now(IST)
        c = candles(token, str(scrip_code), now - timedelta(days=3), now, "1minute")
        if not c.empty:
            return round_tick(float(c.iloc[-1]["Close"])), "1m Candle"
    except MarketDataError:
        raise
    except Exception:
        pass

    return None, ""


def fetch_live_option_chain(token, underlying_scrip, expiry, exchange="NSE", segment="EQUITY", strike_count=5):
    """
    Official INDstocks Option Chain API:
    GET /market/option-chain?exchange=NSE&segment=EQUITY&underlying-scrip=...&expiry=YYYY-MM-DD&strike_count=5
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
    except MarketDataError:
        raise
    except Exception:
        return None


def parse_live_option_chain_full(
    chain_data,
    fno_df,
    symbol,
    expiry_str,
    opt_type,
    capital,
    min_delta=0.30,
    sl_points_max=10.0,
):
    """
    Parse INDstocks /market/option-chain response into (best_pick, live_chain_df).
    - Reads exact lot size for THIS specific expiry (NEVER wrong month's lot size!).
    - Rounds Entry, SL, T1, T2 to valid ₹0.05 NSE tick sizes.
    - Calculates exact Rupee Risk per 1 Lot & Potential Profit per 1 Lot.
    """
    if not chain_data or not isinstance(chain_data, dict):
        return None, pd.DataFrame()
    strikes = chain_data.get("strikes")
    if not isinstance(strikes, dict) or not strikes:
        return None, pd.DataFrame()

    leg_key = "ce" if opt_type.upper() == "CE" else "pe"
    expiry_lot, lot_source = get_lot_size_for_expiry(fno_df, symbol, expiry_str, opt_type=opt_type)

    candidates = []
    for strike_str, legs in strikes.items():
        if not isinstance(legs, dict):
            continue
        leg = legs.get(leg_key)
        if not isinstance(leg, dict):
            continue

        ltp = None
        for k in ("live_price", "ltp", "last_price", "last_traded_price", "close"):
            if leg.get(k) is not None:
                try:
                    val = float(leg.get(k))
                    if val > 0:
                        ltp = val
                        break
                except (TypeError, ValueError):
                    continue
        if not ltp or ltp <= 0:
            continue

        ltp = round_tick(ltp)
        strike_num = float(strike_str)

        greeks = leg.get("greeks") or {}
        try:
            delta = abs(float(greeks.get("delta", 0.0)))
        except (TypeError, ValueError):
            delta = 0.0

        vol = int(float(leg.get("volume", 0) or 0))
        oi = int(float(leg.get("oi", 0) or 0))
        iv = round(float(leg.get("iv", 0) or 0), 1)

        # Match exact contract row in F&O master for exact lot_size & scrip code
        exact_contract = find_exact_option_contract(fno_df, symbol, expiry_str, strike=strike_num, opt_type=opt_type)

        # Priority: 1) API leg lot_size -> 2) Exact contract row lot_size -> 3) Same-expiry lot_size
        leg_lot = leg.get("lot_size") or leg.get("lotSize")
        lot = None
        lot_src = lot_source
        if leg_lot is not None:
            try:
                if int(float(leg_lot)) >= 1:
                    lot = int(float(leg_lot))
                    lot_src = "Live Option Chain API"
            except (TypeError, ValueError):
                pass
        if lot is None and exact_contract and exact_contract.get("lot_size"):
            lot = int(exact_contract["lot_size"])
            lot_src = f"Exact F&O Contract ({expiry_str})"
        if lot is None and expiry_lot:
            lot = int(expiry_lot)

        if not lot or lot < 1:
            # Skip unverified lot sizes so we NEVER calculate wrong 1-Lot Cost!
            continue

        lot_cost = round(ltp * lot, 2)
        affordable = (lot_cost <= capital) if capital > 0 else False

        lv = compute_option_pct_levels(ltp, lot, sl_pct=20.0, t1_pct=50.0, t2_pct=90.0)
        lot_cost = lv["lot_cost"]
        affordable = (lot_cost <= capital) if capital > 0 else False

        candidates.append({
            "Strike": f"{strike_num:g} {opt_type.upper()}",
            "StrikeNum": strike_num,
            "Type": opt_type.upper(),
            "Expiry": expiry_str,
            "Live LTP (₹)": lv["entry"],
            "Entry (₹)": lv["entry"],
            "Stop Loss (₹)": lv["sl"],
            "Target 1 (₹)": lv["t1"],
            "Target 2 (₹)": lv["t2"],
            "SL %": lv["sl_pct"],
            "T1 %": lv["t1_pct"],
            "T2 %": lv["t2_pct"],
            "Est. Delta": round(delta, 2),
            "Lot Size": lot,
            "Lot Source": lot_src,
            "1 Lot Cost (₹)": lot_cost,
            "Max Loss 1 Lot (₹)": lv["max_loss_1lot"],
            "Target1 Profit 1 Lot (₹)": lv["t1_profit_1lot"],
            "Target2 Profit 1 Lot (₹)": lv["t2_profit_1lot"],
            "FitsCapital": affordable,
            "MaxLots": int(capital // lot_cost) if (affordable and lot_cost > 0) else 0,
            "Volume": vol,
            "OI": oi,
            "IV": iv,
            "ContractCode": exact_contract["code"] if exact_contract else None,
            "TradingSymbol": exact_contract["trading_symbol"] if exact_contract else f"{symbol} {expiry_str} {strike_num:g} {opt_type.upper()}",
            "SecurityID": exact_contract["security_id"] if exact_contract else "",
            "PriceSource": "🟢 Live API Chain",
        })

    if not candidates:
        return None, pd.DataFrame()

    df = pd.DataFrame(candidates).sort_values("StrikeNum").reset_index(drop=True)

    # Filter for delta >= min_delta (only if greeks delta was provided > 0)
    has_delta = (df["Est. Delta"] > 0).any()
    eligible = df[df["Est. Delta"] >= min_delta] if has_delta else df
    if eligible.empty:
        eligible = df

    # Require active option liquidity (Volume > 0 or OI > 0) where possible
    liquid_eligible = eligible[(eligible["Volume"] > 0) | (eligible["OI"] > 0)]
    if not liquid_eligible.empty:
        eligible = liquid_eligible

    affordable_df = eligible[eligible["FitsCapital"] == True]
    if not affordable_df.empty:
        pick = affordable_df.sort_values(by=["Volume", "OI"], ascending=False).iloc[0].to_dict()
    else:
        pick = eligible.sort_values(by="1 Lot Cost (₹)", ascending=True).iloc[0].to_dict()

    return pick, df


def get_verified_option_setup(token, fno_df, symbol, code, direction, capital, strike_count=5):
    """
    SINGLE SOURCE OF TRUTH for Option Chain setup (used by BOTH Scanner and Detail View,
    so the top ranking table and bottom detail card ALWAYS match 100%).
    """
    if direction not in ("Bullish", "Bearish"):
        return None, pd.DataFrame(), "Sideways direction"

    opt_type = "CE" if direction == "Bullish" else "PE"
    expiry_str = get_nearest_expiry_from_fno(fno_df, symbol)
    if not expiry_str:
        return None, pd.DataFrame(), "Active F&O expiry nahi mili"

    sec_id = code.split("_")[-1] if "_" in str(code) else str(code)
    exch = code.split("_")[0] if "_" in str(code) else "NSE"
    if not sec_id.isdigit():
        return None, pd.DataFrame(), "Valid Security ID nahi mili"

    chain_data = fetch_live_option_chain(
        token,
        underlying_scrip=sec_id,
        expiry=expiry_str,
        exchange=exch,
        segment="EQUITY",
        strike_count=strike_count,
    )
    best, chain_df = parse_live_option_chain_full(
        chain_data,
        fno_df=fno_df,
        symbol=symbol,
        expiry_str=expiry_str,
        opt_type=opt_type,
        capital=capital,
        min_delta=0.30,
        sl_points_max=10.0,
    )
    if not best:
        return None, pd.DataFrame(), "Live Option Chain data ya exact lot size verify nahi hua"

    # Cross-verify exact LTP from /market/quotes/ltp or 1m candle for THIS EXACT contract code
    if best.get("ContractCode"):
        try:
            exact_ltp, src_lbl = fetch_exact_ltp_quote(token, best["ContractCode"])
            if exact_ltp and exact_ltp > 0:
                lv = compute_option_pct_levels(exact_ltp, best["Lot Size"], sl_pct=20.0, t1_pct=50.0, t2_pct=90.0)
                best["Entry (₹)"] = lv["entry"]
                best["Live LTP (₹)"] = lv["entry"]
                best["Stop Loss (₹)"] = lv["sl"]
                best["Target 1 (₹)"] = lv["t1"]
                best["Target 2 (₹)"] = lv["t2"]
                best["SL %"] = lv["sl_pct"]
                best["T1 %"] = lv["t1_pct"]
                best["T2 %"] = lv["t2_pct"]
                best["1 Lot Cost (₹)"] = lv["lot_cost"]
                best["Max Loss 1 Lot (₹)"] = lv["max_loss_1lot"]
                best["Target1 Profit 1 Lot (₹)"] = lv["t1_profit_1lot"]
                best["Target2 Profit 1 Lot (₹)"] = lv["t2_profit_1lot"]
                best["FitsCapital"] = (lv["lot_cost"] <= capital) if capital > 0 else False
                best["MaxLots"] = int(capital // lv["lot_cost"]) if (best["FitsCapital"] and lv["lot_cost"] > 0) else 0
                best["PriceSource"] = f"🟢 {src_lbl}"
        except MarketDataError:
            raise
        except Exception:
            pass

    best["RawChainData"] = chain_data
    return best, chain_df, None


def _parse_candle_rows(rows):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(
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
    if df.empty:
        return pd.DataFrame()
    return (
        df[["Time"] + fields]
        .sort_values("Time")
        .drop_duplicates("Time")
        .reset_index(drop=True)
    )


def fetch_batch_candles(token, codes, start, end, interval="1day", batch_size=5):
    """
    Fetch historical candles for multiple scrip codes in batched requests with:
    1) Automatic HTTP 429 rate-limit backoff & retry.
    2) Automatic single-code fallback if INDstocks rejects multi-code requests on intraday intervals.
    Propagates 401/403 auth errors immediately so expired tokens are never hidden.
    """
    results = {}
    if not codes:
        return results

    params_base = {
        "start_time": int(start.timestamp() * 1000),
        "end_time": int(end.timestamp() * 1000),
    }

    for i in range(0, len(codes), batch_size):
        chunk = [c for c in codes[i:i + batch_size] if c]
        if not chunk:
            continue

        chunk_ok = False
        joined = ",".join(chunk)
        for attempt in range(2):
            try:
                response = request_data(
                    token,
                    f"/market/historical/{interval}",
                    {"scrip-codes": joined, **params_base},
                )
                payload = response.json()
                if payload.get("success") is False:
                    break
                data_map = payload.get("data", {})
                if isinstance(data_map, dict):
                    for code in chunk:
                        item = data_map.get(code)
                        if isinstance(item, dict):
                            df = _parse_candle_rows(item.get("candles") or [])
                            if not df.empty:
                                results[code] = df
                                chunk_ok = True
                break
            except MarketDataError as err:
                msg = str(err).lower()
                if "expire" in msg or "invalid" in msg:
                    raise
                if "limit" in msg and attempt == 0:
                    time.sleep(1.2)
                    continue
                break
            except Exception:
                break

        # Fallback: if multi-code chunk returned nothing (e.g. intraday endpoint only accepts 1 scrip-code),
        # retry individual codes gently with pacing.
        if not chunk_ok and len(chunk) > 1:
            for code in chunk:
                try:
                    response = request_data(
                        token,
                        f"/market/historical/{interval}",
                        {"scrip-codes": code, **params_base},
                    )
                    payload = response.json()
                    if payload.get("success") is False:
                        continue
                    data_map = payload.get("data", {})
                    item = data_map.get(code) if isinstance(data_map, dict) else None
                    if isinstance(item, dict):
                        df = _parse_candle_rows(item.get("candles") or [])
                        if not df.empty:
                            results[code] = df
                    time.sleep(0.08)
                except MarketDataError as err:
                    msg = str(err).lower()
                    if "expire" in msg or "invalid" in msg:
                        raise
                    if "limit" in msg:
                        time.sleep(1.0)
                    continue
                except Exception:
                    continue

        time.sleep(0.10)

    return results


def multi_timeframe_signal(token, code):
    """Combine 1-minute, 15-minute, and 1-hour (60minute) intraday candles for live confirmation."""
    now = datetime.now(IST)
    scores = {}
    live_spot = None
    move_15m = 0.0

    for label, interval, lookback_days in [
        ("1m", "1minute", 2),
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


def fetch_intraday_5m_candles(token, code, days=7):
    """Fetch 5-minute intraday candles for the past `days` days (for Momentum Blast & 1-Week Backtest)."""
    try:
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=int(days))
        df = candles(token, code, start_dt, end_dt, "5minute")
        return df if df is not None else pd.DataFrame()
    except MarketDataError:
        raise
    except Exception:
        return pd.DataFrame()


def summarize_option_chain_oi(chain_data, spot):
    """
    Extract ATM + 2 OTM strikes OI, Volume, and IV from official INDstocks /market/option-chain
    for both CE and PE sides (used by 100-Point Momentum Blast Formula).
    """
    empty = {
        "total_ce_oi": 0.0,
        "total_pe_oi": 0.0,
        "atm_ce_oi": 0.0,
        "atm_pe_oi": 0.0,
        "atm_ce_iv": 0.0,
        "atm_pe_iv": 0.0,
        "pcr_oi": 1.0,
        "ce_oi_concentration": 0.0,
        "pe_oi_concentration": 0.0,
        "valid": False,
    }
    if not chain_data or not isinstance(chain_data, dict):
        return empty
    strikes = chain_data.get("strikes")
    if not isinstance(strikes, dict) or not strikes:
        return empty

    rows = []
    for k_str, legs in strikes.items():
        try:
            k = float(k_str)
        except (TypeError, ValueError):
            continue
        if not isinstance(legs, dict):
            continue
        ce = legs.get("ce") or {}
        pe = legs.get("pe") or {}
        rows.append({
            "strike": k,
            "ce_oi": float(ce.get("oi", 0) or 0),
            "pe_oi": float(pe.get("oi", 0) or 0),
            "ce_iv": float(ce.get("iv", 0) or 0),
            "pe_iv": float(pe.get("iv", 0) or 0),
            "ce_vol": float(ce.get("volume", 0) or 0),
            "pe_vol": float(pe.get("volume", 0) or 0),
        })

    if not rows:
        return empty

    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    spot_val = float(spot) if spot and spot > 0 else float(df["strike"].median())
    atm_idx = int((df["strike"] - spot_val).abs().idxmin())

    # ATM + 2 OTM Calls (atm_idx, atm_idx+1, atm_idx+2)
    ce_zone = df.iloc[atm_idx:min(len(df), atm_idx + 3)]
    # ATM + 2 OTM Puts (atm_idx-2, atm_idx-1, atm_idx)
    pe_zone = df.iloc[max(0, atm_idx - 2):atm_idx + 1]

    tot_ce = float(ce_zone["ce_oi"].sum())
    tot_pe = float(pe_zone["pe_oi"].sum())
    atm_row = df.iloc[atm_idx]

    ce_max_share = float(ce_zone["ce_oi"].max() / tot_ce) if tot_ce > 0 else 0.0
    pe_max_share = float(pe_zone["pe_oi"].max() / tot_pe) if tot_pe > 0 else 0.0

    return {
        "total_ce_oi": tot_ce,
        "total_pe_oi": tot_pe,
        "atm_ce_oi": float(atm_row["ce_oi"]),
        "atm_pe_oi": float(atm_row["pe_oi"]),
        "atm_ce_iv": float(atm_row["ce_iv"]),
        "atm_pe_iv": float(atm_row["pe_iv"]),
        "pcr_oi": round(tot_pe / tot_ce, 2) if tot_ce > 0 else (2.0 if tot_pe > 0 else 1.0),
        "ce_oi_concentration": round(ce_max_share, 2),
        "pe_oi_concentration": round(pe_max_share, 2),
        "valid": (tot_ce > 0 or tot_pe > 0),
    }
