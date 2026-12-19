from datetime import datetime, timedelta
from io import BytesIO
import re
import time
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
    Works accurately across ALL option premiums with valid NSE ₹0.05 tick rounding.
    """
    entry = round_tick(float(ltp))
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
            "API request limit complete ho gayi hai. 30 second baad try karein."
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
    """Official GET /market/instruments?source=equity"""
    response = request_data(token, "/market/instruments", {"source": "equity"})
    try:
        df = pd.read_csv(BytesIO(response.content), dtype=str, low_memory=False)
        df.columns = df.columns.str.strip().str.upper()

        required = {"EXCH", "SECURITY_ID", "TRADING_SYMBOL"}
        if not required.issubset(df.columns):
            raise ValueError

        df = df.dropna(subset=list(required)).copy()
        df["EXCH"] = df["EXCH"].str.strip().str.upper()
        df = df[df["EXCH"].isin(["NSE", "BSE"])].copy()

        df["SECURITY_ID"] = df["SECURITY_ID"].str.strip().str.replace(r"\.0$", "", regex=True)
        df = df[df["SECURITY_ID"].str.fullmatch(r"\d+")]
        df["CODE"] = df["EXCH"] + "_" + df["SECURITY_ID"]

        name = df["CUSTOM_SYMBOL"].fillna("") if "CUSTOM_SYMBOL" in df else df["TRADING_SYMBOL"]
        df["LABEL"] = (
            df["TRADING_SYMBOL"] + " | " + name + " | " + df["EXCH"] + " | " + df["SECURITY_ID"]
        )
        df = df.drop_duplicates("CODE")
        if df.empty:
            raise ValueError
        return df.sort_values("TRADING_SYMBOL").reset_index(drop=True)
    except (ValueError, KeyError, pd.errors.ParserError):
        raise MarketDataError("Stock master list sahi format mein nahi mili.")


def _clean_symbol_token(val):
    s = str(val or "").strip().upper()
    if not s or s == "NAN":
        return ""
    if " " in s:
        s = s.split(" ")[0].strip()
    if "_" in s:
        s = s.split("_")[0].strip()
    if "-" in s:
        m_dash = re.match(
            r"^([A-Z0-9&]+(?:-[A-Z]+)?)-(?:\d{1,4}|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|FUT|EQ|CE|PE)",
            s,
        )
        if m_dash:
            s = m_dash.group(1).strip()
    m_compact = re.match(
        r"^([A-Z0-9&_-]+?)\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)",
        s,
    )
    if m_compact:
        return m_compact.group(1).rstrip("-_").strip()
    return s


def normalize_fno_master(df):
    """
    Normalize INDstocks official /market/instruments?source=fno CSV.
    Official documented columns:
      EXCH, SEGMENT, SECURITY_ID, INSTRUMENT_NAME, TRADING_SYMBOL, LOT_UNITS,
      CUSTOM_SYMBOL, EXPIRY_DATE, STRIKE_PRICE, OPTION_TYPE, TICK_SIZE, SYMBOL_NAME
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    out.columns = out.columns.str.strip().str.upper()

    # 1. Official base symbol column is SYMBOL_NAME (fallback to UNDERLYING_SYMBOL / TRADING_SYMBOL)
    sym_col = next(
        (c for c in ["SYMBOL_NAME", "UNDERLYING_SYMBOL", "UNDERLYING", "SYMBOL", "TRADING_SYMBOL"] if c in out.columns),
        None,
    )
    if sym_col:
        out["_UNDERLYING"] = out[sym_col].apply(_clean_symbol_token)
    else:
        out["_UNDERLYING"] = ""

    # 2. Option type (CE / PE)
    opt_col = next((c for c in ["OPTION_TYPE", "SEM_OPTION_TYPE", "OPT_TYPE"] if c in out.columns), None)
    if opt_col:
        out["_OPT_TYPE"] = out[opt_col].fillna("").astype(str).str.strip().str.upper().replace({"CALL": "CE", "PUT": "PE"})
    else:
        out["_OPT_TYPE"] = ""

    # 3. Strike price (official CSV has STRIKE_PRICE with 5 decimals)
    strike_col = next((c for c in ["STRIKE_PRICE", "SEM_STRIKE_PRICE", "STRIKE"] if c in out.columns), None)
    out["_STRIKE_NUM"] = pd.to_numeric(out[strike_col], errors="coerce") if strike_col else float("nan")

    # 4. Official lot size column is LOT_UNITS! (fallbacks for any future rename)
    lot_col = next(
        (c for c in ["LOT_UNITS", "LOT_SIZE", "SEM_LOT_UNITS", "BOARD_LOT_QUANTITY", "MARKET_LOT"] if c in out.columns),
        None,
    )
    if not lot_col:
        lot_col = next((c for c in out.columns if "LOT" in c.upper()), None)
    out["_LOT_NUM"] = pd.to_numeric(out[lot_col], errors="coerce") if lot_col else float("nan")

    # 5. Clean TRADING_SYMBOL, SECURITY_ID, EXCH
    out["_TS"] = out["TRADING_SYMBOL"].fillna("").astype(str).str.strip().str.upper() if "TRADING_SYMBOL" in out.columns else ""
    out["_SEC_ID"] = (
        out["SECURITY_ID"].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
        if "SECURITY_ID" in out.columns
        else ""
    )
    out["_EXCH"] = out["EXCH"].fillna("NSE").astype(str).str.strip().str.upper() if "EXCH" in out.columns else "NSE"

    # 6. Parse EXPIRY_DATE safely (handles YYYY-MM-DD, DD-MMM-YYYY, MM/DD/YYYY HH:MM, or raw epoch safely)
    exp_col = next((c for c in ["EXPIRY_DATE", "SEM_EXPIRY_DATE", "EXPIRY"] if c in out.columns), None)
    if exp_col:
        raw_exp = out[exp_col].fillna("").astype(str).str.strip()
        try:
            parsed_exp = pd.to_datetime(raw_exp, errors="coerce")
        except Exception:
            parsed_exp = pd.Series(pd.NaT, index=out.index)
        # If string parse mostly failed, try numeric epoch (seconds / ms)
        if parsed_exp.isna().mean() > 0.5:
            num_exp = pd.to_numeric(raw_exp, errors="coerce")
            valid_nums = num_exp.dropna()
            if not valid_nums.empty and valid_nums.median() > 1e8:
                unit = "ms" if valid_nums.median() > 1e12 else "s"
                parsed_exp = pd.to_datetime(num_exp, unit=unit, utc=True, errors="coerce").dt.tz_convert(IST).dt.tz_localize(None)
        out["_EXP_DT"] = parsed_exp
        out["_EXP_ISO"] = parsed_exp.dt.strftime("%Y-%m-%d").fillna("")
    else:
        out["_EXP_DT"] = pd.NaT
        out["_EXP_ISO"] = ""

    return out


def fno_master(token):
    """Fetch and normalize official INDstocks /market/instruments?source=fno."""
    response = request_data(token, "/market/instruments", {"source": "fno"})
    df = pd.read_csv(BytesIO(response.content), dtype=str, low_memory=False)
    return normalize_fno_master(df)


def get_fno_option_symbols(fno_df):
    """Return exact set of NSE stocks that have active OPTSTK / CE / PE contracts in F&O master."""
    if fno_df is None or fno_df.empty or "_UNDERLYING" not in fno_df.columns:
        return set()
    sub = fno_df[fno_df["_OPT_TYPE"].isin(["CE", "PE"])]
    if "INSTRUMENT_NAME" in fno_df.columns:
        optstk = sub[sub["INSTRUMENT_NAME"].fillna("").str.upper().str.contains("OPTSTK|OPT", regex=True)]
        if not optstk.empty:
            sub = optstk
    if sub.empty:
        sub = fno_df
    return set(sub["_UNDERLYING"].dropna().astype(str).str.strip().str.upper()) - {""}


# ==============================================================================
# OFFICIAL INDSTOCKS CONTRACTS & EXPIRIES APIs (api-docs.indstocks.com/contracts/)
# ==============================================================================
def fetch_upcoming_expiries_api(token, symbol):
    """
    Official INDstocks endpoint:
    GET /market/instruments/expiries?underlying=SWIGGY&segment=DERIVATIVE
    Returns sorted list of upcoming YYYY-MM-DD expiry dates directly from exchange server!
    """
    try:
        resp = request_data(
            token,
            "/market/instruments/expiries",
            {"underlying": symbol.upper().strip(), "segment": "DERIVATIVE"},
        )
        payload = resp.json()
        data = payload.get("data", payload)
        exps = []
        if isinstance(data, list):
            exps = [str(x).strip() for x in data if x]
        elif isinstance(data, dict):
            raw = data.get("expiries") or data.get("dates") or []
            exps = [str(x).strip() for x in raw if x]
        today_iso = datetime.now(IST).date().isoformat()
        valid = sorted([e[:10] for e in exps if re.match(r"^\d{4}-\d{2}-\d{2}", e) and e[:10] >= today_iso])
        return valid
    except MarketDataError:
        raise
    except Exception:
        return []


def search_option_contracts_api(token, symbol, expiry_str, opt_type=None):
    """
    Official INDstocks endpoint:
    GET /market/instruments/search?underlying=SWIGGY&segment=DERIVATIVE&instrument_type=OPTSTK&expiry=2026-12-29
    Returns list of dicts with exact: security_id, trading_symbol, expiry, strike_price, option_type, lot_size!
    """
    params = {
        "underlying": symbol.upper().strip(),
        "segment": "DERIVATIVE",
        "instrument_type": "OPTSTK",
        "expiry": str(expiry_str).strip(),
        "page_size": 100,
    }
    if opt_type:
        params["option_type"] = opt_type.upper().strip()
    try:
        resp = request_data(token, "/market/instruments/search", params)
        payload = resp.json()
        data = payload.get("data", payload)
        if isinstance(data, dict) and isinstance(data.get("instruments"), list):
            return data["instruments"]
        if isinstance(data, list):
            return data
        return []
    except MarketDataError:
        raise
    except Exception:
        return []


def get_nearest_expiry(token, fno_df, symbol):
    """
    Get exact nearest upcoming YYYY-MM-DD expiry:
    1) Check normalized fno_df first (0 extra API calls, instant!)
    2) Fallback to official GET /market/instruments/expiries?underlying=...&segment=DERIVATIVE!
    """
    sym = symbol.upper().strip()
    if fno_df is not None and not fno_df.empty and "_UNDERLYING" in fno_df.columns:
        try:
            sub = fno_df[
                (fno_df["_UNDERLYING"] == sym)
                & (fno_df["_OPT_TYPE"].isin(["CE", "PE"]))
                & (fno_df["_EXP_DT"].notna())
            ]
            if not sub.empty:
                today = pd.Timestamp(datetime.now(IST).date())
                future = sub[sub["_EXP_DT"] >= today].sort_values("_EXP_DT")
                if not future.empty:
                    iso = str(future.iloc[0]["_EXP_ISO"]).strip()
                    if re.match(r"^\d{4}-\d{2}-\d{2}$", iso):
                        return iso
        except Exception:
            pass

    # Official API fallback — guaranteed exact YYYY-MM-DD from INDstocks!
    exps = fetch_upcoming_expiries_api(token, sym)
    return exps[0] if exps else None


# ==============================================================================
# OFFICIAL INDSTOCKS MARKET QUOTES API (UP TO 1000 INSTRUMENTS IN 1 REQUEST!)
# ==============================================================================
def fetch_full_quotes_batch(token, codes, chunk_size=50):
    """
    Official INDstocks endpoint:
    GET /market/quotes/full?scrip-codes=NSE_2885,NSE_27066,...
    Chunks by 50 scrip-codes (4 fast calls for 200 F&O stocks, safe URL length & zero 429).
    Returns dict: {code: quote_dict}. Propagates 401/403 auth errors immediately.
    """
    if not codes:
        return {}
    results = {}
    for i in range(0, len(codes), chunk_size):
        chunk = [c for c in codes[i:i + chunk_size] if c]
        if not chunk:
            continue
        try:
            resp = request_data(token, "/market/quotes/full", {"scrip-codes": ",".join(chunk)})
            payload = resp.json()
            data = payload.get("data", payload)
            if isinstance(data, dict):
                for code in chunk:
                    item = data.get(code) or data.get(code.split("_")[-1])
                    if isinstance(item, dict):
                        results[code] = item
            time.sleep(0.18)
        except MarketDataError as err:
            msg = str(err).lower()
            if "expire" in msg or "invalid" in msg:
                raise
            # On 429 wait briefly and retry once
            if "limit" in msg:
                time.sleep(1.0)
                try:
                    resp = request_data(token, "/market/quotes/full", {"scrip-codes": ",".join(chunk)})
                    payload = resp.json()
                    data = payload.get("data", payload)
                    if isinstance(data, dict):
                        for code in chunk:
                            item = data.get(code) or data.get(code.split("_")[-1])
                            if isinstance(item, dict):
                                results[code] = item
                except Exception:
                    continue
            continue
        except Exception:
            continue
    return results


def fetch_exact_ltp_quote(token, scrip_code):
    """Official GET /market/quotes/ltp for a single option/equity scrip_code (e.g. NFO_51011)."""
    if not scrip_code:
        return None, ""
    for ep in ("/market/quotes/ltp", "/market/quotes/full"):
        try:
            resp = request_data(token, ep, {"scrip-codes": str(scrip_code)})
            payload = resp.json()
            data = payload.get("data", payload)
            if isinstance(data, dict):
                item = data.get(str(scrip_code), data)
                if isinstance(item, dict):
                    for k in ("live_price", "last_price", "ltp", "close"):
                        val = item.get(k)
                        if val is not None and float(val) > 0:
                            return round_tick(float(val)), "Live Quote"
        except MarketDataError:
            raise
        except Exception:
            pass
    return None, ""


# ==============================================================================
# HISTORICAL CANDLES (UP TO 5 SCRIP-CODES PER CALL, 5 REQ/SEC RATE LIMIT)
# ==============================================================================
def _parse_candle_rows(rows):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(
        columns={"ts": "Time", "o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
    )
    fields = ["Open", "High", "Low", "Close", "Volume"]
    for field in fields:
        if field in df.columns:
            df[field] = pd.to_numeric(df[field], errors="coerce")
    df["Time"] = pd.to_datetime(df["Time"], unit="s", utc=True).dt.tz_convert(IST)
    df = df.dropna(subset=fields + ["Time"])
    if df.empty:
        return pd.DataFrame()
    return df[["Time"] + fields].sort_values("Time").drop_duplicates("Time").reset_index(drop=True)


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
        return _parse_candle_rows(rows)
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
    df = pd.concat(frames).drop_duplicates("Time").sort_values("Time").reset_index(drop=True)
    df = df[df["Time"].dt.date < end.date()].copy()
    if len(df) < 100:
        raise MarketDataError("Prediction ke liye enough history nahi hai.")
    return df.reset_index(drop=True)


def latest_minute(token, code):
    now = datetime.now(IST)
    df = candles(token, code, now - timedelta(days=4), now, "1minute")
    if df.empty:
        raise MarketDataError("Recent market price available nahi hai.")
    return df.iloc[-1]


def fetch_intraday_5m_candles(token, code, days=6):
    try:
        end_dt = datetime.now(IST)
        start_dt = end_dt - timedelta(days=int(days))
        df = candles(token, code, start_dt, end_dt, "5minute")
        return df if df is not None else pd.DataFrame()
    except MarketDataError:
        raise
    except Exception:
        return pd.DataFrame()


def fetch_batch_candles(token, codes, start, end, interval="1day", batch_size=5):
    """Official batch candles (up to 5 scrip-codes per call) with 429 retry & pacing."""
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
        joined = ",".join(chunk)
        for attempt in range(2):
            try:
                response = request_data(token, f"/market/historical/{interval}", {"scrip-codes": joined, **params_base})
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
        time.sleep(0.22)  # Respect official 5 req/sec Data API rate limit
    return results


# ==============================================================================
# OFFICIAL INDSTOCKS OPTION CHAIN + EXACT CONTRACT/LOT MATCHING
# ==============================================================================
def fetch_live_option_chain(token, underlying_scrip, expiry, exchange="NSE", segment="EQUITY", strike_count=5):
    """
    Official GET /market/option-chain
    Returns dict with `underlying_ltp`, `expiry`, and `strikes` (keyed by strike price).
    Each ce/pe leg has: trading_symbol, security_id, last_price, previous_close_price,
    oi, previous_oi, volume, top_bid_price, top_ask_price, iv, greeks{delta,gamma,theta,vega}.
    """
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


def _lookup_exact_lot_and_code(token, fno_df, symbol, expiry_str, strike_num, opt_type, leg_trading_symbol="", leg_security_id="", api_contracts_cache=None):
    """
    3-Layer 100% Exact Contract & Lot Size Lookup (NEVER mixes Dec vs Jan expiry!):
    Layer 1: Match by exact `SECURITY_ID` or exact `TRADING_SYMBOL` returned by Option Chain leg in `fno_df` (`LOT_UNITS`)!
    Layer 2: Match in `fno_df` by exact `_UNDERLYING` + exact `_EXP_ISO` + `_OPT_TYPE` + `_STRIKE_NUM`!
    Layer 3: Official `GET /market/instruments/search?underlying=...&segment=DERIVATIVE&instrument_type=OPTSTK&expiry=...` (`lot_size`)!
    """
    ts_clean = str(leg_trading_symbol or "").strip().upper()
    sec_clean = str(leg_security_id or "").strip().replace(".0", "")

    if fno_df is not None and not fno_df.empty:
        # Layer 1A: Exact SECURITY_ID match (100% unique per contract & expiry!)
        if sec_clean and "_SEC_ID" in fno_df.columns:
            m = fno_df[fno_df["_SEC_ID"] == sec_clean]
            if not m.empty and pd.notna(m.iloc[0]["_LOT_NUM"]) and float(m.iloc[0]["_LOT_NUM"]) >= 1:
                row = m.iloc[0]
                return int(row["_LOT_NUM"]), f"NFO_{sec_clean}", str(row["_TS"] or ts_clean), f"Exact SecurityID ({expiry_str})"

        # Layer 1B: Exact TRADING_SYMBOL match (100% unique per contract & expiry!)
        if ts_clean and "_TS" in fno_df.columns:
            m = fno_df[fno_df["_TS"] == ts_clean]
            if not m.empty and pd.notna(m.iloc[0]["_LOT_NUM"]) and float(m.iloc[0]["_LOT_NUM"]) >= 1:
                row = m.iloc[0]
                sid = str(row["_SEC_ID"] or sec_clean)
                return int(row["_LOT_NUM"]), (f"NFO_{sid}" if sid else None), ts_clean, f"Exact Symbol ({expiry_str})"

        # Layer 2: Exact Underlying + Exact Expiry + Strike match
        if "_UNDERLYING" in fno_df.columns and "_EXP_ISO" in fno_df.columns:
            m = fno_df[
                (fno_df["_UNDERLYING"] == symbol.upper().strip())
                & (fno_df["_EXP_ISO"] == str(expiry_str).strip())
                & (fno_df["_OPT_TYPE"] == opt_type.upper().strip())
            ]
            if not m.empty:
                m_str = m[(m["_STRIKE_NUM"] - float(strike_num)).abs() < 0.05]
                pick_row = m_str.iloc[0] if not m_str.empty else m.iloc[0]
                if pd.notna(pick_row["_LOT_NUM"]) and float(pick_row["_LOT_NUM"]) >= 1:
                    sid = str(pick_row["_SEC_ID"] or sec_clean)
                    return int(pick_row["_LOT_NUM"]), (f"NFO_{sid}" if sid else None), str(pick_row["_TS"] or ts_clean), f"F&O Master ({expiry_str})"

    # Layer 3: Official INDstocks /market/instruments/search API (returns exact `lot_size` per expiry!)
    if api_contracts_cache is not None:
        contracts = api_contracts_cache
    else:
        contracts = search_option_contracts_api(token, symbol, expiry_str, opt_type=opt_type)

    if contracts:
        # Match exact strike first, else take lot_size of same expiry
        matched = None
        for c in contracts:
            try:
                if c.get("strike_price") is not None and abs(float(c["strike_price"]) - float(strike_num)) < 0.05:
                    matched = c
                    break
            except Exception:
                continue
        c_row = matched or contracts[0]
        if c_row.get("lot_size") and int(c_row["lot_size"]) >= 1:
            sid = str(c_row.get("security_id") or sec_clean).replace(".0", "")
            ts_val = str(c_row.get("trading_symbol") or ts_clean)
            return int(c_row["lot_size"]), (f"NFO_{sid}" if sid else None), ts_val, f"INDstocks Search API ({expiry_str})"

    return None, (f"NFO_{sec_clean}" if sec_clean else None), ts_clean, "Unverified"


def get_verified_option_setup(token, fno_df, symbol, code, direction, capital, strike_count=5):
    """
    SINGLE SOURCE OF TRUTH for Option Chain setup (aligned 100% to official INDstocks API docs):
    1) Gets exact expiry YYYY-MM-DD (from fno_df or official /market/instruments/expiries).
    2) Calls official GET /market/option-chain?exchange=NSE&segment=EQUITY&underlying-scrip=...
    3) Reads official `last_price`, `oi`, `previous_oi`, `volume`, `iv`, `greeks.delta`, `trading_symbol`, `security_id`.
    4) Verifies exact lot_size for THIS exact contract/expiry (3-layer exact lookup, NEVER wrong month!).
    5) Computes 100% percentage-based SL (-20%), T1 (+50%), T2 (+90%) rounded to valid ₹0.05 NSE tick.
    """
    if direction not in ("Bullish", "Bearish"):
        return None, pd.DataFrame(), "Sideways direction"

    opt_type = "CE" if direction == "Bullish" else "PE"
    expiry_str = get_nearest_expiry(token, fno_df, symbol)
    if not expiry_str:
        return None, pd.DataFrame(), f"{symbol} ki upcoming F&O expiry nahi mili"

    sec_id = code.split("_")[-1] if "_" in str(code) else str(code)
    exch = code.split("_")[0] if "_" in str(code) else "NSE"
    if not sec_id.isdigit():
        return None, pd.DataFrame(), "Valid cash-market Security ID nahi mili"

    try:
        chain_data = fetch_live_option_chain(
            token,
            underlying_scrip=sec_id,
            expiry=expiry_str,
            exchange=exch,
            segment="EQUITY",
            strike_count=strike_count,
        )
    except MarketDataError as err:
        return None, pd.DataFrame(), str(err)
    except Exception:
        return None, pd.DataFrame(), "Option Chain API call fail hua"

    if not chain_data or not isinstance(chain_data, dict):
        return None, pd.DataFrame(), "Option Chain response khali aaya"

    strikes = chain_data.get("strikes")
    if not isinstance(strikes, dict) or not strikes:
        return None, pd.DataFrame(), "Strikes data khali aaya"

    # Prefetch official /market/instruments/search once ONLY if fno_df is empty or missing this symbol
    api_contracts_cache = None
    need_api_search = True
    if fno_df is not None and not fno_df.empty and "_UNDERLYING" in fno_df.columns:
        if (fno_df["_UNDERLYING"] == symbol.upper().strip()).any():
            need_api_search = False
    if need_api_search:
        api_contracts_cache = search_option_contracts_api(token, symbol, expiry_str, opt_type=opt_type)

    leg_key = "ce" if opt_type == "CE" else "pe"
    candidates = []

    for strike_str, legs in strikes.items():
        if not isinstance(legs, dict):
            continue
        leg = legs.get(leg_key)
        if not isinstance(leg, dict):
            continue

        # Official field is `last_price` (fallback to `live_price` / `ltp` / `previous_close_price`)
        ltp = None
        for k in ("last_price", "live_price", "ltp", "previous_close_price"):
            val = leg.get(k)
            if val is not None:
                try:
                    fval = float(val)
                    if fval > 0:
                        ltp = fval
                        break
                except (TypeError, ValueError):
                    continue
        if not ltp or ltp <= 0:
            continue

        strike_num = float(strike_str)
        leg_ts = leg.get("trading_symbol") or ""
        leg_sid = leg.get("security_id") or ""

        lot, contract_code, resolved_ts, lot_src = _lookup_exact_lot_and_code(
            token, fno_df, symbol, expiry_str, strike_num, opt_type,
            leg_trading_symbol=leg_ts, leg_security_id=leg_sid,
            api_contracts_cache=api_contracts_cache,
        )
        if not lot:
            # One last try via official search API if fno_df didn't have lot for this strike
            if api_contracts_cache is None:
                api_contracts_cache = search_option_contracts_api(token, symbol, expiry_str, opt_type=opt_type)
                lot, contract_code, resolved_ts, lot_src = _lookup_exact_lot_and_code(
                    token, fno_df, symbol, expiry_str, strike_num, opt_type,
                    leg_trading_symbol=leg_ts, leg_security_id=leg_sid,
                    api_contracts_cache=api_contracts_cache,
                )
        if not lot:
            continue

        greeks = leg.get("greeks") or {}
        try:
            delta = abs(float(greeks.get("delta", 0.0)))
        except (TypeError, ValueError):
            delta = 0.0

        vol = int(float(leg.get("volume", 0) or 0))
        oi = int(float(leg.get("oi", 0) or 0))
        prev_oi = int(float(leg.get("previous_oi", 0) or 0))
        oi_chg = oi - prev_oi if prev_oi > 0 else 0
        iv = round(float(leg.get("iv", 0) or 0), 1)

        lv = compute_option_pct_levels(ltp, lot, sl_pct=20.0, t1_pct=50.0, t2_pct=90.0)
        lot_cost = lv["lot_cost"]
        affordable = (lot_cost <= capital) if capital > 0 else False

        candidates.append({
            "Strike": f"{strike_num:g} {opt_type}",
            "StrikeNum": strike_num,
            "Type": opt_type,
            "Expiry": str(chain_data.get("expiry") or expiry_str),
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
            "OI Chg": oi_chg,
            "IV": iv,
            "ContractCode": contract_code,
            "TradingSymbol": resolved_ts or f"{symbol} {expiry_str} {strike_num:g} {opt_type}",
            "PriceSource": "🟢 Live Option Chain API",
        })

    if not candidates:
        return None, pd.DataFrame(), "Option Chain mein valid strikes/lot size nahi mile"

    df = pd.DataFrame(candidates).sort_values("StrikeNum").reset_index(drop=True)
    has_delta = (df["Est. Delta"] > 0).any()
    eligible = df[df["Est. Delta"] >= 0.30] if has_delta else df
    if eligible.empty:
        eligible = df

    liquid_eligible = eligible[(eligible["Volume"] > 0) | (eligible["OI"] > 0)]
    if not liquid_eligible.empty:
        eligible = liquid_eligible

    affordable_df = eligible[eligible["FitsCapital"] == True]
    if not affordable_df.empty:
        pick = affordable_df.sort_values(by=["Volume", "OI"], ascending=False).iloc[0].to_dict()
    else:
        pick = eligible.sort_values(by="1 Lot Cost (₹)", ascending=True).iloc[0].to_dict()

    # Cross-check exact live LTP via /market/quotes/ltp for the selected contract
    if pick.get("ContractCode"):
        try:
            exact_ltp, src_lbl = fetch_exact_ltp_quote(token, pick["ContractCode"])
            if exact_ltp and exact_ltp > 0:
                lv = compute_option_pct_levels(exact_ltp, pick["Lot Size"], sl_pct=20.0, t1_pct=50.0, t2_pct=90.0)
                pick["Entry (₹)"] = lv["entry"]
                pick["Live LTP (₹)"] = lv["entry"]
                pick["Stop Loss (₹)"] = lv["sl"]
                pick["Target 1 (₹)"] = lv["t1"]
                pick["Target 2 (₹)"] = lv["t2"]
                pick["SL %"] = lv["sl_pct"]
                pick["T1 %"] = lv["t1_pct"]
                pick["T2 %"] = lv["t2_pct"]
                pick["1 Lot Cost (₹)"] = lv["lot_cost"]
                pick["Max Loss 1 Lot (₹)"] = lv["max_loss_1lot"]
                pick["Target1 Profit 1 Lot (₹)"] = lv["t1_profit_1lot"]
                pick["Target2 Profit 1 Lot (₹)"] = lv["t2_profit_1lot"]
                pick["FitsCapital"] = (lv["lot_cost"] <= capital) if capital > 0 else False
                pick["MaxLots"] = int(capital // lv["lot_cost"]) if (pick["FitsCapital"] and lv["lot_cost"] > 0) else 0
                pick["PriceSource"] = f"🟢 {src_lbl}"
        except Exception:
            pass

    pick["RawChainData"] = chain_data
    return pick, df, None


def summarize_option_chain_oi(chain_data, spot):
    """
    Extract ATM + 2 OTM strikes OI, REAL Intraday OI Change (`oi - previous_oi` from official API!),
    and IV for BOTH CE and PE sides!
    """
    empty = {
        "total_ce_oi": 0.0, "total_pe_oi": 0.0,
        "ce_oi_chg_day_pct": None, "pe_oi_chg_day_pct": None,
        "atm_ce_oi": 0.0, "atm_pe_oi": 0.0,
        "atm_ce_iv": 0.0, "atm_pe_iv": 0.0,
        "pcr_oi": 1.0, "ce_oi_concentration": 0.0, "pe_oi_concentration": 0.0,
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
            "ce_prev_oi": float(ce.get("previous_oi", 0) or 0),
            "pe_oi": float(pe.get("oi", 0) or 0),
            "pe_prev_oi": float(pe.get("previous_oi", 0) or 0),
            "ce_iv": float(ce.get("iv", 0) or 0),
            "pe_iv": float(pe.get("iv", 0) or 0),
        })

    if not rows:
        return empty

    df = pd.DataFrame(rows).sort_values("strike").reset_index(drop=True)
    spot_val = float(spot) if spot and spot > 0 else float(chain_data.get("underlying_ltp") or df["strike"].median())
    atm_idx = int((df["strike"] - spot_val).abs().idxmin())

    ce_zone = df.iloc[atm_idx:min(len(df), atm_idx + 3)]
    pe_zone = df.iloc[max(0, atm_idx - 2):atm_idx + 1]

    tot_ce = float(ce_zone["ce_oi"].sum())
    tot_ce_prev = float(ce_zone["ce_prev_oi"].sum())
    tot_pe = float(pe_zone["pe_oi"].sum())
    tot_pe_prev = float(pe_zone["pe_prev_oi"].sum())
    atm_row = df.iloc[atm_idx]

    ce_day_chg_pct = round(((tot_ce - tot_ce_prev) / tot_ce_prev) * 100.0, 2) if tot_ce_prev > 0 else None
    pe_day_chg_pct = round(((tot_pe - tot_pe_prev) / tot_pe_prev) * 100.0, 2) if tot_pe_prev > 0 else None

    return {
        "total_ce_oi": tot_ce,
        "total_pe_oi": tot_pe,
        "ce_oi_chg_day_pct": ce_day_chg_pct,
        "pe_oi_chg_day_pct": pe_day_chg_pct,
        "atm_ce_oi": float(atm_row["ce_oi"]),
        "atm_pe_oi": float(atm_row["pe_oi"]),
        "atm_ce_iv": float(atm_row["ce_iv"]),
        "atm_pe_iv": float(atm_row["pe_iv"]),
        "pcr_oi": round(tot_pe / tot_ce, 2) if tot_ce > 0 else (2.0 if tot_pe > 0 else 1.0),
        "ce_oi_concentration": round(float(ce_zone["ce_oi"].max() / tot_ce), 2) if tot_ce > 0 else 0.0,
        "pe_oi_concentration": round(float(pe_zone["pe_oi"].max() / tot_pe), 2) if tot_pe > 0 else 0.0,
        "valid": (tot_ce > 0 or tot_pe > 0),
    }
