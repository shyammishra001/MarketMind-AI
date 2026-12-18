from datetime import datetime, timedelta
import json
import os
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import database as db

from api_client import (
    MarketDataError,
    fno_master,
    fetch_batch_candles,
    fetch_live_option_chain,
    multi_timeframe_signal,
    get_live_option_ltp,
    get_lot_size_from_fno,
    get_nearest_expiry_from_fno,
    parse_best_live_option_leg,
    parse_live_option_chain_full,
    historical_data,
    instrument_master,
    intraday_momentum_check,
    latest_minute,
    validate_token,
)
import requests
import xml.etree.ElementTree as ET

from indicators import add_indicators
from learning_engine import predict
from option_engine import (
    TOP_FNO_WATCHLIST,
    build_option_chain_recommendation,
)


IST = ZoneInfo("Asia/Kolkata")
SESSION_FILE = ".marketmind_session.json"

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide",
)

state = st.session_state


def now():
    return datetime.now(IST)


def save_local_session(token, login_time):
    """Save token locally so browser hard refresh does not log out for 24 hours."""
    try:
        with open(SESSION_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "token": token,
                    "login_time": login_time.isoformat(),
                },
                f,
            )
    except Exception:
        pass


def load_local_session():
    """Restore saved token after browser refresh if within 24 hours."""
    if not os.path.exists(SESSION_FILE):
        return False
    try:
        with open(SESSION_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        token = data.get("token", "").strip()
        login_time = datetime.fromisoformat(data.get("login_time", ""))
        if not token:
            return False
        if login_time.tzinfo is None:
            login_time = login_time.replace(tzinfo=IST)
        if now() < login_time + timedelta(hours=24):
            state.token = token
            state.login_time = login_time
            return True
        else:
            clear_local_session()
            return False
    except Exception:
        return False


def clear_local_session():
    try:
        if os.path.exists(SESSION_FILE):
            os.remove(SESSION_FILE)
    except Exception:
        pass


def logout():
    clear_local_session()
    state.clear()


def check_session():
    if "token" not in state or "login_time" not in state:
        # Try restoring from persistent local session file after refresh
        if not load_local_session():
            return False

    if now() >= state.login_time + timedelta(hours=24):
        logout()
        return False

    return True


if not check_session():
    left, center, right = st.columns([1, 2, 1])

    with center:
        st.title("MarketMind AI")
        st.caption("Stock Momentum Scanner • Option Chain Finder • Entry / SL / Target")

        with st.form("login", clear_on_submit=True):
            token = st.text_input(
                "INDmoney / INDstocks Access Token",
                type="password",
            )

            submitted = st.form_submit_button(
                "Login",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            try:
                clean_token = token.strip()
                validate_token(clean_token)

                login_dt = now()
                state.token = clean_token
                state.login_time = login_dt
                save_local_session(clean_token, login_dt)

                st.rerun()

            except MarketDataError as error:
                st.error(str(error))

    st.stop()


try:
    db.initialize()
except Exception:
    st.error(
        "Database connect nahi hua. "
        "Search record save nahi ho sakta."
    )
    st.stop()


with st.sidebar:
    st.title("MarketMind AI")

    st.success("Login verified (24h auto-saved)")

    st.caption(
        "Login: "
        + state.login_time.strftime("%d %b %Y, %I:%M %p")
    )

    expiry = state.login_time + timedelta(hours=24)

    st.caption(
        "Session limit: "
        + expiry.strftime("%d %b %Y, %I:%M %p")
    )

    page = st.radio(
        "Menu",
        [
            "Dashboard (Stock Prediction)",
            "Search History",
            "Performance",
        ],
    )

    st.button(
        "Logout",
        on_click=logout,
        use_container_width=True,
    )


try:
    if (
        "master" not in state
        or state.get("master_date") != now().date()
    ):
        with st.spinner("Stock list load ho rahi hai..."):
            state.master = instrument_master(state.token)
            state.master_date = now().date()

    master = state.master

    if (
        "fno_master" not in state
        or state.get("fno_master_date") != now().date()
    ):
        state.fno_master = fno_master(state.token)
        state.fno_master_date = now().date()

    fno_df = state.fno_master

except MarketDataError as error:
    st.error(error)
    st.stop()


def fetch_news_sentiment(symbol):
    """Quick live news check from Yahoo Finance RSS for basic bullish/bearish verification."""
    try:
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}.NS&region=IN&lang=en-IN"
        r = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return "Neutral", 0
        root = ET.fromstring(r.content)
        titles = [item.findtext("title", "") for item in root.findall(".//item")[:5]]
        if not titles:
            return "Neutral", 0
        pos_words = ["surge", "jump", "gain", "rally", "profit", "buy", "upgrade", "high", "win", "beat", "rise"]
        neg_words = ["fall", "drop", "slump", "loss", "sell", "downgrade", "low", "miss", "cut", "decline", "warn"]
        score = 0
        for t in titles:
            tl = t.lower()
            score += sum(1 for w in pos_words if w in tl)
            score -= sum(1 for w in neg_words if w in tl)
        if score > 0:
            return "Positive", score
        elif score < 0:
            return "Negative", score
        return "Neutral", 0
    except Exception:
        return "Neutral", 0


@st.fragment(run_every="15s")
def price_panel(code):
    if not check_session():
        st.rerun()

    try:
        latest = latest_minute(state.token, code)

        age = (
            now() - latest["Time"].to_pydatetime()
        ).total_seconds()

        st.metric(
            "Latest available price",
            f"₹{latest['Close']:,.2f}",
        )

        st.caption(
            latest["Time"].strftime(
                "%d %b %Y, %I:%M:%S %p IST"
            )
        )

        if age > 180:
            st.warning(
                "Price purana hai. Market band ho sakta hai "
                "ya latest data nahi mila."
            )

    except MarketDataError as error:
        st.warning(str(error))


def display_chart(df):
    recent = df.tail(100)

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=recent["Time"],
            open=recent["Open"],
            high=recent["High"],
            low=recent["Low"],
            close=recent["Close"],
            name="Price",
        )
    )

    for name, color in [
        ("EMA9", "#00C896"),
        ("EMA21", "#FFB020"),
        ("EMA50", "#638BFF"),
    ]:
        fig.add_trace(
            go.Scatter(
                x=recent["Time"],
                y=recent[name],
                name=name,
                line={"color": color, "width": 1.5},
            )
        )

    fig.update_layout(
        height=420,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=20, b=10),
    )

    st.plotly_chart(fig, use_container_width=True)


def style_ranking_table(df):
    """
    Color rows based on Direction & Probability %:
    - Bullish (CE): Green rgba(0, 200, 83, alpha)
    - Bearish (PE): Red rgba(255, 59, 48, alpha)
    - Sideways: Neutral gray
    Alpha = Probability % / 100 (100% = full solid color, 0% = fully transparent)
    """
    def row_style(row):
        direction = str(row.get("Direction", ""))
        prob = float(row.get("Prob %", 0) or 0)
        alpha = max(0.0, min(1.0, prob / 100.0))

        if direction == "Bullish":
            bg = f"rgba(0, 200, 83, {alpha:.2f})"
            fg = "#ffffff" if alpha > 0.55 else "#111111"
        elif direction == "Bearish":
            bg = f"rgba(255, 59, 48, {alpha:.2f})"
            fg = "#ffffff" if alpha > 0.55 else "#111111"
        else:
            bg = f"rgba(140, 140, 140, {alpha * 0.25:.2f})"
            fg = "#222222"

        return [f"background-color: {bg}; color: {fg}; font-weight: 500;" for _ in row]

    return df.style.apply(row_style, axis=1)


def display_option_setup(symbol, code, spot, direction, capital, atr):
    if direction == "Sideways":
        st.warning("Stock sideways hai — Option buying ke liye strong directional move nahi mila.")
        return

    opt_type = "CE" if direction == "Bullish" else "PE"
    expiry_str = get_nearest_expiry_from_fno(fno_df, symbol)
    real_lot = get_lot_size_from_fno(fno_df, symbol)

    sec_id = code.split("_")[-1] if "_" in str(code) else str(code)
    exch = code.split("_")[0] if "_" in str(code) else "NSE"

    best = None
    chain_df = pd.DataFrame()
    if expiry_str and sec_id.isdigit():
        chain_data = fetch_live_option_chain(
            state.token,
            underlying_scrip=sec_id,
            expiry=expiry_str,
            exchange=exch,
            segment="EQUITY",
            strike_count=6,
        )
        best, chain_df = parse_live_option_chain_full(
            chain_data,
            opt_type=opt_type,
            capital=capital,
            lot_size=real_lot,
            min_delta=0.30,
            sl_points_max=10.0,
        )

    if not best:
        st.warning(
            f"⚠️ {symbol} ka LIVE Option Chain INDstocks API se nahi mila "
            "(ya yeh stock F&O mein nahi hai). Fake/estimated price nahi dikhaya ja raha."
        )
        return

    # Cross-verify exact latest LTP from 1-minute candle / quote for the chosen strike
    exact_ltp, _, exact_lot, _ = get_live_option_ltp(
        state.token, fno_df, symbol, best["StrikeNum"], opt_type
    )
    if exact_lot and exact_lot > 1:
        best["Lot Size"] = int(exact_lot)
    if exact_ltp and exact_ltp > 0:
        best["Entry (₹)"] = round(exact_ltp, 2)
        best["Live LTP (₹)"] = round(exact_ltp, 2)
        sl_risk = round(min(10.0, max(0.5, exact_ltp * 0.25)), 2)
        best["Stop Loss (₹)"] = round(max(0.05, exact_ltp - sl_risk), 2)
        best["Target 1 (₹)"] = round(exact_ltp + sl_risk * 3.0, 2)
        best["Target 2 (₹)"] = round(exact_ltp + sl_risk * 5.0, 2)

    best["1 Lot Cost (₹)"] = round(best["Entry (₹)"] * best["Lot Size"], 2)
    best["FitsCapital"] = (best["1 Lot Cost (₹)"] <= capital) if capital > 0 else False
    best["MaxLots"] = int(capital // best["1 Lot Cost (₹)"]) if (best["FitsCapital"] and best["1 Lot Cost (₹)"] > 0) else 0

    st.subheader(f"🎯 LIVE Option Chain Setup ({symbol} • Expiry: {expiry_str})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Strike", best["Strike"], f"Delta {best['Est. Delta']}")
    c2.metric("LIVE Entry (LTP)", f"₹{best['Entry (₹)']:.2f}", "🟢 Live API")
    c3.metric("Tight SL", f"₹{best['Stop Loss (₹)']:.2f}")
    c4.metric("Target 1 (1:3)", f"₹{best['Target 1 (₹)']:.2f}", f"T2: ₹{best['Target 2 (₹)']:.2f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Real Lot Size", best["Lot Size"])
    c6.metric("1 Lot Cost", f"₹{best['1 Lot Cost (₹)']:,.1f}")
    c7.metric("Affordable Lots", best["MaxLots"])
    c8.metric("OI / Volume", f"{best['OI']:,}", f"Vol: {best['Volume']:,}")

    if best["FitsCapital"]:
        st.success(
            f"₹{capital:,.0f} capital mein {best['MaxLots']} lot(s) "
            f"(Total ₹{best['MaxLots'] * best['1 Lot Cost (₹)']:,.1f}) fit ho raha hai."
        )
    else:
        st.warning(
            f"₹{capital:,.0f} capital mein 1 lot (₹{best['1 Lot Cost (₹)']:,.1f}) fit nahi ho raha."
        )

    if not chain_df.empty:
        with st.expander("Full LIVE Option Chain Strikes (INDstocks API)"):
            display_cols = [
                "Strike",
                "Live LTP (₹)",
                "Est. Delta",
                "Lot Size",
                "1 Lot Cost (₹)",
                "Stop Loss (₹)",
                "Target 1 (₹)",
                "Target 2 (₹)",
                "Volume",
                "OI",
                "IV",
                "FitsCapital",
            ]
            st.dataframe(
                chain_df[display_cols],
                hide_index=True,
                use_container_width=True,
            )


def display_prediction(record, capital):
    result = record["result"]
    df = record["data"]
    latest = df.iloc[-1]
    symbol = record["symbol"]

    st.subheader(record["label"])
    price_panel(record["code"])

    st.caption(
        "Analysis base: "
        + latest["Time"].strftime("%d %b %Y")
        + " ka completed daily candle."
    )

    direction = result["direction"]
    if direction == "Bullish":
        st.success(f"Probable Up Move (Bullish / CE) — {result['probability']}%")
    elif direction == "Bearish":
        st.error(f"Probable Down Move (Bearish / PE) — {result['probability']}%")
    else:
        st.warning(f"Sideways movement ka chance hai — {result['probability']}%")

    a, b, c = st.columns(3)
    a.metric("Bullish (CE)", f"{result['bullish']}%")
    b.metric("Bearish (PE)", f"{result['bearish']}%")
    c.metric("Sideways", f"{result['sideways']}%")

    st.info(result["reason"])

    if direction != "Sideways":
        a, b, c, d = st.columns(4)
        a.metric("Stock Entry", f"₹{result['entry']:.2f}")
        b.metric("Stock SL", f"₹{result['stop_loss']:.2f}")
        c.metric("Target 1", f"₹{result['target1']:.2f}")
        d.metric("Target 2", f"₹{result['target2']:.2f}")

    # Option Chain Recommendation for the predicted stock
    display_option_setup(
        symbol=symbol,
        code=record["code"],
        spot=float(result["entry"]),
        direction=direction,
        capital=capital,
        atr=float(latest["ATR"]) if pd.notna(latest["ATR"]) else None,
    )

    # Cash share calculation
    price = result["entry"]
    qty = int(capital // price) if price > 0 else 0
    with st.expander("Cash Equity Capital Calculation"):
        st.metric("Maximum Cash Shares", qty)
        st.metric("Reference Cost", f"₹{qty * price:,.2f}")

    with st.expander("Technical Indicators Table"):
        fields = {
            "Previous close": "Close",
            "Previous high": "High",
            "Previous low": "Low",
            "RSI": "RSI",
            "EMA 9": "EMA9",
            "EMA 21": "EMA21",
            "EMA 50": "EMA50",
            "Volume": "Volume",
            "Volume ratio": "VolumeRatio",
            "ATR": "ATR",
            "Support 1": "Support1",
            "Resistance 1": "Resistance1",
            "Pivot": "Pivot",
        }
        table = [
            {
                "Indicator": label,
                "Value": f"{latest[field]:,.2f}" if pd.notna(latest[field]) else "N/A",
            }
            for label, field in fields.items()
        ]
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)

    display_chart(df)


def evaluate_pending():
    count = 0
    failed = 0

    for code in db.pending_codes():
        try:
            df = historical_data(state.token, code)
            db.evaluate(code, df)
            count += 1
        except MarketDataError:
            failed += 1

    return count, failed


def scan_moving_stocks(capital, universe_mode="F&O Only", max_scan=250):
    """
    Senior RA-grade F&O Option Chain Scanner:
    - Strictly filters for stocks that ACTUALLY exist in INDstocks F&O master (no non-F&O cash stocks like 21STCENMGM/20MICRONS).
    - Batch fetches 1-day candles (5 stocks/request).
    - Verifies live Option Chain availability (NO fake Black-Scholes strike/lot/premium on non-F&O stocks).
    - Confirms Multi-Timeframe alignment (1m / 15m / 1h) + liquidity/volume before picking the single best CE/PE setup.
    """
    nse_master = master[master["EXCH"] == "NSE"].drop_duplicates("TRADING_SYMBOL").copy()

    fno_syms = set()
    if fno_df is not None and not fno_df.empty:
        sym_col = next((c for c in ["UNDERLYING_SYMBOL", "SYMBOL"] if c in fno_df.columns), None)
        if sym_col:
            fno_syms = set(fno_df[sym_col].dropna().astype(str).str.upper().str.strip())

    if fno_syms:
        candidates = nse_master[nse_master["TRADING_SYMBOL"].str.upper().isin(fno_syms)].head(max_scan)
    else:
        candidates = nse_master[nse_master["TRADING_SYMBOL"].isin(TOP_FNO_WATCHLIST)].head(max_scan)

    if candidates.empty:
        return [], None

    codes = candidates["CODE"].tolist()
    code_to_row = {row["CODE"]: row for _, row in candidates.iterrows()}

    progress = st.progress(0, text=f"RA Scanner: {len(codes)} F&O stocks batch-fetch ho rahe hain...")
    end_dt = now()
    start_dt = end_dt - timedelta(days=365)

    daily_map = {}
    batch_size = 5
    total_batches = max(1, (len(codes) + batch_size - 1) // batch_size)
    for b_idx in range(0, len(codes), batch_size):
        chunk = codes[b_idx:b_idx + batch_size]
        cur_b = (b_idx // batch_size) + 1
        progress.progress(min(0.60, cur_b / total_batches * 0.60), text=f"Batch {cur_b}/{total_batches} ({len(chunk)} F&O stocks)...")
        part_map = fetch_batch_candles(state.token, chunk, start_dt, end_dt, interval="1day", batch_size=batch_size)
        daily_map.update(part_map)

    if not daily_map:
        progress.empty()
        return [], None

    daily_scored = []
    for code, df in daily_map.items():
        if len(df) < 80:
            continue
        try:
            df_ind = add_indicators(df)
            res = predict(df_ind)
            latest = df_ind.iloc[-1]
            vol_ratio = float(latest["VolumeRatio"]) if pd.notna(latest["VolumeRatio"]) else 0.0
            atr_pct = float(latest["ATRPercent"]) if pd.notna(latest["ATRPercent"]) else 0.0
            prob = float(res["probability"])
            if res["direction"] == "Sideways":
                rank_score = prob * 0.3
            else:
                rank_score = prob + min(vol_ratio * 10, 20) + min(atr_pct * 4, 15)
            daily_scored.append((rank_score, code, df_ind, res, latest))
        except Exception:
            continue

    daily_scored.sort(key=lambda x: x[0], reverse=True)

    top_candidates = daily_scored[:15]
    results = []
    t_len = max(1, len(top_candidates))

    for i, (rank_score, code, df_ind, res, latest) in enumerate(top_candidates):
        stock = code_to_row[code]
        sym = stock["TRADING_SYMBOL"]
        progress.progress(0.60 + (i + 1) / t_len * 0.40, text=f"RA Verification (MTF + Live Option Chain): {sym} ({i + 1}/{t_len})...")

        vol_ratio = float(latest["VolumeRatio"]) if pd.notna(latest["VolumeRatio"]) else 0.0
        atr_pct = float(latest["ATRPercent"]) if pd.notna(latest["ATRPercent"]) else 0.0
        rsi_val = float(latest["RSI"]) if pd.notna(latest["RSI"]) else 50.0
        is_liquid = (vol_ratio >= 0.8) and (atr_pct >= 0.8)
        liquidity_status = "🟢 Active" if is_liquid else "🔴 Low Vol/Move"

        mtf = multi_timeframe_signal(state.token, code)
        live_spot = mtf["live_spot"] if mtf.get("live_spot") else float(res["entry"])
        move_15m = mtf.get("move_15m_pct", 0.0)

        opt_dir = res["direction"] if res["direction"] != "Sideways" else mtf.get("consensus", "Bullish")
        if opt_dir == "Sideways":
            opt_dir = "Bullish"
        opt_type = "CE" if opt_dir == "Bullish" else "PE"

        # STRICT LIVE OPTION CHAIN CHECK — NO synthetic BS strike/lot on non-F&O stocks
        best_opt = None
        expiry_str = get_nearest_expiry_from_fno(fno_df, sym)
        if expiry_str and str(stock["SECURITY_ID"]).isdigit():
            chain_data = fetch_live_option_chain(
                state.token,
                underlying_scrip=stock["SECURITY_ID"],
                expiry=expiry_str,
                exchange=stock["EXCH"],
                segment="EQUITY",
                strike_count=5,
            )
            real_lot = get_lot_size_from_fno(fno_df, sym)
            best_opt, _ = parse_live_option_chain_full(
                chain_data,
                opt_type=opt_type,
                capital=capital,
                lot_size=real_lot,
                min_delta=0.30,
                sl_points_max=10.0,
            )

        if not best_opt:
            best_opt = {
                "Strike": "N/A (No Live Chain)",
                "Est. Premium (₹)": 0.0,
                "Entry (₹)": 0.0,
                "Stop Loss (₹)": 0.0,
                "Target 1 (₹)": 0.0,
                "Target 2 (₹)": 0.0,
                "Est. Delta": 0.0,
                "Lot Size": 0,
                "1 Lot Cost (₹)": 0.0,
                "FitsCapital": False,
                "MaxLots": 0,
                "PriceSource": "⚪ No Live Chain",
            }

        news_sent, _ = fetch_news_sentiment(sym)
        res["news_sentiment"] = news_sent
        res["move_15m"] = move_15m
        res["live_spot"] = live_spot
        res["mtf"] = f"{mtf['tf_1m']}/{mtf['tf_15m']}/{mtf['tf_1h']}"

        has_live_chain = best_opt["PriceSource"] == "🟢 Live API Chain"
        mtf_bonus = 15 if mtf["consensus"] == res["direction"] and res["direction"] != "Sideways" else 0
        chain_bonus = 25 if has_live_chain else -50
        final_score = float(res["probability"]) + mtf_bonus + chain_bonus + (15 if is_liquid else -20) + (10 if best_opt["FitsCapital"] else 0)

        results.append({
            "score": final_score,
            "has_live_chain": has_live_chain,
            "probability": float(res["probability"]),
            "is_liquid": is_liquid,
            "liquidity_status": liquidity_status,
            "atr_pct": round(atr_pct, 2),
            "symbol": sym,
            "label": stock["LABEL"],
            "code": stock["CODE"],
            "result": res,
            "data": df_ind,
            "best_option": best_opt,
            "vol_ratio": round(vol_ratio, 2),
            "rsi": round(rsi_val, 1),
        })

    progress.empty()
    results = [r for r in results if r["has_live_chain"]]
    results.sort(key=lambda x: (x["score"], x["probability"]), reverse=True)

    # RA Best Pick: MUST have live Option Chain + Liquid + Directional + Fits Capital
    actionable = [
        r for r in results
        if r["has_live_chain"] and r["is_liquid"] and r["result"]["direction"] in ("Bullish", "Bearish") and r["best_option"]["FitsCapital"]
    ]
    if not actionable:
        actionable = [r for r in results if r["has_live_chain"] and r["result"]["direction"] in ("Bullish", "Bearish")]
    top_pick = actionable[0] if actionable else (results[0] if results else None)
    return results, top_pick


# ============================================================
# PAGE 1: DASHBOARD (STOCK PREDICTION + CAPITAL AUTO-SCAN)
# ============================================================
if page == "Dashboard (Stock Prediction)":
    st.title("MarketMind AI — Senior RA Desk (F&O Option Chain)")
    st.caption("Verified F&O Stocks Only • Live Option Chain Filter • MTF (1m/15m/1h/1d) • Tight SL (₹1–₹10)")

    records = db.history()
    completed = records[records["status"] == "EVALUATED"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Searches", len(records))
    k2.metric("Predictions", len(records[records["direction"].notna()]))
    k3.metric("Evaluated", len(completed))
    if len(completed):
        acc = completed["correct"].astype(float).mean()
        k4.metric("Accuracy", f"{acc:.1%}")
    else:
        k4.metric("Accuracy", "N/A")

    st.divider()

    # Step 1: Capital Input
    capital = st.number_input(
        "💰 Apna Capital Dalein (₹)",
        min_value=500,
        value=5000,
        step=1000,
        key="capital",
    )

    # Step 2: Predict button RIGHT BELOW Capital (RA-grade F&O Option Chain scanner)
    if st.button(
        "🚀 Predict Best Moving Stock & Option Chain",
        type="primary",
        use_container_width=True,
    ):
        scan_results, top_pick = scan_moving_stocks(
            capital=capital,
            universe_mode="F&O Only",
            max_scan=250,
        )
        state.scan_results = scan_results
        state.top_pick = top_pick
        if top_pick:
            state.last_prediction = {
                "result": top_pick["result"],
                "data": top_pick["data"],
                "label": top_pick["label"],
                "code": top_pick["code"],
                "symbol": top_pick["symbol"],
            }
            try:
                stock_row = master[master["CODE"] == top_pick["code"]].iloc[0]
                sid = db.start_search(stock_row, capital)
                db.save_prediction(sid, top_pick["code"], top_pick["data"], top_pick["result"])
            except Exception:
                pass
        else:
            st.warning("Is batch mein koi valid signal nahi mila. Token validity (07:00 IST expiry) ya internet check karke dobara scan karein.")

    # Show scan summary table if available
    if state.get("scan_results"):
        st.subheader("🔥 Scanned Momentum Stocks Ranking (Probability High → Low)")
        st.caption(
            "🟢 **Bullish (CE)** = Green | 🔴 **Bearish (PE)** = Red | "
            "100% Probability = Full solid color, 0% ke paas = Transparent"
        )

        # Highlight the best single recommendation
        top = state.get("top_pick")
        if top:
            opt = top["best_option"]
            st.info(
                f"⭐ **Best Suggested Pick (High Liquidity + Momentum):** **{top['symbol']}** "
                f"({top['result']['direction']} — {top['probability']}% Prob) | "
                f"Option: **{opt['Strike']}** @ **₹{opt['Entry (₹)']}** | "
                f"Lot Cost: **₹{opt['1 Lot Cost (₹)']:,.2f}** | "
                f"Buy Lots: **{opt['MaxLots']}** | "
                f"SL: **₹{opt['Stop Loss (₹)']}** | T1: **₹{opt['Target 1 (₹)']}** | "
                f"Volume/Move: **{top['liquidity_status']}** (Vol {top['vol_ratio']}x, ATR {top['atr_pct']}%)"
            )

        rows = []
        for item in state.scan_results:
            opt = item["best_option"]
            rows.append({
                "Stock": item["symbol"],
                "Direction": item["result"]["direction"],
                "Prob %": round(float(item["probability"]), 1),
                "News": item["result"].get("news_sentiment", "Neutral"),
                "15m %": round(float(item["result"].get("move_15m", 0.0)), 1),
                "Liquidity": item["liquidity_status"],
                "Vol Ratio": round(float(item["vol_ratio"]), 1),
                "ATR %": round(float(item["atr_pct"]), 1),
                "Option Strike": opt["Strike"],
                "Prem Source": opt.get("PriceSource", "🟡 Est."),
                "Prem (₹)": round(float(opt["Est. Premium (₹)"]), 1),
                "1 Lot Cost (₹)": round(float(opt["1 Lot Cost (₹)"]), 1),
                "Lots": int(opt["MaxLots"]),
                "Entry / SL / T1": f"{opt['Entry (₹)']:.1f} / {opt['Stop Loss (₹)']:.1f} / {opt['Target 1 (₹)']:.1f}",
                "Fits Capital": "✅ Yes" if opt["FitsCapital"] else "❌ No",
            })

        rank_df = pd.DataFrame(rows).sort_values("Prob %", ascending=False).reset_index(drop=True)
        styled_df = style_ranking_table(rank_df).format({
            "Prob %": "{:.1f}",
            "15m %": "{:.1f}",
            "Vol Ratio": "{:.1f}",
            "ATR %": "{:.1f}",
            "Prem (₹)": "{:.1f}",
            "1 Lot Cost (₹)": "{:.1f}",
        })
        st.dataframe(styled_df, hide_index=True, use_container_width=True)

    st.divider()

    # Step 3: Manual Stock Finder BELOW Predict
    st.subheader("🔍 Stock Find Karein (Manual Search)")
    selected = st.selectbox(
        "Stock name ya symbol search karein",
        master["LABEL"].tolist(),
        index=None,
        placeholder="Stock select karein (e.g., RELIANCE, SBIN, TATAMOTORS)",
    )

    if st.button(
        "Search & Predict Selected Stock",
        use_container_width=True,
    ):
        if selected is None:
            st.warning("Pehle stock select karein.")
        else:
            stock = master[master["LABEL"] == selected].iloc[0]
            state.pop("last_prediction", None)
            search_id = db.start_search(stock, capital)

            try:
                with st.spinner("Historical data aur Option Chain analyse ho raha hai..."):
                    df = historical_data(state.token, stock["CODE"])
                    db.evaluate(stock["CODE"], df)
                    df = add_indicators(df)
                    result = predict(df)
                    db.save_prediction(search_id, stock["CODE"], df, result)

                    state.last_prediction = {
                        "result": result,
                        "data": df,
                        "label": selected,
                        "code": stock["CODE"],
                        "symbol": stock["TRADING_SYMBOL"],
                    }

            except (MarketDataError, ValueError) as error:
                db.fail_search(search_id, str(error))
                st.error(str(error))

            except Exception:
                message = "Analysis ya database save nahi hua."
                try:
                    db.fail_search(search_id, message)
                except Exception:
                    pass
                st.error(message)

    # Display active prediction
    if "last_prediction" in state:
        st.divider()
        display_prediction(state.last_prediction, capital)


# ============================================================
# PAGE 2: SEARCH HISTORY
# ============================================================
elif page == "Search History":
    st.title("Search History")

    records = db.history()

    if records.empty:
        st.info("Abhi koi search record nahi hai.")
    else:
        query = st.text_input("Stock filter").strip()

        if query:
            records = records[
                records["symbol"].str.contains(
                    query,
                    case=False,
                    regex=False,
                    na=False,
                )
            ]

        st.dataframe(
            records.drop(columns=["snapshot"]),
            hide_index=True,
            use_container_width=True,
        )

        st.download_button(
            "Download Search History CSV",
            records.to_csv(index=False).encode("utf-8-sig"),
            file_name="marketmind_history.csv",
            mime="text/csv",
        )


# ============================================================
# PAGE 3: PERFORMANCE
# ============================================================
elif page == "Performance":
    st.title("Prediction Performance")

    if st.button(
        "Check Actual Results",
        type="primary",
    ):
        with st.spinner("Results check ho rahe hain..."):
            checked, failed = evaluate_pending()

        st.success(f"{checked} stocks check hue.")

        if failed:
            st.warning(f"{failed} stocks ka data nahi mila.")

    records = db.history()
    completed = records[records["status"] == "EVALUATED"].copy()

    if completed.empty:
        st.info("Abhi evaluated predictions available nahi hain.")
    else:
        completed = completed.drop_duplicates(
            subset=["code", "base_date", "direction"]
        )

        total = len(completed)
        correct = int(completed["correct"].astype(float).sum())

        a, b, c = st.columns(3)
        a.metric("Evaluated", total)
        b.metric("Correct", correct)
        c.metric("Accuracy", f"{correct / total:.1%}")

        summary = (
            completed.groupby("direction")["correct"]
            .agg(["count", "mean"])
            .reset_index()
        )
        summary["mean"] = (summary["mean"].astype(float) * 100).round(2)
        summary.columns = ["Direction", "Predictions", "Accuracy %"]

        st.dataframe(summary, hide_index=True, use_container_width=True)

        st.subheader("Prediction vs Actual Result")
        st.dataframe(
            completed[
                [
                    "symbol",
                    "base_date",
                    "direction",
                    "actual_date",
                    "actual_direction",
                    "actual_close",
                    "target_hit",
                    "stop_hit",
                    "outcome",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
