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
    fetch_live_option_chain,
    get_live_option_ltp,
    get_nearest_expiry_from_fno,
    parse_best_live_option_leg,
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


def display_option_setup(symbol, spot, direction, capital, atr):
    if direction == "Sideways":
        st.warning("Stock sideways hai — Option buying ke liye strong directional move nahi mila.")
        return

    best, chain_df = build_option_chain_recommendation(
        symbol=symbol,
        spot=spot,
        direction=direction,
        capital=capital,
        atr=atr,
        min_delta=0.30,
        sl_ratio=0.30,
        tp_ratio=0.60,
    )

    st.subheader(f"🎯 Recommended Option Chain Setup ({symbol})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Strike", best["Strike"], best["Moneyness"])
    c2.metric("Option Entry (Est.)", f"₹{best['Entry (₹)']:,.2f}", f"Delta {best['Est. Delta']}")
    c3.metric("Stop Loss (-30%)", f"₹{best['Stop Loss (₹)']:,.2f}")
    c4.metric("Target 1 (+60%)", f"₹{best['Target 1 (₹)']:,.2f}", f"T2: ₹{best['Target 2 (₹)']:,.2f}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Lot Size", best["Lot Size"])
    c6.metric("1 Lot Cost", f"₹{best['1 Lot Cost (₹)']:,.2f}")
    c7.metric("Affordable Lots", best["MaxLots"])
    c8.metric("Est. IV", f"{best['EstIVPct']}%")

    if best["FitsCapital"]:
        st.success(
            f"₹{capital:,.0f} capital mein {best['MaxLots']} lot(s) "
            f"(Total ~₹{best['TotalCost']:,.2f}) fit ho raha hai."
        )
    else:
        st.warning(
            f"₹{capital:,.0f} capital mein 1 lot (₹{best['1 Lot Cost (₹)']:,.2f}) "
            "fit nahi ho raha. Kam premium wala strike ya cash share consider karein."
        )

    with st.expander("Full Option Chain Strikes (Delta ≥ 0.30 highlight)"):
        display_cols = [
            "Strike",
            "Moneyness",
            "Est. Premium (₹)",
            "Est. Delta",
            "Lot Size",
            "1 Lot Cost (₹)",
            "Entry (₹)",
            "Stop Loss (₹)",
            "Target 1 (₹)",
            "Target 2 (₹)",
            "Affordable",
        ]
        st.dataframe(
            chain_df[display_cols],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Note: Option premiums aur Delta Black-Scholes estimation par based hain. "
            "Order lene se pehle INDmoney / Groww par live Option Chain LTP & spread zaroor verify karein."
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


def scan_moving_stocks(capital, universe_mode="F&O Stocks (~200)", max_scan=200):
    """
    Auto-scan liquid NSE F&O stocks for upcoming momentum & suitable option chain.
    Includes liquidity & volume checks so dead/low-movement stocks are flagged or skipped.
    """
    nse_master = master[master["EXCH"] == "NSE"].drop_duplicates("TRADING_SYMBOL").copy()
    if universe_mode.startswith("Top 15"):
        candidates = nse_master[nse_master["TRADING_SYMBOL"].isin(TOP_FNO_WATCHLIST)].head(max_scan)
    elif universe_mode.startswith("F&O"):
        if fno_df is not None and not fno_df.empty:
            sym_col = next((c for c in ["UNDERLYING_SYMBOL", "SYMBOL"] if c in fno_df.columns), None)
            if sym_col:
                fno_syms = set(fno_df[sym_col].dropna().astype(str).str.upper().str.strip())
                candidates = nse_master[nse_master["TRADING_SYMBOL"].str.upper().isin(fno_syms)].head(max_scan)
            else:
                candidates = nse_master.head(max_scan)
        else:
            candidates = nse_master.head(max_scan)
    else:
        # Full Indian Equity Master (NSE)
        candidates = nse_master.head(max_scan)

    if candidates.empty:
        return [], None

    results = []
    progress = st.progress(0, text="High-momentum aur high-liquidity stocks scan ho rahe hain...")

    total = len(candidates)
    for idx, (_, stock) in enumerate(candidates.iterrows()):
        sym = stock["TRADING_SYMBOL"]
        progress.progress((idx + 1) / total, text=f"Checking {sym} ({idx + 1}/{total})...")
        try:
            df = historical_data(state.token, stock["CODE"])
            df = add_indicators(df)
            res = predict(df)
            latest = df.iloc[-1]

            vol_ratio = float(latest["VolumeRatio"]) if pd.notna(latest["VolumeRatio"]) else 0.0
            atr_pct = float(latest["ATRPercent"]) if pd.notna(latest["ATRPercent"]) else 0.0
            rsi_val = float(latest["RSI"]) if pd.notna(latest["RSI"]) else 50.0

            # Liquidity & Movement check: Avoid dead/no-volume stocks
            is_liquid = (vol_ratio >= 0.8) and (atr_pct >= 0.8)
            liquidity_status = "🟢 Active" if is_liquid else "🔴 Low Vol/Move"

            # 1) Live 5-min intraday check (for remaining session momentum)
            intra = intraday_momentum_check(state.token, stock["CODE"])
            live_spot = intra["live_spot"] if intra else float(res["entry"])
            move_15m = intra["move_15m_pct"] if intra else 0.0

            # 2) Build option recommendation using LIVE spot
            opt_dir = res["direction"] if res["direction"] != "Sideways" else "Bullish"
            best_opt, _ = build_option_chain_recommendation(
                symbol=sym,
                spot=live_spot,
                direction=opt_dir,
                capital=capital,
                atr=float(latest["ATR"]) if pd.notna(latest["ATR"]) else None,
            )

            # 3) Official INDstocks /market/option-chain API first (live LTP + Greeks + OI)
            opt_type = "CE" if opt_dir == "Bullish" else "PE"
            expiry_str = get_nearest_expiry_from_fno(fno_df, sym)
            chain_pick = None
            if expiry_str and str(stock["SECURITY_ID"]).isdigit():
                chain_data = fetch_live_option_chain(
                    state.token,
                    underlying_scrip=stock["SECURITY_ID"],
                    expiry=expiry_str,
                    exchange=stock["EXCH"],
                    segment="EQUITY",
                    strike_count=5,
                )
                chain_pick = parse_best_live_option_leg(
                    chain_data,
                    opt_type=opt_type,
                    capital=capital,
                    lot_size=best_opt["Lot Size"],
                    min_delta=0.30,
                    sl_points_max=10.0,
                )

            if chain_pick:
                best_opt = chain_pick
            else:
                live_ltp, exp_str, live_lot, opt_code = get_live_option_ltp(
                    state.token, fno_df, sym, best_opt["StrikeNum"], opt_type
                )
                if live_ltp is not None and live_ltp > 0:
                    best_opt["Est. Premium (₹)"] = round(live_ltp, 2)
                    best_opt["Entry (₹)"] = round(live_ltp, 2)
                    sl_risk = round(min(10.0, max(1.0, live_ltp * 0.25)), 2)
                    best_opt["Stop Loss (₹)"] = round(max(0.05, live_ltp - sl_risk), 2)
                    best_opt["Target 1 (₹)"] = round(live_ltp + sl_risk * 3.0, 2)
                    best_opt["Target 2 (₹)"] = round(live_ltp + sl_risk * 5.0, 2)
                    if live_lot:
                        best_opt["Lot Size"] = live_lot
                    best_opt["1 Lot Cost (₹)"] = round(live_ltp * best_opt["Lot Size"], 2)
                    best_opt["FitsCapital"] = best_opt["1 Lot Cost (₹)"] <= capital
                    best_opt["MaxLots"] = int(capital // best_opt["1 Lot Cost (₹)"]) if best_opt["FitsCapital"] else 0
                    best_opt["PriceSource"] = "🟢 Live LTP"
                else:
                    best_opt["PriceSource"] = "🟡 Est. (BS)"

            # 4) News sentiment cross-check
            news_sent, _ = fetch_news_sentiment(sym)
            res["news_sentiment"] = news_sent
            res["move_15m"] = move_15m
            res["live_spot"] = live_spot

            # Combined score: Probability first, boosted by Volume + Movement + Capital Fit
            prob = float(res["probability"])
            dir_bonus = 15 if res["direction"] in ("Bullish", "Bearish") else -20
            liq_bonus = 20 if is_liquid else -30
            fit_bonus = 15 if best_opt["FitsCapital"] else 0
            score = prob + dir_bonus + liq_bonus + fit_bonus

            results.append({
                "score": score,
                "probability": prob,
                "is_liquid": is_liquid,
                "liquidity_status": liquidity_status,
                "atr_pct": round(atr_pct, 2),
                "symbol": sym,
                "label": stock["LABEL"],
                "code": stock["CODE"],
                "result": res,
                "data": df,
                "best_option": best_opt,
                "vol_ratio": round(vol_ratio, 2),
                "rsi": round(rsi_val, 1),
            })
        except Exception:
            continue

    progress.empty()

    # Sort primarily by Probability % (Descending: 100% -> 0%), then by Liquidity & Score
    results.sort(key=lambda x: (x["probability"], x["is_liquid"], x["score"]), reverse=True)

    # Select BEST actionable pick: Liquid + Directional + Fits Capital (fallback to highest score)
    actionable = [
        r for r in results
        if r["is_liquid"] and r["result"]["direction"] in ("Bullish", "Bearish") and r["best_option"]["FitsCapital"]
    ]
    if not actionable:
        actionable = [
            r for r in results
            if r["is_liquid"] and r["result"]["direction"] in ("Bullish", "Bearish")
        ]
    top_pick = actionable[0] if actionable else (results[0] if results else None)

    return results, top_pick


# ============================================================
# PAGE 1: DASHBOARD (STOCK PREDICTION + CAPITAL AUTO-SCAN)
# ============================================================
if page == "Dashboard (Stock Prediction)":
    st.title("MarketMind AI — Dashboard & Prediction")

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

    u_col1, u_col2 = st.columns([2, 1])
    with u_col1:
        universe_mode = st.selectbox(
            "📊 Scan Universe (Kitne stocks scan karne hain?)",
            ["F&O Stocks (~200)", "Full NSE Equity Master", "Top 15 Watchlist"],
            index=0,
        )
    with u_col2:
        max_scan = st.number_input(
            "Max Stocks Limit",
            min_value=10,
            max_value=500,
            value=100,
            step=25,
            help="Rate-limit se bachne ke liye ek click mein scan hone wale stocks ki limit.",
        )

    # Step 2: Predict button RIGHT BELOW Capital
    if st.button(
        "🚀 Predict Best Moving Stock & Option Chain",
        type="primary",
        use_container_width=True,
    ):
        scan_results, top_pick = scan_moving_stocks(
            capital=capital,
            universe_mode=universe_mode,
            max_scan=int(max_scan),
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
            st.error("Abhi koi F&O stock scan nahi ho paya. Token ya market connection check karein.")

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
