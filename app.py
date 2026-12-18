from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import database as db

from api_client import (
    MarketDataError,
    historical_data,
    instrument_master,
    latest_minute,
    validate_token,
)

from indicators import add_indicators
from learning_engine import predict
from option_engine import (
    TOP_FNO_WATCHLIST,
    build_option_chain_recommendation,
)


IST = ZoneInfo("Asia/Kolkata")

st.set_page_config(
    page_title="MarketMind AI",
    page_icon="📈",
    layout="wide",
)

state = st.session_state


def now():
    return datetime.now(IST)


def logout():
    state.clear()


def check_session():
    if "login_time" not in state:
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
                validate_token(token.strip())

                state.token = token.strip()
                state.login_time = now()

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

    st.success("Login verified")

    st.caption(
        "Login: "
        + state.login_time.strftime("%d %b %Y, %I:%M %p")
    )

    expiry = state.login_time + timedelta(hours=24)

    st.caption(
        "Session limit: "
        + expiry.strftime("%d %b %Y, %I:%M %p")
    )

    # Stock Prediction is now FIRST (Dashboard) page!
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

except MarketDataError as error:
    st.error(error)
    st.stop()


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
        st.success(f"Probable Up Move (Bullish) — {result['probability']}%")
    elif direction == "Bearish":
        st.error(f"Probable Down Move (Bearish) — {result['probability']}%")
    else:
        st.warning(f"Sideways movement ka chance hai — {result['probability']}%")

    a, b, c = st.columns(3)
    a.metric("Bullish", f"{result['bullish']}%")
    b.metric("Bearish", f"{result['bearish']}%")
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


def scan_moving_stocks(capital, max_scan=10):
    """Auto-scan liquid NSE F&O stocks for upcoming momentum & suitable option chain."""
    nse_master = master[master["EXCH"] == "NSE"].copy()
    candidates = nse_master[
        nse_master["TRADING_SYMBOL"].isin(TOP_FNO_WATCHLIST)
    ].drop_duplicates("TRADING_SYMBOL").head(max_scan)

    if candidates.empty:
        return [], None

    results = []
    progress = st.progress(0, text="High-momentum stocks scan ho rahe hain...")

    total = len(candidates)
    for idx, (_, stock) in enumerate(candidates.iterrows()):
        sym = stock["TRADING_SYMBOL"]
        progress.progress((idx + 1) / total, text=f"Checking {sym} ({idx + 1}/{total})...")
        try:
            df = historical_data(state.token, stock["CODE"])
            df = add_indicators(df)
            res = predict(df)
            latest = df.iloc[-1]

            best_opt, _ = build_option_chain_recommendation(
                symbol=sym,
                spot=float(res["entry"]),
                direction=res["direction"] if res["direction"] != "Sideways" else "Bullish",
                capital=capital,
                atr=float(latest["ATR"]) if pd.notna(latest["ATR"]) else None,
            )

            # Momentum score: probability + volume boost + affordable option bonus
            vol_ratio = float(latest["VolumeRatio"]) if pd.notna(latest["VolumeRatio"]) else 1.0
            dir_bonus = 20 if res["direction"] in ("Bullish", "Bearish") else 0
            fit_bonus = 15 if best_opt["FitsCapital"] else 0
            score = res["probability"] + min(vol_ratio * 10, 20) + dir_bonus + fit_bonus

            results.append({
                "score": score,
                "symbol": sym,
                "label": stock["LABEL"],
                "code": stock["CODE"],
                "result": res,
                "data": df,
                "best_option": best_opt,
                "vol_ratio": round(vol_ratio, 2),
                "rsi": round(float(latest["RSI"]), 1) if pd.notna(latest["RSI"]) else 50.0,
            })
        except Exception:
            continue

    progress.empty()
    results.sort(key=lambda x: x["score"], reverse=True)
    return results, (results[0] if results else None)


# ============================================================
# PAGE 1: DASHBOARD (STOCK PREDICTION + CAPITAL AUTO-SCAN)
# ============================================================
if page == "Dashboard (Stock Prediction)":
    st.title("MarketMind AI — Dashboard & Prediction")

    # Quick stats bar at the top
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

    # Step 2: Predict button RIGHT BELOW Capital
    if st.button(
        "🚀 Predict Best Moving Stock & Option Chain",
        type="primary",
        use_container_width=True,
    ):
        scan_results, top_pick = scan_moving_stocks(capital=capital, max_scan=10)
        state.scan_results = scan_results
        if top_pick:
            state.last_prediction = {
                "result": top_pick["result"],
                "data": top_pick["data"],
                "label": top_pick["label"],
                "code": top_pick["code"],
                "symbol": top_pick["symbol"],
            }
            # Save top pick to DB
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
        st.subheader("🔥 Scanned Momentum Stocks Ranking")
        rows = []
        for item in state.scan_results:
            opt = item["best_option"]
            rows.append({
                "Stock": item["symbol"],
                "Direction": item["result"]["direction"],
                "Prob %": item["result"]["probability"],
                "Spot (₹)": item["result"]["entry"],
                "Vol Ratio": item["vol_ratio"],
                "RSI": item["rsi"],
                "Option Strike": opt["Strike"],
                "Est. Prem (₹)": opt["Est. Premium (₹)"],
                "1 Lot Cost (₹)": opt["1 Lot Cost (₹)"],
                "Entry / SL / T1": f"{opt['Entry (₹)']} / {opt['Stop Loss (₹)']} / {opt['Target 1 (₹)']}",
                "Fits Capital": "✅ Yes" if opt["FitsCapital"] else "❌ No",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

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

    # Display active prediction (either auto-scanned top pick or manually selected stock)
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
