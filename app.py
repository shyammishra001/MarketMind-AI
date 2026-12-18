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

    page = st.radio(
        "Menu",
        [
            "Dashboard",
            "Stock Prediction",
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
    st.error(str(error))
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
        height=450,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=20, b=10),
    )

    st.plotly_chart(fig, use_container_width=True)


def display_prediction(record):
    result = record["result"]
    df = record["data"]
    latest = df.iloc[-1]

    st.subheader(record["label"])

    price_panel(record["code"])

    st.caption(
        "Analysis base: "
        + latest["Time"].strftime("%d %b %Y")
        + " ka completed daily candle."
    )

    st.subheader("Next Trading Session Forecast")

    direction = result["direction"]

    if direction == "Bullish":
        st.success("Probable Up Move")
    elif direction == "Bearish":
        st.error("Probable Down Move")
    else:
        st.warning("Sideways movement ka chance hai.")

    a, b, c = st.columns(3)

    a.metric("Bullish", f"{result['bullish']}%")
    b.metric("Bearish", f"{result['bearish']}%")
    c.metric("Sideways", f"{result['sideways']}%")

    st.caption(
        "Yeh historical similar patterns ka result hai. "
        "Guaranteed prediction nahi hai."
    )

    st.info(result["reason"])

    if result["direction"] != "Sideways":
        a, b, c, d = st.columns(4)

        a.metric("Reference", f"₹{result['entry']:.2f}")
        b.metric("Stop Loss", f"₹{result['stop_loss']:.2f}")
        c.metric("Target 1", f"₹{result['target1']:.2f}")
        d.metric("Target 2", f"₹{result['target2']:.2f}")

        st.caption(
            "Reference price par theoretical risk reward "
            "1:2 aur 1:3 hai. Actual entry alag ho sakti hai."
        )

        if result["direction"] == "Bullish":
            st.warning(
                f"₹{result['stop_loss']:.2f} ke neeche "
                "bullish setup invalid ho jayega."
            )
        else:
            st.warning(
                f"₹{result['stop_loss']:.2f} ke upar "
                "bearish setup invalid ho jayega."
            )

    st.subheader("Technical Analysis")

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
        "Support 2": "Support2",
        "Resistance 1": "Resistance1",
        "Resistance 2": "Resistance2",
        "Pivot": "Pivot",
        "CPR low": "CPRLow",
        "CPR high": "CPRHigh",
        "52 week high": "High52",
        "52 week low": "Low52",
        "52 week high distance (%)": "HighDistance",
        "52 week low distance (%)": "LowDistance",
    }

    table = []

    for label, field in fields.items():
        value = latest[field]

        table.append({
            "Indicator": label,
            "Value": (
                f"{value:,.2f}"
                if pd.notna(value)
                else "Available nahi hai"
            ),
        })

    st.dataframe(
        pd.DataFrame(table),
        hide_index=True,
        use_container_width=True,
    )

    display_chart(df)

    st.success(
        "Search, prediction aur market data save ho gaya."
    )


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


if page == "Dashboard":
    st.title("Market Dashboard")

    records = db.history()

    completed = records[
        records["status"] == "EVALUATED"
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Searches", len(records))

    col2.metric(
        "Predictions",
        len(records[records["direction"].notna()]),
    )

    col3.metric("Evaluated", len(completed))

    if len(completed):
        accuracy = completed["correct"].astype(float).mean()
        col4.metric("Direction Accuracy", f"{accuracy:.1%}")
    else:
        col4.metric("Direction Accuracy", "N/A")

    st.subheader("Recent Searches")

    if records.empty:
        st.info(
            "Abhi koi search nahi hai. "
            "Stock Prediction mein pehli search karein."
        )
    else:
        st.dataframe(
            records[
                [
                    "created_at",
                    "symbol",
                    "exchange",
                    "direction",
                    "probability",
                    "status",
                ]
            ].head(15),
            hide_index=True,
            use_container_width=True,
        )

    if "last_prediction" in state:
        st.subheader("Last Selected Stock")
        price_panel(state.last_prediction["code"])


elif page == "Stock Prediction":
    st.title("Stock Prediction")

    capital = st.number_input(
        "Capital (₹)",
        min_value=0,
        value=5000,
        step=1000,
        key="capital",
    )

    selected = st.selectbox(
        "Stock name ya symbol search karein",
        master["LABEL"].tolist(),
        index=None,
        placeholder="Stock select karein",
    )

    if st.button(
        "Search & Predict",
        type="primary",
        use_container_width=True,
    ):
        if selected is None:
            st.warning("Pehle stock select karein.")

        else:
            stock = master[
                master["LABEL"] == selected
            ].iloc[0]

            state.pop("last_prediction", None)

            search_id = db.start_search(stock, capital)

            try:
                with st.spinner(
                    "Historical data analyse ho raha hai..."
                ):
                    df = historical_data(
                        state.token,
                        stock["CODE"],
                    )

                    db.evaluate(stock["CODE"], df)

                    df = add_indicators(df)

                    result = predict(df)

                    db.save_prediction(
                        search_id,
                        stock["CODE"],
                        df,
                        result,
                    )

                    state.last_prediction = {
                        "result": result,
                        "data": df,
                        "label": selected,
                        "code": stock["CODE"],
                    }

            except (MarketDataError, ValueError) as error:
                db.fail_search(search_id, str(error))
                st.error(str(error))

            except Exception:
                message = (
                    "Analysis ya database save nahi hua."
                )

                try:
                    db.fail_search(search_id, message)
                except Exception:
                    pass

                st.error(message)

    if "last_prediction" in state:
        record = state.last_prediction

        if record["label"] == selected:
            display_prediction(record)

            price = record["result"]["entry"]
            quantity = int(capital // price)

            st.subheader("Capital Calculation")

            st.metric("Maximum cash shares", quantity)

            st.metric(
                "Reference cost",
                f"₹{quantity * price:,.2f}",
            )

            st.caption(
                "Yeh sirf cash share calculation hai. "
                "Brokerage aur taxes included nahi hain."
            )

            if quantity == 0:
                st.warning(
                    "Selected capital mein ek share bhi "
                    "fit nahi ho raha."
                )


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
            st.warning(
                f"{failed} stocks ka data nahi mila."
            )

    records = db.history()

    completed = records[
        records["status"] == "EVALUATED"
    ].copy()

    if completed.empty:
        st.info(
            "Abhi evaluated predictions available nahi hain."
        )

    else:
        # Avoid counting repeated identical forecasts
        # as independent observations.
        completed = completed.drop_duplicates(
            subset=["code", "base_date", "direction"]
        )

        total = len(completed)

        correct = int(
            completed["correct"].astype(float).sum()
        )

        a, b, c = st.columns(3)

        a.metric("Evaluated", total)
        b.metric("Correct", correct)
        c.metric("Accuracy", f"{correct / total:.1%}")

        summary = (
            completed.groupby("direction")["correct"]
            .agg(["count", "mean"])
            .reset_index()
        )

        summary["mean"] = (
            summary["mean"].astype(float) * 100
        ).round(2)

        summary.columns = [
            "Direction",
            "Predictions",
            "Accuracy %",
        ]

        st.dataframe(
            summary,
            hide_index=True,
            use_container_width=True,
        )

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

        st.caption(
            "Accuracy profit ke barabar nahi hoti. "
            "Charges aur actual execution alag hote hain."
        )
