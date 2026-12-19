from datetime import datetime, timedelta
import json
import os
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import database as db
from api_client import (
    MarketDataError,
    fetch_batch_candles,
    fetch_exact_ltp_quote,
    fetch_full_quotes_batch,
    fetch_intraday_5m_candles,
    fno_master,
    get_fno_option_symbols,
    get_verified_option_setup,
    historical_data,
    instrument_master,
    latest_minute,
    summarize_option_chain_oi,
    validate_token,
)
from indicators import add_indicators
from learning_engine import predict
from momentum_blast import (
    backtest_strategies_last_week,
    compute_intraday_features,
    evaluate_momentum_blast,
    get_stock_sector,
    is_in_momentum_window,
    quick_intraday_rank_score,
)
from option_engine import TOP_FNO_WATCHLIST


IST = ZoneInfo("Asia/Kolkata")
SESSION_FILE = ".marketmind_session.json"

st.set_page_config(
    page_title="MarketMind AI — Senior RA Desk",
    page_icon="📈",
    layout="wide",
)

state = st.session_state


def now():
    return datetime.now(IST)


def next_token_expiry(login_dt):
    """INDstocks access tokens expire at 07:00 AM IST the following day."""
    cutoff = login_dt.replace(hour=7, minute=0, second=0, microsecond=0)
    if login_dt >= cutoff:
        cutoff += timedelta(days=1)
    return cutoff


def save_local_session(token, login_time):
    try:
        with open(SESSION_FILE, "w", encoding="utf-8") as f:
            json.dump({"token": token, "login_time": login_time.isoformat()}, f)
    except Exception:
        pass


def clear_local_session():
    try:
        if os.path.exists(SESSION_FILE):
            os.remove(SESSION_FILE)
    except Exception:
        pass


def load_local_session():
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
        if now() >= next_token_expiry(login_time):
            clear_local_session()
            return False
        validate_token(token)
        state.token = token
        state.login_time = login_time
        return True
    except Exception:
        clear_local_session()
        return False


def logout():
    clear_local_session()
    state.clear()


def check_session():
    if "token" not in state or "login_time" not in state:
        if not load_local_session():
            return False
    if now() >= next_token_expiry(state.login_time):
        logout()
        return False
    return True


if not check_session():
    left, center, right = st.columns([1, 2, 1])
    with center:
        st.title("MarketMind AI — Senior RA Desk")
        st.caption("Official INDstocks API • 1-Second 200+ F&O Full Quotes Scan • Exact Lot & Live Option Chain")

        with st.form("login", clear_on_submit=True):
            token = st.text_input("INDmoney / INDstocks Access Token", type="password")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)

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
    st.error("Database connect nahi hua. Search record save nahi ho sakta.")
    st.stop()


with st.sidebar:
    st.title("MarketMind AI")
    st.success("Login verified (auto-saved)")
    st.caption("Login: " + state.login_time.strftime("%d %b %Y, %I:%M %p"))
    expiry = next_token_expiry(state.login_time)
    st.caption("Token expiry: " + expiry.strftime("%d %b %Y, %I:%M %p IST"))

    win_status = "🟢 Active Momentum Window" if is_in_momentum_window(now()) else "🟡 Off-Peak (Best: 9:30–11:30 / 1:30–2:45)"
    st.caption(win_status)

    if db.is_persistent_cloud_db():
        st.success("🗄️ Cloud DB Connected (Permanent Memory)")
    else:
        st.warning("⚠️ Local SQLite mode: GitHub update ke baad Streamlit Cloud local file reset karta hai. Permanent memory ke liye Streamlit Secrets mein DATABASE_URL daalein ya neeche se Backup download karein.")

    page = st.radio(
        "Menu",
        [
            "Dashboard (Stock Prediction)",
            "Saved Signals & History",
            "Paper Trade Lab (Zero Risk)",
            "1-Week Strategy Backtest Lab",
            "Performance",
        ],
    )

    if st.button("Refresh F&O Master", use_container_width=True):
        state.pop("fno_master", None)
        state.pop("fno_master_date", None)
        st.rerun()

    st.download_button(
        "💾 Download Memory Backup (JSON)",
        data=db.export_backup_json(),
        file_name="marketmind_memory_backup.json",
        mime="application/json",
        use_container_width=True,
    )
    uploaded_bak = st.file_uploader("Restore Memory Backup", type=["json"], label_visibility="collapsed")
    if uploaded_bak is not None:
        try:
            cnt = db.import_backup_json(uploaded_bak.getvalue())
            st.success(f"{cnt} saved records restore ho gaye!")
        except Exception:
            st.error("Backup file valid nahi hai.")

    st.button("Logout", on_click=logout, use_container_width=True)


# Load Equity Master & F&O Master (NEVER cache empty fno_df!)
try:
    if "master" not in state or state.get("master_date") != now().date():
        with st.spinner("NSE Stock Master load ho rahi hai..."):
            state.master = instrument_master(state.token)
            state.master_date = now().date()
    master = state.master

    if "fno_master" not in state or state.get("fno_master_date") != now().date() or state.fno_master.empty:
        with st.spinner("INDstocks NSE F&O Master (SYMBOL_NAME & LOT_UNITS) load ho rahi hai..."):
            loaded_fno = fno_master(state.token)
            if not loaded_fno.empty:
                state.fno_master = loaded_fno
                state.fno_master_date = now().date()
            else:
                state.fno_master = pd.DataFrame()
    fno_df = state.fno_master

except MarketDataError as error:
    st.error(str(error))
    if "expire" in str(error).lower() or "invalid" in str(error).lower():
        logout()
    st.stop()
except Exception as err:
    st.error(f"Master load error: {err}")
    fno_df = state.get("fno_master", pd.DataFrame())


@st.fragment(run_every="15s")
def price_panel(code):
    if not check_session():
        st.rerun()
    try:
        latest = latest_minute(state.token, code)
        age = (now() - latest["Time"].to_pydatetime()).total_seconds()
        st.metric("Live Spot Price", f"₹{latest['Close']:,.2f}")
        st.caption(latest["Time"].strftime("%d %b %Y, %I:%M:%S %p IST"))
        if age > 180:
            st.caption("⚠️ Market band hai ya latest tick delay par hai.")
    except MarketDataError as error:
        st.warning(str(error))


def display_chart(df):
    if df is None or df.empty:
        return
    recent = df.tail(100)
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=recent["Time"], open=recent["Open"], high=recent["High"],
            low=recent["Low"], close=recent["Close"], name="Price",
        )
    )
    for name, color in [("EMA9", "#00C896"), ("EMA21", "#FFB020"), ("EMA50", "#638BFF")]:
        if name in recent.columns:
            fig.add_trace(
                go.Scatter(x=recent["Time"], y=recent[name], name=name, line={"color": color, "width": 1.5})
            )
    fig.update_layout(height=380, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)


def style_ranking_table(df):
    """Bullish (CE) = Green, Bearish (PE) = Red, transparency scaled 0%->100% by Score %."""
    def row_style(row):
        direction = str(row.get("Direction", ""))
        prob = float(row.get("Score %", 0) or 0)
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


def display_action_card(symbol, code, direction, blast_info, best, chain_df, capital, err_msg=None):
    if not best:
        st.warning(f"⚠️ {symbol} ka LIVE Option Chain verify nahi hua: {err_msg or 'No live data'}")
        return

    tier = blast_info.get("tier", "ACTIVE") if blast_info else "ACTIVE"
    conf = blast_info.get("hybrid_score_pct", 0.0) if blast_info else 0.0

    if direction == "Bullish":
        st.success(f"🟢 **BUY CALL ({tier}) — {symbol} {best['Strike']} ({best['Expiry']})** | Confidence: **{conf:.1f}%**")
    else:
        st.error(f"🔴 **BUY PUT ({tier}) — {symbol} {best['Strike']} ({best['Expiry']})** | Confidence: **{conf:.1f}%**")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Option Strike", best["Strike"], f"Delta {best['Est. Delta']:.2f}")
    c2.metric("LIVE Entry (LTP)", f"₹{best['Entry (₹)']:.2f}", best["PriceSource"])
    c3.metric("Stop Loss (%)", f"₹{best['Stop Loss (₹)']:.2f}", f"-{best['SL %']:.1f}%")
    c4.metric(
        "Target 1 / Target 2",
        f"₹{best['Target 1 (₹)']:.2f} (+{best['T1 %']:.0f}%)",
        f"T2: ₹{best['Target 2 (₹)']:.2f} (+{best['T2 %']:.0f}%)",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Exact Lot Size", f"{best['Lot Size']}", best["Lot Source"])
    c6.metric("1 Lot Cost", f"₹{best['1 Lot Cost (₹)']:,.1f}")
    c7.metric("Max Risk (1 Lot)", f"-₹{best['Max Loss 1 Lot (₹)']:,.1f}")
    c8.metric("Target 1 Profit (1 Lot)", f"+₹{best['Target1 Profit 1 Lot (₹)']:,.1f}", f"T2: +₹{best.get('Target2 Profit 1 Lot (₹)', 0):,.0f}")

    trail_price = round(best["Entry (₹)"] * 1.25, 2)
    st.info(
        f"**📋 RA Execution Plan:** Entry **₹{best['Entry (₹)']:.2f}** | "
        f"SL **₹{best['Stop Loss (₹)']:.2f}** (-{best['SL %']:.1f}%) | "
        f"Price **₹{trail_price:.2f} (+25%)** cross karte hi SL ko **Cost (₹{best['Entry (₹)']:.2f})** par trail kar dein | "
        f"T1 **₹{best['Target 1 (₹)']:.2f}** par profit book karein | "
        f"⏱️ **20–30 min** mein follow-through na aaye to exit karein."
    )

    if blast_info:
        if blast_info.get("short_covering_bonus"):
            st.success("🚀 BONUS TRIGGER: Short Covering Blast (ATM/OTM Call Unwinding ≤ -5% while price rising!)")
        if blast_info.get("long_unwinding_bonus"):
            st.error("💥 BONUS TRIGGER: Long Unwinding Crash (ATM/OTM Put Unwinding ≤ -5% while price falling!)")
        if blast_info.get("traps"):
            for trap in blast_info["traps"]:
                st.error(f"⛔ TRAP ALERT: {trap}")

    b_col1, b_col2 = st.columns([1, 1])
    with b_col1:
        btn_key = f"paper_{symbol}_{best['Strike']}_{best['Expiry']}"
        if st.button("📝 Paper Trade Log Karein (₹0 Risk Live Test)", key=btn_key, use_container_width=True):
            db.add_paper_trade(
                symbol=symbol, contract_symbol=best["TradingSymbol"],
                contract_code=best.get("ContractCode", ""), expiry=best["Expiry"],
                direction=direction, strike=best["Strike"], lot_size=best["Lot Size"],
                entry=best["Entry (₹)"], sl=best["Stop Loss (₹)"],
                t1=best["Target 1 (₹)"], t2=best["Target 2 (₹)"],
                notes=f"Tier: {tier} | Conf: {conf:.1f}%",
            )
            st.success(f"Paper Trade saved: {best['TradingSymbol']} @ ₹{best['Entry (₹)']:.2f} (Lot {best['Lot Size']}).")
    with b_col2:
        cap_txt = "✅ Yes" if best["FitsCapital"] else f"⚠️ Needs ₹{best['1 Lot Cost (₹)']:,.0f}"
        st.caption(
            f"OI: **{best['OI']:,}** (Chg: {best.get('OI Chg', 0):+,}) | Vol: **{best['Volume']:,}** | IV: **{best['IV']}%** | "
            f"Capital Fit: {cap_txt}"
        )

    if blast_info and blast_info.get("breakdown"):
        with st.expander("📊 100% Normalized Momentum Blast Breakdown (All 6 Factors)"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("15m Move %", f"{blast_info.get('ret_15m_pct', 0):+.2f}%", f"Target ≥ {blast_info.get('strong_15m_thr_pct', 0.4):.2f}%")
            m2.metric("5m Volume Shock", f"{blast_info.get('vol_ratio_5m', 0):.1f}x")
            m3.metric("Spot vs VWAP", f"{blast_info.get('vwap_dist_pct', 0):+.2f}%", f"VWAP ₹{blast_info.get('vwap', 0):.2f}")
            m4.metric(f"Sector ({blast_info.get('sector', '')})", f"{blast_info.get('sector_chg_pct', 0):+.2f}%")
            bd_df = pd.DataFrame([{"Factor": k, "Weight Earned (%)": v} for k, v in blast_info["breakdown"].items()])
            st.dataframe(bd_df, hide_index=True, use_container_width=True)

    with st.expander("🔍 Verify Raw Exchange Contract Details (INDstocks Master)"):
        st.write({
            "Trading Symbol": best.get("TradingSymbol", ""),
            "Expiry Date": best.get("Expiry", ""),
            "Strike": best.get("Strike", ""),
            "Verified Lot Size": best.get("Lot Size", ""),
            "Lot Size Source": best.get("Lot Source", ""),
            "Option Scrip Code": best.get("ContractCode", ""),
            "Price Source": best.get("PriceSource", ""),
        })

    if chain_df is not None and not chain_df.empty:
        with st.expander("Full LIVE Option Chain Strikes (INDstocks API)"):
            display_cols = [
                "Strike", "Live LTP (₹)", "Est. Delta", "Lot Size",
                "1 Lot Cost (₹)", "Stop Loss (₹)", "Target 1 (₹)", "Target 2 (₹)",
                "Volume", "OI", "OI Chg", "IV",
            ]
            st.dataframe(chain_df[display_cols], hide_index=True, use_container_width=True)


def display_prediction(record, capital):
    result = record["result"]
    df = record["data"]
    latest = df.iloc[-1]
    symbol = record["symbol"]
    blast_info = record.get("blast_info")

    st.subheader(record["label"])
    price_panel(record["code"])

    active_dir = blast_info["blast_direction"] if (blast_info and not blast_info.get("is_trapped")) else result["direction"]

    display_action_card(
        symbol=symbol, code=record["code"], direction=active_dir,
        blast_info=blast_info, best=record.get("best_option"),
        chain_df=record.get("option_chain_df"), capital=capital,
        err_msg=record.get("opt_err"),
    )

    st.caption(f"Daily Trend Confirmation ({latest['Time'].strftime('%d %b %Y')}): {result['reason']}")

    with st.expander("Technical Indicators & Chart"):
        fields = {
            "Previous close": "Close", "RSI": "RSI", "EMA 9": "EMA9", "EMA 21": "EMA21",
            "EMA 50": "EMA50", "Volume ratio": "VolumeRatio", "ATR %": "ATRPercent",
            "Support 1": "Support1", "Resistance 1": "Resistance1", "Pivot": "Pivot",
        }
        table = [
            {"Indicator": label, "Value": f"{latest[field]:,.2f}" if field in latest and pd.notna(latest[field]) else "N/A"}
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


def scan_all_fno_live(capital):
    """
    SUPER-FAST OFFICIAL INDSTOCKS 200+ F&O SCANNER:
    Step 1 (1 SINGLE API CALL, <1 sec!):
        Calls official GET /market/quotes/full for ALL 200+ NSE F&O stocks at once!
        Gets live_price, open, high, low, prev_close, volume, day % change, and sector for ALL 200+ stocks
        with ZERO rate-limit (429) risk!
    Step 2 (Top 16 active non-exhausted movers):
        Fetches 5-min intraday candles + Daily candles (batched 5/call, respectful 5 req/sec pacing)
        + Official GET /market/option-chain (with real `previous_oi` OI change + exact `LOT_UNITS` / Search API lot_size!).
    Step 3:
        Saves ALL top verified signals to `scan_signals` memory table and returns Top 8 ranked setups!
    """
    nse_master = master[master["EXCH"] == "NSE"].drop_duplicates("TRADING_SYMBOL").copy()
    fno_syms = get_fno_option_symbols(fno_df)

    candidates = pd.DataFrame()
    if fno_syms:
        candidates = nse_master[nse_master["TRADING_SYMBOL"].str.upper().isin(fno_syms)]
    if candidates.empty:
        candidates = nse_master[nse_master["TRADING_SYMBOL"].str.upper().isin(TOP_FNO_WATCHLIST)]

    if candidates.empty:
        return [], None, {"scanned": 0, "reason": "F&O master empty hai."}

    codes = candidates["CODE"].tolist()
    code_to_row = {row["CODE"]: row for _, row in candidates.iterrows()}

    progress = st.progress(0.08, text=f"Step 1/3: 1-Click Live Full Quotes fetching for all {len(codes)} NSE F&O stocks...")

    # STEP 1: Official /market/quotes/full — ALL 200+ stocks in ONE fast call!
    quotes_map = fetch_full_quotes_batch(state.token, codes)
    if not quotes_map:
        progress.empty()
        return [], None, {"scanned": len(codes), "reason": "Full Quotes API se live data nahi mila."}

    sector_moves = {}
    quote_ranked = []

    for code, q in quotes_map.items():
        if code not in code_to_row:
            continue
        sym = code_to_row[code]["TRADING_SYMBOL"]
        try:
            ltp = float(q.get("live_price") or q.get("last_price") or q.get("close") or 0)
            prev_c = float(q.get("prev_close") or q.get("previous_close") or q.get("day_open") or q.get("open") or ltp)
            day_open = float(q.get("day_open") or q.get("open") or prev_c)
            day_high = float(q.get("day_high") or q.get("high") or ltp)
            day_low = float(q.get("day_low") or q.get("low") or ltp)
            vol = float(q.get("volume") or 0)
        except (TypeError, ValueError):
            continue

        if ltp <= 0 or prev_c <= 0:
            continue

        chg_pct = ((ltp - prev_c) / prev_c) * 100.0
        range_pct = ((day_high - day_low) / ltp) * 100.0 if ltp > 0 else 0.0
        sec = str(q.get("sector") or get_stock_sector(sym)).upper()
        sector_moves.setdefault(sec, []).append(chg_pct)

        # Exhaustion Filter: skip stocks already moved > 5.5% today
        if abs(chg_pct) > 5.5:
            continue

        # Score active directional movers with real volume & clean candle position
        pos_in_range = ((ltp - day_low) / max(day_high - day_low, 1e-6))
        dir_guess = "Bullish" if chg_pct >= 0 else "Bearish"
        strength = abs(chg_pct) * 12.0 + range_pct * 4.0 + (np.log10(max(vol, 1.0)) * 3.0)
        if dir_guess == "Bullish" and pos_in_range >= 0.65:
            strength += 10.0
        elif dir_guess == "Bearish" and pos_in_range <= 0.35:
            strength += 10.0

        quote_ranked.append((strength, dir_guess, code, chg_pct, sec))

    sector_avg = {s: float(np.mean(v)) for s, v in sector_moves.items() if v}
    quote_ranked.sort(key=lambda x: x[0], reverse=True)

    # STEP 2: Deep 5-Min + Daily + Official Live Option Chain on Top 16 Active F&O Movers
    top_16 = quote_ranked[:16]
    top_codes = [x[2] for x in top_16]

    end_dt = now()
    progress.progress(0.30, text=f"Step 2/3: Top {len(top_codes)} Active F&O Movers ka 5-Min & Daily data load ho raha hai...")
    map_5m = fetch_batch_candles(state.token, top_codes, end_dt - timedelta(days=6), end_dt, interval="5minute", batch_size=5)
    daily_map = fetch_batch_candles(state.token, top_codes, end_dt - timedelta(days=365), end_dt, interval="1day", batch_size=5)

    results = []
    trapped_backup = []
    last_err = ""
    t_len = max(1, len(top_16))

    for i, (strength, q_dir, code, q_chg, sec_name) in enumerate(top_16):
        stock = code_to_row[code]
        sym = stock["TRADING_SYMBOL"]
        progress.progress(
            0.45 + (i + 1) / t_len * 0.55,
            text=f"Step 3/3: Official Option Chain, OI Change & Exact Lot Size — {sym} ({i + 1}/{t_len})...",
        )

        df_5m = map_5m.get(code)
        intra_feat = compute_intraday_features(df_5m)
        if intra_feat:
            _, q_dir_5m = quick_intraday_rank_score(intra_feat)
            if q_dir_5m in ("Bullish", "Bearish"):
                q_dir = q_dir_5m

        df_daily = daily_map.get(code)
        if df_daily is not None and len(df_daily) >= 80:
            try:
                df_ind = add_indicators(df_daily)
                daily_res = predict(df_ind)
                daily_row = df_ind.iloc[-1]
            except Exception:
                df_ind = df_daily
                spot_ref = intra_feat["close"] if intra_feat else float(df_daily.iloc[-1]["Close"])
                daily_res = {"direction": q_dir, "probability": 55.0, "bullish": 55.0, "bearish": 45.0, "sideways": 0.0, "entry": spot_ref, "stop_loss": spot_ref, "target1": spot_ref, "target2": spot_ref, "reason": "Live Intraday Momentum."}
                daily_row = None
        else:
            df_ind = df_5m if df_5m is not None else pd.DataFrame()
            spot_ref = intra_feat["close"] if intra_feat else 0.0
            daily_res = {"direction": q_dir, "probability": 55.0, "bullish": 55.0, "bearish": 45.0, "sideways": 0.0, "entry": spot_ref, "stop_loss": spot_ref, "target1": spot_ref, "target2": spot_ref, "reason": "Live Intraday Momentum."}
            daily_row = None

        best_opt, chain_df, opt_err = get_verified_option_setup(
            state.token, fno_df, sym, code, q_dir, capital, strike_count=5
        )
        if not best_opt:
            last_err = opt_err or last_err
            continue

        spot_now = intra_feat["close"] if intra_feat else float(daily_res["entry"])
        oi_sum = summarize_option_chain_oi(best_opt.get("RawChainData"), spot_now)
        prev_snap = db.get_previous_oi_snapshot(sym, best_opt["Expiry"])
        if oi_sum.get("valid"):
            db.save_oi_snapshot(
                sym, best_opt["Expiry"], spot_now,
                oi_sum["total_ce_oi"], oi_sum["total_pe_oi"],
                oi_sum["atm_ce_oi"], oi_sum["atm_pe_oi"],
                oi_sum["atm_ce_iv"], oi_sum["atm_pe_iv"],
            )

        sec_chg = sector_avg.get(sec_name, 0.0)
        blast = evaluate_momentum_blast(
            symbol=sym, intraday_feat=intra_feat, daily_row=daily_row,
            daily_pred=daily_res, oi_summary=oi_sum, prev_oi_snap=prev_snap,
            sector_chg_pct=sec_chg,
        )

        final_dir = blast["blast_direction"]
        if final_dir != q_dir and final_dir in ("Bullish", "Bearish"):
            best_opt2, chain_df2, _ = get_verified_option_setup(
                state.token, fno_df, sym, code, final_dir, capital, strike_count=5
            )
            if best_opt2:
                best_opt, chain_df = best_opt2, chain_df2

        delta_ok = (best_opt["Est. Delta"] == 0.0) or (best_opt["Est. Delta"] >= 0.30)
        score_sort = blast["hybrid_score_pct"] + (15 if best_opt["FitsCapital"] else -30) + (8 if delta_ok else -10)

        entry_item = {
            "score": score_sort,
            "display_score": round(float(blast["hybrid_score_pct"]), 1),
            "direction": final_dir,
            "tier": blast["tier"],
            "symbol": sym,
            "label": stock["LABEL"],
            "code": stock["CODE"],
            "result": daily_res,
            "data": df_ind,
            "blast_info": blast,
            "best_option": best_opt,
            "option_chain_df": chain_df,
            "fits_capital": best_opt["FitsCapital"],
        }

        if blast["is_trapped"]:
            trapped_backup.append(entry_item)
        else:
            results.append(entry_item)

    progress.empty()

    pool = results if results else trapped_backup
    fitting = [r for r in pool if r["fits_capital"]]
    final_list = fitting if fitting else pool
    final_list.sort(key=lambda x: (x["display_score"], x["score"]), reverse=True)
    final_list = final_list[:8]

    # Save ALL top scanned signals automatically into database memory!
    if final_list:
        db.save_scan_signals(final_list, capital)

    stats = {
        "scanned": len(codes),
        "quotes_received": len(quotes_map),
        "active_movers": len(quote_ranked),
        "verified_clean": len(results),
        "capital_fit": len(fitting),
        "reason": "" if final_list else (last_err or "Live Option Chain match nahi hua."),
    }
    return final_list, (final_list[0] if final_list else None), stats


# ============================================================
# PAGE 1: DASHBOARD (EXECUTIVE RA DESK)
# ============================================================
if page == "Dashboard (Stock Prediction)":
    st.title("MarketMind AI — Senior RA Live Desk")
    st.caption("Official INDstocks 1-Call Full Quotes Scan (200+ F&O) • Real OI Change • Exact Exchange Lot • Pure % SL & Targets")

    records = db.history()
    saved_sigs = db.list_scan_signals(500)
    completed = records[records["status"] == "EVALUATED"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Saved Scan Signals", len(saved_sigs))
    k2.metric("Manual Searches", len(records))
    k3.metric("Evaluated", len(completed))
    k4.metric("Accuracy", f"{completed['correct'].astype(float).mean():.1%}" if len(completed) else "N/A")

    st.divider()

    capital = st.number_input("💰 Apna Capital Dalein (₹)", min_value=500, value=10000, step=1000, key="capital")

    if st.button("🚀 Scan All 200+ F&O & Find Best Option Trade", type="primary", use_container_width=True):
        try:
            scan_results, top_pick, scan_stats = scan_all_fno_live(capital=capital)
            state.scan_results = scan_results
            state.top_pick = top_pick
            state.scan_stats = scan_stats
            if top_pick:
                state.last_prediction = {
                    "result": top_pick["result"],
                    "data": top_pick["data"],
                    "label": top_pick["label"],
                    "code": top_pick["code"],
                    "symbol": top_pick["symbol"],
                    "blast_info": top_pick["blast_info"],
                    "best_option": top_pick["best_option"],
                    "option_chain_df": top_pick["option_chain_df"],
                }
                try:
                    stock_row = master[master["CODE"] == top_pick["code"]].iloc[0]
                    sid = db.start_search(stock_row, capital)
                    db.save_prediction(sid, top_pick["code"], top_pick["data"], top_pick["result"])
                except Exception:
                    pass
            else:
                diag = scan_stats or {}
                st.warning(
                    f"Scan complete hua par koi final setup nahi mila. Reason: {diag.get('reason', 'Unknown')} "
                    f"(Scanned F&O: {diag.get('scanned', 0)} | Quotes: {diag.get('quotes_received', 0)} | Movers: {diag.get('active_movers', 0)})"
                )
        except MarketDataError as err:
            st.error(str(err))

    if state.get("scan_results"):
        stats = state.get("scan_stats") or {}
        st.subheader("🔥 Top Verified Live F&O Picks (Confidence % High → Low)")
        if stats:
            st.caption(
                f"All F&O Scanned: {stats.get('quotes_received', 0)}/{stats.get('scanned', 0)} | "
                f"Active Movers: {stats.get('active_movers', 0)} | "
                f"Option Chain Verified: {stats.get('verified_clean', 0)} | "
                f"Capital-Fit: {stats.get('capital_fit', 0)} (Auto-Saved in Memory ✅)"
            )

        rows = []
        for item in state.scan_results:
            opt = item["best_option"]
            rows.append({
                "Stock": item["symbol"],
                "Grade": item["tier"],
                "Direction": item["direction"],
                "Score %": round(float(item["display_score"]), 1),
                "Option Strike": opt["Strike"],
                "Entry (₹)": round(float(opt["Entry (₹)"]), 2),
                "SL (₹)": f"{opt['Stop Loss (₹)']:.2f} (-{opt['SL %']:.0f}%)",
                "Target 1 (₹)": f"{opt['Target 1 (₹)']:.2f} (+{opt['T1 %']:.0f}%)",
                "Lot": int(opt["Lot Size"]),
                "1 Lot Cost (₹)": round(float(opt["1 Lot Cost (₹)"]), 1),
            })

        rank_df = pd.DataFrame(rows).sort_values("Score %", ascending=False).reset_index(drop=True)
        styled_df = style_ranking_table(rank_df).format({
            "Score %": "{:.1f}", "Entry (₹)": "{:.2f}", "1 Lot Cost (₹)": "{:.1f}",
        })
        st.dataframe(styled_df, hide_index=True, use_container_width=True)

        pick_syms = [r["symbol"] for r in state.scan_results]
        chosen_pick = st.selectbox("Kisi bhi scanned stock ka full Action Card dekhein:", pick_syms, index=0)
        for item in state.scan_results:
            if item["symbol"] == chosen_pick:
                state.last_prediction = {
                    "result": item["result"], "data": item["data"], "label": item["label"],
                    "code": item["code"], "symbol": item["symbol"], "blast_info": item["blast_info"],
                    "best_option": item["best_option"], "option_chain_df": item["option_chain_df"],
                }
                break

    if "last_prediction" in state:
        st.divider()
        display_prediction(state.last_prediction, capital)

    st.divider()

    st.subheader("🔍 Manual Stock Find Karein")
    selected = st.selectbox(
        "Stock name ya symbol search karein",
        master["LABEL"].tolist(),
        index=None,
        placeholder="Stock select karein (e.g., SWIGGY, AXISBANK, RELIANCE, SBIN)",
    )

    if st.button("Search & Predict Selected Stock", use_container_width=True):
        if selected is None:
            st.warning("Pehle stock select karein.")
        else:
            stock = master[master["LABEL"] == selected].iloc[0]
            state.pop("last_prediction", None)
            search_id = db.start_search(stock, capital)
            try:
                with st.spinner("Live 5-Min Blast + Daily Trend + Official Option Chain verify ho raha hai..."):
                    df = historical_data(state.token, stock["CODE"])
                    db.evaluate(stock["CODE"], df)
                    df = add_indicators(df)
                    result = predict(df)
                    db.save_prediction(search_id, stock["CODE"], df, result)

                    df_5m = fetch_intraday_5m_candles(state.token, stock["CODE"], days=6)
                    intra_feat = compute_intraday_features(df_5m)
                    _, q_dir = quick_intraday_rank_score(intra_feat)
                    use_dir = q_dir if q_dir in ("Bullish", "Bearish") else result["direction"]
                    if use_dir not in ("Bullish", "Bearish"):
                        use_dir = "Bullish" if float(result["bullish"]) >= float(result["bearish"]) else "Bearish"

                    best_opt, chain_df, opt_err = get_verified_option_setup(
                        state.token, fno_df, stock["TRADING_SYMBOL"], stock["CODE"], use_dir, capital, strike_count=5
                    )
                    oi_sum = summarize_option_chain_oi(
                        best_opt.get("RawChainData") if best_opt else None,
                        intra_feat["close"] if intra_feat else float(result["entry"]),
                    )
                    prev_snap = db.get_previous_oi_snapshot(stock["TRADING_SYMBOL"], best_opt["Expiry"]) if best_opt else None
                    blast_info = evaluate_momentum_blast(
                        symbol=stock["TRADING_SYMBOL"], intraday_feat=intra_feat,
                        daily_row=df.iloc[-1], daily_pred=result,
                        oi_summary=oi_sum, prev_oi_snap=prev_snap, sector_chg_pct=0.0,
                    )
                    if best_opt:
                        db.save_scan_signals([{
                            "symbol": stock["TRADING_SYMBOL"], "direction": use_dir,
                            "tier": blast_info.get("tier", "MANUAL"),
                            "display_score": blast_info.get("hybrid_score_pct", result["probability"]),
                            "best_option": best_opt,
                        }], capital)

                    state.last_prediction = {
                        "result": result, "data": df, "label": selected,
                        "code": stock["CODE"], "symbol": stock["TRADING_SYMBOL"],
                        "blast_info": blast_info, "best_option": best_opt,
                        "option_chain_df": chain_df, "opt_err": opt_err,
                    }
                    st.rerun()
            except (MarketDataError, ValueError) as error:
                db.fail_search(search_id, str(error))
                st.error(str(error))
            except Exception as exc:
                message = f"Analysis ya database save nahi hua: {exc}"
                try:
                    db.fail_search(search_id, message)
                except Exception:
                    pass
                st.error(message)


# ============================================================
# PAGE 2: SAVED SIGNALS & SEARCH HISTORY (MEMORY BANK)
# ============================================================
elif page == "Saved Signals & History":
    st.title("🗄️ Saved Signals & Search History (Memory)")

    tab1, tab2 = st.tabs(["🔥 Auto-Saved Scan Signals", "🔍 Manual Search History"])
    with tab1:
        sigs = db.list_scan_signals(500)
        if sigs.empty:
            st.info("Abhi koi saved scan signal nahi hai. Dashboard par scan chalayein.")
        else:
            q_sym = st.text_input("Filter Signal by Stock").strip()
            if q_sym:
                sigs = sigs[sigs["symbol"].str.contains(q_sym, case=False, regex=False, na=False)]
            st.dataframe(sigs, hide_index=True, use_container_width=True)
            st.download_button(
                "Download All Saved Signals CSV",
                sigs.to_csv(index=False).encode("utf-8-sig"),
                file_name="marketmind_saved_signals.csv",
                mime="text/csv",
            )
    with tab2:
        records = db.history()
        if records.empty:
            st.info("Abhi koi search record nahi hai.")
        else:
            query = st.text_input("Stock filter").strip()
            if query:
                records = records[records["symbol"].str.contains(query, case=False, regex=False, na=False)]
            st.dataframe(records.drop(columns=["snapshot"]), hide_index=True, use_container_width=True)
            st.download_button(
                "Download Search History CSV",
                records.to_csv(index=False).encode("utf-8-sig"),
                file_name="marketmind_history.csv",
                mime="text/csv",
            )


# ============================================================
# PAGE 3: PAPER TRADE LAB (ZERO-RISK LIVE VERIFICATION)
# ============================================================
elif page == "Paper Trade Lab (Zero Risk)":
    st.title("📝 Paper Trade Lab (Live Market Zero-Risk Testing)")
    st.caption("Real paisa lagane se pehle live market mein signals aur P&L yahan test karein.")

    pt_df = db.list_paper_trades()
    if pt_df.empty:
        st.info("Abhi koi paper trade nahi hai. Dashboard par Action Card ke neeche 'Paper Trade Log Karein' dabakar test shuru karein.")
    else:
        open_trades = pt_df[pt_df["status"] == "OPEN"]
        closed_trades = pt_df[pt_df["status"] != "OPEN"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Open Paper Trades", len(open_trades))
        m2.metric("Closed Paper Trades", len(closed_trades))
        total_pnl = float(closed_trades["pnl_rupees"].fillna(0).sum()) if not closed_trades.empty else 0.0
        m3.metric("Closed Paper P&L (₹)", f"₹{total_pnl:,.1f}")

        if not open_trades.empty:
            st.subheader("Active Open Paper Trades (Live LTP Check)")
            if st.button("🔄 Refresh Live LTP & Check SL/Target", type="primary"):
                for _, row in open_trades.iterrows():
                    code = row.get("contract_code", "")
                    if not code:
                        continue
                    try:
                        live_p, _ = fetch_exact_ltp_quote(state.token, code)
                        if live_p and live_p > 0:
                            if live_p <= float(row["stop_loss"]) or live_p >= float(row["target1"]):
                                db.close_paper_trade(row["id"], live_p)
                    except Exception:
                        continue
                st.rerun()

            for _, row in open_trades.iterrows():
                c1, c2, c3 = st.columns([4, 2, 1])
                c1.write(
                    f"**#{row['id']} {row['contract_symbol']}** | Lot: {row['lot_size']} | "
                    f"Entry: ₹{row['entry_price']:.2f} | SL: ₹{row['stop_loss']:.2f} | T1: ₹{row['target1']:.2f}"
                )
                manual_exit = c2.number_input(
                    "Exit Price (₹)", min_value=0.05, value=float(row["entry_price"]), step=0.05, key=f"exit_{row['id']}"
                )
                if c3.button("Close", key=f"close_{row['id']}"):
                    db.close_paper_trade(row["id"], manual_exit)
                    st.rerun()

        st.subheader("All Paper Trades Log")
        st.dataframe(pt_df, hide_index=True, use_container_width=True)


# ============================================================
# PAGE 4: 1-WEEK REAL STRATEGY BACKTEST LAB
# ============================================================
elif page == "1-Week Strategy Backtest Lab":
    st.title("🧪 1-Week Live Strategy Backtest Comparator")
    st.caption("Pichhle 7 din ke REAL INDstocks 5-minute aur daily data par Volatility-Normalized % strategies ka test.")

    test_count = st.slider("Kitne top liquid F&O stocks par 1-week backtest chalana hai?", 5, 25, 12)
    if st.button("▶️ Run Real 1-Week Backtest (INDstocks Live 5m Data)", type="primary", use_container_width=True):
        nse_master = master[master["EXCH"] == "NSE"].drop_duplicates("TRADING_SYMBOL").copy()
        sample_df = nse_master[nse_master["TRADING_SYMBOL"].isin(TOP_FNO_WATCHLIST)].head(test_count)

        stock_5m_map = {}
        stock_daily_map = {}
        prog = st.progress(0, text="Pichhle 7 din ka 5-minute data fetch ho raha hai...")
        total = max(1, len(sample_df))
        for idx, (_, row) in enumerate(sample_df.iterrows()):
            sym = row["TRADING_SYMBOL"]
            prog.progress((idx + 1) / total, text=f"Fetching 1-week 5m & daily data: {sym} ({idx + 1}/{total})...")
            try:
                d_df = historical_data(state.token, row["CODE"])
                d_df = add_indicators(d_df)
                d_pred = predict(d_df)
                stock_daily_map[sym] = d_pred
                m5_df = fetch_intraday_5m_candles(state.token, row["CODE"], days=8)
                if not m5_df.empty:
                    stock_5m_map[sym] = m5_df
            except Exception:
                continue
        prog.empty()

        summary_df, trades_df = backtest_strategies_last_week(stock_5m_map, stock_daily_map)
        if summary_df.empty:
            st.warning("Is 1-week window mein enough 5-minute data ya signals nahi mile.")
        else:
            st.subheader("📊 1-Week Real Data Comparison Table")
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
            with st.expander("All Individual 1-Week Backtest Signals"):
                st.dataframe(trades_df, hide_index=True, use_container_width=True)


# ============================================================
# PAGE 5: PERFORMANCE
# ============================================================
elif page == "Performance":
    st.title("Prediction Performance")
    if st.button("Check Actual Results", type="primary"):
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
        completed = completed.drop_duplicates(subset=["code", "base_date", "direction"])
        total = len(completed)
        correct = int(completed["correct"].astype(float).sum())
        a, b, c = st.columns(3)
        a.metric("Evaluated", total)
        b.metric("Correct", correct)
        c.metric("Accuracy", f"{correct / total:.1%}")

        summary = completed.groupby("direction")["correct"].agg(["count", "mean"]).reset_index()
        summary["mean"] = (summary["mean"].astype(float) * 100).round(2)
        summary.columns = ["Direction", "Predictions", "Accuracy %"]
        st.dataframe(summary, hide_index=True, use_container_width=True)

        st.subheader("Prediction vs Actual Result")
        st.dataframe(
            completed[
                [
                    "symbol", "base_date", "direction", "actual_date",
                    "actual_direction", "actual_close", "target_hit", "stop_hit", "outcome",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
