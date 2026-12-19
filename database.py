import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")


def get_database_url():
    """Read DATABASE_URL from env OR Streamlit secrets (so Streamlit Cloud persists data across redeploys!)."""
    url = os.getenv("DATABASE_URL")
    if url:
        return url.strip()
    try:
        import streamlit as st
        if "DATABASE_URL" in st.secrets:
            return str(st.secrets["DATABASE_URL"]).strip()
    except Exception:
        pass
    return None


def is_persistent_cloud_db():
    return bool(get_database_url())


@contextmanager
def connection():
    db_url = get_database_url()
    if db_url:
        import psycopg
        con = psycopg.connect(db_url)
    else:
        con = sqlite3.connect("marketmind.db", timeout=30)

    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def sql(query):
    return query.replace("?", "%s") if get_database_url() else query


def initialize():
    primary_key = (
        "BIGSERIAL PRIMARY KEY"
        if get_database_url()
        else "INTEGER PRIMARY KEY AUTOINCREMENT"
    )

    with connection() as con:
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS searches (
                id {primary_key},
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                exchange TEXT NOT NULL,
                code TEXT NOT NULL,
                capital REAL NOT NULL,
                status TEXT NOT NULL,
                base_date TEXT,
                direction TEXT,
                probability REAL,
                entry REAL,
                stop_loss REAL,
                target1 REAL,
                target2 REAL,
                reason TEXT,
                snapshot TEXT,
                actual_date TEXT,
                actual_close REAL,
                actual_direction TEXT,
                correct INTEGER,
                target_hit INTEGER,
                stop_hit INTEGER,
                outcome TEXT
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS candles (
                code TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open_price REAL,
                high_price REAL,
                low_price REAL,
                close_price REAL,
                volume REAL,
                PRIMARY KEY (code, trade_date)
            )
        """)

        con.execute(f"""
            CREATE TABLE IF NOT EXISTS paper_trades (
                id {primary_key},
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                contract_symbol TEXT NOT NULL,
                contract_code TEXT,
                expiry TEXT,
                direction TEXT NOT NULL,
                strike TEXT NOT NULL,
                lot_size INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                target1 REAL NOT NULL,
                target2 REAL,
                exit_price REAL,
                status TEXT NOT NULL,
                pnl_rupees REAL,
                notes TEXT
            )
        """)

        con.execute(f"""
            CREATE TABLE IF NOT EXISTS oi_snapshots (
                id {primary_key},
                captured_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                expiry TEXT NOT NULL,
                spot REAL,
                total_ce_oi REAL,
                total_pe_oi REAL,
                atm_ce_oi REAL,
                atm_pe_oi REAL,
                atm_ce_iv REAL,
                atm_pe_iv REAL
            )
        """)

        con.execute(f"""
            CREATE TABLE IF NOT EXISTS scan_signals (
                id {primary_key},
                created_at TEXT NOT NULL,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                grade TEXT,
                score_pct REAL,
                option_strike TEXT,
                expiry TEXT,
                entry_ltp REAL,
                stop_loss REAL,
                target1 REAL,
                target2 REAL,
                lot_size INTEGER,
                lot_cost REAL,
                capital REAL
            )
        """)


def save_scan_signals(items, capital):
    """Save EVERY signal generated in a scan so user never loses past scan ratings."""
    if not items:
        return
    now_iso = datetime.now(IST).isoformat(timespec="seconds")
    rows = []
    for item in items:
        opt = item.get("best_option") or {}
        rows.append((
            now_iso,
            str(item.get("symbol", "")),
            str(item.get("direction", "")),
            str(item.get("tier", "")),
            float(item.get("display_score", 0.0)),
            str(opt.get("Strike", "")),
            str(opt.get("Expiry", "")),
            float(opt.get("Entry (₹)", 0.0)),
            float(opt.get("Stop Loss (₹)", 0.0)),
            float(opt.get("Target 1 (₹)", 0.0)),
            float(opt.get("Target 2 (₹)", 0.0)),
            int(opt.get("Lot Size", 0)),
            float(opt.get("1 Lot Cost (₹)", 0.0)),
            float(capital),
        ))
    try:
        with connection() as con:
            cur = con.cursor()
            cur.executemany(
                sql("""
                    INSERT INTO scan_signals (
                        created_at, symbol, direction, grade, score_pct,
                        option_strike, expiry, entry_ltp, stop_loss,
                        target1, target2, lot_size, lot_cost, capital
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """),
                rows,
            )
    except Exception:
        pass


def list_scan_signals(limit=200):
    with connection() as con:
        cur = con.execute(f"SELECT * FROM scan_signals ORDER BY id DESC LIMIT {int(limit)}")
        fields = [column[0] for column in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=fields)


def start_search(stock, capital):
    values = (
        datetime.now(IST).isoformat(timespec="seconds"),
        stock["TRADING_SYMBOL"],
        stock["EXCH"],
        stock["CODE"],
        float(capital),
        "PENDING",
    )
    with connection() as con:
        cur = con.execute(
            sql("""
                INSERT INTO searches (
                    created_at, symbol, exchange, code, capital, status
                )
                VALUES (?, ?, ?, ?, ?, ?)
                RETURNING id
            """),
            values,
        )
        return cur.fetchone()[0]


def fail_search(search_id, message):
    with connection() as con:
        con.execute(
            sql("UPDATE searches SET status = ?, reason = ? WHERE id = ?"),
            ("FAILED", message, search_id),
        )


def save_prediction(search_id, code, df, result):
    latest = df.iloc[-1]
    base_date = latest["Time"].date().isoformat()
    snapshot = json.loads(latest.drop(labels=["Time"]).to_json())
    snapshot["probabilities"] = {
        "bullish": result["bullish"],
        "bearish": result["bearish"],
        "sideways": result["sideways"],
    }
    rows = [
        (
            code,
            row.Time.date().isoformat(),
            float(row.Open),
            float(row.High),
            float(row.Low),
            float(row.Close),
            float(row.Volume),
        )
        for row in df.itertuples()
    ]
    with connection() as con:
        cur = con.cursor()
        cur.executemany(
            sql("""
                INSERT INTO candles (
                    code, trade_date, open_price, high_price, low_price, close_price, volume
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (code, trade_date)
                DO UPDATE SET
                    open_price = excluded.open_price,
                    high_price = excluded.high_price,
                    low_price = excluded.low_price,
                    close_price = excluded.close_price,
                    volume = excluded.volume
            """),
            rows,
        )
        cur.execute(
            sql("""
                UPDATE searches SET
                    status = ?, base_date = ?, direction = ?, probability = ?,
                    entry = ?, stop_loss = ?, target1 = ?, target2 = ?,
                    reason = ?, snapshot = ?
                WHERE id = ?
            """),
            (
                "RECORDED",
                base_date,
                result["direction"],
                result["probability"],
                result["entry"],
                result["stop_loss"],
                result["target1"],
                result["target2"],
                result["reason"],
                json.dumps(snapshot),
                search_id,
            ),
        )


def history():
    with connection() as con:
        cur = con.execute("SELECT * FROM searches ORDER BY id DESC")
        fields = [column[0] for column in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=fields)


def pending_codes():
    with connection() as con:
        rows = con.execute("SELECT DISTINCT code FROM searches WHERE status = 'RECORDED'").fetchall()
        return [row[0] for row in rows]


def evaluate(code, df):
    with connection() as con:
        rows = con.execute(
            sql("""
                SELECT id, base_date, direction, entry, stop_loss, target1, created_at
                FROM searches WHERE code = ? AND status = 'RECORDED'
            """),
            (code,),
        ).fetchall()

        for row in rows:
            record_id, base_date, direction, entry, sl, target, created_at = row
            future = df[df["Time"].dt.strftime("%Y-%m-%d") > base_date]
            if future.empty:
                continue

            actual = future.iloc[0]
            actual_date = actual["Time"].date()
            created = datetime.fromisoformat(created_at)
            opening = datetime.combine(actual_date, datetime.min.time(), tzinfo=IST).replace(hour=9, minute=15)

            if created >= opening:
                con.execute(
                    sql("UPDATE searches SET status = ?, outcome = ? WHERE id = ?"),
                    ("EXCLUDED", "Session shuru hone ke baad search hua.", record_id),
                )
                continue

            close = float(actual["Close"])
            high = float(actual["High"])
            low = float(actual["Low"])
            change = (close / entry - 1) * 100
            actual_direction = "Bullish" if change > 0.3 else ("Bearish" if change < -0.3 else "Sideways")
            correct = int(direction == actual_direction)

            target_hit = stop_hit = None
            if direction == "Bullish":
                target_hit = int(high >= target)
                stop_hit = int(low <= sl)
            elif direction == "Bearish":
                target_hit = int(low <= target)
                stop_hit = int(high >= sl)

            if target_hit and stop_hit:
                outcome = "Target aur SL dono touch hue."
            elif target_hit:
                outcome = "Target touch hua."
            elif stop_hit:
                outcome = "Stop loss touch hua."
            elif direction == "Sideways":
                outcome = "Sirf direction evaluate ki gayi."
            else:
                outcome = "Target aur SL dono touch nahi hue."

            con.execute(
                sql("""
                    UPDATE searches SET
                        status = ?, actual_date = ?, actual_close = ?,
                        actual_direction = ?, correct = ?, target_hit = ?,
                        stop_hit = ?, outcome = ?
                    WHERE id = ?
                """),
                ("EVALUATED", actual_date.isoformat(), close, actual_direction, correct, target_hit, stop_hit, outcome, record_id),
            )


def add_paper_trade(symbol, contract_symbol, contract_code, expiry, direction, strike, lot_size, entry, sl, t1, t2, notes=""):
    with connection() as con:
        cur = con.execute(
            sql("""
                INSERT INTO paper_trades (
                    created_at, symbol, contract_symbol, contract_code, expiry,
                    direction, strike, lot_size, entry_price, stop_loss,
                    target1, target2, status, pnl_rupees, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
            """),
            (
                datetime.now(IST).isoformat(timespec="seconds"),
                symbol, contract_symbol, contract_code or "", expiry or "",
                direction, strike, int(lot_size), float(entry), float(sl),
                float(t1), float(t2) if t2 is not None else None, "OPEN", 0.0, notes,
            ),
        )
        return cur.fetchone()[0]


def list_paper_trades():
    with connection() as con:
        cur = con.execute("SELECT * FROM paper_trades ORDER BY id DESC")
        fields = [column[0] for column in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=fields)


def close_paper_trade(trade_id, exit_price):
    with connection() as con:
        row = con.execute(
            sql("SELECT entry_price, lot_size FROM paper_trades WHERE id = ?"),
            (int(trade_id),),
        ).fetchone()
        if not row:
            return
        entry, lot = float(row[0]), int(row[1])
        pnl = round((float(exit_price) - entry) * lot, 2)
        status = "PROFIT" if pnl > 0 else ("LOSS" if pnl < 0 else "BREAKEVEN")
        con.execute(
            sql("UPDATE paper_trades SET exit_price = ?, status = ?, pnl_rupees = ? WHERE id = ?"),
            (float(exit_price), status, pnl, int(trade_id)),
        )


def save_oi_snapshot(symbol, expiry, spot, total_ce_oi, total_pe_oi, atm_ce_oi, atm_pe_oi, atm_ce_iv, atm_pe_iv):
    try:
        with connection() as con:
            con.execute(
                sql("""
                    INSERT INTO oi_snapshots (
                        captured_at, symbol, expiry, spot,
                        total_ce_oi, total_pe_oi, atm_ce_oi, atm_pe_oi, atm_ce_iv, atm_pe_iv
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """),
                (
                    datetime.now(IST).isoformat(timespec="seconds"),
                    symbol.upper(), str(expiry or ""), float(spot or 0),
                    float(total_ce_oi or 0), float(total_pe_oi or 0),
                    float(atm_ce_oi or 0), float(atm_pe_oi or 0),
                    float(atm_ce_iv or 0), float(atm_pe_iv or 0),
                ),
            )
    except Exception:
        pass


def get_previous_oi_snapshot(symbol, expiry, min_age_minutes=5, max_age_minutes=90):
    try:
        now_dt = datetime.now(IST)
        today_prefix = now_dt.date().isoformat()
        with connection() as con:
            rows = con.execute(
                sql("""
                    SELECT captured_at, spot, total_ce_oi, total_pe_oi,
                           atm_ce_oi, atm_pe_oi, atm_ce_iv, atm_pe_iv
                    FROM oi_snapshots
                    WHERE symbol = ? AND expiry = ? AND captured_at LIKE ?
                    ORDER BY id DESC LIMIT 25
                """),
                (symbol.upper(), str(expiry or ""), today_prefix + "%"),
            ).fetchall()

        best = None
        for r in rows:
            ts = datetime.fromisoformat(r[0])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=IST)
            age_min = (now_dt - ts).total_seconds() / 60.0
            if min_age_minutes <= age_min <= max_age_minutes:
                best = {
                    "captured_at": r[0], "age_min": round(age_min, 1),
                    "spot": float(r[1] or 0), "total_ce_oi": float(r[2] or 0),
                    "total_pe_oi": float(r[3] or 0), "atm_ce_oi": float(r[4] or 0),
                    "atm_pe_oi": float(r[5] or 0), "atm_ce_iv": float(r[6] or 0),
                    "atm_pe_iv": float(r[7] or 0),
                }
                if age_min >= 12:
                    return best
        return best
    except Exception:
        return None


def export_backup_json():
    """Export all saved searches, scan_signals, and paper_trades as a portable JSON backup."""
    payload = {
        "exported_at": datetime.now(IST).isoformat(timespec="seconds"),
        "searches": history().to_dict(orient="records"),
        "scan_signals": list_scan_signals(500).to_dict(orient="records"),
        "paper_trades": list_paper_trades().to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2, default=str)


def import_backup_json(raw_bytes):
    """Restore searches, scan_signals, and paper_trades from a previously exported JSON backup."""
    data = json.loads(raw_bytes.decode("utf-8"))
    restored = 0
    with connection() as con:
        for row in data.get("scan_signals", []):
            try:
                con.execute(
                    sql("""
                        INSERT INTO scan_signals (
                            created_at, symbol, direction, grade, score_pct,
                            option_strike, expiry, entry_ltp, stop_loss,
                            target1, target2, lot_size, lot_cost, capital
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """),
                    (
                        row.get("created_at"), row.get("symbol"), row.get("direction"),
                        row.get("grade"), row.get("score_pct"), row.get("option_strike"),
                        row.get("expiry"), row.get("entry_ltp"), row.get("stop_loss"),
                        row.get("target1"), row.get("target2"), row.get("lot_size"),
                        row.get("lot_cost"), row.get("capital"),
                    ),
                )
                restored += 1
            except Exception:
                continue
        for row in data.get("paper_trades", []):
            try:
                con.execute(
                    sql("""
                        INSERT INTO paper_trades (
                            created_at, symbol, contract_symbol, contract_code, expiry,
                            direction, strike, lot_size, entry_price, stop_loss,
                            target1, target2, exit_price, status, pnl_rupees, notes
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """),
                    (
                        row.get("created_at"), row.get("symbol"), row.get("contract_symbol"),
                        row.get("contract_code"), row.get("expiry"), row.get("direction"),
                        row.get("strike"), row.get("lot_size"), row.get("entry_price"),
                        row.get("stop_loss"), row.get("target1"), row.get("target2"),
                        row.get("exit_price"), row.get("status", "OPEN"), row.get("pnl_rupees"),
                        row.get("notes"),
                    ),
                )
                restored += 1
            except Exception:
                continue
    return restored
