"""Telegram-only policy. See docs/specs/alert-focus.md."""
import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import config
from telegram_delivery_audit import classify_message

ROOT = Path(__file__).resolve().parent / ".runtime"
PIN = ROOT / "focused_chat"
DB = ROOT / "focused_alerts.sqlite"
log = logging.getLogger(__name__)


def allowed(chat):
    try:
        pin = PIN.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return True
    return str(chat) == pin


def reserve(source, symbol, tf, closing_alert, now):
    key = f"{source}/{symbol}/{tf}"
    DB.parent.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB, timeout=.5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS sent(symbol TEXT PRIMARY KEY, stamp REAL)")
        db.execute("CREATE TABLE IF NOT EXISTS muted(slot TEXT PRIMARY KEY)")
        muted = db.execute("DELETE FROM muted WHERE slot=?", (key,)).rowcount
        if closing_alert:
            return not muted
        row = db.execute("SELECT stamp FROM sent WHERE symbol=?", (symbol,)).fetchone()
        if row and 0 <= now-row[0] < 14400:
            db.execute("INSERT INTO muted VALUES (?)", (key,))
            return False
        db.execute("REPLACE INTO sent VALUES (?,?)", (symbol, now))
        return True


def release(ticket):
    if ticket is None:
        return
    try:
        with closing(sqlite3.connect(DB, timeout=.5)) as db, db:
            db.execute("DELETE FROM sent WHERE symbol=? AND stamp=?", ticket)
    except sqlite3.Error:
        log.exception("Observation reservation release failed")


def route(source, text, now=None):
    if not config.FOCUSED_ALERTS_ENABLED:
        return text, None
    if text.startswith(("🟡 *РАННИЙ СИГНАЛ РОСТА*", "STRONG SIGNAL - entry blocked by chase guard",
                        "WATCH ONLY - agent soft-block candidate")):
        return None, None
    meta = classify_message(text)
    sym, tf = meta["sym"], meta["tf"]
    if not sym or tf not in ("15m", "1h"):
        return text, None
    entry = meta["message_kind"] == "buy" or text.startswith("🔁 *ПОВТОРНЫЙ ВХОД")
    end = meta["message_kind"] == "sell" or (source == "agent" and "💰 Выход:" in text)
    if not entry and not end:
        return text, None
    now = time.time() if now is None else now
    ticket = None
    try:
        if not reserve(source, sym, tf, end, now):
            return None, None
        if entry:
            ticket = (sym, now)
    except (sqlite3.Error, OSError):
        log.exception("Observation ledger unavailable")
    who = "Агент" if source == "agent" else "Сканер"
    if end:
        body = text.split("\n", 1)[1].lstrip() if text.startswith("🔴") else text
        return f"🏁 Итог наблюдения · {who}\n{body}", None
    title, _, body = text.partition("\n")
    mode = title.partition(" — ")[2]
    body = body.split("⚙️")[0].strip()
    return f"🔎 Наблюдение · {who} · {mode}\n{body}\nКраткосрочный сигнал без ордера.", ticket
