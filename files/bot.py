# -*- coding: utf-8 -*-
from __future__ import annotations

"""
Crypto Trend Bot — Telegram interface.

Меню:
  🔍 Анализ всего списка   → форвард-тест + активные сигналы по всем 100 монетам
  ▶️ Старт мониторинга     → запускает фоновый мониторинг
  ⏹ Стоп мониторинга      → останавливает мониторинг
  📈 P6                   → подтверждённые тренды и ожидание
  📋 Список монет          → просмотр / добавление / удаление
  ⚙️ Настройки             → текущие параметры стратегии
"""

import os
import atexit

LOCK_PATH = "bot.lock"

def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True

def _acquire_lock() -> None:
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        os.close(fd)
    except FileExistsError:
        try:
            stale_pid = int(Path(LOCK_PATH).read_text(encoding="utf-8").strip())
        except Exception:
            stale_pid = None
        if stale_pid and not _pid_is_running(stale_pid):
            try:
                os.remove(LOCK_PATH)
            except Exception:
                pass
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("utf-8"))
            os.close(fd)
            return
        raise RuntimeError("Another bot instance is already running (bot.lock exists).")

def _release_lock() -> None:
    try:
        os.remove(LOCK_PATH)
    except Exception:
        pass

_acquire_lock()
atexit.register(_release_lock)

import asyncio
import json
from pathlib import Path
from datetime import datetime, timezone
import logging
import re
import urllib.parse
import urllib.request

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardMarkup, ReplyKeyboardRemove, Update
from telegram.constants import ParseMode
from telegram.request import HTTPXRequest
from telegram.ext import (
    ApplicationHandlerStop,
    TypeHandler,
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from runtime_executors import install_default_io_executor, run_telegram_io
from build_info import build_badge as _runtime_build_badge

import config
import botlog
import p6_trends
import trend_menu
from monitor import (
    MonitorState,
    _build_full_watchlist_reports,
    _build_shortlist_reports,
    load_positions,
    monitoring_loop,
    save_positions,
)
from menu_text import is_hide_menu_text, is_open_menu_text
from strategy import market_scan, check_entry_conditions, check_setup_conditions, analyze_coin, fetch_klines, get_entry_mode
from telegram_delivery_audit import classify_message
import alert_focus


class _TelegramTokenRedactionFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        token = str(getattr(config, "TELEGRAM_BOT_TOKEN", "") or "")
        if not token:
            return True
        redacted = "<telegram-token>"
        message = record.getMessage().replace(token, redacted)
        message = message.replace(f"bot{redacted}", "bot<telegram-token>")
        record.msg = message
        record.args = ()
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
_telegram_token_filter = _TelegramTokenRedactionFilter()
logging.getLogger().addFilter(_telegram_token_filter)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_telegram_token_filter)
log = logging.getLogger(__name__)

state = MonitorState()
# Фикс: восстанавливаем позиции после рестарта
state.positions = load_positions()
AGENT_POSITIONS_PATH = Path(__file__).resolve().parent / "agent_positions.json"
AGENT_STATUS_PATH = Path(__file__).resolve().parent / ".runtime" / "market_agent_status.json"
_menu_send_locks: dict[int, asyncio.Lock] = {}


def build_badge() -> str:
    return _runtime_build_badge()


def signal_mode_label(mode: str) -> str:
    labels = {
        "trend": "📈 Тренд",
        "strong_trend": "💪 Сильный тренд",
        "impulse_speed": "⚡ Быстрое движение",
        "4h_leader_watch": "🧭 4h лидер",
        "retest": "🔄 Ретест EMA20",
        "breakout": "⚡ Пробой флэта",
        "impulse": "🚀 Импульс",
        "impulse_cross": "🚀 Импульс (кросс)",
        "alignment": "🌊 Выравнивание тренда",
    }
    return labels.get(str(mode or "trend"), "📈 Тренд")


# ── Keyboards ─────────────────────────────────────────────────────────────────

def _agent_positions_are_fresh() -> bool:
    max_age_sec = int(getattr(config, "UNIFIED_PORTFOLIO_AGENT_STATUS_MAX_AGE_SEC", 300))
    try:
        raw = json.loads(AGENT_STATUS_PATH.read_text(encoding="utf-8"))
        worker = raw.get("worker") if isinstance(raw, dict) else {}
        heartbeat = (worker or {}).get("last_heartbeat")
        if not heartbeat:
            return False
        last = datetime.fromisoformat(str(heartbeat).replace("Z", "+00:00"))
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        age_sec = (datetime.now(timezone.utc) - last.astimezone(timezone.utc)).total_seconds()
        return age_sec <= max_age_sec
    except FileNotFoundError:
        return False
    except Exception as exc:
        log.warning("Failed to read agent status from %s: %s", AGENT_STATUS_PATH, exc)
        return False


def _load_agent_positions() -> dict:
    if not _agent_positions_are_fresh():
        return {}
    try:
        raw = json.loads(AGENT_POSITIONS_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        log.warning("Failed to load agent positions from %s: %s", AGENT_POSITIONS_PATH, exc)
        return {}


def kb_main() -> InlineKeyboardMarkup:
    wl = len(config.load_watchlist())
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📊 Позиции P6 · сопровождение", callback_data="positions")],
        [InlineKeyboardButton("👀 Наблюдение · входа пока нет", callback_data="pending")],
        [InlineKeyboardButton("🔎 Краткосрочные наблюдения", callback_data="short")],
        [InlineKeyboardButton("🧪 Теневые модели", callback_data="shadow")],
        [InlineKeyboardButton(f"📋 Список монет [{wl}]", callback_data="watchlist"),
         InlineKeyboardButton("⚙️ Настройки", callback_data="settings")],
    ])


def kb_watchlist(page=0, pages=1) -> InlineKeyboardMarkup:
    nav = [InlineKeyboardButton(label, callback_data=f"watchlist:{i}")
           for label, i in (("◀", page-1), ("▶", page+1)) if 0 <= i < pages]
    return InlineKeyboardMarkup(([nav] if nav else []) + [
        [InlineKeyboardButton("➕ Добавить монету", callback_data="add_coin")],
        [InlineKeyboardButton("➖ Удалить монету",  callback_data="del_coin")],
        [InlineKeyboardButton("🔙 Назад",           callback_data="back_main")],
    ])


def kb_back() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("🔙 Назад", callback_data="back_main")]])


def kb_quick_menu() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        [["📋 Открыть меню", "🙈 Скрыть меню"]],
        resize_keyboard=True,
        is_persistent=True,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_truncate(text: str, max_len: int = 4000) -> str:
    """Обрезает текст до max_len символов по границе строки, не посередине тега."""
    if len(text) <= max_len:
        return text
    # Обрезаем по последнему переносу строки в пределах лимита
    cut = text[:max_len].rfind("\n")
    if cut < max_len // 2:
        cut = max_len  # нет переносов — режем жёстко
    return text[:cut] + "\n…"


def _reply_markup_json(reply_markup) -> str | None:
    if reply_markup is None:
        return None
    if hasattr(reply_markup, "to_json"):
        return reply_markup.to_json()
    if hasattr(reply_markup, "to_dict"):
        return json.dumps(reply_markup.to_dict(), ensure_ascii=False)
    return None


def _raw_send_message_sync(
    chat_id: int,
    text: str,
    *,
    parse_mode=None,
    reply_markup=None,
    timeout: float = 4.0,
) -> None:
    token = config.TELEGRAM_BOT_TOKEN
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is empty")
    payload = {
        "chat_id": str(chat_id),
        "text": _safe_truncate(text),
        "disable_web_page_preview": "true",
    }
    if parse_mode:
        payload["parse_mode"] = str(parse_mode)
    markup_json = _reply_markup_json(reply_markup)
    if markup_json:
        payload["reply_markup"] = markup_json
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=data,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Telegram raw send HTTP {resp.status}")
        resp.read()


def _raw_answer_callback_query_sync(
    callback_query_id: str,
    text: str | None = None,
    *,
    timeout: float = 2.0,
) -> None:
    token = config.TELEGRAM_BOT_TOKEN
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is empty")
    payload = {"callback_query_id": str(callback_query_id)}
    if text:
        payload["text"] = str(text)[:200]
    data = urllib.parse.urlencode(payload).encode("utf-8")
    req = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/answerCallbackQuery",
        data=data,
        method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"Telegram raw callback HTTP {resp.status}")
        resp.read()


async def _raw_send_message(
    chat_id: int,
    text: str,
    *,
    parse_mode=None,
    reply_markup=None,
    timeout: float = 4.0,
) -> None:
    await run_telegram_io(
        _raw_send_message_sync,
        chat_id,
        text,
        parse_mode=parse_mode,
        reply_markup=reply_markup,
        timeout=timeout,
    )


async def _raw_answer_callback_query(callback_query_id: str, text: str | None = None) -> None:
    await run_telegram_io(_raw_answer_callback_query_sync, callback_query_id, text, timeout=2.0)


async def _send_message_retry(
    app: Application,
    chat_id: int,
    text: str,
    *,
    parse_mode=None,
    reply_markup=None,
    attempts: int = 2,
    timeout: float = 2.5,
    raw_fallback: bool = True,
) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            await asyncio.wait_for(
                app.bot.send_message(
                    chat_id=chat_id,
                    text=_safe_truncate(text),
                    parse_mode=parse_mode,
                    reply_markup=reply_markup,
                ),
                timeout=timeout,
            )
            return
        except Exception as exc:
            last_exc = exc
            log.warning(
                "send_message failed chat_id=%s attempt=%s/%s: %s",
                chat_id,
                attempt,
                attempts,
                exc.__class__.__name__,
            )
            await asyncio.sleep(0.25)
    if raw_fallback:
        try:
            await asyncio.wait_for(
                _raw_send_message(
                    chat_id,
                    text,
                    parse_mode=parse_mode,
                    reply_markup=reply_markup,
                    timeout=max(2.0, timeout),
                ),
                timeout=max(3.0, timeout + 1.0),
            )
            log.info("send_message raw fallback ok chat_id=%s", chat_id)
            return
        except Exception as exc:
            log.warning("send_message raw fallback failed chat_id=%s: %s", chat_id, exc.__class__.__name__)
            last_exc = exc
    if last_exc is not None:
        raise last_exc


async def _send_message_control(
    app: Application,
    chat_id: int,
    text: str,
    *,
    parse_mode=None,
    reply_markup=None,
    timeout: float = 1.8,
    audit_delivery: bool = True,
    require_delivery: bool = False,
) -> None:
    meta = classify_message(text)
    if audit_delivery:
        botlog.log_telegram_delivery(
            delivery_stage="attempt",
            delivery_path="control_raw",
            chat_id=chat_id,
            **meta,
        )
    try:
        await asyncio.wait_for(
            _raw_send_message(
                chat_id,
                text,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
                timeout=timeout,
            ),
            timeout=timeout + 0.7,
        )
        log.info("control send raw ok chat_id=%s", chat_id)
        if audit_delivery:
            botlog.log_telegram_delivery(
                delivery_stage="ok",
                delivery_path="control_raw",
                chat_id=chat_id,
                **meta,
            )
        return
    except Exception as exc:
        if audit_delivery:
            botlog.log_telegram_delivery(
                delivery_stage="failed",
                delivery_path="control_raw",
                chat_id=chat_id,
                error_class=exc.__class__.__name__,
                **meta,
            )
        log.warning("control send raw failed chat_id=%s: %s", chat_id, exc.__class__.__name__)
    if audit_delivery:
        botlog.log_telegram_delivery(
            delivery_stage="attempt",
            delivery_path="control_ptb_fallback",
            chat_id=chat_id,
            **meta,
        )
    try:
        await _send_message_retry(
            app,
            chat_id,
            text,
            parse_mode=parse_mode,
            reply_markup=reply_markup,
            attempts=1,
            timeout=1.0,
            raw_fallback=False,
        )
        if audit_delivery:
            botlog.log_telegram_delivery(
                delivery_stage="ok",
                delivery_path="control_ptb_fallback",
                chat_id=chat_id,
                **meta,
            )
    except Exception as exc:
        if audit_delivery:
            botlog.log_telegram_delivery(
                delivery_stage="failed",
                delivery_path="control_ptb_fallback",
                chat_id=chat_id,
                error_class=exc.__class__.__name__,
                **meta,
            )
        log.warning("control send PTB fallback failed chat_id=%s: %s", chat_id, exc.__class__.__name__)
        if require_delivery:
            raise


async def _send(chat_id: int, text: str, app: Application) -> None:
    await _send_message_control(
        app,
        chat_id,
        text,
        parse_mode=ParseMode.MARKDOWN,
        timeout=1.8,
        audit_delivery=False,
        require_delivery=True,
    )


async def _answer_callback_fast(query, text: str | None = None) -> None:
    try:
        await asyncio.wait_for(_raw_answer_callback_query(str(query.id), text), timeout=1.2)
        log.info("callback answer raw ok action=%s", getattr(query, "data", ""))
        return
    except Exception as exc:
        log.warning("callback answer raw failed action=%s: %s", getattr(query, "data", ""), exc.__class__.__name__)
    try:
        await asyncio.wait_for(query.answer(text=text), timeout=1.0)
        log.info("callback answer PTB fallback ok action=%s", getattr(query, "data", ""))
    except Exception as exc:
        log.warning("callback answer PTB fallback failed action=%s: %s", getattr(query, "data", ""), exc.__class__.__name__)


def _callback_ack_text(action: str) -> str | None:
    if action in {"positions"}:
        return "Открываю тренды P6…"
    if action in {"market_scan", "scan_and_start"}:
        return "Анализ запущен..."
    if action == "stop_monitor":
        return "Останавливаю мониторинг..."
    return None


async def _edit_or_send(query, app: Application, text: str, *, parse_mode=None, reply_markup=None) -> None:
    try:
        await asyncio.wait_for(
            query.edit_message_text(
                text=_safe_truncate(text),
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            ),
            timeout=2.5,
        )
        return
    except Exception as exc:
        if "message is not modified" in str(exc).lower():
            return
        log.warning("edit_message_text failed for action=%s: %s", getattr(query, "data", ""), exc)
    await _send_message_retry(
        app,
        query.message.chat_id,
        text,
        parse_mode=parse_mode,
        reply_markup=reply_markup,
        attempts=1,
        timeout=2.0,
    )


def _early_signal_line(r) -> str:
    """Компактная строка для секции ⚡ — сигнал активен но не подтверждён."""
    acc_parts = "  ".join(
        str(r.today_accuracy[h])
        for h in config.FORWARD_BARS
        if h in r.today_accuracy and r.today_accuracy[h].total > 0
    ) or "нет оценок"
    return (
        f"⚡ *{r.symbol}* `[{r.tf}]`  "
        f"сигналов сегодня: {r.today_signals}  {acc_parts}\n"
        f"   Цена: `{r.current_price:.6g}`  "
        f"slope:`{r.current_slope:+.2f}%`  "
        f"RSI:`{r.current_rsi:.1f}`  "
        f"ADX:`{r.current_adx:.1f}`  "
        f"vol×:`{r.current_vol_x:.2f}`"
    )


def _format_early_watch(now_ms: int, window_ms: int = 3600_000) -> str:
    """Return EARLY WATCH section for last N ms from MonitorState."""
    items = []
    msgs = getattr(state, "early_warn_msgs", {}) or {}
    for key, val in msgs.items():
        try:
            ts, txt = val
        except Exception:
            continue
        if now_ms - int(ts) <= window_ms:
            items.append((int(ts), txt))
    items.sort(key=lambda x: x[0], reverse=True)
    if not items:
        return ""
    # show up to 5
    lines = ["⚠️ *EARLY WATCH (последний час):*"]
    for _, t in items[:5]:
        lines.append(t)
    if len(items) > 5:
        lines.append(f"_...и ещё {len(items)-5} предупреждений_")
    # EARLY WATCH section
    try:
        now_ms = int(time.time()*1000)
        ew = _format_early_watch(now_ms)
        if ew:
            lines.append("\n"+ew)
    except Exception:
        pass
    return "\n".join(lines)

def _format_analysis_result(in_play, skipped, title: str, scan: bool = False) -> str:
    lines = ["🔎 *Краткосрочный анализ · 15м и 1ч*", title, ""]

    if in_play:
        active  = [r for r in in_play if r.signal_now]
        waiting = [r for r in in_play if not r.signal_now]

        header = f"✅ *Подтверждено сегодня — {len(in_play)} монет:*"
        if active:
            header += f"\n🟢 *Сигнал активен прямо сейчас: {len(active)}*"
        lines.append(header)

        for r in active:
            lines.append(r.summary())

        if waiting:
            lines.append(f"\n⏸ *Стратегия подтверждена, ждут сигнала: {len(waiting)}*")
            for r in waiting:
                lines.append(r.summary())
    else:
        lines.append(
            "❌ Ни одна монета не прошла порог точности.\n"
            f"Порог точности: {config.MIN_ACCURACY}%  |  T+3 ≥ {config.TODAY_T3_MIN}%  |  T+10 ≥ {config.TODAY_T10_MIN}%\n"
            f"Мин. сигналов сегодня: {config.TODAY_MIN_SIGNALS}"
        )

    # ── ⚡ BUY активен, но форвард-тест не подтверждён ─────────────────────────
    early = sorted(
        [r for r in skipped if r.signal_now],
        key=lambda r: r.today_signals, reverse=True,
    )
    if early:
        lines.append(
            f"\n⚡ *BUY активен, не подтверждены ({len(early)}):*\n"
            f"_Форвард-тест не накопил данных — повышенный риск_"
        )
        for r in early[:6]:
            lines.append(_early_signal_line(r))
        if len(early) > 6:
            lines.append(f"_...и ещё {len(early) - 6} с активным BUY_")

    # ── 🟡 SETUP — тренд зарождается, до BUY не хватает 1 фильтра ───────────
    setup_list = sorted(
        [r for r in skipped if r.setup_now and not r.signal_now],
        key=lambda r: r.today_signals, reverse=True,
    )
    if setup_list:
        lines.append(f"\n🟡 *SETUP — структура складывается ({len(setup_list)}):*")
        for r in setup_list[:6]:
            lines.append(
                f"🟡 *{r.symbol}* `[{r.tf}]`  "
                f"`{r.current_price:.6g}`  "
                f"slope:`{r.current_slope:+.2f}%`  "
                f"RSI:`{r.current_rsi:.1f}`  "
                f"vol×:`{r.current_vol_x:.2f}`\n"
                + "   _" + (r.setup_reason
                    .replace("[", "\\[").replace("]", "\\]")
                    .replace("_", "\\_").replace("(", "\\(").replace(")", "\\)")
                ) + "_"
            )
        if len(setup_list) > 6:
            lines.append(f"_...и ещё {len(setup_list) - 6} в SETUP_")

    # ── Пропущенные без сигнала ───────────────────────────────────────────────
    cold = [r for r in skipped if not r.signal_now and not r.setup_now]
    if cold:
        lines.append(f"\n⏭ *Пропущено ({len(cold)}):*")
        for r in cold[:3]:
            lines.append(r.summary())
        if len(cold) > 3:
            lines.append(f"_...и ещё {len(cold) - 3} монет не прошли порог_")

    # EARLY WATCH section
    try:
        now_ms = int(time.time()*1000)
        ew = _format_early_watch(now_ms)
        if ew:
            lines.append("\n"+ew)
    except Exception:
        pass
    return "\n".join(lines)


# ── Handlers ──────────────────────────────────────────────────────────────────

# Хранилище chat_id для авто-уведомлений и реанализа
_known_chat_ids: set[int] = set()

try:
    _chat_ids_file = Path(".chat_ids")
    if _chat_ids_file.exists():
        import json as _json
        _known_chat_ids = {cid for cid in _json.loads(_chat_ids_file.read_text()) if alert_focus.allowed(cid)}
except Exception:
    pass


def _save_chat_id(chat_id: int) -> None:
    if not alert_focus.allowed(chat_id):
        return
    _known_chat_ids.add(chat_id)
    try:
        import json as _json
        Path(".chat_ids").write_text(_json.dumps(list(_known_chat_ids)))
    except Exception:
        pass


def _make_broadcast_send(app: "Application"):
    """
    Возвращает функцию send которая рассылает сообщение всем известным chat_id.
    РСЃРїРѕР»СЊР·СѓРµС‚СЃСЏ РґР»СЏ monitoring_loop Р·Р°РїСѓС‰РµРЅРЅРѕРіРѕ РёР· Р°РІС‚Рѕ-СЂРµР°РЅР°Р»РёР·Р°.
    """
    async def _broadcast(text: str) -> None:
        original = text
        text, ticket = alert_focus.route("bot", text)
        if text is None:
            botlog.log_telegram_delivery(delivery_stage="skipped", delivery_path="focus",
                                         chat_id=None, **classify_message(original))
            return
        meta = classify_message(text)
        delivered = False
        chat_ids = list(_known_chat_ids)
        if not chat_ids:
            botlog.log_telegram_delivery(
                delivery_stage="skipped",
                delivery_path="broadcast",
                chat_id=None,
                **meta,
            )
        for cid in chat_ids:
            botlog.log_telegram_delivery(
                delivery_stage="attempt",
                delivery_path="broadcast",
                chat_id=cid,
                **meta,
            )
            try:
                await _send(cid, text, app)
                delivered = True
                botlog.log_telegram_delivery(
                    delivery_stage="ok",
                    delivery_path="broadcast",
                    chat_id=cid,
                    **meta,
                )
            except Exception as e:
                botlog.log_telegram_delivery(
                    delivery_stage="failed",
                    delivery_path="broadcast",
                    chat_id=cid,
                    error_class=e.__class__.__name__,
                    **meta,
                )
                log.warning("broadcast send failed for %s: %s", cid, e)
        if not delivered:
            alert_focus.release(ticket)
        # Сохраняем chat_ids на диск при каждой отправке
        try:
            import json as _json
            Path(".chat_ids").write_text(_json.dumps(list(_known_chat_ids)))
        except Exception:
            pass
    return _broadcast



def _update_hot_coins(state, in_play, skipped) -> None:
    """
    Обновляет state.hot_coins:
    - в full-watchlist режиме сохраняет весь целевой watchlist;
    - иначе confirmed монеты (in_play) мониторятся всегда;
    - НЕ-confirmed монеты с signal_now=True мониторятся с пометкой риска.
    
    Это главный фикс: раньше монеты типа TRXUSDT (signal_now=True, confirmed=False)
    полностью игнорировались мониторингом. Теперь они включаются.
    """
    if bool(getattr(config, "MONITOR_FULL_WATCHLIST", False)):
        default_tf = str((getattr(config, "TIMEFRAMES", None) or ["15m"])[0])
        state.hot_coins = _build_full_watchlist_reports(
            config.load_watchlist(),
            list(in_play),
            list(skipped),
            list(state.hot_coins),
            default_tf=default_tf,
        )
        _ensure_positions_monitored(state)
        return

    state.hot_coins = _build_shortlist_reports(list(in_play), list(skipped))


def _main_menu_text() -> str:
    return (
        "📈 *P6 · Многодневные тренды*\n\n"
        "🟢 СИГНАЛ ПОКУПКИ — новый вход модели\n"
        "🔴 СИГНАЛ ПРОДАЖИ — выход модели\n"
        "👀 Наблюдение — входа пока нет\n"
        "Пробные сигналы, ордера не выставляются.\n\n"
        "/positions — сопровождение прежних входов\n"
        "/trends TRX — история монеты\n"
        "/short — отдельные наблюдения 15м и 1ч\n"
        "/trends on и /trends off — уведомления P6"
    )


async def _send_main_menu(update: Update, ctx: ContextTypes.DEFAULT_TYPE, *, refresh_quick_keyboard: bool) -> None:
    chat_id = update.message.chat_id
    _save_chat_id(chat_id)
    lock = _menu_send_locks.setdefault(int(chat_id), asyncio.Lock())
    if lock.locked():
        log.info("MENU send coalesced chat_id=%s", chat_id)
        return
    async with lock:
        await _send_main_menu_locked(update, ctx, refresh_quick_keyboard=refresh_quick_keyboard)


async def _send_main_menu_locked(update: Update, ctx: ContextTypes.DEFAULT_TYPE, *, refresh_quick_keyboard: bool) -> None:
    chat_id = update.message.chat_id
    if refresh_quick_keyboard:
        await _send_message_control(
            ctx.application,
            chat_id,
            "Кнопки меню включены.",
            reply_markup=kb_quick_menu(),
            timeout=4.0,
        )
    await _send_message_control(
        ctx.application,
        chat_id,
        _main_menu_text(), parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main(),
        timeout=4.0,
    )


async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.message.chat_id
    _save_chat_id(chat_id)
    await _send_main_menu(update, ctx, refresh_quick_keyboard=True)


async def cmd_trends(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    chat = update.message.chat_id
    query = (ctx.args or [""])[0].strip().lower()
    try:
        if query == "off":
            p6_trends.subscribe(p6_trends.SUBS, chat, False)
            messages = ["Уведомления P6 отключены."]
        elif not config.P6_TRACKING_ENABLED:
            messages = ["Сопровождение P6 отключено."]
        elif query == "on":
            p6_trends.subscribe(p6_trends.SUBS, chat, True)
            messages = ["Уведомления P6 включены для этого чата. Отключить /trends off"]
        else:
            snapshot = await asyncio.to_thread(p6_trends.load, p6_trends.STATE)
            now = int(datetime.now(timezone.utc).timestamp()*1000)//p6_trends.STEP
            messages = (p6_trends.render(snapshot, query[:32], now) if snapshot
                        else ["P6 · первый срез ещё не готов."])
    except (OSError, ValueError):
        log.exception("P6 snapshot unavailable")
        messages = ["Данные P6 временно недоступны."]
    for message in messages:
        await _send_message_control(ctx.application, chat, message, timeout=4.0)


async def _section_message(section, page=0):
    states, problem = {}, ""
    rows = []
    if section == "short":
        rows = trend_menu.short_rows(state.positions, _load_agent_positions())
    elif section != "shadow":
        states, problem = await asyncio.to_thread(trend_menu.snapshot)
    text, menu = trend_menu.view(section, page, states, problem, rows, trend_menu.current_bar())
    if section == "short":
        controls = [[InlineKeyboardButton("🔄 Анализ 15м / 1ч", callback_data="market_scan")],
                    [InlineKeyboardButton("⏹ Остановить сканер" if state.running else "▶️ Запустить сканер",
                                          callback_data="stop_monitor" if state.running else "scan_and_start")]]
        menu = InlineKeyboardMarkup(controls + list(menu.inline_keyboard))
    return text, menu


async def _send_section(app, chat_id, section):
    text, menu = await _section_message(section)
    await _send_message_control(app, chat_id, text, reply_markup=menu, timeout=4.0)


async def cmd_positions(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await _send_section(ctx.application, update.message.chat_id, "positions")


async def cmd_short(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    await _send_section(ctx.application, update.message.chat_id, "short")


async def btn(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    query   = update.callback_query
    action  = query.data
    asyncio.create_task(_answer_callback_fast(query, _callback_ack_text(action)))
    await asyncio.sleep(0)
    chat_id = query.message.chat_id
    log.info("MENU CALLBACK action=%s chat_id=%s", action, chat_id)

    # ── 🌅 Анализ на день ─────────────────────────────────────────────────────
    if action == "market_scan":
        n = len(config.load_watchlist())
        rescan_note = " (мониторинг продолжается)" if state.running else ""
        await _edit_or_send(
            query,
            ctx.application,
            f"🔍 Анализирую список — *{n}* монет{rescan_note}...\n"
            f"Форвард-тест на данных сегодняшнего дня.\n"
            f"Займёт ~1–2 минуты.",
            parse_mode=ParseMode.MARKDOWN,
        )
        in_play, skipped = await market_scan()
        _update_hot_coins(state, in_play, skipped)

        from datetime import datetime, timezone
        now_str    = datetime.now(timezone.utc).strftime("%H:%M UTC")
        conf_count = len([r for r in in_play if r.today_confirmed])
        mon_note   = f"\n▶️ Мониторинг продолжается | Подтверждено: *{conf_count}*" if state.running else ""
        text = _format_analysis_result(
            in_play, skipped,
            f"🔍 *Анализ завершён* — {n} монет  _{now_str}_{mon_note}",
        )
        await _edit_or_send(
            query,
            ctx.application,
            _safe_truncate(text), parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main(),
        )

    # ── ▶️ Анализ + Мониторинг (единая кнопка) ───────────────────────────────
    elif action == "scan_and_start":
        if state.running:
            # query.answer() уже был вызван выше — дублировать нельзя
            await _edit_or_send(
            query,
            ctx.application,
                "▶️ Мониторинг уже запущен.",
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=kb_main(),
            )
            return
        n = len(config.load_watchlist())
        await _edit_or_send(
            query,
            ctx.application,
            f"🔍 Анализирую список — *{n}* монет...\n"
            f"Форвард-тест на данных сегодняшнего дня.\n"
            f"Займёт ~1–2 минуты, затем мониторинг запустится автоматически.",
            parse_mode=ParseMode.MARKDOWN,
        )
        in_play, skipped = await market_scan()
        _update_hot_coins(state, in_play, skipped)

        # Автоматически стартуем мониторинг после анализа
        state.running = True

        state.task = asyncio.create_task(monitoring_loop(state, _make_broadcast_send(ctx.application)))

        from datetime import datetime, timezone
        now_str    = datetime.now(timezone.utc).strftime("%H:%M UTC")
        conf_count = len([r for r in in_play if r.today_confirmed])
        text = _format_analysis_result(
            in_play, skipped,
            f"🔍 *Анализ завершён* — {n} монет  _{now_str}_\n"
            f"▶️ *Мониторинг запущен автоматически* | Подтверждено: *{conf_count}*",
        )
        await _edit_or_send(
            query,
            ctx.application,
            _safe_truncate(text), parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main(),
        )

    # ── ⏹ Стоп мониторинга ───────────────────────────────────────────────────
    elif action == "stop_monitor":
        state.running = False
        if state.task:
            state.task.cancel()
            state.task = None
        await _edit_or_send(
            query,
            ctx.application,
            f"⏹ *Краткосрочный сканер остановлен.* P6 работает отдельно.\n"
            f"Наблюдений сканера: {len(state.positions)}",
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=kb_main(),
        )

    elif action.partition(":")[0] in {"positions", "pending", "short", "shadow"}:
        section, _, raw_page = action.partition(":")
        if action == "positions":
            # Also serve old portfolio buttons without overwriting historical messages.
            await _send_section(ctx.application, chat_id, section)
            return
        text, keyboard = await _section_message(section, int(raw_page) if raw_page.isdigit() else 0)
        await _edit_or_send(query, ctx.application, text, reply_markup=keyboard)

    elif action == "watchlist" or action.startswith("watchlist:"):
        wl   = config.load_watchlist()
        total = len(wl)
        pages = max(1, (total+149)//150)
        index = action.partition(":")[2]
        page = min(int(index) if index.isdigit() else 0, pages-1)
        wl = wl[150*page:150*(page+1)]
        rows = [wl[i:i+5] for i in range(0, len(wl), 5)]
        grid = "\n".join("  ".join(f"`{s}`" for s in row) for row in rows)
        txt  = f"📋 *Binance Spot* · {total} · {page+1}/{pages}\n\n{grid}"
        await _edit_or_send(
            query,
            ctx.application,
            _safe_truncate(txt), parse_mode=ParseMode.MARKDOWN, reply_markup=kb_watchlist(page, pages),
        )

    elif action == "add_coin":
        ctx.user_data["awaiting"] = "add_coin"
        await _edit_or_send(
            query,
            ctx.application,
            "Введите тикер монеты, например `SOLUSDT`:",
            parse_mode=ParseMode.MARKDOWN,
        )

    elif action == "del_coin":
        ctx.user_data["awaiting"] = "del_coin"
        wl = config.load_watchlist()
        await _edit_or_send(
            query,
            ctx.application,
            "Введите тикер для удаления.\n\nСейчас в списке:\n"
            + "  ".join(f"`{s}`" for s in wl[:20])
            + (" ..." if len(wl) > 20 else ""),
            parse_mode=ParseMode.MARKDOWN,
        )

    # ── ⚙️ Настройки ──────────────────────────────────────────────────────────
    elif action == "settings":
        tf_str = ", ".join(config.TIMEFRAMES)
        fb_str = ", ".join(f"T+{h}" for h in config.FORWARD_BARS)
        txt = (
            f"⚙️ *Текущие настройки*\n\n"
            f"*Таймфреймы:* `{tf_str}`\n"
            f"*Горизонты прогноза:* `{fb_str}`\n"
            f"*Порог точности:* `{config.MIN_ACCURACY}%`\n"
            f"*Дневное подтверждение:*\n"
            f"  Мин. сигналов сегодня: `{config.TODAY_MIN_SIGNALS}`\n"
            f"  T+3 ≥ `{config.TODAY_T3_MIN}%`  |  T+10 ≥ `{config.TODAY_T10_MIN}%`\n"
            f"  Лучший горизонт ≥ `{config.MIN_ACCURACY}%`\n\n"
            f"*Условия входа:*\n"
            f"  Цена > EMA20 > EMA50\n"
            f"  EMA20 наклон ≥ `{config.EMA_SLOPE_MIN}%` за {config.SLOPE_LOOKBACK} баров\n"
            f"  ADX ≥ `{config.ADX_MIN}` и ADX > SMA(ADX,{config.ADX_SMA_PERIOD})\n"
            f"  Объём ≥ `{config.VOL_MULT}×` среднего\n"
            f"  RSI: `{config.RSI_BUY_LO}` – `{config.RSI_BUY_HI}`\n"
            f"  MACD гистограмма > 0\n"
            f"  Рост от дна дня < `{config.DAILY_RANGE_MAX}%`\n\n"
            f"*Условия выхода:*\n"
            f"  ATR-трейлинг (×`{config.ATR_TRAIL_K}` ATR / сильный тренд ×`{getattr(config,'ATR_TRAIL_K_STRONG', config.ATR_TRAIL_K + 0.5):.1f}`)\n"
            f"  2 закрытия подряд ниже EMA20 — ранний разворот _(новое)_\n"
            f"  Одиночное закрытие ниже EMA20 — страховка\n"
            f"  RSI > `{config.RSI_OVERBOUGHT}`\n"
            f"  EMA20 slope < 0\n"
            f"  ADX < `{config.ADX_DROP_RATIO*100:.0f}%` × ADX[{config.ADX_GROW_BARS} бара назад]\n"
            f"  Лимит: `{config.MAX_HOLD_BARS}` баров\n\n"
            f"*ADX-bypass:* при ADX ≥ `{getattr(config,'ADX_SMA_BYPASS',35.0):.0f}` фильтр ADX>SMA пропускается\n"
            f"⚠️ MACD-предупреждение: падает `{config.MACDWARN_BARS}` бара подряд\n"
            f"🔄 Авто-реанализ: каждые `{config.AUTO_REANALYZE_SEC//3600}ч`\n\n"
            f"? ???????? ??????: `{config.POLL_SEC}?`\n\n"
            f"_Для изменения — отредактируйте config.py_"
        )
        await _edit_or_send(
            query,
            ctx.application,
            txt, parse_mode=ParseMode.MARKDOWN, reply_markup=kb_back(),
        )

    elif action == "back_main":
        await _edit_or_send(query, ctx.application, _main_menu_text(),
                            parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main())


async def cmd_why(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """Команда /why SYMBOL — показывает почему нет сигнала по монете прямо сейчас."""
    parts = (update.message.text or "").strip().split()
    if len(parts) < 2:
        await update.message.reply_text(
            "РСЃРїРѕР»СЊР·РѕРІР°РЅРёРµ: `/why SYMBOL`\nРџСЂРёРјРµСЂ: `/why TONUSDT`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    symbol = parts[1].upper()
    if not symbol.endswith("USDT") and symbol not in config.load_watchlist():
        symbol += "USDT"

    await update.message.reply_text(
        f"🔍 Проверяю *{symbol}*...", parse_mode=ParseMode.MARKDOWN
    )

    import aiohttp as _aiohttp
    import numpy as np
    from indicators import compute_features
    from strategy import (
        check_retest_conditions, check_breakout_conditions,
        check_impulse_conditions, check_alignment_conditions,
    )

    results = []
    async with _aiohttp.ClientSession() as session:
        for tf in config.TIMEFRAMES:
            # РСЃРїРѕР»СЊР·СѓРµРј LIVE_LIMIT вЂ” С‚Рµ Р¶Рµ РґР°РЅРЅС‹Рµ С‡С‚Рѕ Рё Сѓ РјРѕРЅРёС‚РѕСЂРёРЅРіР°
            data = await fetch_klines(session, symbol, tf, limit=config.LIVE_LIMIT)
            if data is None:
                results.append(f"`{tf}`: ❌ нет данных с Binance")
                continue

            c    = data["c"].astype(float)
            feat = compute_features(data["o"], data["h"], data["l"], c, data["v"])
            i    = len(c) - 2

            ef    = float(feat["ema_fast"][i])
            es    = float(feat["ema_slow"][i])
            slp   = float(feat["slope"][i])
            rsi   = float(feat["rsi"][i])
            adx   = float(feat["adx"][i])
            adx_s = float(feat["adx_sma"][i]) if np.isfinite(feat["adx_sma"][i]) else 0.0
            vx    = float(feat["vol_x"][i])
            dr    = float(feat["daily_range_pct"][i]) if np.isfinite(feat["daily_range_pct"][i]) else 0.0
            price = float(c[i])

            buy_ok,  buy_r  = check_entry_conditions(feat, i, c)
            ret_ok,  ret_r  = check_retest_conditions(feat, i)
            brk_ok,  brk_r  = check_breakout_conditions(feat, i)
            imp_ok,  imp_r  = check_impulse_conditions(feat, i)
            aln_ok,  aln_r  = check_alignment_conditions(feat, i)
            stp_ok,  stp_r, _ = check_setup_conditions(feat, i, c)

            any_sig = buy_ok or ret_ok or brk_ok or imp_ok or aln_ok

            def _fmt(ok, reason, label):
                icon = "🟢" if ok else "🔴"
                return f"{icon} {label}" + ("" if ok else f": {reason[:80]}")

            lines = [
                f"*{tf}*  `{price:.6g}`  EMA20:`{ef:.4g}`  EMA50:`{es:.4g}`",
                f"  slope:`{slp:+.2f}%`  ADX:`{adx:.1f}`(sma:{adx_s:.1f})  RSI:`{rsi:.1f}`  vol×:`{vx:.2f}`  dr:`{dr:.1f}%`",
                f"  {'вњ… РЎРР“РќРђР› Р•РЎРўР¬' if any_sig else 'в›” СЃРёРіРЅР°Р»Р° РЅРµС‚'}",
                f"  {_fmt(buy_ok, buy_r, 'BUY')}",
                f"  {_fmt(ret_ok, ret_r, 'RETEST')}",
                f"  {_fmt(brk_ok, brk_r, 'BREAKOUT')}",
                f"  {_fmt(imp_ok, imp_r, 'IMPULSE')}",
                f"  {_fmt(aln_ok, aln_r, 'ALIGNMENT')}",
            ]
            if not any_sig:
                lines.append(f"  ⬜ SETUP: {'есть' if stp_ok else stp_r[:80]}")
            results.append("\n".join(lines))

    text = f"🔍 *{symbol}* (данные мониторинга, {config.LIVE_LIMIT} баров)\n\n" + "\n\n".join(results)
    await update.message.reply_text(_safe_truncate(text), parse_mode=ParseMode.MARKDOWN)


async def cmd_test(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """Команда /test — диагностика состояния бота и мониторинга."""
    from datetime import datetime, timezone
    chat_id = update.message.chat_id

    task_alive = False
    task_status = "⏹ остановлен"
    if state.task is not None:
        if state.task.done():
            exc = state.task.exception() if not state.task.cancelled() else None
            task_status = f"💀 зомби (упал: {exc})" if exc else "💀 зомби (отменён)"
            # Реанимируем
            if state.running:
                state.task = asyncio.create_task(
                    monitoring_loop(state, _make_broadcast_send(ctx.application))
                )
                task_status += " → 🔄 перезапущен"
        else:
            task_alive = True
            task_status = "▶️ работает"
    elif state.running:
        task_status = "⚠️ running=True но task=None"

    import time as _time
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_ms  = int(_time.time() * 1000)

    # Позиции
    pos_lines = ""
    if state.positions:
        lines = []
        for sym, pos in state.positions.items():
            bars_in = (now_ms - pos.entry_ts) // (
                15 * 60 * 1000 if pos.tf == "15m" else 60 * 60 * 1000
            )
            lines.append(f"  {sym} [{pos.tf}] {pos.signal_mode} @{pos.entry_price:.6g} | {bars_in} баров")
        pos_lines = "\n<b>🔎 Наблюдения сканера:</b>\n" + "\n".join(lines)
    else:
        pos_lines = "\n🔎 Наблюдений сканера: 0"

    # Кулдауны
    cd_lines = ""
    if state.cooldowns:
        active_cd = {s: u for s, u in state.cooldowns.items() if u > now_ms}
        if active_cd:
            lines = []
            for sym, until_ms in sorted(active_cd.items(), key=lambda x: x[1]):
                left_min = max(0, (until_ms - now_ms) // 60000)
                left_h   = left_min // 60
                left_m   = left_min % 60
                time_str = f"{left_h}ч {left_m}м" if left_h else f"{left_m}м"
                lines.append(f"  {sym}: ещё {time_str}")
            cd_lines = f"\n\n<b>⏳ Кулдаун ({len(active_cd)} монет):</b>\n" + "\n".join(lines)
        else:
            cd_lines = "\n\n⏳ Кулдаунов нет"
    else:
        cd_lines = "\n\n⏳ Кулдаунов нет"

    # HTML — не зависит от [] () * _ в exception-тексте и chat_id
    text = (
        f"✅ <b>Тестовое сообщение</b>\n\n"
        f"🕐 Время UTC: <code>{now_str}</code>\n"
        f"📡 Мониторинг: {task_status}\n"
        f"👀 Монет в слежке: {len(state.hot_coins)}"
        f"{pos_lines}"
        f"{cd_lines}\n\n"
        f"рџ“¬ РР·РІРµСЃС‚РЅС‹С… С‡Р°С‚РѕРІ: <code>{list(_known_chat_ids)}</code>\n"
        f"🔑 Этот chat_id: <code>{chat_id}</code>"
    )
    await update.message.reply_text(text, parse_mode=ParseMode.HTML)


async def text_handler(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    incoming_text = (update.message.text or "").strip()
    chat_id = update.effective_chat.id if update.effective_chat else None
    log.info("MENU TEXT chat_id=%s text=%r", chat_id, incoming_text)
    lower_text = incoming_text.lower()
    if is_open_menu_text(incoming_text):
        await _send_main_menu(update, ctx, refresh_quick_keyboard=False)
        return
    if "открыть" in lower_text and "меню" in lower_text:
        await _send_main_menu(update, ctx, refresh_quick_keyboard=False)
        return
    if is_hide_menu_text(incoming_text):
        await update.message.reply_text(
            "Кнопки меню скрыты. Чтобы вернуть их, отправьте /menu.",
            reply_markup=ReplyKeyboardRemove(),
        )
        return
    if "скрыть" in lower_text and "меню" in lower_text:
        await update.message.reply_text(
            "Кнопки меню скрыты. Чтобы вернуть их, отправьте /menu.",
            reply_markup=ReplyKeyboardRemove(),
        )
        return

    awaiting = ctx.user_data.get("awaiting")
    if not awaiting:
        await cmd_start(update, ctx)
        return

    ticker = update.message.text.strip().upper()
    wl     = config.load_watchlist()
    if (awaiting in {"add_coin", "del_coin"} and ticker not in wl
            and not (ticker.isalnum() and (ticker.endswith("USDT") or ticker == "USDTUSD"))):
        await update.message.reply_text(
            "⚠️ Тикер должен быть в формате `SYMBOLUSDT`, например `SOLUSDT`.",
            parse_mode=ParseMode.MARKDOWN,
            reply_markup=kb_main(),
        )
        ctx.user_data.pop("awaiting", None)
        return

    if awaiting == "add_coin":
        if ticker in wl:
            await update.message.reply_text(
                f"⚠️ `{ticker}` уже есть в списке.", parse_mode=ParseMode.MARKDOWN,
            )
        else:
            wl.append(ticker)
            config.save_watchlist(wl)
            await update.message.reply_text(
                f"✅ `{ticker}` добавлен. Всего: {len(wl)}",
                parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main(),
            )

    elif awaiting == "del_coin":
        if ticker not in wl:
            await update.message.reply_text(
                f"⚠️ `{ticker}` не найден.", parse_mode=ParseMode.MARKDOWN,
            )
        else:
            wl.remove(ticker)
            config.save_watchlist(wl)
            state.hot_coins = [r for r in state.hot_coins if r.symbol != ticker]
            await update.message.reply_text(
                f"✅ `{ticker}` удалён. Осталось: {len(wl)}",
                parse_mode=ParseMode.MARKDOWN, reply_markup=kb_main(),
            )

    ctx.user_data.pop("awaiting", None)


# ── Entry point ───────────────────────────────────────────────────────────────

def _ensure_positions_monitored(state) -> None:
    """
    Гарантирует что монеты с открытыми позициями всегда в hot_coins.
    Фикс 15.03.2026: реанализ больше не закрывает открытые позиции.
    Позиция выходит только по техническим условиям (ATR/EMA20/RSI/hold).
    """
    from strategy import CoinReport
    hot_syms = {r.symbol for r in state.hot_coins}
    for sym, pos in list(state.positions.items()):
        if sym not in hot_syms:
            from strategy import CoinReport
            dummy = CoinReport(
                symbol=sym, tf=pos.tf,
                today_signals=0, today_confirmed=True,
                signal_now=False, today_accuracy={},
                best_horizon=0,
                best_accuracy=0.0,
                note="удерживаем позицию (exit guard)",
                in_play=True,
            )
            state.hot_coins.append(dummy)
            log.info("_ensure_positions_monitored: keeping %s [%s] in hot_coins", sym, pos.tf)



async def _auto_reanalyze(app: Application) -> None:
    """Фоновая задача: пересчитывает список монет каждые AUTO_REANALYZE_SEC секунд."""
    if config.AUTO_REANALYZE_SEC <= 0:
        return
    while True:
        await asyncio.sleep(config.AUTO_REANALYZE_SEC)
        try:
            from strategy import market_scan, check_entry_conditions, check_setup_conditions, analyze_coin, fetch_klines, get_entry_mode
            from datetime import datetime, timezone
            log.info("Auto-reanalyze started")
            in_play, skipped = await market_scan()
            _update_hot_coins(state, in_play, skipped)
            # Фикс 15.03.2026: монеты с позицией остаются в мониторинге
            _ensure_positions_monitored(state)
            now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
            n = len(config.load_watchlist())

            # ── Авто-старт мониторинга если он не работает (после перезапуска бота) ──
            _task_dead = state.task is not None and state.task.done()
            if _task_dead:
                exc = state.task.exception() if not state.task.cancelled() else None
                log.warning("Auto-reanalyze: zombie task detected (exc=%s) — restarting", exc)
                state.task = None
                state.running = False

            full_watchlist_active = bool(
                getattr(config, "MONITOR_FULL_WATCHLIST", False)
                and state.hot_coins
            )
            if (in_play or full_watchlist_active or state.positions) and (not state.running or _task_dead):
                state.running = True
                state.task = asyncio.create_task(
                    monitoring_loop(state, _make_broadcast_send(app))
                )
                mon_note = f"\n▶️ *Мониторинг запущен автоматически*"
            elif not in_play and state.running and not state.positions and not full_watchlist_active:
                # Нет подтверждённых монет и нет открытых позиций — останавливаем
                state.running = False
                if state.task:
                    state.task.cancel()
                    state.task = None
                mon_note = "\n⏹ Мониторинг приостановлен (нет подтверждённых)"
            else:
                mon_note = ""

            if getattr(config, "AUTO_REANALYZE_TELEGRAM_REPORTS_ENABLED", False):
                msg = (
                    f"🔄 *Анализ 15м и 1ч* _{now_str}_\n"
                    f"Пересчитано {n} монет.\n"
                    f"Подтверждено: *{len(in_play)}*"
                    f"{mon_note}"
                )
                for cid in list(_known_chat_ids):
                    try:
                        await _send(cid, msg, app)
                    except Exception:
                        pass
        except Exception as e:
            log.exception("Auto-reanalyze error: %s", e)


async def _post_init(app: Application) -> None:
    """При старте: уведомляет пользователей и автоматически запускает анализ+мониторинг."""
    asyncio.create_task(_auto_reanalyze(app))
    if config.P6_TRACKING_ENABLED:
        async def notify(chat, text):
            if not alert_focus.allowed(chat):
                return
            await _send_message_control(app, chat, text, timeout=4.0, require_delivery=True)

        app.bot_data["p6_worker"] = asyncio.create_task(
            p6_trends.run(config.load_watchlist,
                          lambda *args, **kw: fetch_klines(*args, **kw, minimum_bars=1),
                          notify), name="p6-watchlist")

    # ML: запускаем фоновый сборщик данных (каждые 15 минут обновляет ml_dataset.jsonl)
    # Важно: data_collector импортируется здесь чтобы не создавать циклических импортов
    if getattr(config, "BOT_ENABLE_DATA_COLLECTOR", False):
        try:
            import data_collector as _dc
            asyncio.create_task(_dc.run_forever(app))
            log.info("DataCollector task started")
        except Exception as _dc_err:
            log.error("DataCollector failed to start: %s", _dc_err)
    else:
        log.info("DataCollector disabled in Telegram bot process")

    asyncio.create_task(_startup_scan_and_resume(app))


async def _stop_p6_worker(app: Application) -> None:
    worker = app.bot_data.pop("p6_worker", None)
    if worker is not None:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


async def _startup_scan_and_resume(app: Application) -> None:
    if not _known_chat_ids:
        return

    wl = config.load_watchlist()
    for cid in list(_known_chat_ids):
        try:
            await app.bot.send_message(
                chat_id=cid,
                text="Кнопки меню включены.",
                reply_markup=kb_quick_menu(),
            )
            receipt = await app.bot.send_message(
                chat_id=cid,
                text=(
                    f"📈 *P6 · Многодневные тренды* · бот перезапущен\n\n"
                    f"{build_badge()}\n\n"
                    f"Монет в списке: *{len(wl)}*\n"
                    + ("🟢 Покупка и 🔴 Продажа — отдельные сигналы модели.\n"
                       "📊 Позиции — сопровождение прежних входов.\n" if config.P6_TRACKING_ENABLED else "")
                    + "Меню уже доступно. Фоновый анализ запускаю отдельно."
                ),
                parse_mode=ParseMode.MARKDOWN,
                reply_markup=kb_main(),
            )
            log.info("Startup Telegram receipt message_id=%s", receipt.message_id)
            botlog.log_telegram_delivery(delivery_stage="ok", delivery_path="startup",
                                         chat_id=cid, **classify_message(receipt.text))
        except Exception as e:
            log.warning("startup notify failed for %s: %s", cid, e)

    if not getattr(config, "BOT_STARTUP_AUTO_SCAN_ENABLED", False):
        log.info("Startup auto scan disabled; menu remains interactive")
        return

    try:
        from strategy import market_scan
        in_play, skipped = await market_scan()
        _update_hot_coins(state, in_play, skipped)

        if not state.running:
            state.task = asyncio.create_task(monitoring_loop(state, _make_broadcast_send(app)))
            state.running = True
        mon_line = f"▶️ Сканер 15м и 1ч | Монет: {len(state.hot_coins)}"

        from datetime import datetime, timezone
        now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
        for cid in list(_known_chat_ids):
            try:
                await app.bot.send_message(
                    chat_id=cid,
                    text=f"🔍 Анализ завершён — {len(wl)} монет  {now_str}\n{build_badge()}\n{mon_line}",
                    parse_mode=ParseMode.MARKDOWN,
                    reply_markup=kb_main(),
                )
            except Exception as e:
                log.warning("startup result notify failed for %s: %s", cid, e)
    except Exception as e:
        log.error("startup auto-analysis failed: %s", e)
        for cid in list(_known_chat_ids):
            try:
                await app.bot.send_message(
                    chat_id=cid,
                    text="⚠️ Авто-анализ не удался. Нажмите *🔍 Анализ* вручную.",
                    parse_mode=ParseMode.MARKDOWN,
                    reply_markup=kb_main(),
                )
            except Exception:
                pass



async def _restrict_destination(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not alert_focus.allowed(getattr(update.effective_chat, "id", None)):
        raise ApplicationHandlerStop


async def _on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Global error handler to surface Conflict and shut down cleanly."""
    try:
        import telegram
        err = context.error
        if isinstance(err, telegram.error.Conflict):
            log.error("Telegram Conflict (another getUpdates active). Shutting down.")
            # Notify known chats
            for cid in list(_known_chat_ids):
                try:
                    await _send(cid, "⚠️ *Telegram Conflict 409*: другой экземпляр бота уже запущен. Остановите его и перезапустите текущий.", context.application)
                except Exception:
                    pass
            # Stop application
            try:
                await context.application.stop()
            except Exception:
                pass
            return
    except Exception:
        pass
    # default log
    log.exception("Unhandled error: %s", context.error)

def main() -> None:
    config.SPOT_KLINES_PER_SECOND = 12
    install_default_io_executor()
    token = config.TELEGRAM_BOT_TOKEN
    if not token:
        raise RuntimeError(
            "Токен не задан.\nСоздайте файл .env:\n"
            "TELEGRAM_BOT_TOKEN=ваш_токен"
        )
    request = HTTPXRequest(
        connection_pool_size=32,
        connect_timeout=10.0,
        read_timeout=20.0,
        write_timeout=20.0,
        pool_timeout=5.0,
    )
    updates_request = HTTPXRequest(
        connection_pool_size=4,
        connect_timeout=10.0,
        read_timeout=30.0,
        write_timeout=10.0,
        pool_timeout=5.0,
    )
    app = (
        Application.builder()
        .token(token)
        .request(request)
        .get_updates_request(updates_request)
        .concurrent_updates(True)
        .post_init(_post_init)
        .post_stop(_stop_p6_worker)
        .build()
    )
    app.add_handler(TypeHandler(Update, _restrict_destination), group=-1)
    app.add_handler(CommandHandler("start", cmd_start, block=False))
    app.add_handler(CommandHandler("menu",  cmd_start, block=False))
    app.add_handler(CommandHandler("positions", cmd_positions))
    app.add_handler(CommandHandler("short", cmd_short))
    app.add_handler(CommandHandler("trends", cmd_trends))
    app.add_handler(CommandHandler("why",   cmd_why))
    app.add_handler(CommandHandler("test",  cmd_test))
    app.add_handler(CallbackQueryHandler(btn, block=False))
    app.add_error_handler(_on_error)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_handler, block=False))
    log.info("Bot started.")
    app.run_polling(drop_pending_updates=True, poll_interval=0.0, timeout=10, bootstrap_retries=-1)


if __name__ == "__main__":
    main()
