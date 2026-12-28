from __future__ import annotations

import hashlib
import re
from typing import Any


_PAIR = r"(?:USDTUSD|[A-Z0-9\u3400-\u9fff]{1,32}USDT)"
_SYMBOL_RE = re.compile(r"(?<!\w)(" + _PAIR + r")(?!\w)")
_TF_RE = re.compile(r"\[(15m|1h|4h|1d)\]")
_MARKDOWN_SYMBOL_RE = re.compile(r"\*(" + _PAIR + r")\*")


def chat_id_hash(chat_id: int | str) -> str:
    raw = str(chat_id).encode("utf-8", errors="ignore")
    return hashlib.sha256(raw).hexdigest()[:16]


def classify_message(text: str) -> dict[str, Any]:
    text = str(text or "")
    lower = text.lower()
    if "crypto trend bot" in lower or "кнопки меню" in lower or "меню" in lower and "портфель" in lower:
        kind = "menu"
    elif "сигнал покупки" in lower or "buy signal" in lower:
        kind = "buy"
    elif "сигнал продажи" in lower or "sell signal" in lower:
        kind = "sell"
    elif text.startswith("🏁 Итог наблюдения"):
        kind = "watch_end"
    elif text.startswith("🔎 Наблюдение") or "watch only" in lower or "shadow re-entry" in lower:
        kind = "watch"
    elif "v2 shadow" in lower:
        kind = "v2_shadow"
    elif "единый портфель" in lower or "portfolio" in lower:
        kind = "portfolio"
    else:
        kind = "other"

    symbol = None
    markdown_match = _MARKDOWN_SYMBOL_RE.search(text)
    if markdown_match:
        symbol = markdown_match.group(1)
    else:
        symbol_match = _SYMBOL_RE.search(text)
        if symbol_match:
            symbol = symbol_match.group(1)

    tf = None
    tf_match = _TF_RE.search(text)
    if tf_match:
        tf = tf_match.group(1)

    preview = " ".join(text.replace("`", "").replace("*", "").split())
    if len(preview) > 180:
        preview = preview[:177] + "..."
    return {
        "message_kind": kind,
        "sym": symbol,
        "tf": tf,
        "text_preview": preview,
    }
