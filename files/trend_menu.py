"""Read-only Telegram sections. No admission decisions or portfolio scoring."""
from datetime import datetime, timezone

from telegram import InlineKeyboardButton as Button, InlineKeyboardMarkup as Markup

import config
import p6_trends as p6


def snapshot():
    if not config.P6_TRACKING_ENABLED:
        return {}, "Сопровождение P6 выключено"
    try:
        data = p6.load(p6.STATE)
    except (OSError, ValueError):
        return {}, "Не удалось прочитать данные P6"
    return data, "" if data else "Ожидается первый срез P6"


def sections(states, now):
    active, pending, delayed = [], [], []
    for sym, state in states.items():
        if state.get("error") or state.get("cursor") != now or not state.get("ready"):
            if state.get("active") or state.get("pending"):
                delayed.append(sym)
            continue
        for pos in state.get("active", []):
            active.append((sym, pos, state["price"]))
        if state.get("pending"):
            pending.append((sym, state["pending"], state["price"]))
    key = lambda row: (-row[1]["t"], row[0])
    return sorted(active, key=key), sorted(pending, key=key), sorted(delayed)


def short_rows(main, agent):
    groups = {}
    for sym, pos in main.items():
        groups.setdefault(sym, []).append(f"сканер {pos.tf} · {pos.entry_price:.8g}")
    for key, raw in agent.items():
        sym = raw.get("symbol") or key.split("|")[0]
        groups.setdefault(sym, []).append(
            f"агент {raw.get('tf','?')} · {float(raw['entry_price']):.8g}")
    return [f"{sym} · " + " / ".join(groups[sym]) for sym in sorted(groups)]


def view(section, page, states, problem, short, now):
    active, pending, delayed = sections(states, now)
    if section == "short":
        title = "🔎 Краткосрочные наблюдения · 15м / 1ч"
        note = "Виртуальные входы по алфавиту. Цены указаны отдельно для каждого источника."
        lines = short
    elif section == "shadow":
        return ("🧪 Экспериментальные модели\n\nF, C1, C+M и C+M с проверкой через 8 часов "
                "предназначены для теневого журнала. В списки P6 их результаты не попадают.",
                Markup([[Button("‹ Меню", callback_data="back_main")]]))
    else:
        confirmed = section == "positions"
        title = "📊 Позиции P6 · сопровождение" if confirmed else "👀 P6 · входа пока нет"
        note = "4ч · UTC · срез " + p6.stamp(now) + "\n"
        note += ("Это прежние входы модели. Новых сигналов покупки здесь нет." if confirmed
                 else "Проверка через 12 часов после начала наблюдения.")
        if delayed:
            note += f"\nБез свежей оценки по {len(delayed)} монетам. Подробности в /trends."
        lines = []
        for sym, pos, price in active if confirmed else pending:
            if confirmed:
                delta = (price/pos["buy"]-1)*100
                peak = max(pos["peak"], price)
                lines.append(f"🔹 {sym} [4h] · {delta:+.2f}%\n"
                             f"💰 Вход {pos['buy']:.8g} · {p6.stamp(pos['t'])}\n"
                             f"📍 Цена среза {price:.8g} · пик {peak:.8g}\n"
                             f"📉 От пика {(price/peak-1)*100:.2f}% · прошло {(now-pos['t'])*4} ч")
            else:
                lines.append(f"{sym} · {pos['buy']:.8g} · проверка {p6.stamp(pos['t']+3)}")
        if problem:
            note = problem
    size = 12
    pages = max(1, (len(lines)+size-1)//size)
    page = min(max(page, 0), pages-1)
    header = f"{title} · {len(lines)}" if lines or section == "short" or not problem else title
    body = "\n\n".join(lines[page*size:(page+1)*size])
    text = f"{header}\n{note}" + ("\n\n"+body if body else "")
    keys = []
    if pages > 1:
        text += f"\n\nСтраница {page+1}/{pages}"
        keys.append([Button(label, callback_data=f"{section}:{i}")
                     for label,i in (("‹ Назад",page-1),("Далее ›",page+1)) if 0 <= i < pages])
    keys.append([Button("Обновить", callback_data=f"{section}:{page}"),
                 Button("‹ Меню", callback_data="back_main")])
    return text, Markup(keys)


def current_bar():
    return int(datetime.now(timezone.utc).timestamp()*1000)//p6.STEP
