"""P6 watchlist tracking, independent of accounts and trade admission."""
import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

STEP = 14_400_000
ROOT = Path(__file__).resolve().parent / ".runtime"
STATE = ROOT / "p6_trends.json"
SUBS = ROOT / "p6_subscribers.json"
log = logging.getLogger(__name__)


def features(t, h, low, c):
    """Closed candles only. The original UP signals use UTC daily volatility."""
    n = len(c)
    daily = np.flatnonzero((t+1) % 6 == 0)
    daily = daily[daily >= 5]
    sd = np.full(n, np.nan)
    if len(daily) >= 61:
        values = sliding_window_view(np.diff(np.log(c[daily])), 60).std(axis=1, ddof=1)
        sd[daily[60]:] = np.clip(np.repeat(values, 6)[:n-daily[60]], .01, .12)
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, prev)-np.minimum(low, prev)
    atr = tr.copy()
    for j in range(1, n):
        atr[j] = atr[j-1]+(tr[j]-atr[j-1])/14

    def prior(count, reduce, shift=0):
        out = np.full(n, np.nan)
        out[count+shift:] = reduce(sliding_window_view(c[:n-1-shift], count), axis=1)
        return out

    bottom = np.minimum(prior(11, np.min), c)
    drop = np.log(prior(42, np.max, 11)/bottom)
    gain = np.log(c/bottom)
    higher = np.r_[False, low[1:] > low[:-1]]
    up = higher & (c > prior(3, np.max))
    quiet = up & (sd <= .03) & (drop >= 3*sd) & (gain >= .25*sd) & (gain <= 1.5*sd)
    quiet[1:] &= ~quiet[:-1]
    core = np.r_[False, quiet[:-1] & higher[1:] & (c[1:] > c[:-1]) & np.isfinite(sd[1:])]
    turn = (drop >= 2.5*sd) & (gain >= .4*sd) & (gain <= 1.25*sd)
    high = prior(12, np.max)
    base = (c > high) & (np.log(high/prior(12, np.min)) <= 1.5*sd)
    extra = up & (turn | base) & (gain <= 1.5*sd)
    extra[1:] &= ~extra[:-1]
    return sd, atr, core, extra


def track(t, buy, sd, atr):
    return dict(t=t, buy=buy, peak=buy, floor=buy-4*atr, sd=sd,
                arm=buy*max(1.08, float(np.exp(4*sd))), phase="trail")


def exit_due(v, t, close, atr, prior_floor, extended):
    """Evaluate the preceding close for the current opening t."""
    buy, phase = v["buy"], v["phase"]
    if phase in ("bounce", "structure"):
        if close <= v["guard"]:
            return True
        if phase == "bounce":
            return t >= v["until"] or close >= buy+.80*(v["peak"]-buy)
        if close < v["arm"]:
            return t % 3 == 0 and close < prior_floor
        v.update(phase="resume", peak=close, floor=buy+.85*(close-buy))
    peak = v["peak"] = max(v["peak"], close)
    floor = v["floor"] = max(v["floor"], peak-4*atr)
    lock = buy+.85*(peak-buy)
    armed = peak >= v["arm"]
    if close >= (max(floor, lock) if armed else floor):
        return False
    if not extended or close <= buy or phase == "resume":
        return True
    if armed and (lock < floor or (close-buy)/(peak-buy) >= .75):
        return True
    v.update(guard=max(buy, close*float(np.exp(-v["sd"]))), until=t+18,
             phase="bounce" if armed else "structure")
    return False


def advance(state, bars, allow=True):
    """One contiguous OHLC segment with epoch ms opens, including the current open."""
    if not len(bars):
        return []
    stamps = bars[:, 0].astype(np.int64)
    if np.any(stamps % STEP) or np.any(np.diff(stamps) != STEP):
        raise ValueError("non-contiguous P6 series")
    t = stamps//STEP
    last = state.get("cursor")
    if last is not None and t[-1] <= last:
        return []
    events = []
    active = state.setdefault("active", [])
    # After a long outage even a full response can lack the 61 daily
    # closes needed at the old cursor. Never bridge an unobservable gap.
    cold = (last is not None and state.get("ready") and len(t) >= 1000
            and np.count_nonzero(((t+1) % 6 == 0) & (t <= last) & (t >= t[0]+5)) < 61)
    if last is not None and (last < t[0] or cold):
        for v in active:
            events.append(dict(kind="unknown", t=max(last+1, int(t[0])), entry=v["t"]))
        if state.get("pending"):
            events.append(dict(kind="unknown", t=max(last+1, int(t[0])), entry=state["pending"]["t"]))
        state.clear()
        active = state.setdefault("active", [])
        last = None
    if len(t) < 367:
        if last is not None and state.get("ready"):
            raise ValueError("short P6 response")
        state.update(cursor=int(t[-1]), ready=False)
        return events
    o, h, low, c = bars[:, 1:].T
    sd, atr, core, extra = features(t[:-1], h[:-1], low[:-1], c[:-1])
    first = 1 if last is None else int(last-t[0])+1
    if last is not None and state.get("ready") and not np.isfinite(sd[first-1]):
        raise ValueError("insufficient overlap for P6 catch-up")
    for i in range(first, len(t)):
        if not np.isfinite(sd[i-1]):
            continue
        now, price = int(t[i]), float(o[i])
        close, atr0 = float(c[i-1]), float(atr[i-1])
        watch = state.get("watch")
        if watch and exit_due(watch, now, close, atr0, 0., False):
            state["free"] = max(now+1, watch["t"]+6)
            state.pop("watch")
        for v in active[:]:
            floor = float(c[i-9:i-3].min()) if v["phase"] == "structure" else 0.
            if exit_due(v, now, close, atr0, floor, True):
                events.append(dict(kind="end", t=now, entry=v["t"], price=price, buy=v["buy"]))
                active.remove(v)
        pending = state.get("pending")
        if pending and now == pending["t"]+3:
            state.pop("pending")
            above = c[i-3:i] > pending["buy"]
            if above[-1] and above.sum() >= 2 and low[i-1] > low[i-3]:
                active.append(track(now, price, float(sd[i-1]), atr0))
                events.append(dict(kind="start", t=now, price=price, watch=pending["t"]))
            else:
                events.append(dict(kind="expired", t=now, watch=pending["t"]))
        if (allow and (core[i-1] or extra[i-1]) and not state.get("watch")
                and now >= state.get("free", 0)):
            state["watch"] = track(now, price, float(sd[i-1]), atr0)
            state["pending"] = dict(t=now, buy=price)
            events.append(dict(kind="watch", t=now, price=price, rank=int(not core[i-1])))
    state.update(cursor=int(t[-1]), ready=bool(np.isfinite(sd[-1])), price=float(o[-1]))
    if state["ready"]:
        state["closed_bar"] = [float(c[-2]), float(sd[-1])]
    return events


def universe(watchlist, states):
    return set(watchlist) | {s for s, v in states.items() if v.get("active") or v.get("pending")}

def load(path):
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("invalid P6 snapshot")
    return data


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def subscribe(path, chat_id, enabled):
    chats = load(path)
    if enabled:
        chats[str(chat_id)] = True
    else:
        chats.pop(str(chat_id), None)
    store(path, chats)


def stamp(t):
    return datetime.fromtimestamp(t*STEP/1000, timezone.utc).strftime("%d.%m.%Y %H:%M")


def pages(lines):
    result, page = [], ""
    for line in lines:
        if len(page)+len(line)+1 > 3500:
            result.append(page)
            page = ""
        page += ("\n" if page else "")+line
    return result+[page] if page else result


def signal_card(symbol, event):
    """Only consecutive live bars reach this formatter. History uses event_text."""
    kind = event["kind"]
    asset = f"{symbol} [4h] · P6"
    when = stamp(event["t"]) + " UTC"
    if kind == "start":
        return (f"🟢 СИГНАЛ ПОКУПКИ · P6\n{asset}\n"
                f"💰 Цена входа модели {event['price']:.8g}\n"
                f"🕓 {when}\n✅ Рост подтверждён через 12 часов\n"
                "Пробный сигнал · без ордера")
    if kind == "end":
        change = 100*(event["price"]/event["buy"]-1)
        return (f"🔴 СИГНАЛ ПРОДАЖИ · P6\n{asset}\n"
                f"💰 Выход модели {event['price']:.8g} · {when}\n"
                f"Вход {event['buy']:.8g} · {stamp(event['entry'])} UTC\n"
                f"📊 Изменение {change:+.2f}% до издержек\n"
                "Сопровождение завершено · без ордера")
    if kind == "watch":
        return (f"👀 НАБЛЮДЕНИЕ · входа пока нет\n{asset}\n"
                f"Цена {event['price']:.8g} · {when}\n"
                f"Проверка {stamp(event['t']+3)} UTC")
    if kind == "expired":
        return f"⚪ Вход отменён · рост не подтвердился\n{asset} · {when}"
    return event_text(symbol, event)


def event_text(symbol, event):
    label = {"watch": "Наблюдение", "start": "Рост подтверждён", "end": "Завершение",
             "unknown": "Разрыв данных", "expired": "Рост не подтверждён"}[event["kind"]]
    line = f"{symbol} · {label} · {stamp(event['t'])}"
    if "price" in event:
        line += f" · {event['price']:.8g}"
    if "entry" in event:
        line += f" · начало {stamp(event['entry'])}"
    return line


def render(states, query, now):
    key = query.upper()
    selected = key if key.endswith("USDT") else key+"USDT"
    if key and selected not in states:
        return [f"{selected} · данных P6 нет."]
    current = {s: v for s, v in states.items() if s == selected} if key else states
    lines = ["📋 P6 · сопровождение и история · 4ч · UTC", "Здесь нет новых сигналов покупки."]
    alerts, delayed = [], []
    for sym, v in sorted(current.items()):
        fresh = v.get("cursor") == now and not v.get("error")
        if not fresh or not v.get("ready"):
            why = "нет свежих данных" if not fresh else "накопление истории"
            delayed.append(f"{sym} · {why}")
        tag = "" if fresh else " · устарело"
        for pos in v.get("active", []):
            alerts.append(f"{sym} · с {stamp(pos['t'])} · {pos['buy']:.8g} · пик {pos['peak']:.8g}{tag}")
        if v.get("pending"):
            alerts.append(f"{sym} · наблюдение с {stamp(v['pending']['t'])}{tag}")
    lines.append(f"Монет {len(current)} · без оценки {len(delayed)} · срез {stamp(now)}")
    lines.extend(alerts or ["Нет зарегистрированных активных трендов."])
    lines.extend(delayed)
    if key:
        lines.extend(event_text(selected, e) for e in reversed(current[selected].get("recent", [])))
    else:
        lines.append("/trends TRX — история · /trends on или /trends off — уведомления")
    return pages(lines)


def update(old, bars, now, allow):
    import copy
    state = copy.deepcopy(old)
    if bars is None or len(bars) == 0:
        raise ValueError("no bars")
    b = np.column_stack([bars[k] for k in "tohlc"]) if bars.dtype.names else bars
    if (b[-1, 0] != now*STEP or not np.isfinite(b).all() or np.any(b[:, 1:] <= 0)
            or np.any(np.diff(b[:, 0]) <= 0)
            or np.any(b[:, 2] < np.maximum(b[:, 1], b[:, 4]))
            or np.any(b[:, 3] > np.minimum(b[:, 1], b[:, 4]))):
        raise ValueError("stale or malformed P6 candles")
    breaks = np.flatnonzero(np.diff(b[:, 0]) != STEP)
    if len(breaks):
        b = b[breaks[-1]+1:]
    events = advance(state, b, allow)
    state.pop("error", None)
    state["recent"] = (old.get("recent", [])+events)[-30:]
    fresh = [e for e in events if e["t"] == now and old.get("cursor") == now-1]
    return state, fresh


async def scan(watchlist, fetch, now, path=STATE):
    states = load(path)
    symbols = set(watchlist)
    targets = universe(symbols, states)
    states = {k: v for k, v in states.items() if k in targets}
    sem = asyncio.Semaphore(4)
    notices = []
    tape = {}

    async def one(sym):
        old = states.get(sym, {})
        if old.get("cursor", -1) >= now and not old.get("error"):
            return
        try:
            async with sem:
                bars = await fetch(sym)
                state, fresh = await asyncio.to_thread(update, old, bars, now, sym in symbols)
            if not old.get("cursor"):
                # Historical signals used for warm-up were never announced.
                state["active"] = []
                state.pop("pending", None)
            if state.get("ready") and state.get("closed_bar"):
                tape[sym] = [state["price"], *state["closed_bar"], fresh]
            states[sym] = state
            notices.extend((event["kind"], signal_card(sym, event)) for event in fresh)
        except Exception as exc:
            states[sym] = dict(old, error=type(exc).__name__)
            log.warning("P6 %s unavailable (%s)", sym, type(exc).__name__)

    await asyncio.gather(*(one(sym) for sym in sorted(targets)))
    store(path, states)
    if tape:
        try:
            target = path.parent / "p6_forward" / f"{now}.json"
            store(target, {**load(target), **tape})
        except Exception:
            log.exception("P6 measurement gap at %d", now)
    log.info("P6 symbols=%d unavailable=%d active=%d", len(states),
             sum(bool(v.get("error")) for v in states.values()),
             sum(len(v.get("active", [])) for v in states.values()))
    messages = []
    for kind in ("end", "start", "watch", "expired", "unknown"):
        cards = sorted(card for k, card in notices if k == kind)
        messages.extend(s.rstrip() for s in pages([card+"\n" for card in cards]))
    return messages


async def deliver(messages, send, path):
    if not messages:
        return
    for chat, enabled in load(path).items():
        if not enabled:
            continue
        for message in messages:
            if not load(path).get(chat):
                break
            try:
                await send(int(chat), message)
            except Exception:
                log.warning("P6 notification failed")


async def run(watchlist, fetch, send):
    import aiohttp
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                now = int(time.time()*1000)//STEP
                messages = await scan(watchlist(), lambda sym: fetch(session, sym, "4h", limit=1000), now)
                await deliver(messages, send, SUBS)
            except Exception:
                log.exception("P6 tracking cycle failed")
            await asyncio.sleep(180)
