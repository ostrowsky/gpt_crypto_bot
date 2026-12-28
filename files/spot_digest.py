"""Daily diagnostics, separate live P6, paper events and service health."""
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean, median
from zoneinfo import ZoneInfo

import numpy as np

from audit_swing_cycle import swings, hit, COST

TZ = ZoneInfo("Europe/Budapest")
WINDOWS = (1, 7, 30, 90)
FOCUS = "2026-12-27T22:04:24Z"
SPOT = "2026-12-28T10:21:57Z"


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def net(buy, sell):
    return 100 * (sell * (1-COST) / (buy * (1+COST)) - 1)


def stats(values):
    return dict(n=len(values), avg=mean(values) if values else None,
                median=median(values) if values else None)


def records(path, start, end):
    with path.open("rb") as f:
        for line in f:
            if line.startswith(b'{"event": "') and not line.startswith((
                    b'{"event": "entry"', b'{"event": "exit"', b'{"event": "analysis_done"',
                    b'{"event": "telegram_delivery"')):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if start <= row.get("ts", "") < end:
                yield row


def short(rows, end):
    entries, opened, exits, scans, sent = [], {}, [], set(), Counter()
    for r in rows:
        kind, ts = r.get("event"), r["ts"]
        if kind == "analysis_done":
            scans.add(datetime.fromisoformat(ts.replace("Z","+00:00")).astimezone(TZ).date())
        elif kind == "telegram_delivery" and ts >= iso(end-timedelta(days=1)):
            sent[r.get("delivery_stage")] += 1
        elif kind in ("entry", "exit"):
            key = r.get("sym"), r.get("tf")
            if kind == "entry" and (r.get("price") or 0) > 0:
                opened[key] = dict(ts=ts, buy=r["price"], pnl=None)
                entries.append(opened[key])
            elif kind == "exit":
                trade = opened.get(key)
                buy, sell = r.get("entry_price"), r.get("exit_price")
                if trade and trade["buy"] == buy and sell and sell > 0:
                    trade["pnl"] = net(buy, sell)
                    del opened[key]
                exits.append((ts, key, buy, sell))
    def summary(a, b):
        chosen = [x for x in entries if a <= x["ts"] < b]
        closed = [x["pnl"] for x in chosen if x["pnl"] is not None]
        return dict(entries=len(chosen), **stats(closed))
    windows = {}
    for n in WINDOWS:
        start = end-timedelta(days=n)
        windows[str(n)] = dict(**summary(iso(start), iso(end)),
            scan_days=sum(start.date() <= d < end.date() for d in scans))
    seen, repeats = set(), 0
    for ts, key, buy, sell in exits:
        if ts >= iso(end-timedelta(days=1)):
            repeats += int((key,buy,sell) in seen)
            seen.add((key,buy,sell))
    return dict(windows=windows, delivery=dict(sent), repeat_keys=repeats,
                phases=[summary(a,b) for a,b in zip(
                    [iso(end-timedelta(days=90)), FOCUS, SPOT], [FOCUS, SPOT, iso(end)])])


def forward(folder, end):
    # Each frame contains the current open, prior closed price, daily sigma,
    # and only signals emitted by consecutive live scans.
    frames = {}
    for path in folder.glob("*.json"):
        if path.stem.isdigit() and int(path.stem)*14400 < end.timestamp():
            frames[int(path.stem)] = read(path)
    series = defaultdict(list)
    for t, frame in sorted(frames.items()):
        for sym, row in frame.items():
            series[sym].append((t, row))
    trades, benchmarks = [], {}
    for sym, rows in series.items():
        blocks = [[]]
        for t, row in rows:
            if blocks[-1] and t != blocks[-1][-1][0]+1:
                blocks.append([])
            blocks[-1].append((t, row))
        for block in blocks:
            closes = np.array([r[1] for _, r in block])
            legs, bound = swings(closes, np.array([r[2] for _, r in block]))
            ended = {e["entry"]: (j,e) for j,(_,r) in enumerate(block)
                     for e in r[3] if e["kind"] == "end"}
            for i,(t,r) in enumerate(block):
                for event in r[3]:
                    if event["kind"] != "start":
                        continue
                    item = dict(t=t, pnl=None, early=None, cycle=None, retained=None, excess=None)
                    trades.append(item)
                    if t not in ended:
                        continue
                    j, sale = ended[t]
                    buy, sell = event["price"], sale["price"]
                    item["pnl"] = net(buy,sell)
                    pair = t, block[j][0]
                    if pair not in benchmarks:
                        later = frames[pair[1]]
                        benchmarks[pair] = {s: net(x[0],later[s][0]) for s,x in frames[t].items()
                                            if s in later and s != "USDTUSD"}
                    others = [v for s,v in benchmarks[pair].items() if s != sym]
                    if others and sym != "USDTUSD":
                        item["excess"] = item["pnl"]-mean(others)
                    # Row i contains close of i-1. Omit left-censored first leg.
                    if i >= bound or not i:
                        continue
                    item.update(early=False, cycle=False)
                    for leg in legs:
                        a,k,_ = leg
                        if a == 0 and a <= i <= k:
                            item.update(early=None, cycle=None)
                            break
                        early, _, full = hit(leg, closes[a], closes[k], i+1, j+1, buy, sell)
                        if early:
                            item.update(early=True, cycle=bool(full),
                                        retained=100*(sell-buy)/(closes[k]-buy))
                            break
    result = {}
    for n in WINDOWS:
        cutoff = (end-timedelta(days=n)).timestamp()
        selected = [x for x in trades if x["t"]*14400 >= cutoff]
        def values(key):
            return [v[key] for v in selected if v[key] is not None]
        expected = sum(cutoff <= t*14400 < end.timestamp()
                       for t in range(int(cutoff//14400), int(end.timestamp()//14400)+1))
        result[str(n)] = dict(frames=sum(t*14400 >= cutoff for t in frames), expected=expected,
            starts=len(selected), scored=len(values("early")), early=sum(values("early")),
            cycles=sum(values("cycle")), returns=stats(values("pnl")),
            retained=stats(values("retained")), excess=stats(values("excess")))
    return result

def build(root, day):
    end = datetime.fromisoformat(day).replace(tzinfo=TZ)+timedelta(days=1)
    start = iso(end-timedelta(days=90))
    data = {}
    for name in ("bot","agent"):
        path = root / (name+"_events.jsonl")
        if path.exists():
            data[name] = short(records(path, start, iso(end)), end)
    runtime = root/".runtime"
    data["p6"] = forward(runtime/"p6_forward", end)
    states = read(runtime/"p6_trends.json")
    wl = set(read(root/"watchlist.json"))
    cursor = int(datetime.now(timezone.utc).timestamp()//14400)
    data["health"] = dict(watch=len(wl), cursor=cursor,
        warming=sum(states.get(s,{}).get("ready") is False and states[s].get("cursor")==cursor
                    and not states[s].get("error") for s in wl),
        ready=sum(bool(states.get(s,{}).get("ready")) and states[s].get("cursor")==cursor
                  and not states[s].get("error") for s in wl),
        active=sum(len(v.get("active",[])) for v in states.values()),
        error=sum(bool(states.get(s,{}).get("error")) for s in wl))
    for name in ("agent", "bot"):
        path = root/(name+"_events.jsonl")
        if path.exists():
            with path.open("rb") as stream:
                stream.seek(max(0,path.stat().st_size-4_000_000))
                for line in reversed(stream.readlines()):
                    if b'"analysis_done"' in line:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if row.get("event") == "analysis_done":
                            data["health"][name] = [row["ts"], row.get("n_scanned")]
                            break
    return data


def pct(x):
    return "н/д" if x is None else f"{x:+.2f}%"


def ratio(x, n):
    return f"{x}/{n} ({100*x/n:.1f}%)" if n and x is not None else "н/д"


def render(report):
    d = report["spot_daily"]
    h = d["health"]
    out = [f"Бот · {report['latest_day']} · Будапешт",
           "P6 · 4ч · по дате входа",
           "Окно · срезы · старты · ранние · полные циклы"]
    for n in WINDOWS:
        x = d["p6"][str(n)]
        out.append(f"{n}д · {x['frames']}/{x['expected']} · {x['starts']} · "
                   f"{ratio(x['early'],x['scored'])} · {ratio(x['cycles'],x['scored'])}")
    z = d["p6"]["90"]
    out += [f"90д · вне первой трети {ratio(z['scored']-z['early'],z['scored'])} · "
            f"без оценки {z['starts']-z['scored']}",
            f"Удержано роста у ранних, медиана {pct(z['retained']['median'])} (n={z['retained']['n']})",
            f"Закрытые P6 · средняя {pct(z['returns']['avg'])} · медиана {pct(z['returns']['median'])} (n={z['returns']['n']})",
            f"Сверх равновесной корзины других USDT-пар за те же часы "
            f"{pct(z['excess']['avg'])} (n={z['excess']['n']}, ожидание случайного выбора)",
            "Оценены закрытые входы на завершённых участках. Неполные окна предварительны."]
    if not z["frames"]:
        out = out[:2]+["Нет живых срезов за период. Исторический прогрев исключён."]
    elif not z["scored"]:
        out = out[:2]+[f"За день срезов {d['p6']['1']['frames']}/{d['p6']['1']['expected']} · "
                       f"стартов {d['p6']['1']['starts']}",
                       f"За 90д стартов {z['starts']}, закрыто {z['returns']['n']}. "
                       "Данных для оценки полных циклов пока нет."]
    out += ["", "Сканер и агент · виртуальные входы",
            "Окно · дни со сканами · закрыто/входов · средняя · медиана"]
    for key, label in (("bot","Сканер"),("agent","Агент")):
        if key not in d:
            out.append(label+" · нет журнала")
            continue
        out.append(label)
        for n in WINDOWS:
            x = d[key]["windows"][str(n)]
            out.append(f"{n}д · {x['scan_days']}/{n} · {x['n']}/{x['entries']} · "
                       f"{pct(x['avg'])} · {pct(x['median'])}")
        out.append("90д до смены / с 27.12 / весь Spot с 28.12 · " +
                   " / ".join(f"{pct(y['avg'])} (n={y['n']})" for y in d[key]["phases"]))
    out.append("По дате входа. Издержки 0,15% на сторону. Средние по сделкам, без расчёта капитала.")
    latest = report["latest"]
    q = d.get("quality", {})
    out += ["", "Диагностика дня · сканер и агент",
            f"Пропущено эпизодов от 3% · {ratio(q.get('missed_trends'),q.get('trend_episodes_total'))}",
            f"Ложные входы по оценке дня · {ratio(q.get('false_positive_buys'),q.get('buys_total'))}",
            (f"Из топ-20 биржи в списке {latest['watchlist_top_count']} · "
             f"ранних по дневному критерию {ratio(latest['early'],latest['watchlist_top_count'])}"
             if latest.get('critic_present') and latest.get('goal_denominator_consistent')
             else "Топ-20 · нет согласованных данных"),
            "", "Ранжирование · отложенная выборка"]
    t = report["training_results"]
    at = t.get("generated_at_utc") or ""
    if t.get("evidence_valid") and at and 0 <= (datetime.fromisoformat(report['generated_at_utc'].replace('Z','+00:00')) -
            datetime.fromisoformat(at.replace('Z','+00:00'))).total_seconds() <= 86400:
        out += [f"{at[:16]} UTC · {t['label']}",
                "Разница с базой, п.п. · " + " · ".join(
                    f"Top-{x['top_n']} {x['delta_avg_target_return']:+.4f} (n={x['ranker_count']})"
                    for x in t["top_n"])]
    else:
        out.append("Нет свежей подтверждённой оценки ранжирования")
    stale = sum(report[k].get('status') == 'stale' for k in
                ('shadow_tail_selector','shadow_entry_admission','blocker_reward','portfolio_replacement'))
    learner = report["exit_failure_learning"]
    if learner.get("evidence_valid") and learner.get("status") == "fresh/shadow-only":
        out.append("Ошибки выхода · "+learner["detail"])
    out += [f"Устаревших проверок {stale}/4 · контур {report['automatic_learning_loop'].get('state','UNKNOWN')}",
            "", "Состояние на момент сборки",
            f"Spot {h['watch']} · P6 готовы {h['ready']}/{h['watch']} · набирают историю {h['warming']} · "
            f"активных {h['active']} · ошибок {h['error']}"]
    for key,label in (("bot","Сканер"),("agent","Агент")):
        if key in d:
            if h.get(key):
                ts, size = h[key]
                unit = "монет" if key == "bot" else "пар × интервалов"
                out.append(f"{label} · последний обход {ts[:16]} UTC · {size} {unit}")
            a = d[key]["delivery"]
            out.append(f"{label} за день · Telegram принято {a.get('ok',0)}, ошибок {a.get('failed',0)} · "
                       f"повторы цен входа и выхода {d[key]['repeat_keys']}")
    return "\n".join(out)
