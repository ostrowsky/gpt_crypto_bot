"""Local human-readable report, no external services or publication."""
from html import escape
import json
import numpy as np
import pandas as pd
from audit_spot542 import OUT, COST


def pct(x):
    return "—" if pd.isna(x) else f"{x:.2f}%"


def ratio(a,b):
    return f"{int(a)}/{int(b)} · {pct(100*a/b)}" if b else "—"


def interval(x):
    return "—" if x is None else f"[{x[0]:+.2f}, {x[1]:+.2f}]"


def table(headers, rows, name=""):
    tr = lambda items, tag: "<tr>"+"".join(f"<{tag}>{escape(str(i))}</{tag}>" for i in items)+"</tr>"
    return (f'<div class="scroll"><table id="{name}"><thead>'+tr(headers.split("|"),"th")+
            "</thead><tbody>"+"".join(tr(row,"td") for row in rows)+"</tbody></table></div>")


def run():
    read = lambda name: pd.read_csv(OUT/(name+".csv"))
    c,t,l,base = map(read,["coverage","trades","trends","controls"])
    summary = json.loads((OUT/"summary.json").read_text())
    actual = summary["all"]
    random = base.iloc[1:]
    assert len(c)==542 and c.symbol.is_unique and len(random)==20
    assert t.full.sum()==actual["full"] and l.full.sum()==actual["legs_full"]
    assert t.groupby(["symbol","entry"]).size().max()==1
    periods, moves = [], []
    for key,x in summary.items():
        if key == "all":
            label, span = "Весь период",l
        elif key == "before2024":
            label,span = "До 2024", l[l.year<2024]
        elif key == "since2024":
            label,span = "С 2024",l[l.year>=2024]
        else:
            label,span = key,l[l.year==int(key)]
        periods.append([label,x["entries"],ratio(x["early"],x["scored"]),ratio(x["full"],x["scored"]),
                        x["closed"],pct(x["avg"]),pct(x["median"]),interval(x["net_ci"]),pct(x["excess"])])
        moves.append([label,len(span),ratio(span.early.sum(),len(span)),ratio(span.full.sum(),len(span)),
                      ratio(span.full.sum(),span.early.sum())])
    assets = []
    for x in c.itertuples():
        n = 0 if pd.isna(x.entries) else int(x.entries)
        assets.append([x.symbol,x.first[:10],x.bars,x.eligible,n,
                       ratio(x.early,x.scored) if n else "—",ratio(x.legs_full,x.trends) if n else ratio(0,x.trends),
                       int(x.closed) if n else 0,pct(x.avg),pct(x.median)])
    comparisons = []
    for k,label in [("precision","Ранние входы"),("cycles","Полные циклы"),("avg","Средняя сделка")]:
        comparisons.append([label,pct(actual[k]),pct(random[k].mean()),pct(random[k].min()),
                            pct(random[k].max()),f"{sum(random[k]<actual[k])}/20"])
    selected = t[t.known & t.early & (t.end>=0)]
    lag = selected.lag
    n = len(selected)
    overview = [("Монет с прогревом",f"{(c.eligible>0).sum()}/542"),
                ("Входов P6",f"{len(t):,}"),("Ранних входов",pct(actual['precision'])),
                ("Полных циклов",pct(actual['cycles'])),("Средняя сделка",pct(actual['avg']))]
    cards = "".join(f"<div>{a}<strong>{b}</strong></div>" for a,b in overview)
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>P6 · исследование Binance Spot</title><style>
body{{background:#f4f7f8;color:#142c3e;font:16px/1.55 system-ui;margin:4% auto;padding:0 3%;max-width:1360px}}
h1{{font-size:clamp(26px,4vw,48px);line-height:1.1}}h2{{margin:38px 0 8px}}
header{{color:#057366;font-weight:700;letter-spacing:2px}}
section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}}
section div{{background:#103448;border-radius:10px;padding:16px;color:#e6ffff}}strong{{display:block;font-size:27px}}
.scroll{{overflow:auto;max-height:580px;border-radius:8px}}table{{border-collapse:collapse;background:white;white-space:nowrap;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
td,th{{text-align:right;padding:10px;border-bottom:1px solid #dfebed}}th{{position:sticky;top:0;background:#dbeae9}}td:first-child,th:first-child{{text-align:left;font-weight:bold}}
tr:hover{{background:#e6f8f2}}input{{padding:10px;width:250px;margin-bottom:12px}}p{{max-width:1000px}}
</style><header>BINANCE SPOT · 4 ЧАСА · UTC</header>
<h1>Как часто P6 ловит начало и вершину роста</h1>
<p>{c['first'].min()} — {c['last'].max()} UTC. Все сигналы, включая пересекающиеся входы. Ограничений капитала нет.</p>
<section>{cards}</section>
<h2>Охват отдельных трендов</h2>
<p>Каждый завершённый рост учитывается один раз, по году минимума. Учитываем только закрытые сделки. Последний столбец показывает, как часто после раннего входа удавалось выйти у вершины.</p>
{table("Период|Тренды|Есть ранний вход|Полный цикл|Цикл среди пойманных",moves,"legs")}
<h2>Качество сигналов</h2>
<p>Год входа. Для точности доступны {actual['scored']} из {len(t)} сигналов. Нет выхода у {len(t)-actual['closed']}, у ещё {actual['closed']-actual['scored']} закрытых исход тренда не определён. Доходность по всем закрытым, до ограничения капитала, после модельных издержек {100*COST:.2f}% на сторону.</p>
{table("Входы по годам|Всего|Ранние|Циклы|Закрыты|Средняя|Медиана|95% ДИ средней|Сверх рынка",periods,"signals")}
<h2>Куда пришёлся выход</h2>
<p>Среди {n} ранних входов с известным результатом выход раньше окна вершины — {ratio((lag<-24).sum(),n)}, в пределах суток — {ratio((lag.abs()<=24).sum(),n)}, позже — {ratio((lag>24).sum(),n)}. Медиана удержанной доли движения от входа до пика — {pct(actual['retained'])}.</p>
<h2>Контроль случайными входами</h2>
<p>20 повторов. В каждой монете, непрерывном участке и месяце случайно берём столько же доступных открытий свечей. Выход и издержки одинаковы. Это диагностический контроль, не независимая проверка.</p>
{table("Показатель|P6|Среднее контроля|Минимум|Максимум|P6 выше",comparisons,"controls")}
<p>Сравнение для {actual['compared']} сделок с равновесной корзиной других USDT-пар за те же часы, у которых есть непрерывные цены на всём интервале. Разность {actual['excess']:+.3f} п.п., 95% ДИ {interval(actual['excess_ci'])} п.п. USDTUSD исключена из сравнения с рынком. Интервалы по 3 000 выборкам месяцев входа с возвращением.</p>
<h2>Все 542 пары</h2>
<input aria-label="Поиск монеты" placeholder="Введите тикер, например TRX" oninput="for(const r of document.querySelectorAll('#pairs tbody tr')) r.hidden=!r.cells[0].innerText.includes(this.value.trim().toUpperCase())">
{table("Пара|Начало|Свечей|После прогрева|Входы|Ранние входы|Циклы / тренды|Закрыты|Средняя|Медиана",assets,"pairs")}
<h2>Правила и ограничения</h2>
<p>Исходные свечи Binance Spot. В конце использовано только открытие последней свечи. Индикаторы заново прогреваются на каждом непрерывном отрезке. Всего {c.bars.sum():,} свечей, {c.segments.sum()-len(c)} разрывов. После прогрева ноль означает отсутствие пригодной истории. Прочерк означает отсутствие знаменателя.</p>
<p>После наблюдения P6 ждёт 12 часов. Нужны два из трёх закрытий выше исходной цены, включая последнее, и повышение минимума третьей свечи относительно первой. Решение исполняется на следующем открытии. Рост длится минимум 4 дня, логарифм роста не меньше максимума из ln(1,08) и четырёх дневных сигм. Завершение фиксируется откатом на 2,5 сигмы. Разметка используется только для оценки.</p>
<p>Ранний вход — до первого пересечения трети логарифмического роста и в пределах этой трети по цене. Для полного цикла выход нужен в пределах 24 часов от пика закрытий, с сохранением 80% роста от дна и прибылью после затрат. Средняя сделка не является доходностью счёта. Список взят на дату теста и не включает исчезнувшие пары. История многократно использовалась для исследований.</p></html>"""
    (OUT/"report.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    run()
