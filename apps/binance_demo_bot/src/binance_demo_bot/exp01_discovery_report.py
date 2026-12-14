"""Render the offline Russian review report from EXP-01-R tables."""
from pathlib import Path
import base64
import csv
import json
import numpy as np
from exp01_rediscovery import OUT, DATA, HORIZONS, STEP, DAY, LIMIT
from exp01_reconcile import START, DAYS, METHODS

LABELS = ["5м", "15м", "30м", "1ч", "2ч", "4ч", "8ч", "24ч", "48ч"]


def table(name):
    with (OUT/name).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def basic(rows):
    return (sum(int(x["trades"]) == 0 for x in rows), sum(int(x["stopped"]) for x in rows),
            max(int(x["trades"]) for x in rows), sum(float(x["net"]) > 0 for x in rows))


def heat(x):
    if not np.isfinite(x):
        return "<td>—</td>"
    color = "#d4f1e8" if x > 0 else "#fae5de" if x < 0 else "#edf2f6"
    return f'<td style="background:{color}">{x:+.2f}</td>'


def average(rows, field):
    return np.average([float(x[field]) for x in rows], weights=[int(x["n"]) for x in rows])


def graph():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#17324a", "axes.edgecolor": "#bacad4",
                         "axes.labelcolor": "#17324a", "xtick.color": "#29465a",
                         "ytick.color": "#29465a", "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    eq = np.load(OUT/"daily.npz")
    curves = dict(zip(eq["variants"], 100+eq["pnl"].cumsum(1)))
    ax = axes[0]
    for key, label in [("STOP", "База ±0,5%"), ("240", "4 часа"),
                       ("1440", "24 часа"), ("2880", "48 часов")]:
        ax.step(np.arange(15), np.r_[100, curves["BTC/0/22/"+key][:14]], where="post", label=label)
    ax.axhline(100, c="#203344", ls=":", label="USDT")
    ax.set(title="BTCUSDT · первые 14 дней с 01.11.2019", xlabel="День", ylabel="Капитал, USDT")
    ax.legend(ncol=2, fontsize=8)
    ax = axes[1]
    rank = {x["method"]:float(x["net22"]) for x in table("ranking.csv")
            if x["minutes"] == "1440" and x["K"] == "1"}
    names = ["Случайно", "Оборот", "Импульс", "Ridge", "CatBoost RMSE", "QueryRMSE", "LambdaMart"]
    values = [rank[k] for k in METHODS]
    ax.barh(names, values, color="#be6246")
    ax.invert_yaxis()
    ax.set(title="H04 · выбор одной пары, 24 часа", xlabel="Среднее после 22 б.п., базисные пункты")
    for a in axes:
        a.set_axisbelow(True)
        a.grid(alpha=.2)
    fig.savefig(OUT/"portfolios.png", dpi=150)
    plt.close(fig)
    market = table("market.csv")
    moves = table("excursions.csv")[-9:]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    ax = axes[0]
    for k, label in [("gross", "До расходов"), ("net12", "12 б.п."), ("net22", "22 б.п."),
                     ("net44", "44 б.п.")]:
        ax.plot(LABELS, [float(x[k]) for x in market], marker="o", label=label)
    ax.set(title="H02 · одни и те же входы", ylabel="Средняя доходность, б.п.")
    ax.axhline(0, c="#12344a", ls=":")
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    ax = axes[1]
    for k, label, color in [("mfe_bp", "Максимальный рост", "#068273"),
                            ("mae_bp", "Максимальное падение", "#be6246")]:
        ax.bar(LABELS, [float(x[k])/100 for x in moves], label=label, color=color)
    ax.set(title="Движение внутри окна от цены входа", ylabel="Средний экстремум, %")
    ax.legend(fontsize=8)
    for a in axes:
        a.set_axisbelow(True)
        a.grid(axis="y", alpha=.2)
    fig.savefig(OUT/"market.png", dpi=150)
    plt.close(fig)


def image(name):
    b64 = base64.b64encode((OUT/name).read_bytes()).decode()
    return f'<img alt="{name}" src="data:image/png;base64,{b64}">'


def render():
    graph()
    pairs = table("pairs.csv")
    n = sum(int(x["n"]) for x in pairs)
    bars = sum(int(x["bars"]) for x in pairs)
    available = sum(int(x["candidates"]) for x in pairs)
    missing = ", ".join(x["symbol"] for x in pairs if not int(x["n"]))
    start = min(x["first"] for x in pairs if x["first"])
    end = max(x["last"] for x in pairs if x["last"])
    portfolios = table("portfolios.csv")
    none, stops, most, positive = basic(portfolios)
    low = min(float(x["holm"]) for x in table("contrasts.csv"))
    cells = table("map.csv")
    def row(label, values):
        return "<tr><th>"+label+"</th>"+"".join(heat(x) for x in values)+"</tr>"
    matrix = ""
    for k in range(8):
        flags = ["↑" if k & 4 else "↓", "≥15k" if k & 2 else "<15k", "↑" if k & 1 else "↓"]
        items = [x for x in cells if int(x["group"]) == k]
        matrix += row(" · ".join(flags)+f' ({int(items[0]["matched"]):,})',
                      [float(x["net22"]) for x in items])
    def results(prefix):
        sub = [x for x in portfolios if x["variant"].startswith(prefix)]
        z, frozen, peak, plus = basic(sub)
        return f"<tr><th>{prefix}</th><td>{len(sub)}</td><td>{z}</td><td>{frozen}</td><td>{peak}</td><td>{plus}</td></tr>"
    quant = ""
    for model in ("constant", "cell"):
        r = [x for x in table("quantiles.csv") if x["model"] == model and x["full"] == "1"]
        quant += "<tr><th>"+model+"</th><td>"+str(sum(int(x["n"]) for x in r))+"</td>"
        quant += "".join(f"<td>{average(r,k):.3f}</td>" for k in
                         ("loss10","loss50","loss90","coverage80","width_bp"))+"</tr>"
    btc = np.load(DATA/"btc-h02.npy", mmap_mode="r")
    first = np.searchsorted(btc[:, 0], START*DAY+STEP)
    last = np.searchsorted(btc[:, 0], LIMIT*DAY)-1
    if btc[first, 0] != START*DAY+STEP or btc[last, 0] != LIMIT*DAY-STEP:
        raise ValueError("missing BTC boundary")
    buy = np.floor(30/float(btc[first, 1])*100000)/100000
    hold = buy*(btc[last, 4]-btc[first, 1]*1.0022)
    q = [x for x in portfolios if int(x["bp"]) == 22]
    best = max(q, key=lambda x: float(x["net"]))
    text = f"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>EXP-01 · Экономика входа</title>
<style>body{{margin:auto;max-width:1120px;padding:4%;font:16px/1.55 Segoe UI,Arial;color:#15344a}}
small,b{{color:#006e68}}h1{{font-size:36px;line-height:1.15}}h2{{border-top:1px solid #b6cbd4;padding-top:16px}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:7px;text-align:right;border-bottom:1px solid #dce5eb}}th:first-child{{text-align:left}}
section{{overflow:auto}}img{{width:100%}}aside{{background:#edf5f7;padding:18px}}@media print{{table,img{{break-inside:avoid}}}}</style>
<small>BINANCE SPOT / USDT &nbsp; · &nbsp; EXP-01-R &nbsp; · &nbsp; 14.12.2026 &nbsp; · &nbsp; SIMULATION</small>
<h1>Почему проверенные входы не прошли отбор</h1>
<aside><b>Кандидатов для теневого запуска нет.</b> Из {len(portfolios)} непрерывных сценариев
{none} остались в USDT без сделок. В {stops} сработал запрет новых покупок.
Максимум {most} закрытия при минимуме 500. Просмотренная история не является независимой проверкой.</aside>
<h2>01 &nbsp; Рынок и расходы</h2>
<p>{start} — {end} UTC. В каталоге {len(pairs)} обозначений, {bars:,} проверенных пятиминутных строк.
Из {available:,} моментов с закрытой 15-минутной свечой {n:,} имеют общее покрытие всех горизонтов
при обеих задержках. Вне общего набора {available-n:,}. Без общего окна: {missing}.</p>
{image("market.png")}
<p>1 базисный пункт (б.п.) равен 0,01%. Положительный максимум внутри окна можно увидеть
задним числом. Для его реализации потребовалось бы заранее знать момент выхода.
Рыночные исходы пересекаются. Их нельзя складывать как прибыль счёта.</p>
<h2>02 &nbsp; Карта по известным на входе признакам</h2>
<p>В строке последовательно указаны знак движения за сутки, оборот за последние 15 минут
в USDT, знак движения за эти 15 минут и число полных наблюдений. ↑ включает нуль.
Нужны непрерывные сутки прошлого. Ячейка показывает среднее после 22 б.п. при задержке
5 минут. Интервалы и пропуски приведены в map.csv, 14-дневные срезы в blocks.csv.</p>
<section><table><tr><th>24ч · оборот · 15м (N)</th>{"".join("<th>"+x+"</th>" for x in LABELS)}</tr>{matrix}</table></section>
<h2>03 &nbsp; Реализуемость при ограниченном капитале</h2>
<p>С 01.11.2019, {DAYS} дней. Старт 100 USDT, до 30 USDT на позицию. Один слот.
Потеря или просадка от 1 USDT блокирует дальнейшие входы, ранее открытая позиция
завершается. Капитал между днями не сбрасывается. Комиссии и проскальзывание
заданы общей стоимостью цикла от входного номинала.</p>
{image("portfolios.png")}
<section><table><tr><th>Серия</th><th>Всего</th><th>Без сделок</th><th>Стоп входов</th><th>Макс. закрытий</th><th>Итог &gt; 0</th></tr>
{results("BTC/")}{results("H04/")}{results("next/")}</table></section>
<p>BTC — H02, H04 — ранжирование, next — H07, возврат к среднему, H01 и H03.
Из {positive} положительных итогов ни один не прошёл фильтр. Пример смещения
при выборе максимума среди сценариев 22 б.п.: {best["variant"]}, +{float(best["net"]):.3f}
USDT при {best["trades"]} закрытиях. Для сравнения CASH дал 0 USDT, BTC buy &amp; hold
на 30 USDT без стопа дал {hold:+.2f} USDT. У последнего другой риск.</p>
<p>Минимальное p после поправки Холма на 1 848 парных сравнений — {low:.4f}.
Базы — хранение USDT и BTC с барьерами ±0,5%, при неоднозначности стоп первым.
Общие круговые блоки по 14 дней, 10 000 повторов. Номинальные интервалы не
исправляют смещение отбора. Дефлированный Sharpe в portfolios.csv является
диагностикой с допущением независимости доходностей, нарушаемым остановками.</p>
<h2>04 &nbsp; Проверка прогнозов</h2>
<p>H04 использует сохранённые прогнозы Ridge, CatBoost и ранжирующих моделей,
пересчитанные агрегаты по 29 окнам 24/3/3 месяца. У последнего окна только 40 дней.
На графике показаны доступные исходы каждого метода. Для сравнения на общих
временах используйте matched-ranking.csv. Входы всех 15-минутных срезов
отличаются от расписания портфеля раз в 3 часа.</p>
<p>Новая оценка квантилей 24-часовой доходности в полночь UTC. Полные 28 окон,
зазор 48 часов. Общие квантили и квантили восьми групп. Чем ниже функция потерь,
тем лучше. Целевое покрытие — 0,80. Ширина и потери в б.п.</p>
<section><table><tr><th>Модель</th><th>N</th><th>Q10</th><th>Q50</th><th>Q90</th><th>Покрытие</th><th>Ширина</th></tr>{quant}</table></section>
<h2>05 &nbsp; Решения и границы</h2>
<p>H02: смена срока отклонена. H04: выбор одной монеты не прошёл портфельные условия.
Top-3/5/10 оценены только как исследовательские корзины. H07: остаточный импульс не прошёл.
H01: пороги стоимости не решают проблему числа сделок. H03: барьеры и адаптивная
защита не прошли. Для сценариев без сделок экономический эффект не определён.</p>
<p>Claude: X4 улучшал убыточную базу, XSF и IMOM остановлены на обучении. Ранее
выделенный E4 Clean35 закрыт по EXP-02 и EXP-03.5. Эти серии не входят в 924
сценария. Общий Truth Harness FAIL TH-11 по историческому отчёту основного бота.</p>
<p>Исторические статусы торгов, размер шага, доставка и реальная исполнимость
каждого открытия не сертифицированы. Вход по OHLC — допущение. Условия исполнения
Demo и частичные исполнения не восстанавливаются из свечей. Не переносить
результаты на другие котировки и деривативы. Следующий шаг — сверить по времени
реальных кандидатов и исполнимые котировки, оценить мощность до новой проверки.
Не менять торговую политику.</p></html>"""
    (OUT/"report.html").write_text(text, encoding="utf8")
    print("BTC hold", hold, "pairs", len(pairs), "bars", bars, "support", n, "dates", start, end)


if __name__ == "__main__":
    render()
