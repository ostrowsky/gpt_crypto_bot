"""Static Russian EXP-04.1 review page. All values from checked audit exports."""
import csv
import html
from pathlib import Path

import numpy as np

import exp04_audit as a
from exp04_tables import SOURCE

NAMES = ["Случайно", "Оборот", "Импульс", "Ridge", "RMSE", "QueryRMSE", "LambdaMART"]


def read(name):
    with (a.OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def number(x):
    return f"{float(x):.2f}" if x not in (None, "") else "—"


def percentage(n, d):
    return number(100*float(n)/float(d))+"%" if float(d) else "—"


def primary(rows, scope):
    selected = [x for x in rows if int(x["minutes"]) == 1440 and x["scope"] == scope]
    a.require(len(selected) == len(set(x["method"] for x in selected)) == 7, scope)
    return selected


def figure(rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    v = np.arange(len(rows))
    for ax in axes:
        ax.set_yticks(v, NAMES)
        ax.invert_yaxis()
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x", color="#e2eaf1")
        ax.set_axisbelow(True)
    ax = axes[0]
    for i,(key, name, color) in enumerate([("mean","Среднее","#265f93"),
                                            ("trim","Усечённое","#179782"),
                                            ("median","Медиана","#b55829")]):
        ax.scatter([float(x[key]) for x in rows], v+(i-1)*.19, color=color, s=38, label=name)
    ax.axvline(0, color="#637c8b", lw=.8)
    ax.set(title="Доходность до издержек", xlabel="Базисные пункты за 24 часа")
    ax.legend(fontsize=9, loc="lower left", frameon=False)
    ax = axes[1]
    for key, color, label in (("share05","#aacce5","5%"), ("share01","#487cad","1%"),
                              ("share001","#163f68","0,1%")):
        q = np.array([100*float(x[key]) for x in rows])
        ax.barh(v,q,height=.55,color=color,label=label)
        if key == "share05":
            for i, val in enumerate(q):
                ax.text(val+.5,i,f"{val:.1f}%", va="center",fontsize=9)
            ax.set_xlim(0, max(q)*1.25)
    ax.set(title="Доля валовых потерь в худших окнах", xlabel="Доля потерь, % · вложенные множества")
    ax.legend(ncol=3,fontsize=8,loc="upper center", bbox_to_anchor=(.5,-.14),frameon=False)
    fig.suptitle("EXP-04.1    /    Первое место рейтинга    ·    29 периодов",fontsize=15)
    fig.savefig(a.OUT/"losses.png",dpi=135)
    plt.close(fig)


def table(header, rows):
    def tr(cells, tag):
        return "<tr>"+"".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in cells)+"</tr>"
    return "<section><table>"+tr(header.split("|"),"th")+"".join(tr(r,"td") for r in rows)+"</table></section>"


def run():
    rows = read("summary")
    data = sorted(primary(rows,"all"),key=lambda x:a.METHODS.index(x["method"]))
    full = {x["method"]:x for x in primary(rows,"full")}
    pairs = {x["method"]:x for x in read("paired") if x["scope"]=="all"}
    conc = {(x["method"],x["kind"]):x for x in read("concentration")
            if x["scope"]=="all" and x["rank"]=="1"}
    figure(data)
    report = ['''<!doctype html><html lang="ru"><meta charset="utf-8">
<title>EXP-04.1 · Аудит отрицательных исходов</title>
<style>body{max-width:1120px;margin:4% auto;padding:0 2%;font:16px/1.55 system-ui;color:#193448}
h1,h2{line-height:1.2}h2{margin-top:40px}table{width:100%;font-size:14px;border-collapse:collapse}
td,th{text-align:right;padding:8px;white-space:nowrap;border-bottom:1px solid #d6e4ec}
th{background:#193f57;color:white}tr:nth-child(even){background:#f1f6fc}
td:first-child,th:first-child{text-align:left}section{overflow:auto}img{width:100%}a{color:#225a9b}</style>
<small>EXP-04.1　/　SIMULATION　/　01.11.2019 – 10.12.2026 UTC</small>
<h1>Где теряет первое место рейтинга</h1>
<p>Решение каждые 15 минут, вход через 5 минут, горизонт 24 часа. Данные уже изучались.
Показаны изменения цены до расходов. 100 б.п. равны 1%. Окна перекрываются.
Сумма таких движений не измеряет дневной результат счёта.</p>
<img src="losses.png" alt="Средние, медианы и концентрация отрицательных движений">''']
    items = list(zip(NAMES,data))
    report.append("<h2>01　Распределение и крайние потери</h2>")
    report.append(table("Метод|N|Среднее|Без 1% с краёв|Медиана|P1|P99|Среднее без №29",
                        [[name,d["n"],*[number(d[k]) for k in ("mean","trim","median","q01","q99")],
                          number(full[d["method"]]["mean"])] for name,d in items]))
    report.append("<p>Усечение симметрично и используется только для диагностики. "
                  "Период №29 содержит часть квартала. Обе сводки включают реальные экстремумы в основном среднем.</p>")
    report.append(table("Метод|Худшие 0,1%|Худший 1%|Худшие 5%|Главный символ|Доля|Главный день UTC|Доля",
                        [[name,*[percentage(d["loss"+k],d["loss"]) for k in ("001","01","05")],
                          *[val for key in ("symbol","day") for val in (
                              conc[d["method"],key]["id"],percentage(conc[d["method"],key]["loss"],d["loss"]))]]
                         for name,d in items]))
    report.append("<p>Знаменатель — сумма модулей всех отрицательных движений метода. "
                  "Хвосты входят друг в друга. День определяется по времени входа.</p>")
    report.append("<h2>02　Повторные окна и состав рейтинга</h2>")
    report.append(table("Метод|Отрицательных|Цепочек|Макс. окон|Первое в цепочке, б.п.|Общих окон|Лидер|Места 2–10",
                        [[name,d["negative"],d["chain_count"],d["chain_max"],number(d["first_loss_mean"]),
                          pairs[d["method"]]["paired"],number(pairs[d["method"]]["top"]),
                          number(pairs[d["method"]]["rest"])] for name,d in items]))
    report.append("<p>Слева объединены только пересекающиеся отрицательные окна одного символа "
                  "и метода. Их первое окно выбрано с учётом знака результата. Оно не моделирует сделку. "
                  "Справа парные средние на общих временах с полным Top-10. Причину различий предстоит проверить.</p>")
    report.append("<h2>03　Доступность исходов</h2>")
    report.append(table("Метод|Сетка|Нет лидера|За границей|Нет метки|Длинный разрыв / обрыв|Доля|Уникальных",
                        [[name,d["grid"],d["absent"],d["censored"],d["unknown"],d["flagged"],
                          percentage(d["flagged"],d["unknown"]),d["unique_interruptions"]] for name,d in items]))
    report.append("<p>Доля рассчитана среди неизвестных исходов внутри периода. Пропуск от 12 пятиминутных "
                  "свечей считается длинным. Разрыв ряда не устанавливает причину. Пропуски не заменены нулями.</p>")
    report.append("<h2>04　Объявления и прекращение торгов</h2>")
    report.append(table("Метод|Публикация внутри окна|Из них отрицательных|Доля валовых потерь",
                        [[name,d["publication_n"],d["publication_negative"],
                          percentage(d["publication_loss"],d["loss"])] for name,d in items]))
    report.append(f"""<p>Неполный локальный архив Claude. Только заголовки Binance Will Delist с явным
перечнем тикеров и датой. Таблица измеряет совпадение по времени публикации.
Общая доля потерь от делистингов, миграций и смен номинала неизвестна.
Отдельно проверено <a href="{SOURCE}">объявление Binance от 13.05.2022</a>
с точными моментами остановки LUNA/USDT и UST/USDT. Пересечения приведены в
<a href="removals.csv">removals.csv</a>.</p>""")
    report.append("<h2>05　Проверка</h2><p>Основной Truth Harness — FAIL TH-11. "
                  "Исследование не даёт допуска к торговле. Восстановление полного рейтинга и проверка "
                  "децилей относятся к следующим этапам.</p>")
    report.append(" · ".join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(a.OUT.glob("*.csv"))))
    (a.OUT/"report.html").write_text("\n".join(report)+"</html>",encoding="utf8")
    a.write(a.OUT/"report-source.json",dict(sha256=a.sha(Path(__file__))))
