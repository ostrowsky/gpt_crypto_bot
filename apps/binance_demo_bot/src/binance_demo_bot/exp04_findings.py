"""Static review report; only the base inference table determines the research verdict."""
import csv
from html import escape
from pathlib import Path
import exp04_deciles as d
from exp04_deciles import a,g

ROOT = d.DEST
NAMES = dict(zip(a.METHODS, ("Случайно","Оборот","Импульс","Ridge","RMSE","QueryRMSE","LambdaMART")))


def fmt(x):
    return "—" if x is None or x=="" else f"{float(x):.2f}"


def line(data, method):
    points = sorted((int(x["decile"]),float(x["net22"])) for x in data
                    if x["scenario"]=="base" and x["method"]==method)
    a.require([k for k,_ in points]==list(range(1,11)),method)
    return [v for _,v in points]


def load(file):
    with file.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def grid(titles,rows):
    def tr(row,tag):
        return "<tr>"+"".join(f"<{tag}>{escape(str(s))}</{tag}>" for s in row)+"</tr>"
    return "<section><table>"+tr(titles.split("|"),"th")+"".join(tr(row,"td") for row in rows)+"</table></section>"


def run():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    inf = a.get(ROOT/"inference.json")["results"]
    data = load(ROOT/"deciles.csv")
    details = load(ROOT/"summary.csv")
    summary = {x["method"]:x for x in details if x["scenario"]=="base"}
    sens = load(ROOT/"sensitivity.csv")
    risk = load(ROOT/"overlap.csv")
    past = load(ROOT/"past.csv")
    review = load(g.OUT/"review.csv")
    fig,ax = plt.subplots(figsize=(11,5),layout="constrained")
    for k,color in zip(["random",*inf],["#83909c","#195684","#db6d37","#18947a","#8557a8"]):
        ax.plot(range(1,11),line(data,k),"o-",label=NAMES[k],color=color)
    ax.axhline(0,ls="--",lw=1,color="#172c3d")
    ax.set(xticks=range(1,11),xlabel="Дециль · 1 = наивысшая оценка",
           ylabel="Базисные пункты за 24 часа",title="Замороженные рейтинги H04 · среднее после 22 б.п. расходов")
    ax.grid(alpha=.16)
    ax.legend(ncol=5,loc="upper center",bbox_to_anchor=(.5,-.16))
    fig.savefig(ROOT/"curve.png",dpi=140)
    plt.close(fig)
    page = ["""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>EXP-04 · Диагностика ранжирования</title>
<style>body{max-width:1120px;margin:4% auto;padding:0 2%;font:16px/1.55 system-ui;color:#193448}
h2{margin-top:40px}table{width:100%;font-size:14px;border-collapse:collapse}
td,th{text-align:right;padding:7px;white-space:nowrap;border-bottom:1px solid #d6e4ec}
th{background:#193f57;color:white}tr:nth-child(even){background:#f1f6fc}
td:first-child,th:first-child{text-align:left}section{overflow:auto}img{width:100%}a{color:#225a9b}</style>
<small>EXP-04.2–04.4 · SIMULATION · 01.11.2019 – 10.12.2026 UTC</small>
<h1>Что происходит на вершине рейтинга</h1>
<p>Проверены 29 периодов, включая последний неполный. Сохранённые первые места и
корзины воспроизведены точно. Ниже доходности в базисных пунктах за 24 часа.
100 б.п. = 1%. Окна перекрываются, суммировать как прибыль счёта нельзя.</p>
<h2>01　Основной результат</h2>
<p>Все 96 решений дня и все 14 дней блока должны иметь полный результат.
Менее 30 блоков дают INCONCLUSIVE. Столбцы эффектов по полноценным блокам
показывают разницу с контролем, превышение порога +10 б.п. чистыми и разницу
с BTC. Прочерк означает отсутствие оценки.</p>"""]
    page.append(grid("Метод|Моментов|Дней|Блоков|Контроль|Порог|BTC|Решение",
        [[NAMES[m],v["origins"],v["days"],v["blocks"],*[fmt(z) for z in (v["mean"] or [None]*3)],
          v["decision"]] for m,v in inf.items()]))
    page.append("""<h2>02　Распределение доходности</h2>
<img src="curve.png" alt="Средние доходности десяти децилей">
<p>График охватывает наблюдаемые корзины каждого дециля до подбора контроля.
Разные корзины могут иметь разное число доступных исходов. Числа опубликованы в deciles.csv.</p>""")
    page.append(grid("Метод|Кандидатов ≥10|Контроль ≥80%|Полный исход|Нет цены дециля|Нет цены контроля|Нет цены BTC",
        [[NAMES[m],*[v[k] for k in ("eligible","matched","complete","missing_top","missing_control","missing_btc")]]
         for m,v in summary.items()]))
    page.append("""<p>Причины потери охвата могут пересекаться. Участники дециля с доступным
контролем и весь дециль отвечают на разные вопросы. Контроль можно использовать повторно.</p>
<h2>03　Риск и прошлое движение</h2>
<p>Пересечение верхнего дециля с самыми волатильными активами до и после
требования 80% контроля. Доля и ожидаемая случайная доля даны от 0 до 1.</p>""")
    page.append(grid("Метод|Отбор|Моментов|Масса|Мест|Доля|Случайно|Первое место",
      [[NAMES[x["method"]],x["selection"],x["times"],fmt(x["mass"]),int(float(x["total"])),
        *[fmt(x[k]) for k in ("observed","expected","first")]] for x in risk
        if x["fold"]=="0" and x["scenario"]=="base"]))
    page.append("<p>Прошлые 24 часа. Для мест 2–10 сначала усредняем девять движений.</p>")
    page.append(grid("Метод|Место|N|Среднее|P10|Медиана|P90|Падений|Доля",
      [[NAMES[x["method"]],x["group"],x["n"],*[fmt(x[k]) for k in ("mean","q10","median","q90")],
        x["falling"],fmt(x["share"])] for x in past if x["horizon"]=="24" and x["scenario"]=="base"]))
    page.append("""<h2>04　Повторные выборы и объявления</h2>
<p>Обрыв означает конец доступной истории. Подтверждение публикации требует
совпадения тикера и даты UTC. Безымянные заголовки не позволяют определить
актив. Видимость в архиве проверялась по t_seen. Задним числом сигнал не фильтровался.</p>""")
    page.append(grid("Метод|Окон|Обрывов|С повтором|С серией|Публично до первого|Не установлено|Получено до первого",
      [[NAMES[x["method"]],*[x[k] for k in ("windows","events","repeated","consecutive","pub_first","unknown","seen_first")]]
        for x in review]))
    page.append("""<h2>05　Дополнительные проверки после просмотра результатов</h2>
<p>После 04.1 добавлены S1 и S2. S1 заменяет только пропуски с ценой входа.
last — последнее закрытие перед разрывом, stress — потеря всей позиции.
В S2 заново построен рейтинг без 28 инструментов. После 04.1-R добавлены hybrid
(полная потеря только при обрыве, иначе последнее закрытие) и S3 без 50 токенов
с плечом. Состав вариантов не смешивается. cal — приближение по калибровке Claude.
Каждое среднее рассчитано на доступных моментах своего варианта. Это диагностика.</p>""")
    page.append(grid("Вариант|Метод|Режим|N|Дней|Блоков|Контроль|Чистыми|BTC",
      [[x["scenario"],NAMES[x["method"]],x["mode"],x["n"],x["days"],x["blocks"],
        *[fmt(x[k]) for k in ("vs_control","net","vs_btc")]] for x in sens if x["method"] in inf]))
    page.append("<p>История уже изучалась. Полный Truth Harness — FAIL TH-11. Допуска к торговле нет.</p>")
    page.append(" · ".join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(ROOT.glob("*.csv"))))
    (ROOT/"report.html").write_text("\n".join(page)+"</html>",encoding="utf8")
