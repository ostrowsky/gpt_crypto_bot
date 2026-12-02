# Дорожная карта: автономная торговля Binance Demo и обучение по дневному PnL

Дата: 2026-10-11. На 2026-12-02 целевой режим —
[постоянный сервис Binance Spot Demo](../specs/binance-demo-phase4-baseline-policy.md#постоянный-режим-binance-spot-demo)
без даты завершения. Допуск отдельных версий стратегии, торговый риск,
сверка счёта и проверка дневного PnL остаются независимыми от времени работы
сервиса. Реальные средства — отдельный этап после подтверждения устойчивой
чистой прибыли на Demo и решения пользователя. Октябрьский технический пилот
завершился по сроку 29 октября. Постоянный торговый сервис ещё не запущен.

История на 2026-10-28: **ограниченный технический Demo-пилот включён;519/519 USDT-котировок; исходные лимиты/expiry сохранены; финансовая сертификация PENDING, прибыльная политика не включена**.
Новый [финансово-исследовательский этап](../specs/binance-demo-financial-research-integration.md)
связывает фактические исполнения с исходным ledger:4 fills импортированы,
4/4 ненулевых остатков совпали, бухгалтерская атрибуция сошлась. Календарные
границы/flows/cut/delivery ещё не сертифицированы; daily PnL остаётся null.
Замороженный trend-breakout-v1 и портфельный исследовательский runner реализованы
отдельно от live worker; сбор максимальной истории519 пар продолжается. Следующие
зависимости: P0 cut/calendar/flow/delivery, полное историческое исследование и
новая forward-когорта перед торговлей по стратегии/обучением. Ниже сохранена
датированная история этапов; прежние «следующий шаг» не заменяют этот порядок.
Канонические спецификации фаз 0–7 и зависимости зарегистрированы в
[программе реализации](../specs/binance-demo-autonomous-trading-program.md).

Текущий приоритет пользователя (2026-10-27): торговый контур. Первый
[P3-A шаг](../specs/binance-demo-p3a-durable-intents.md) реализован:39 focused
GREEN, local reservation/outbox, idempotency, epoch/CAS, persistent entry kill
и uncertain-attempt recovery. Он не отправляет ордера. Следующие зависимости:
собственная demo credential pair, signed account/ownership, certified valuation
и свежие данные; затем audited sender/risk/filters, protection и BUY→SELL
canary со сверкой. После отдельного provisioning signed REST smoke2026-10-27
прошёл5/5; raw UID redaction исправлена до первого запроса. Отдельный
[order-test validator](../specs/binance-demo-order-test-validation.md) реализован:
39 focused GREEN,2/2 source-version diagnostics PASS, по1 non-matching POST.
Наблюдаемые balances/orders/lists не изменились; KEY_TRADE_VALIDATED был SUPPORTED
с30s TTL. Signed private transport затем проверен:2/2 subscriptions,4/4
heartbeat,5/5 checks PASS,866/866 returned REST assets agree. Economic events0;
PRIVATE_EVENTS не сертифицирован,2 close gaps сохранены. Пользователь подтвердил
эксклюзивность Demo-счёта для нового бота. [P0-C1 manifest](../specs/binance-demo-account-opening-manifest.md)
регистрирует декларацию и provisional opening inventory/valuation; далее
certified account cut/recovery, затем actual sender/protection/reconcile. ORDER_SEND
disabled.
P0-C1 свежий capture:866 returned assets,2 ненулевых остатка, COMPLETE observed
Demo midpoint valuation,2 SEED lots;39 focused /829 full tests GREEN.
Financial episode ещё не открыт, daily PnL null; стартовые средства не прибыль.
P0-C2 [financial bridge](../specs/binance-demo-financial-account-bridge.md)
реализован:39 новых /868 full GREEN; исходный seed не заменяется при restart,
fill import/fee dedup/recovery и независимые проверки остатков. Fresh signed
comparison:2/2 required assets MATCH,866 returned, actual fills0/global N unknown.
Financial PENDING; старые incidents сохранены, после close comparison stale.
Следующий приоритет — certified cut/recovery/flows/delivery и P3
audited sender/risk/protection; read-only equality не разрешает обычные entries.
Ниже — история
ранее выполненных шагов и их отдельных результатов; прежние «следующий
приоритет» не заменяют этот текущий порядок. Торговые gates не ослаблены.

P0-A/B: свой package/.venv/lock, financial/isolation kernel и SQLite journal,
atomic outbox/restart/replay/report revisions, 110 GREEN после RED.
P1-A: read-only REST adapter, подпись, clock/TLS/rate guards, account/orders/fills;
56 focused GREEN после RED. P1-B: private reader, durable evidence/cursors и
diagnostic reconcile; 69 new GREEN после RED. P2-A: полный публичный каталог,
immutable as-of snapshots, REST quotes/closed bars/features и portfolio marks;
57 новых тестов после RED. P2-B1: потоки, shards/reconnect/quota, incremental
L2 и atomic receipts; 46 новых тестов после RED, всего **338 app tests GREEN**.
Публичные Demo REST ping/time и WSS time/Pong проверены; signed private smoke,
certified account cut/ownership и финансовые anchors ещё не подтверждены.
Фаза 0 ещё требует фактические account anchors/cursors/reconcile integration;
Публичный P2-A smoke проверил 3727 инструментов, котировки, свечи/признаки
BTC/ETH/SOL и условную оценку портфеля. Полный ручной прогон занял 173.67s;
это не сертификация real-time задержек или прав/баланса аккаунта.
Публичный 20s stream/L2 sample BTC/ETH/SOL: все достигли READY; первая финальная
точка 2/3, повторная 3/3 L2 и 3/3 quotes. Это не sustained all-market readiness.
P2-B2 добавляет refresh, closed-candle topics, atomic batches/FIFO и coordinator;
36 новых тестов, всего 374 GREEN. Полные сетевые прогоны: 3727 discovered,
1375 active, 6 shards; итог 0/6 connected из-за WS_PROCESSING_LAG — FAIL.
P1/P2 завершены частично; фазы 3–7 PLANNED. Следующий приоритет — устранение
полномасштабных задержек P2-B2, затем P2-C certified valuation/
account filters и authenticated integration после explicit credential provisioning;
ORDER_SEND disabled.
P2-B2 contention repair добавляет 26 tests (400 всего): WAL readers, подготовку
atomic writes вне writer, indexed candle conflict guards и cleanup соединений.
Последний полный прогон 46.23s: sample 4/6 connected, финал 0/6 — FAIL;
commit до 400.63ms. Следующий шаг — storage/checkpoint latency; перед
конкурентным checkpoint нужен исправленный SQLite runtime. FULL/250ms сохраняются.
P2B2-07 выполнен: market-only APSW 3.53.4.0 / SQLite 3.53.4, отдельный
PASSIVE checkpoint, ограничения WAL и явные failure/busy diagnostics;
22 новых теста после RED, всего 422 GREEN. FULL/250ms сохраняются.
Полномасштабный поток всё ещё FAIL; дальнейшая работа — задержки SQL writer,
после технической квалификации — P2-C account/valuation integration.
P2B2-08 добавляет bounded bulk INSERT, чтение результата вне writer и cache
неизменяемых зависимостей внутри группы; 12 новых тестов после RED, 434 GREEN.
Исправлены pinned return и bootstrap трёх закрытых свечей с текущей открытой.
Профилирование разделяет SQL wall/CPU и фактические cache spills; данные не
подменяют сетевую квалификацию. Порог250ms и FULL сохраняются.
P2B2-09: измерены стадии до durable commit, добавлен строгий post-commit250ms
guard и lossless lag evidence. 17 новых тестов после RED,451 GREEN.
Обработка отказа объединена в одну FULL-транзакцию с атомарным откатом.
Public trial1791737943969095300:52.9277s,0/6 connected,quotes0/1375,
history8/1375 — FAIL; next gate — SQL/CPU/scheduler и bounded handoffs.
Отказ сохранения/invalidation виден, транспорт закрывается. Startup SLA и
full-market qualification ещё не доказаны; технический gate сохраняется.
P2B2-10 сократил readonly BEGIN/COMMIT handoffs:9->1 транзакция на группу
из восьми записей с общей зависимостью. Caller pins/non-LIFO contexts и
candle conflict guards сохранены;10 новых тестов после RED,461 GREEN.
Уменьшение SQL calls не квалифицирует полный рынок или рост дневного PnL.
Trial1791740709548236200:47.9992632s,1/6 connected,quotes21/1375,
history10/1375 — FAIL. Следующий hot-path gate — повторная TLS trust-store
загрузка при shard startup/reconnect, затем full-population проверка.
P2B2-11 выполнен: own verified TLS context до запуска первых streams,
reuse при reconnect, unsafe/mutated context refusal;10 new после RED,
471 GREEN. Проверка реального полного потока учитывается отдельно.
Trial1791741563868852000:startup6/6, после tick0/6; final48.0524598s,
streams0/6,REST quotes1375/1375,history14/1375 — FAIL.1 market TLS build
подтверждён; следующий gate — scheduling/serialization/writer handoffs.
После P2B2-12 writer: [полный аудит взаимодействий и решений](../specs/binance-demo-interaction-decision-audit.md),
обязательный до execution/learning: все attempts/errors/WS/no-action,
correlation IDs, source clocks и версии, redaction secrets, completeness и
decision->fill->daily net PnL. AUD-A (2026-10-26): explicit journal + durable
REST BEGIN/END, redaction, causal decision API, independent counts/crash gaps;
27 focused /522 app GREEN. AUD-B1 добавил WSS application boundary: все явные
calls/messages, исходные receipt clocks, redaction signature echoes, durable
snapshot/private-record linkage и fail-closed cleanup;25 новых /547 app GREEN.
AUD-B2 добавляет coordinator/supervisor decisions до side effects, causal
source refs, independent gap counts и frozen processing reports;28 новых /575
app GREEN. Сохранены неизвестные результаты и исходные ошибки, исправлен
cleanup при блокировке coordinator thread на собственном lock. AUD-B3 добавляет
parsed PING/PONG/CLOSE, automatic Pong/close echo и локальные socket-write
outcomes;16 новых /591 app GREEN. Не заявляет remote ACK/full wire capture;
capture coverage UNKNOWN. Future OMS/policy audit и live maintenance ещё не готовы.
AUD-C1 реализует frozen verified gzip export и preserve-all retention inventory,
38 новых /629 app GREEN. Real process-death recovery и пределы inflate/disk
проверены; source evidence не удаляется. AUD-C2a реализует maintenance rollover
с immutable seal/ancestry/activation anchors, crash recovery и сохранением
resource ceilings;36 новых /665 app GREEN. AUD-C2b1 реализует полный sealed-tail
SQLite/WAL/prefix backup, pinned restore и opaque hold/release ledger;42 новых
/707 app GREEN. Следующий приоритет — authoritative hold certification и
ledger/full-chain/active-head backup перед reclamation; live rebinding/analytics
и latency/account gates остаются перед исполнением.
P2B2-12: common bounded writer/coalesced FULL commits/durable ACK, independent
group guards/failures, no blind retry при unknown commit и owned lifecycle.
24 new после RED,495 GREEN; исходные receipts/FULL/250ms сохранены.
Trial1791744230720272600:47.555206s,streams0/6,REST1375/1375,history18/1375
— FAIL. Writer1914 groups/1166 commit ACKs,zero failures; полный аудит next,
latency qualification отдельно. Автономное исполнение остаётся выключенным.
Реализация — **самостоятельное приложение `apps/binance_demo_bot`**, со своими
package, зависимостями, `.env`, ledger, runtime, UI и запуском. Текущий бот
не дорабатывается и не подключается к новому контуру.
[Границы изоляции](../specs/binance-demo-application-isolation.md) обязательны.
Область первого релиза: Binance Spot Demo Mode, покупки за имеющиеся средства,
без плеча и шортов. Финансовый результат здесь виртуальный. Подключение реальных
средств — отдельная фаза после проверки, а не автоматическое продолжение демо.

## 1. Новый целевой контракт

Новое назначение: автономно выбирать вход, размер позиции и выход, повышая
ожидаемый дневной финансовый результат всего счёта при фиксированном риске.
Контракт: `daily_net_equity_pnl_v1`. Пользователь подтвердил целевую метрику:
чистый дневной PnL счёта в USDT после комиссий. Поступления от продаж
публикуются отдельно. Положительный результат каждого дня не гарантируется;
бот вправе пропускать торговлю при отсутствии положительного ожидаемого эффекта.

```text
DailyTradingPnL_USDT = Equity_end - Equity_start - ExternalNetFlow
DailyReturn = DailyTradingPnL_USDT / Equity_start
EconomicPnL = DailyTradingPnL_USDT - AI_cost - allocated_infrastructure_cost
```

`Equity` включает свободные и заблокированные средства и открытые позиции.
Основное правило оценки — свежий mid одной торговой среды, переведённый в USDT
по заранее определённым маршрутам. Отдельно показывается оценка ликвидационной
стоимости по доступным bid/depth и ожидаемым расходам выхода. Нет свежей оценки
актива — нет полного дневного результата. Нельзя молча оценить его в ноль.
Изменение стоимости открытых позиций входит в PnL: удержание убыточной позиции
не скрывает убыток. Основная бизнес-метрика — средний дневной net PnL при
одинаковом начальном капитале; нормированная доходность используется для
сравнения версий. EconomicPnL дополнительно проверяет стоимость автоматизации.

Комиссии, списанные биржей, уже уменьшают equity; повторно их не вычитаем.
Исполнения по фактическим ценам уже отражают эффект исполнения; оценочный
slippage не вычитается второй раз. Отдельная атрибуция показывает комиссии,
spread/shortfall и стоимость AI. Сброс демо-баланса начинает новый эпизод;
пополнение и вывод учитываются как внешние потоки, не прибыль, с USDT-оценкой
на момент каждого перевода. Простая формула DailyReturn применяется к
сравниваемым эпизодам без внутридневных пополнений/выводов; иначе нужен
flow-adjusted time-weighted return, а день не смешивается с фиксированным бюджетом.
На период измерения счёт предназначен исключительно этому боту; ручная сделка
или неидентифицированное изменение баланса явно нарушают атрибуцию результата.

День: местные 00:00–24:00 `Europe/Budapest`, события хранятся в UTC; DST даёт
23/25-часовые дни. В отчёте: net PnL, realized PnL, изменение unrealized PnL,
equity/free/locked, комиссии, поступления продаж, оборот, максимальная просадка,
убыточные дни, прибыльные дни `n/N`, покрытие данных и версия политики.
День без новых сделок остаётся в выборке и включает переоценку overnight
позиций и других активов. Нулевой PnL возможен для неизменного полностью USDT
баланса без расходов/внешних потоков; неполный день — pending/incomplete с
причиной. После восстановления данных убытки периода сбоя входят в результат.
Для сравнения моделей неполные дни раскрываются и не превращаются в выигрыши.

Старые early capture/coverage/precision становятся диагностикой входов. Их
исторические контракты и отрицательные результаты сохраняются в прежней области. Старые отчёты
не переименовываются в доказательство прибыльности нового бота. При реализации
фазы 0 новый статус регистрируется отдельно. Спецификации/код/конфигурация
текущего приложения не меняются для подключения новой версии.

## 2. Проверенная исходная точка

На старте этой задачи `pyembed\python.exe files\truth_harness.py full`:
**PASS, blocking=0, warnings=0**. Это результат механической проверки
репозитория, а не доказательство заработка или готовности брокера.

| Сейчас в репозитории | Только design reference для самостоятельного приложения |
|---|---|
| `files/strategy.py`, `files/data_collector.py`, `files/ws/binance_stream.py` | Публичные котировки, сбор истории и проверки свежести; добавить среду demo и весь разрешённый universe. |
| `files/monitor.py`, `files/market_signal_agent.py` | Примеры прежних правил. Эти процессы не подключаются; текущие BUY/SELL остаются виртуальными сигналами. |
| `files/unified_portfolio.py` | Идеи ранжирования/дедупликации. Удаление виртуальных позиций при превышении лимита нельзя переносить в биржевой учёт. |
| `files/portfolio_alpha.py`, `files/turnover_economics.py`, `files/paper/execution.py` | Основы симуляции счёта, денежной атрибуции и исполнения. Требуется новый фактический ledger и более детальный replay. |
| `files/mission_learning.py`, `files/mission_calendar_evaluation.py` | Обучение с созревшими метками и календарная оценка; новый reward и целевая популяция. |
| `files/phase1_experiment_loop.py`, `files/safe_signal_release.py`, `files/validated_ranker_rollout.py` | Источники принципов проверки; новый app реализует свой evaluator/release/rollback, без импорта старого control plane или его approvals. |

В прежнем приложении полноценного подписанного Spot account/order adapter нет.
В отдельном приложении реализованы P1-A/B read-only foundations: REST, private
reader, durable recovery и diagnostic reconcile; certified readiness и исполнение
пока отсутствуют. Узкое место — достоверное исполнение
и бухгалтерия, затем проверка торговой политики. Текущее обучение не объявляется
финансовым улучшением.
Все перечисленные прежние модули остаются нетронутыми. Новые реализации
находятся в отдельном package; его runtime не импортирует `files/`, не читает
старые state/models/logs/`.env` и не управляет существующими workers.

## 3. Порядок реализации и критерии завершения

Оценки ниже — рабочие дни одного разработчика при доступном demo API и ключах;
это ориентиры объёма, не обещание даты или прибыли. Исследовательская гипотеза
может быть отклонена. Сбор данных начинается рано и идёт параллельно разработке.

| Фаза | Объём и функции | Условие завершения | Ориентир |
|---|---|---|---|
| 0. Контракт и границы | Зафиксировать метрику, бюджет демо, лимиты риска, сутки, baseline, схему событий и отдельные статусы readiness/profitability. | Денежные тесты исключают оборот, reset и удержание убытка как ложную прибыль; контракт версионирован. | 1–2 дня |
| 1. Demo adapter | Отдельные demo endpoints/ключи; чтение account, orders, fills, permissions; подписанные запросы и private WebSocket. Пока только чтение и order validation. | Совпадают balances/free/locked/open orders с биржей; проверены разрешения и доступные типы ордеров; production host отвергается. | 2–4 дня |
| 2. Universe и данные | Все инструменты, разрешённые demo account; уникальный список активов, quote-конверсия, свечи, trades, bid/ask, выборочный L2, snapshot времени доступности и фильтров. | Весь разрешённый universe либо наблюдается, либо имеет явную причину/статус отсутствия данных; баланс и цены свежие; нет скрытого top-50/watchlist ограничения. | 3–5 дней, параллельно фазе 1 |
| 3. Исполнение и защита | Свои OMS, ledger и RiskManager для новых app-local policy plugins. Контролируемый demo BUY → fill → TP/SL → SELL; partial fill, cancel race, timeout, restart/reconnect. | Подтверждён полный цикл на демо, защита экспозиции и сверка денег; сбои не создают двойную покупку или oversell. Успешный цикл доказывает интеграцию, не прибыль. | 5–8 дней |
| 4. Автоматическая базовая политика | Frozen rule baseline; решение BUY/HOLD/SELL/WAIT, размер позиции, уровни защиты. Максимальный исторический портфельный replay; затем ограниченный автоматический demo canary. | Работает целый счёт в фиксированных лимитах; подтверждены ордера/отчёты/rollback. Если финансовый gate не пройден, статус остаётся demo research. | 3–5 дней после фазы 3 |
| 5. Дневная аналитика и dataset | Decision → order → fill → fee → position → equity; daily report, созревшие targets, версии; сбор всех кандидатов и отказов. | Независимый пересчёт сходится с Binance; каждый обучающий пример имеет feature/receive/decision/outcome clocks; отчёт объясняет PnL и недостаток данных. | 3–5 дней, ядро учёта строится в фазах 0–3 |
| 6. Обучение и гипотезы | Supervised expectancy/ranking/exit, ограниченный поиск параметров; durable registry, walk-forward, максимальная история, независимый evaluator. | Каждая гипотеза получает воспроизводимый supported/rejected/inconclusive verdict по новому финансовому контракту; новый код/модель сами по себе не считаются прогрессом. | 5–8 дней на инфраструктуру; эксперименты отдельно |
| 7. Проверенная демо-автономия | Frozen champion/challenger; новый forward период; bounded promotion, canary, автоматический rollback, наблюдение 24/7. | Пройден финансовый gate ниже; learner меняет только разрешённые параметры. Readiness и profitability видны отдельно. | Минимум 30 полных новых дней; далее по мощности проверки |

Связь с запросом: пункт 1 → фазы 1/3; пункт 2 → 2; пункт 3 → 2/4;
пункты 4/5 → 3/4; пункт 6 → 5; пункт 7 → 6/7.
Первый milestone — сверенный демо-счёт и один защищённый цикл BUY/SELL.
Автоматический canary расширяется от одного разрешённого инструмента к
портфелю после технических проверок и исторической валидации, при мониторинге
всего universe. Все активы в мониторинге не означают обязанность купить каждый.

## 4. Подключение и исполнение

Использовать **Spot Demo Mode**. Его ключ создаётся в интерфейсе Demo Trading;
REST host — `demo-api.binance.com`, WebSocket API —
`demo-ws-api.binance.com`, market streams — `demo-stream.binance.com`.
Demo Mode и Spot Testnet — разные среды; Binance отдельно предупреждает, что
демо-результат не подтверждает реальную доходность.
[Официальное описание Demo Mode](https://github.com/binance/binance-spot-api-docs/blob/master/demo-mode/general-info.md).

Ключу нужны чтение account/history и право Spot trading. Вывод средств и
переводы не нужны. Секреты передаются через локальное защищённое хранилище,
не через сообщения, логи, ноутбуки или Git. App читает только собственный
`apps/binance_demo_bot/.env` или явно переданную ему пару process variables;
старый `files/.env` не является runtime source. Проектируем отдельный config с
allowlist demo hosts, capability check и запретом использования production
ключа/host. Проверяем доступность Demo Mode для конкретного аккаунта и права
в начале интеграции. Private events получаем через текущую WebSocket
подписку; используем `userDataStream.subscribe.signature` либо Ed25519
session + `userDataStream.subscribe`.
[Текущая документация подписок](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/ws-api/user-data-stream).

Новые компоненты: `BinanceDemoAdapter`, `UniverseService`, `MarketDataService`,
`DecisionIntent`, `RiskManager`, единственный `OrderManager`, `AccountReconciler`,
`DailyPerformanceService`, адаптер profit evaluator/release. Начальный стек:
Python/asyncio, Decimal для денег, transactional SQLite WAL с одним владельцем
записи, журналы событий и outbox внутри app `.runtime`; UI, порт и auth свои.
Если нужен Telegram, token/poller тоже отдельные: действующий UI не используется.
Новый API/dashboard можно добавить без изменения источника истины — exchange
fills и сверенного ledger. JSON виртуальных позиций остаётся старым контуром.

Базовый жизненный цикл:

```text
данные → DecisionIntent → проверка риска/резерв средств → durable order intent
       → Binance send → ACK / QUERY_REQUIRED → fill ledger
       → проверенная биржевая защита → HOLD / TP / SL / signal SELL
       → подтверждённый SELL fill → reconcile → daily equity → mature dataset
```

Связи: `decision_id`, persistent `client_order_id`, exchange order/list ID,
trade ID, commission asset, position ID, policy/model version, account episode.
BUY/SELL отчёт появляется по fills, отдельно от intent/ACK/trigger.
Неизвестный результат отправки сначала проверяется по бирже; слепой повтор
заявки запрещён. Client ID сам по себе не заменяет durable журнал завершённых
решений. Биржа документирует возможность неизвестного исполнения при timeout.
[REST API и обработка статуса](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md).

TP/SL: exchange-side SELL OCO; OTOCO — вариант связанного limit-входа.
Также провести capability/integration-проверку OPOCO: выходная quantity
определяется полученными активами после полного исполнения входа. Эти варианты
не решают автоматически риск partial entry; её защита и cancel/recovery
прорабатываются отдельно. Проверять поддержку символа и фактический статус
обоих защитных ордеров, не считать PENDING_NEW активным стопом.
[Order lists](https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md#order-lists),
[OPO/OPOCO и quantity](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/opo.md).

Для обычного BUY с последующим OCO количество берётся из fills с учётом
доступного base balance/комиссии/округления. Если защита отклонена — блокировать
новые входы, сверить quantity/order status и выполнить заранее протестированное
восстановление защиты или аварийный выход при доступной бирже. Незащищённая
экспозиция — incident, не успешно защищённая позиция. Stop trigger не гарантирует
цену исполнения; stop-limit может остаться неисполненным. Тип защиты выбираем
по поддержке и испытаниям, а не по красивому ожидаемому PnL.

До первой покупки зарегистрировать предел незащищённой quantity/notional и
времени, исходя из проверенной задержки API и pilot budget. Они проверяются
как критерии приёмки, а не только записываются в лог. Отдельный случай — partial
BUY меньше min-notional/step защитного ордера: отменить остаток входа, сверить
fills, восстановить защиту/ограниченно закрыть доступное количество; dust
остаётся в ledger с риском и причиной. Превышение предела блокирует дальнейшие
входы и расширение canary. При недоступной бирже не обещаем моментального
закрытия и не выдаём такой цикл за успешно завершённую проверку защиты.

При сигнале SELL OMS согласует отмену защиты с её возможным fill и продаёт
только остаток. Startup/reconnect восстанавливает orders/lists/fills/balances.
Риск учитывает pending orders, резервы и locked funds всех источников сигналов.
Entry kill switch сохраняет защитные ордера; отдельный emergency-close имеет
проверяемый протокол. Нельзя удалить позицию из памяти и назвать это продажей.

## 5. Мониторинг, решения и дополнительные функции

Universe строится по demo exchangeInfo + account permissions/filters, а не
только по публичному TRADING. Храним пары и уникальные assets, права, статусы,
типы ордеров и время снимка. Cancel-only/остановленный символ нельзя покупать.
Активы с другой quote currency также наблюдаются; торговля требует доступного
quote balance и проверенной USDT-конверсии. В pilot исполнение ограничено USDT
парами; расширение явно меняет eligible trading scope, не отчёт об охвате.
Обрабатываем tick/step/min-notional/order-count и другие применимые ограничения
с Decimal и безопасным округлением.
[Фильтры Binance](https://github.com/binance/binance-spot-api-docs/blob/master/filters.md).

Лёгкий уровень данных для всех разрешённых инструментов: свечи/доходности,
объём, spread, состояние рынка, ликвидность и fresh status. Глубокие trades/L2
и order-flow признаки — для короткого списка и открытых позиций в пределах
rate budget. Для решений фиксируем event time, receive time, доступность,
закрытие свечи, gaps/update IDs и источник. Смена схем, дубли, пропуски,
листинг/делистинг и maintenance имеют явные обработчики. Demo может отдавать
устаревшие данные при обслуживании: успешный HTTP не означает свежесть.
[Demo changelog](https://github.com/binance/binance-spot-api-docs/blob/master/demo-mode/CHANGELOG.md).

Исходная политика остаётся простой и frozen для сравнения. Следующий learner
оценивает net expectancy входа и относительный приоритет кандидатов; exit head
оценивает продолжение/ослабление уже открытой позиции. Волатильность и
вероятностные оценки используются для размера/защиты, направление — для входа.
Исторические perpetual order books не объявляются Spot fill evidence.

Дополнительные функции проверяются по одной, в следующем порядке:

1. Отказ от входов с отрицательным ожидаемым результатом после издержек;
   ликвидность, spread и ограничение оборота. Эффект — меньше слабых сделок.
2. Размер позиции по stop distance/volatility и общий капитал с учётом
   коррелированных активов. Эффект проверяется при одинаковом risk budget.
3. Trailing protection, частичная фиксация, time stop и выход при истощении
   тренда. Отдельно сравнить с простым фиксированным TP/SL.
4. Ранжирование BUY и замена слабых позиций более сильными — только в полной
   портфельной симуляции, учитывающей освобождение капитала и издержки.
5. Marketable limit/ограниченная задержка исполнения по order flow — после
   сбора same-venue clocks/fills. Защитный выход не ждёт благоприятного сигнала.

Ни одна функция не объявлена повышающей PnL заранее. Leverage, мартингейл,
усреднение убытка без лимита и попытка «отбить дневную цель» в этот scope не входят.

Предложенные начальные ограничения demo canary, подлежащие проверке до запуска:
риск по стопу до 0.1% equity на сделку, notional одной позиции до 5%, общий
notional до 25%, первоначально одна открытая позиция, затем контролируемое
расширение; дневной loss stop 1%, drawdown stop 3%. Это инженерные пределы
пилота, не оптимальные параметры и не гарантия максимального убытка при gap.
Количество/сумма проверяются также против фильтров и возможного slippage.
После срабатывания: запрет новых BUY, сохранение/сопровождение защиты,
incident/reconcile и разрешённый сценарий восстановления. Learner не может
ослабить лимиты или сам увеличить выделенный капитал.

## 6. Контур обучения и финансовый release gate

Сначала supervised CatBoost/простые модели и ограниченный поиск параметров,
не бесконтрольное RL на сумме продаж. Decision dataset включает BUY/SELL/HOLD/
WAIT/BLOCK, все кандидаты и состояние капитала. Для невыбранных вариантов
доступен только будущий рыночный target; фактический account reward принадлежит
исполненной политике. Counterfactual fill/PnL помечается как симуляция.
Daily PnL служит оценкой всей политики; credit assignment к сделке не заменяет
портфельный результат. Комиссионные ставки получаем для аккаунта, фактические
расходы — из fills.
[Комиссии Spot](https://github.com/binance/binance-spot-api-docs/blob/master/faqs/commission_faq.md).

Ежедневный ingestion и readiness; обучение по расписанию только при достаточном
приросте созревших данных. Политика между разрешёнными обновлениями стабильна.
Обучение на полной истории закрывшихся сделок не считается «онлайн», если
feature/label clocks не подтверждены. Legacy virtual fills не становятся demo
labels. Данные после даты fit не участвуют ни в scaler, ни в calibration,
подборе параметров или threshold.

Каждая гипотеза регистрирует до результатов: вопрос, primary metric,
популяцию, период, risk budget, practically meaningful эффект, параметры,
baseline, число сравнений, cost/compute budget, правила verdict и rollback.
Walk-forward по времени, train-only transforms, purge/embargo по target/holding
overlap; одинаковые universe snapshots и стартовый капитал. Replay полностью
воспроизводит cash, BUY/HOLD/SELL, partial fills/exits, TP/SL, capacity,
replacement и cooldown обеих политик. Если в свече одновременно достижимы TP
и SL — finer data или заранее выбранное неблагоприятное исполнение.

Использовать **maximum available historical period**, включая рост/падение,
листинги/делистинги и реальные candidate states. Проверить PIT universe и
receipt provenance; отсутствие исторической сертификации раскрыть, не
подменять текущим списком победителей. Доступная максимальная история —
обязательный этап, но уже просмотренные даты не являются новым sealed test.
До изменения поведения требуется отдельный ранее не просмотренный forward.
Временное техническое demo испытание текущей политики не выдаёт financial PASS.

Три контроля: frozen текущая политика, USDT/no-trade, BTC buy-and-hold с тем же
начальным капиталом и явным риском. BTC — диагностика рыночного режима/alpha,
а обязательные финансовые проверки — способность зарабатывать относительно
USDT и улучшение относительно champion при фиксированном риске.
Убыточный кандидат, который теряет меньше champion, ещё не доказал заработок.

До запуска выбрать одну primary гипотезу и фиксированный срок/объём оценки,
минимальный эффект, уровень 95% и block length по training данным. Для группы
сравнений применять заранее выбранную Holm-коррекцию; bootstrap сам не исправляет
множественные проверки. Ежедневные отчёты не разрешают завершить тест при первом
появлении значимости. Промежуточный statistical stop требует отдельного
зарегистрированного последовательного протокола. Risk stop действует всегда,
его срабатывание сохраняется как результат попытки, не стирает убытки.

Forward сравнительный отчёт разделяет одинаково симулированные портфели и
фактические исполнения. Для actual-fill uplift candidate/champion нужны
изолированные, сопоставимые demo budgets: отдельные доступные demo accounts
либо отдельно учитываемые, реально торгуемые OMS subportfolios с `arm_id`,
без перекрёстного финансирования и с проверяемой суммой ledger к общему счёту.
Вариант проверяется по возможностям аккаунта в фазе 0/1; одинаковые API keys
одного аккаунта не создают независимые бюджеты. Общий риск обоих arms ограничен.
Каждый intent/order/fill/fee и резерв имеет неизменный `arm_id`, отдельные
ордера без межполитического неттинга. Одинаковы стартовый бюджет, лимиты и
доступные данные; реакция на общий risk stop симметрична и задана заранее.
Перераспределение исполнения после получения результата запрещено. Вывод
относится к проверенному размеру arm; масштабирование капитала проверяется
отдельно и не следует автоматически из успеха небольшого бюджета.
Если такое сравнение не обеспечено, paired forward shadow остаётся симуляцией,
фактический demo PnL публикуется отдельно; actual-fill превосходство не заявляется.

**READY_FOR_CANARY** требует технической готовности, maximum-history и нового
sealed/forward исследования внутри зарегистрированных ограничений. Оно
разрешает ограниченный демо-эксперимент, а не доказанный прибыльный релиз.
**PROMOTED** требует отдельного нового canary cohort с заранее определённым
финансовым протоколом ниже. Одна выборка не используется повторно для обоих
решений. При отсутствии требуемого типа фактического evidence остаётся
ограниченный исследовательский статус, а не автономная promotion.

Для автономной финансовой demo promotion одновременно нужны:

- Независимо сверенные деньги, fills, valuations, часы и покрытие, согласованные
  версии source/data/model/objective и полный журнал всех попыток.
- Положительный net PnL и положительная нижняя граница заранее выбранного
  интервала средней дневной доходности против USDT/no-trade; paired delta
  candidate–champion с нижней границей выше 0 и достаточным практически важным
  эффектом. Calendar-block/bootstrap учитывает зависимость дней;
  неодинаковые траектории получают собственные портфели.
- Первоначально минимум 30 полных новых дней и 100 закрытых сделок как нижний
  порог, плюс достаточная мощность проверки; сами эти количества не дают PASS.
  При низком обороте длительность увеличивается, сделки ради квоты запрещены.
- Лимиты drawdown/day loss/exposure/связанных активов соблюдены; результат не
  держится на одной монете/аномальном дне; cost/latency/gap stress не разрушает
  вывод. Нет критических OMS/защитных инцидентов без устранения.
- TH-01..12, актуальный full PASS, независимый audit, отдельный bounded canary,
  проверенный rollback и сравнение последующего fresh cohort.

Хранить SUPPORTED / REJECTED / INCONCLUSIVE с причиной; недостаток данных
запускает план сбора/увеличения выборки, а не принудительный победный verdict.
Никакая система проверки не обещает, что положительная стратегия существует.

Автоматический governor может менять только заранее зарегистрированные
параметры: entry thresholds, ranker/exit model version, TP/SL/trailing параметры
в проверенном пространстве. Не может менять цель, среду, риск, equity budget
или себе выдавать права. Новая модель не передаёт новые действия прямо в OMS:
immutable artifact → evaluation → release ticket → canary pointer → rollback.
LLM при необходимости предлагает типизированные гипотезы; deterministic
evaluator считает деньги, а governor разрешает релиз. Дополнительная ценность
LLM проверяется против простого поиска с учётом стоимости и задержки.

## 7. Проверки и эксплуатация

Тесты при реализации соответствующих фаз:

| Группа | Обязательные случаи |
|---|---|
| Денежный контракт | Покупка за 100/продажа за 90 даёт убыток, хотя proceeds=90; overnight переоценка без новых сделок; BNB/base/quote fee; отсутствие двойного вычета; reset/flows и return denominator; DST; missing valuation; known loss после сбоя. |
| Adapter/OMS | Подпись и permissions; filters/Decimal; duplicate intent/event; timeout после успешного send; partial fill/cancel, защитный min-notional и dust; пределы незащищённого notional/time; SELL против TP/SL fill; отказ защиты; restart/reconnect; locked funds; несколько signal producers. |
| Data | Недоступные/новые/остановленные символы; all-universe denominators; stale/candle not closed; gaps/out-of-order; receipt cutoff; schema change; same-venue source identity. |
| Research | Future-prefix invariance; mature-only fit; train-only transforms; purge; собственный cash ledger каждой политики; actual vs simulated arms; intrabar ambiguity; partial exits; fixed horizon/коррекция сравнений; неизменённый baseline; историческое покрытие и независимый пересчёт. |
| Release | Подделанный/stale ticket; превышение scope/risk budget; незавершённый тест; READY_FOR_CANARY vs PROMOTED и новый cohort; rejected experiment; нет power; reset episode; rollback/open orders; entry kill switch сохраняет exits. |

В эксплуатации: uptime/data lag, account reconciliation difference,
unprotected quantity/time, order latency/rejects/query-required, резерв средств,
exposure, equity/PnL/DD, комиссия и turnover, calibration/drift/label lag,
размер/полнота обучающей выборки. Дневной отчёт показывает финансовый результат
и решения с reason/model version; отчёт обучения — baseline/candidate,
периоды/n/N, CI, cost, coverage, ограничения и факт последнего разрешённого
обновления. Рост числа экспериментов не является ростом заработка.

Backup/restore ledger и cursor, один владелец аккаунта/OMS, supervisor,
reconnect с reconcile, rate budget и incident журнал обязательны до 24/7.
Каждый code/behavior change: зарегистрированная спецификация, focused tests,
relevant tests + `git diff --check`, review/stage intended source/spec/test,
`truth_harness.py change --staged`, commit и push. Runtime/keys/logs/weights
не коммитятся. Этот документ фиксирует план, не включает demo execution и
не меняет текущие BUY/SELL или обучение.
