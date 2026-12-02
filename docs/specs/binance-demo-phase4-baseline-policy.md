# Binance Demo phase 4: автоматическая базовая торговая политика

Дата: 2026-10-10. Status: **PLANNED — specification only; not implemented**.
Owner: repository maintainer. Contract: `daily_net_equity_pnl_v1`.

Update2026-10-28: a separate frozen research challenger trend-breakout-v1 and
shared-cash native-archive simulator are implemented in the
[financial/research integration](binance-demo-financial-research-integration.md).
This is not the live decision adapter or an approved champion. Native technical
round-robin remains separate; this phase's financial/PIT/forward admission gates
remain outstanding. Do not translate research code or unit GREEN into live P4.
Parent: [программа](binance-demo-autonomous-trading-program.md).
Boundary: [отдельное приложение](binance-demo-application-isolation.md)
`apps/binance_demo_bot`; свои package/env/config/ledger/процессы.
Depends on: [финансовый контракт](binance-demo-phase0-financial-contract.md),
[market data](binance-demo-phase2-universe-market-data.md),
[OMS/risk](binance-demo-phase3-order-management-risk.md).

## Постоянный режим Binance Spot Demo

Требование пользователя от 2026-12-02: целевой Demo-бот работает непрерывно,
без заранее заданной даты завершения. Его задача — устойчиво улучшать чистый
дневной PnL портфеля на демо-счёте. Действующий API-ключ и допуск бота к новым
покупкам проверяются отдельно. Срок прежнего октябрьского технического пилота
остаётся частью его неизменяемой записи. Ограниченный этап проверки новой
версии стратегии по P7 относится к этой версии и не задаёт срок жизни сервиса.

### Условия запуска и продолжения работы

- `D4-CONT-01` — отдельный worker восстанавливает свой счёт, позиции, ордера,
  резервирование и журнал после рестарта. Один владелец исполнения на счёт.
  Ни рестарт, ни полночь не пересоздают капитал, лимиты, ордера или историю.
  Испытание включает рестарт с позицией и непрерывную работу через две
  подтверждённые календарные границы Europe/Budapest.
- `D4-CONT-02` — мониторинг, сверка, защита и сопровождение позиций продолжаются
  при блокировке входов. Новые BUY разрешены только для допущенной версии P7,
  при свежих данных, сверенном счёте, действующей авторизации и соблюдении
  лимитов. Истечение отдельного решения или допуска версии блокирует новые
  входы до восстановления допуска. Процесс и защитные выходы продолжают работу.
- `D4-CONT-03` — перед подключением прежнего Demo-счёта сверить открытые ордера,
  исполнения, свободные и заблокированные остатки. Октябрьский `buy-5` остаётся
  `QUERY_REQUIRED`: ответ `-2013`, пустой проверенный отрезок `myTrades` и
  совпадающие текущие остатки записываются как наблюдения. Нужен отдельный
  результат сверки полноты истории и владения. Смена идентификатора эпизода
  или запуск сервиса не сбрасывает неопределённую заявку и связанные лимиты.
- `D4-CONT-04` — каждый закрытый календарный день публикует состояние полноты,
  чистый PnL в USDT после комиссий, внешние потоки и просадку согласно P0.
  Пропущенная граница даёт `UNKNOWN`. Контур обучения принимает только зрелые
  подтверждённые исходы соответствующей политики, а смена активной версии
  проходит P6/P7. Конкретный день может быть убыточным или пройти без сделок.
- `D4-CONT-05` — отключение входов сохраняет защитные заявки на бирже,
  выходы и сверку. Процесс показывает отдельно мониторинг, допуск покупок,
  защиту позиций и финансовую полноту. Единственный автоматический профиль
  исполнения этой фазы использует Binance Spot Demo. Проверка для реального
  счёта потребует отдельного решения пользователя и отдельной спецификации.

Приёмка стратегии требует проверки на максимальном доступном периоде для
фактической популяции кандидатов, свежей проверки на данных, не использованных
для настройки, и фактических Demo-исполнений. Для вывода об устойчивой прибыли
применяются критерии P6/P7 на полном чистом дневном PnL, включая сравнение
с портфелем без сделок и лимит просадки. Дольше работающий сервис сам по себе
не добавляет доказательств преимущества. Продолжительная остановка входов
может ухудшить охват, но сохраняет целостность учёта при разрывах связи.

Статус на 2026-12-02: требования зарегистрированы. `usdt_service` связан
с истёкшим техническим профилем, штатная постоянная торговля ещё не внедрена.
Последняя сверка счёта проведена 2026-12-01. Ни календарный PnL Demo, ни
прибыльная политика не подтверждены. Полный Truth Harness остаётся `FAIL`
по TH-11: старый канонический портфельный отчёт не совпадает с текущим
`replay_backtest.py`. Следующая инженерная задача — сверка прежнего эпизода и
покрываемый тестами lifecycle постоянного worker с независимым допуском BUY.

### Первый этап реализации lifecycle, 2026-12-02

Изолированный координатор выполняет цикл в порядке: сверка счёта, проверка
защиты, наблюдение за рынком, публикация допуска. Все три операции выполняются
при закрытом допуске BUY. Ожидаемая ошибка отдельного адаптера помечает его
результат неизвестным на этот цикл, оставляя остальные операции активными.
Следующий цикл повторяет проверки; прошлый успешный результат не наследуется.

Проверку допуска формируют только результаты текущего цикла. Они содержат
время явного подтверждения, состояние неразрешённых ордеров, признак активного
стопа входов и состояние защиты. Результат с временем из будущего или старше
настроенного предела свежести, неполный или отрицательный результат, неизвестная
заявка, стоп входов, отсутствие или истечение допуска стратегии блокируют BUY.
Публикуется причина каждого блока. Срок допуска стратегии имеет исключительную
верхнюю границу и не останавливает процесс. Координатор ожидает интервал между
циклами и завершает цикл работы по сигналу остановки. При сбое публикации
ошибка доходит до вызывающего процесса. Снимок PnL и денежная книга принадлежат
P0/P5. Этот этап не подключает реальные сетевые адаптеры, запись ордеров или
жизненный цикл позиций к координатору, поэтому `order_send_enabled=false`.
Координатор не авторизует trading worker или новую стратегию.

Первичная проверка `buy-5` сверяет журнал решений и соседние записи сетевого
аудита. Записи сетевого журнала 41579–41580 показывают начало matching `POST`
и `TRANSPORT_ERROR` без HTTP-статуса. Вместе с результатами 2026-12-01 это
оставляет итог биржевой заявки `UNKNOWN`; доказательства локального отказа до
попытки вызова транспорта нет. Восстановление истории продолжает блокировать
решение о запуске торговой части на старом счёте.

Тесты этапа: порядок операций при заблокированном входе и без допуска,
частичная ошибка адаптера и восстановление на следующем опросе, игнорирование
старых и будущих подтверждений, неизвестная заявка и риск, граница допуска,
непрерывность циклов через границы суток, прекращение по сигналу и отказ
публикации. Порядок SPEC → RED → CODE → GREEN и полная регрессия приложения.

## Problem

Существующий сигнал по цене свечи не подтверждает покупку на бирже.
Раздельные main/agent JSON-позиции и capacity-pruning нельзя напрямую
превратить в реальные ордера. Для измерения новой цели нужна одна frozen
политика, воспроизводимая в симуляции и демо, с реальным денежным состоянием.

## Objective fit

Создать исходный champion для дневного net PnL, с которым сравниваются
последующие модели. Технически исправное исполнение не доказывает, что эта
политика прибыльна. Диагностика лидеров объясняет входы, не является reward.

## Scope

Правила baseline независимо реализуются в новом package; прежние алгоритмы
могут быть read-only источником идей, не импортируемым decision adapter.
Нет refactor, route или подключения `files/monitor.py`/старых workers.
Новый чистый decision layer не имеет JSON/Telegram/order side effects.
Baseline manifest замораживает
entry/exit modes, thresholds, cooldown, replacement, holding limits, TP/SL,
universe eligibility, price clocks, sizing, portfolio cap и source hashes.
Прежняя политика не переносится как «точный baseline», если эти поля изменены:
изменение записывается отдельным baseline version с причиной.

Decision layer принимает immutable causal snapshot и подтверждённый ledger,
возвращает `BUY | HOLD | SELL | WAIT | BLOCK` intent с reason codes.
Main/agent — только app-local новые plugins одного scheduler; собственный risk/OMS решает
admission и резерв средств. Виртуальный log не подтверждает fill.
Модель обучения, новый entry edge, order-flow delay и real trading здесь
не внедряются. Каждая новая стратегия проходит [phase 6](binance-demo-phase6-profit-hypothesis-evaluation.md).

## Decision contract

`DecisionIntent`: envelope программы + `decision_id`, `action`, `symbol`,
`requested_quantity/quote_budget`, `reference_price`, `feature_cutoff_ms`,
`universe_snapshot_id`, `account_snapshot_id`, `reason_codes`, `expires_at_ms`,
`policy_version`, `risk_contract_id`, план защитных уровней/holding limit.
Один intent относится к одному episode/scope/arm; имеет стабильный hash.

Каждый origin обрабатывает только данные, реально доступные до decision.
Новые свечи не достраивают старый snapshot, unclosed candle не участвует
в closed-bar сигнале. Price forecast, early-rank или trader score не отменяют
проверку fees/liquidity/funds/risk. Полностью определённое tie-breaking
ранжирует одновременных кандидатов; losers сохраняют BLOCK reason.

После принятия решения OMS ещё раз проверяет свежесть, цену, свободный бюджет
и exposure. Истёкший intent не переисполняется как новый без нового snapshot.
SELL указывает подтверждённую позицию/остаток и причину; защитный exit
не откладывается ради favourable order-flow forecast.
Отсутствие positive edge допускает WAIT, без требования дневной квоты сделок.

## Risk parameters

Начальные ограничения pilot — предложения roadmap: риск по стопу до 0.1%
equity, notional одной позиции до 5%, общий notional до 25%, одна открытая
позиция на первом запуске, daily loss stop 1%, DD stop 3%.
Это не включённые параметры и не доказательство оптимальности. Финальный
`risk_contract_id` регистрирует denominator, precision, slippage reserve,
действие на breach, finite max holding и protection timing до первого BUY.
Больший капитал/число позиций — отдельная проверка масштаба, не право learner.

Если planned quantity не проходит min-notional/step или превышает риск,
выдать BLOCK; нельзя округлить её вверх через риск-лимит.
Capacity освобождается только по подтверждённому exit, не по intent/cancel
или удалению строки. Replacement учитывает два fills, время и стоимость
перехода; не создаёт дополнительного кредита под ожидаемую продажу.

## Primary metrics

Daily net PnL/return, max DD, day loss, exposure, turnover/fees и equity
reconciliation. Атрибуция использует поля P0: `gross_realized_fifo_pnl`,
`fee_expenses`, `delta_unrealized_fifo_pnl`; net realized = gross realized
минус fee expenses. Canonical equity PnL не вычитает комиссию повторно.
Technical: filled/submitted `n/N`, protected net quantity/current open net
quantity по каждому asset; aggregate protection только по USDT value,
не суммой BTC/ETH/SOL quantities. Dust остаётся в exposure. Latency и counts query-required/
rejected/partial/dust. Отдельно early/coverage/precision с определённой
популяцией и denominator. Дневной PnL без fills ещё может изменяться из-за MTM.

## Acceptance criteria

- Все новые app-local источники BUY/SELL идут через собственный account-aware
  OMS; действующие monitor/agent не подключаются и их конфигурация не меняется.
- Frozen snapshot повторно воспроизводит action/reason/quantity; prefix future
  mutation не меняет уже выпущенные intents.
- Одновременные BUY не превышают free/reserved budget, cap или correlated
  exposure; активная защита и actual position сохраняются после restart.
- Replay и demo policy используют одинаковые entry/exit/risk definitions.
  Отсутствие подтверждённой parity раскрыто как blocker adoption, не PASS.
- Controlled vertical slice доказывает integration readiness. Автоматический
  demo experiment включается только отдельным admission record с лимитами,
  owner, периодом и rollback; прибыльность остаётся отдельным verdict.

## Risk / trade-offs

Прежние правила могут быть убыточными при честных fills и полном учёте.
Обновлённый all-universe отличается от старого watchlist: не переносить старые
результаты как evidence на новую популяцию. Более редкие входы могут снижать
охват лидеров; увеличение капитала может ухудшить fills. Strict stale gates
создают явные WAIT/BLOCK, а не ретроспективные успешные сделки.

## Backtest / verification gate

Maximum available history с point-in-time universe, causal snapshots и полным
портфелем обеих политик. Проверить partial fills/exits, timing/fees, TP+SL
intrabar ambiguity и holding limits. Если только coarse bars доступны,
использовать зарегистрированный adverse path; execution parity не объявляется
сертифицированной. Старое `MAX_REPLAY_DAYS=30` не является максимальной историей.
Нужны новый forward по frozen policy и техническая готовность P0–P3 перед
автоматическим canary; переход в прибыльный champion — [phase 7](binance-demo-phase7-autonomous-promotion.md).

Планируемые focused tests: `POLICY-01` closed-bar/receipt cutoff;
`POLICY-02` main+agent capacity race; `POLICY-03` expired intent;
`POLICY-04` entry fee/stop distance size; `POLICY-05` replacement reservation;
`POLICY-06` actual exit before capacity release; `POLICY-07` snapshot/prefix
parity; `POLICY-08` no-trade/held-loss daily MTM; `POLICY-09` kill switch keeps
exits; `POLICY-10` old watchlist result cannot approve expanded universe.
Tests указаны для реализации; сейчас не выполнялись как runtime checks.

## Rollback switch

`entry_enabled=false` останавливает admission, не protective SELL.
Отключение policy adapter не удаляет actual exposure. Ledger/reconcile/OMS
остаются до разрешения всех orders и остатков; model pointer возвращается
к проверенному compatible champion **этого приложения** без пересчёта исторических решений.
При несовместимом risk/episode/scope откат блокирует новые входы вместо
включения legacy JSON execution. Управление старым приложением как fallback
запрещено. До реализации новые действия выключены.
