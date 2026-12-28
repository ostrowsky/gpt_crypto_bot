from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import report_signal_quality_coverage
import report_entry_admission_shadow_reward
import report_blocked_winner_causal_reward
import report_portfolio_replacement_shadow_reward
import replay_observable_tail_selector
import research_artifact_provenance as artifact_provenance
import learning_loop_health


ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = ROOT.parent
REPORT_DIR = WORKSPACE_ROOT / ".runtime" / "reports"
STATUS_FILE = WORKSPACE_ROOT / ".runtime" / "rl_worker_status.json"
FEEDBACK_FILE = WORKSPACE_ROOT / ".runtime" / "signal_quality_feedback.json"
DEFAULT_OUTPUT_JSON = REPORT_DIR / "learning_progress_latest.json"
DEFAULT_OUTPUT_TXT = REPORT_DIR / "learning_progress_latest.txt"
SHADOW_REENTRY_SCORECARD_LATEST = REPORT_DIR / "suspicious_reentry_scorecard_latest.json"
EXIT_FAILURE_LEARNER_LATEST = REPORT_DIR / "exit_failure_discriminator_latest.json"
LATEST_TRAIN_REPORT_NAME = "rl_train_latest.json"
TAIL_SELECTOR_RESEARCH_CONFIG = replay_observable_tail_selector.ObservableSelectorConfig()
ENTRY_ADMISSION_RESEARCH_CONFIG = report_entry_admission_shadow_reward.RewardConfig()
BLOCKER_REWARD_RESEARCH_CONFIG = report_blocked_winner_causal_reward.BlockerRewardConfig()
PORTFOLIO_REPLACEMENT_RESEARCH_CONFIG = report_portfolio_replacement_shadow_reward.ReplacementConfig()


@dataclass(frozen=True)
class DayMetrics:
    day: str
    critic_present: bool = True
    goal_present: bool = True
    goal_denominator_consistent: bool = True
    signal_quality_present: bool = True
    watchlist_top_count: int = 0
    bought: int = 0
    missed: int = 0
    early: int = 0
    false_positive_buys: int = 0
    capture_pct: float = 0.0
    early_pct: float = 0.0
    blocked_winner_count: int = 0
    blocked_symbols: tuple[str, ...] = ()
    blocked_reasons: dict[str, int] | None = None
    miss_rate: float | None = None
    false_positive_rate: float | None = None
    median_capture_ratio: float | None = None
    median_exit_efficiency: float | None = None
    median_giveback_pct: float | None = None
    top_median_capture_ratio: float | None = None
    top_capture_sample_count: int = 0
    top_median_exit_efficiency: float | None = None
    top_exit_sample_count: int = 0
    top_median_giveback_pct: float | None = None
    top_giveback_sample_count: int = 0
    coverage_status: str = "unknown"
    coverage_reasons: tuple[str, ...] = ()
    coverage_assessment: str = "unknown"
    missing_series_count: int = 0
    missing_symbol_status_counts: dict[str, int] | None = None


def build_report(
    reports_dir: Path = REPORT_DIR,
    status_file: Path = STATUS_FILE,
    feedback_file: Path = FEEDBACK_FILE,
    focus_symbols: Iterable[str] = (),
    output_json: Path = DEFAULT_OUTPUT_JSON,
    output_txt: Path = DEFAULT_OUTPUT_TXT,
) -> dict[str, Any]:
    days = _load_day_metrics(reports_dir)
    days = _apply_latest_coverage_triage(days, reports_dir)
    latest = days[-1] if days else DayMetrics(day="unknown")
    status = _load_json(status_file)
    feedback = _load_json(feedback_file)
    shadow_reentry = _load_json(reports_dir / SHADOW_REENTRY_SCORECARD_LATEST.name)
    exit_failure_learning = _exit_failure_learning_summary(
        _load_json(reports_dir / EXIT_FAILURE_LEARNER_LATEST.name), latest.day
    )
    training_results = _training_results_summary(
        _load_json(reports_dir / LATEST_TRAIN_REPORT_NAME)
    )
    shadow_tail_selector = _build_shadow_tail_selector_summary(reports_dir)
    shadow_entry_admission = _build_shadow_entry_admission_summary(reports_dir)
    blocker_reward = _build_blocker_reward_summary(reports_dir)
    portfolio_replacement = _build_portfolio_replacement_summary(reports_dir)
    focus = sorted({str(s).upper().replace("/", "").replace("USDT", "") + "USDT" for s in focus_symbols if str(s).strip()})
    focus_findings = _focus_findings(reports_dir, latest.day, focus)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "latest_day": latest.day,
        "days_loaded": len(days),
        "verdict": _verdict(latest, days[:-1], (), status),
        "latest": latest.__dict__,
        "rolling": _rolling_summary(days),
        "learning_components": _learning_components(status, feedback, latest.day, reports_dir),
        "training_results": training_results,
        "automatic_learning_loop": learning_loop_health.summarize(
            learning_loop_health.runtime_root(reports_dir.parent)),
        "shadow_reentry": _shadow_reentry_summary(shadow_reentry),
        "exit_failure_learning": exit_failure_learning,
        "shadow_tail_selector": shadow_tail_selector,
        "shadow_entry_admission": shadow_entry_admission,
        "blocker_reward": blocker_reward,
        "portfolio_replacement": portfolio_replacement,
        "data_confidence": _data_confidence(
            latest,
            reports_dir,
            shadow_tail_selector,
            shadow_entry_admission,
            blocker_reward,
            portfolio_replacement,
        ),
        "previous_decisions": _previous_decisions(feedback, status, latest.day),
        "alerts": _alerts(latest, status, feedback, focus_findings, shadow_reentry, shadow_tail_selector, shadow_entry_admission, blocker_reward, portfolio_replacement),
        "focus_symbols": focus_findings,
        "next_actions": _next_actions(latest, status, feedback, focus_findings, shadow_reentry, shadow_tail_selector, shadow_entry_admission, blocker_reward, portfolio_replacement),
    }
    if reports_dir.resolve() == REPORT_DIR.resolve() and latest.day != "unknown":
        import spot_digest
        daily = spot_digest.build(ROOT, latest.day)
        quality = _load_json(reports_dir / f"signal_quality_{latest.day}_final.json")
        if (quality.get("coverage") or {}).get("status") == "ok":
            daily["quality"] = quality.get("summary", {})
        payload["spot_daily"] = daily
    text = render_text(payload)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    output_txt.write_text(text, encoding="utf-8")
    payload["files"] = {"json": str(output_json), "txt": str(output_txt)}
    return payload


def render_text(report: dict[str, Any]) -> str:
    if "spot_daily" in report:
        import spot_digest
        return spot_digest.render(report)
    latest = report.get("latest") or {}
    rolling = report.get("rolling") or {}
    verdict = report.get("verdict") or {}
    alerts = report.get("alerts") or []
    decisions = report.get("previous_decisions") or []
    actions = report.get("next_actions") or []
    components = report.get("learning_components") or {}
    training_results = report.get("training_results") or {}
    shadow_reentry = report.get("shadow_reentry") or {}
    exit_failure_learning = report.get("exit_failure_learning") or {}
    shadow_tail_selector = report.get("shadow_tail_selector") or {}
    shadow_entry_admission = report.get("shadow_entry_admission") or {}
    blocker_reward = report.get("blocker_reward") or {}
    portfolio_replacement = report.get("portfolio_replacement") or {}
    data_confidence = report.get("data_confidence") or {}
    day = report.get("latest_day") or "unknown"
    emoji = verdict.get("emoji", "⚪")
    title = verdict.get("label", "СТАТУС НЕЯСЕН")
    ask = verdict.get("operator_hint", "проверь полный отчёт")
    confidence = verdict.get("confidence", "unknown")
    confidence_reason = verdict.get("confidence_reason", "")
    early_now = _fmt(rolling.get("early_last7_pct"), 1)
    early_prev = _fmt(rolling.get("early_prev7_pct"), 1)
    early_now_counts = _ratio_counts(
        rolling.get("early_last7_numerator"),
        rolling.get("early_last7_denominator"),
    )
    early_prev_counts = _ratio_counts(
        rolling.get("early_prev7_numerator"),
        rolling.get("early_prev7_denominator"),
    )
    paired_days = int(rolling.get("comparison_days_per_window") or 0)
    early_delta = _fmt_signed(rolling.get("early_delta_pp"), 1)
    early_ci = _fmt_interval(
        rolling.get("early_delta_ci95_low_pp"),
        rolling.get("early_delta_ci95_high_pp"),
        1,
    )
    capture = _fmt(latest.get("capture_pct"), 1)
    early = _fmt(latest.get("early_pct"), 1)
    median_capture = latest.get("top_median_capture_ratio")
    capture_n = int(latest.get("top_capture_sample_count") or 0)
    capture_piece = (
        "top-mover entry timing: нет данных"
        if median_capture is None
        else f"у top movers оставалось медианно {float(median_capture) * 100:.0f}% движения после входа (n={capture_n})"
    )
    blocked = latest.get("blocked_winner_count") or 0
    miss_rate = latest.get("miss_rate")
    miss_piece = "broad trend miss-rate нет" if miss_rate is None else f"broad trend miss-rate {float(miss_rate) * 100:.0f}%"
    top_exit = latest.get("top_median_exit_efficiency")
    top_exit_n = int(latest.get("top_exit_sample_count") or 0)
    top_exit_piece = "top-mover exit efficiency нет" if top_exit is None else f"top-mover exit efficiency median {_fmt(top_exit, 2)} (n={top_exit_n})"
    if not bool(latest.get("critic_present", True)) or not bool(latest.get("goal_present", True)) or not bool(latest.get("goal_denominator_consistent", True)):
        yesterday_line = (
            "Вчера: top-mover denominator недоступен — final critic/goal отсутствует или не согласован; "
            f"{capture_piece}."
        )
    elif int(latest.get("watchlist_top_count") or 0) == 0:
        yesterday_line = (
            "Вчера: watchlist top movers: 0 — метрика дня не применима; "
            f"{capture_piece}."
        )
    else:
        yesterday_line = f"Вчера: поймал {capture}% top movers, вовремя {early}%; {capture_piece}."
    lines = [
        f"Бот — {day}",
        "",
        f"{emoji} {title}   ·   confidence={confidence}   ·   👉 {ask}",
        "",
        (
            f"Главное: paired early-capture {early_prev}% ({early_prev_counts}) → "
            f"{early_now}% ({early_now_counts}), Δ={early_delta}pp, 95% CI {early_ci}, "
            f"valid_days={paired_days}+{paired_days}. Цель — 25%+."
        ),
        yesterday_line,
        f"Где теряем: top-mover blocked winners {blocked}; {miss_piece}; {top_exit_piece}.",
        "",
    ]
    if confidence_reason:
        lines.insert(4, f"Основание: {confidence_reason}")
    if data_confidence:
        lines.extend(["", "🔎 Достоверность данных:"])
        for item in data_confidence.get("items", [])[:5]:
            lines.append(f"  • {item.get('label')}: {item.get('status')} — {item.get('detail')}")
    lines.extend(["", "📋 Прошлые решения:"])
    for item in decisions[:4]:
        lines.append(f"  • {item['name']} — {item['status']} · {item['impact']}")
    if not decisions:
        lines.append("  • нет зафиксированных решений с измеримым эффектом")
    lines.extend(["", "🤖 Результаты обучения (OOS proxy, не доходность портфеля):"])
    lines.append(
        f"  • итог: {training_results.get('label', 'НЕИЗВЕСТНО')} — "
        f"{training_results.get('detail', 'нет пригодного отчёта обучения')}"
    )
    if training_results.get("evidence_valid"):
        lines.append(
            "  • выборка: "
            f"verified={training_results.get('verified_rows')}; "
            f"train={training_results.get('train_rows')}, "
            f"validation={training_results.get('val_rows')}, "
            f"test={training_results.get('test_rows')}; "
            f"run={training_results.get('generated_at_utc') or 'unknown'}"
        )
        for item in training_results.get("top_n", []):
            lines.append(
                f"  • Top-{item['top_n']} (groups={item['eligible_groups']}, n={item['ranker_count']}): "
                f"baseline {_fmt_signed(item['baseline_avg_target_return'], 2)}% → "
                f"ranker {_fmt_signed(item['ranker_avg_target_return'], 2)}%, "
                f"Δ={_fmt_signed(item['delta_avg_target_return'], 2)}pp"
            )
        lines.append(
            "  • production: "
            + ("eligible" if training_results.get("runtime_eligible") else "OFF (shadow-only)")
            + f"; evidence={training_results.get('evidence_status', 'unknown')}"
        )
    lines.append(
        "  • post-exit learner: "
        f"{exit_failure_learning.get('status', 'unknown')} — "
        f"{exit_failure_learning.get('detail', 'нет пригодного отчёта')}"
    )
    lines.extend(["", f"🚨 {len(alerts)} сигнал(ов) тревоги" + (_serious_suffix(alerts))])
    for alert in alerts[:4]:
        lines.append(f"  • {alert['severity']}: {alert['text']}")
    lines.extend(["", "🧠 Контур обучения:"])
    loop = report.get('automatic_learning_loop') or {}
    if loop:
        lines.append(f"  • разделение ролей: {loop.get('isolation_mode', 'UNKNOWN')}; "
                     f"изоляция прав ОС={loop.get('os_access_isolation')}")
        if loop.get('isolation_mode') == 'logical_same_user':
            lines.append(f"  • локальный обучатель: {loop.get('trainer_state', 'UNKNOWN')}; "
                         f"последний результат={loop.get('trainer_last_run')}")
        lines.append(f"  • полные сравнительные портфели: {loop.get('full_portfolio_state', 'UNKNOWN')}; "
                     f"свечных шагов={loop.get('full_portfolio_frames')}; "
                     f"монет={loop.get('full_portfolio_symbols')}; "
                     f"начало наблюдений UTC={loop.get('full_portfolio_observation_start_utc')}")
        lines.append(f"  • независимый приём доказательств: {loop.get('portfolio_intake_state', 'UNKNOWN')}")
        lines.append(f"  • выдача сертификатов: {loop.get('certificate_issuer_state', 'UNKNOWN')}; "
                     f"переход когорт={loop.get('cohort_controller_state', 'UNKNOWN')}; "
                     f"фаза={loop.get('cohort_phase')}; откат={loop.get('rollback_verification', 'UNKNOWN')}")
        lines.append(f"  • реальные paper-решения canary: {loop.get('actual_canary_state', 'UNKNOWN')}; "
                     f"входов={loop.get('actual_canary_admissions')}, закрытий={loop.get('actual_canary_closed')}; "
                     "не полное портфельное подтверждение")
        for phase, evidence in (loop.get('portfolio_intake_phases') or {}).items():
            lines.append(f"    ↳ {phase}: {evidence.get('state', 'UNKNOWN')}")
        lines.append(
            f"  • автоматическое улучшение: {loop.get('state', 'UNKNOWN')}; "
            f"развитие/деградация: {loop.get('improvement_verdict', 'UNKNOWN')}; "
            f"применение в live={loop.get('production_effect', 'UNKNOWN')}; "
            f"сбор={loop.get('collection_state', 'UNKNOWN')}, "
            f"observations={loop.get('observations')}, outcomes={loop.get('outcomes')}"
        )
        for blocker in (loop.get('blockers') or [])[:4]:
            lines.append('    ↳ '+str(blocker))
    for name, comp in components.items():
        lines.append(f"  • {comp['label']}: {comp['status']} — {comp['detail']}")
    lines.append(
        "  • shadow re-entry: "
        f"{shadow_reentry.get('status', 'unknown')} — "
        f"{shadow_reentry.get('detail', 'нет отчёта')}"
    )
    lines.append(
        "  • shadow tail selector: "
        f"{shadow_tail_selector.get('status', 'unknown')} — "
        f"{shadow_tail_selector.get('detail', 'нет отчёта')}"
    )
    lines.append(
        "  • shadow entry admission: "
        f"{shadow_entry_admission.get('status', 'unknown')} — "
        f"{shadow_entry_admission.get('detail', 'нет отчёта')}"
    )
    lines.append(
        "  • blocker reward: "
        f"{blocker_reward.get('status', 'unknown')} — "
        f"{blocker_reward.get('detail', 'нет отчёта')}"
    )
    lines.append(
        "  • portfolio replacement: "
        f"{portfolio_replacement.get('status', 'unknown')} — "
        f"{portfolio_replacement.get('detail', 'нет отчёта')}"
    )
    lines.extend(["", "🎯 ЧТО ДАЛЬШЕ"])
    for action in actions[:6]:
        lines.append(f"{action}")
    return "\n".join(lines).strip()


def _exit_failure_learning_summary(report: dict[str, Any], latest_day: str) -> dict[str, Any]:
    if not isinstance(report, dict) or not report:
        return {"status": "unknown", "detail": "exit_failure_discriminator_latest.json отсутствует"}
    summary = report.get("summary") or {}
    model = report.get("model_payload") or {}
    selected = summary.get("test_precision_top_20pct") or {}
    data_day = str(summary.get("data_through_day") or "")
    causal = (
        model.get("feature_contract") == "causal_at_exit_only"
        and model.get("production_effect") == "none_shadow_only"
        and not bool(model.get("runtime_eligible"))
    )
    evidence_ok = (
        report.get("status") == "ok"
        and causal
        and int(summary.get("test_cases") or 0) > 0
        and selected.get("precision") is not None
        and selected.get("baseline_rate") is not None
    )
    if not evidence_ok:
        return {
            "status": "invalid/insufficient",
            "detail": (
                f"status={report.get('status') or 'missing'}, causal_at_exit={causal}, "
                f"test={int(summary.get('test_cases') or 0)}; production OFF"
            ),
        }
    freshness = "fresh" if data_day and data_day >= latest_day else "stale"
    return {
        "status": f"{freshness}/shadow-only",
        "evidence_valid": True,
        "data_through_day": data_day,
        "decision": report.get("decision"),
        "detail": (
            f"OOS high-risk wrong exits {int(selected.get('wrong') or 0)}/{int(selected.get('n') or 0)} "
            f"({_fmt(float(selected['precision']) * 100, 1)}%) vs baseline "
            f"{int(selected.get('baseline_wrong') or 0)}/{int(selected.get('baseline_n') or 0)} "
            f"({_fmt(float(selected['baseline_rate']) * 100, 1)}%), "
            f"lift={_fmt(selected.get('lift'), 2)}x; train={int(summary.get('train_cases') or 0)}, "
            f"test={int(summary.get('test_cases') or 0)}, data={data_day or 'unknown'}; production OFF"
        ),
    }


def _training_results_summary(session: dict[str, Any]) -> dict[str, Any]:
    """Summarize like-for-like ranker-vs-baseline OOS evidence.

    Run-to-run comparisons are intentionally excluded: the rolling chronological
    test window changes between training runs, so that delta is not comparable.
    """
    if not isinstance(session, dict) or not session:
        return {
            "label": "НЕИЗВЕСТНО",
            "detail": "rl_train_latest.json отсутствует",
            "evidence_valid": False,
        }
    train = session.get("train_report") or {}
    provenance = train.get("evaluation_provenance") or session.get("evaluation_provenance") or {}
    scope = str(provenance.get("evaluation_scope") or "")
    overlap = int(provenance.get("cross_split_group_overlap_count") or 0)
    raw_top_n = ((train.get("test_group_ranking") or {}).get("top_n") or [])
    metrics: list[dict[str, Any]] = []
    for raw in raw_top_n:
        baseline = raw.get("baseline") or {}
        ranker = raw.get("ranker") or {}
        delta = raw.get("delta") or {}
        values = (
            _maybe_float(baseline.get("avg_target_return")),
            _maybe_float(ranker.get("avg_target_return")),
            _maybe_float(delta.get("avg_target_return")),
        )
        eligible_groups = int(raw.get("eligible_groups") or 0)
        ranker_count = int(ranker.get("count") or 0)
        if any(value is None for value in values) or eligible_groups <= 0 or ranker_count <= 0:
            continue
        metrics.append({
            "top_n": int(raw.get("top_n") or 0),
            "eligible_groups": eligible_groups,
            "ranker_count": ranker_count,
            "baseline_avg_target_return": values[0],
            "ranker_avg_target_return": values[1],
            "delta_avg_target_return": values[2],
        })
    published_top_ns = {int(item["top_n"]) for item in metrics}
    evidence_valid = (
        scope == "out_of_sample_time_holdout"
        and overlap == 0
        and published_top_ns == {1, 3, 5}
        and int(train.get("test_rows") or 0) > 0
    )
    shadow = session.get("shadow_report") or {}
    provenance_rows = train.get("data_provenance") or session.get("data_provenance") or {}
    if not evidence_valid:
        label = "НЕИЗВЕСТНО"
        detail = (
            f"невалидная OOS-оценка: scope={scope or 'missing'}, "
            f"split_overlap={overlap}, Top-N={sorted(published_top_ns)}"
        )
    else:
        positive = [m for m in metrics if m["delta_avg_target_return"] > 0 and m["ranker_avg_target_return"] > 0]
        negative = [m for m in metrics if m["delta_avg_target_return"] < 0 and m["ranker_avg_target_return"] < 0]
        if len(positive) == len(metrics):
            label = "УЛУЧШАЕТСЯ НА OOS PROXY"
            detail = "ranker выше baseline и положителен на всех опубликованных Top-N; бизнес-эффект ещё не доказан"
        elif len(negative) == len(metrics):
            label = "ДЕГРАДИРУЕТ НА OOS PROXY"
            detail = "ranker ниже baseline и отрицателен на всех опубликованных Top-N; promotion запрещён"
        else:
            label = "СМЕШАННЫЙ OOS РЕЗУЛЬТАТ"
            detail = "Top-N направления расходятся; считать развитием или деградацией нельзя"
    return {
        "label": label,
        "detail": detail,
        "evidence_valid": evidence_valid,
        "generated_at_utc": str(session.get("generated_at_utc") or ""),
        "evaluation_scope": scope or "unknown",
        "cross_split_group_overlap_count": overlap,
        "verified_rows": int(provenance_rows.get("verified_rows") or 0),
        "train_rows": int(train.get("train_rows") or 0),
        "val_rows": int(train.get("val_rows") or 0),
        "test_rows": int(train.get("test_rows") or 0),
        "top_n": metrics,
        "runtime_eligible": bool(shadow.get("runtime_eligible", False)),
        "evidence_status": str(shadow.get("evidence_status") or "unknown"),
    }


def _load_day_metrics(reports_dir: Path) -> list[DayMetrics]:
    by_day: dict[str, dict[str, Any]] = {}
    for path in sorted(reports_dir.glob("top_gainer_critic_*_final.json")):
        data = _load_json(path)
        day = str(data.get("target_day_local") or "")
        if not day:
            continue
        by_day.setdefault(day, {})["critic"] = data
    for path in sorted(reports_dir.glob("watchlist_top_gainer_goal_*_22h.json")):
        data = _load_json(path)
        day = str(data.get("target_day_local") or "")
        if not day:
            continue
        by_day.setdefault(day, {})["goal"] = data
    for path in sorted(reports_dir.glob("signal_quality_*_final.json")):
        data = _load_json(path)
        day = _day_from_signal_quality_path(path, data)
        if not day:
            continue
        by_day.setdefault(day, {})["signal_quality"] = data
    out = []
    for day in sorted(by_day):
        critic_present = "critic" in by_day[day]
        signal_quality_present = "signal_quality" in by_day[day]
        critic_payload = by_day[day].get("critic") or {}
        critic = critic_payload.get("summary") or {}
        goal_payload = by_day[day].get("goal") or {}
        goal_present = "goal" in by_day[day]
        goal_consistent = goal_present and _goal_matches_critic(goal_payload, critic_payload)
        top_rows = list(critic_payload.get("watchlist_top_gainers") or [])
        sq = by_day[day].get("signal_quality") or {}
        sq_summary = sq.get("summary") or {}
        coverage = sq.get("coverage") or {}
        out.append(
            DayMetrics(
                day=day,
                critic_present=critic_present,
                goal_present=goal_present,
                goal_denominator_consistent=goal_consistent,
                signal_quality_present=signal_quality_present,
                watchlist_top_count=int(critic.get("watchlist_top_count") or 0),
                bought=int(critic.get("watchlist_top_bought") or 0),
                missed=int(critic.get("watchlist_top_missed") or 0),
                early=int(critic.get("watchlist_top_early_captured") or 0),
                false_positive_buys=int(critic.get("bot_false_positive_buys") or 0),
                capture_pct=float(critic.get("watchlist_top_capture_rate_pct") or 0.0),
                early_pct=float(critic.get("watchlist_top_early_capture_rate_pct") or 0.0),
                blocked_winner_count=int(critic.get("blocked_winner_count") or 0),
                blocked_symbols=tuple(critic.get("blocked_winner_symbols") or ()),
                blocked_reasons=dict(critic.get("blocked_winner_reason_counts") or {}),
                miss_rate=_maybe_float(sq_summary.get("miss_rate")),
                false_positive_rate=_maybe_float(sq_summary.get("false_positive_rate")),
                median_capture_ratio=_metric_median(sq_summary, "capture_ratio_at_entry"),
                median_exit_efficiency=_metric_median(sq_summary, "exit_efficiency"),
                median_giveback_pct=_metric_median(sq_summary, "giveback_pct"),
                top_median_capture_ratio=_row_median(top_rows, "capture_ratio_at_entry", "capture_ratio"),
                top_capture_sample_count=_row_value_count(top_rows, "capture_ratio_at_entry", "capture_ratio"),
                top_median_exit_efficiency=_row_median(top_rows, "exit_efficiency"),
                top_exit_sample_count=_row_value_count(top_rows, "exit_efficiency"),
                top_median_giveback_pct=_row_median(top_rows, "giveback_pct"),
                top_giveback_sample_count=_row_value_count(top_rows, "giveback_pct"),
                coverage_status=str(coverage.get("status") or "unknown"),
                coverage_reasons=tuple(str(x) for x in (coverage.get("reasons") or ())),
            )
        )
    return out


def _apply_latest_coverage_triage(days: list[DayMetrics], reports_dir: Path) -> list[DayMetrics]:
    if not days:
        return days
    latest = days[-1]
    path = reports_dir / f"signal_quality_{latest.day}_final.json"
    if not path.exists() or latest.coverage_status in {"ok", "complete"}:
        return days
    runtime_dir = reports_dir.parent
    workspace_dir = runtime_dir.parent
    watchlist_path = workspace_dir / "files" / "watchlist.json"
    try:
        triage = report_signal_quality_coverage.build_report(
            signal_report=path,
            watchlist_path=watchlist_path if watchlist_path.exists() else report_signal_quality_coverage.WATCHLIST,
            cache_dir=runtime_dir / "signal_quality_cache",
            exchange_status_cache=runtime_dir / "exchange_symbol_status.json",
            output_json=reports_dir / "signal_quality_coverage_latest.json",
            output_txt=reports_dir / "signal_quality_coverage_latest.txt",
            save=True,
        )
    except Exception:
        return days
    updated = replace(
        latest,
        coverage_assessment=str(triage.get("assessment") or "unknown"),
        missing_series_count=int(triage.get("missing_series_count") or 0),
        missing_symbol_status_counts=dict(triage.get("missing_symbol_status_counts") or {}),
    )
    return [*days[:-1], updated]


def _rolling_summary(days: list[DayMetrics]) -> dict[str, Any]:
    last7, prev7, last7_valid_unpaired, prev7_valid_unpaired = _paired_objective_windows(days)
    current_metric_days = last7 if last7 else last7_valid_unpaired
    early_last = _count_rate(current_metric_days, "early")
    early_prev = _count_rate(prev7, "early")
    capture_last = _count_rate(current_metric_days, "bought")
    capture_prev = _count_rate(prev7, "bought")
    early_difference = _difference_interval_pp(early_last, early_prev)
    return {
        "early_last7_pct": early_last["pct"],
        "early_last7_numerator": early_last["numerator"],
        "early_last7_denominator": early_last["denominator"],
        "early_prev7_pct": early_prev["pct"],
        "early_prev7_numerator": early_prev["numerator"],
        "early_prev7_denominator": early_prev["denominator"],
        "early_delta_pp": early_difference["delta_pp"],
        "early_delta_ci95_low_pp": early_difference["low_pp"],
        "early_delta_ci95_high_pp": early_difference["high_pp"],
        "capture_last7_pct": capture_last["pct"],
        "capture_last7_numerator": capture_last["numerator"],
        "capture_last7_denominator": capture_last["denominator"],
        "capture_prev7_pct": capture_prev["pct"],
        "capture_prev7_numerator": capture_prev["numerator"],
        "capture_prev7_denominator": capture_prev["denominator"],
        "miss_rate_last7_pct": _avg([d.miss_rate * 100 for d in current_metric_days if d.miss_rate is not None]),
        "blocked_winners_last7": sum(d.blocked_winner_count for d in current_metric_days),
        "n_last7": len(current_metric_days),
        "n_prev7": len(prev7),
        "n_last7_top_days": len(current_metric_days),
        "n_prev7_top_days": len(prev7),
        "n_last7_valid_unpaired": len(last7_valid_unpaired),
        "n_prev7_valid_unpaired": len(prev7_valid_unpaired),
        "comparison_days_per_window": len(last7),
    }


def _days_with_top_denominator(days: Iterable[DayMetrics]) -> list[DayMetrics]:
    return [
        d
        for d in days
        if d.critic_present
        and d.goal_present
        and d.goal_denominator_consistent
        and int(d.watchlist_top_count or 0) > 0
    ]


def _count_rate(days: Iterable[DayMetrics], numerator_field: str) -> dict[str, int | float | None]:
    rows = list(days)
    denominator = sum(int(d.watchlist_top_count or 0) for d in rows)
    numerator = sum(int(getattr(d, numerator_field, 0) or 0) for d in rows)
    return {
        "numerator": numerator,
        "denominator": denominator,
        "pct": round(numerator / denominator * 100.0, 2) if denominator > 0 else None,
    }


def _wilson_interval(numerator: int, denominator: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    if denominator <= 0 or numerator < 0 or numerator > denominator:
        return None
    proportion = numerator / denominator
    z2 = z * z
    scale = 1.0 + z2 / denominator
    center = (proportion + z2 / (2.0 * denominator)) / scale
    half = z * ((proportion * (1.0 - proportion) / denominator + z2 / (4.0 * denominator * denominator)) ** 0.5) / scale
    return max(0.0, center - half), min(1.0, center + half)


def _difference_interval_pp(
    current: dict[str, int | float | None],
    previous: dict[str, int | float | None],
) -> dict[str, float | None]:
    current_denominator = int(current.get("denominator") or 0)
    previous_denominator = int(previous.get("denominator") or 0)
    current_interval = _wilson_interval(int(current.get("numerator") or 0), current_denominator)
    previous_interval = _wilson_interval(int(previous.get("numerator") or 0), previous_denominator)
    current_pct = _maybe_float(current.get("pct"))
    previous_pct = _maybe_float(previous.get("pct"))
    if current_interval is None or previous_interval is None or current_pct is None or previous_pct is None:
        return {"delta_pp": None, "low_pp": None, "high_pp": None}
    return {
        "delta_pp": round(current_pct - previous_pct, 2),
        "low_pp": round((current_interval[0] - previous_interval[1]) * 100.0, 2),
        "high_pp": round((current_interval[1] - previous_interval[0]) * 100.0, 2),
    }


def _paired_objective_windows(
    days: list[DayMetrics],
) -> tuple[list[DayMetrics], list[DayMetrics], list[DayMetrics], list[DayMetrics]]:
    dated: list[tuple[date, DayMetrics]] = []
    for item in days:
        try:
            dated.append((date.fromisoformat(item.day), item))
        except (TypeError, ValueError):
            continue
    if not dated:
        return [], [], [], []
    anchor = max(day for day, _ in dated)
    recent_start = anchor - timedelta(days=6)
    previous_start = anchor - timedelta(days=13)
    previous_end = anchor - timedelta(days=7)
    recent_raw = [item for day, item in dated if recent_start <= day <= anchor]
    previous_raw = [item for day, item in dated if previous_start <= day <= previous_end]
    recent_valid = _days_with_top_denominator(recent_raw)
    previous_valid = _days_with_top_denominator(previous_raw)
    paired_days = min(len(recent_valid), len(previous_valid))
    if paired_days <= 0:
        return [], [], recent_valid, previous_valid
    return (
        recent_valid[-paired_days:],
        previous_valid[-paired_days:],
        recent_valid,
        previous_valid,
    )


def _ranker_training_state(status: dict[str, Any], latest_day: str) -> dict[str, Any]:
    training = status.get("training") or {}
    provenance = training.get("provenance") or {}
    dataset = (status.get("datasets") or {}).get("critic_dataset") or {}
    last_finished = str(training.get("last_finished_at") or "")
    last_error = str(training.get("last_error") or "")
    trained_mtime = _maybe_float(training.get("last_dataset_mtime"))
    current_mtime = _maybe_float(dataset.get("last_write_time"))
    min_new_rows = int(training.get("min_new_rows") or 0)
    verified_rows = int(provenance.get("verified_rows") or 0)
    labeled_rows = int(provenance.get("labeled_rows") or 0)
    required_rows = int(training.get("min_rows") or 0)
    if provenance and verified_rows < required_rows:
        state = "accumulating_verified_cohort"
        reason = (
            f"provenance-verified rows={verified_rows}/{required_rows}; "
            f"legacy/unknown={int(provenance.get('legacy_unknown_rows') or 0)} of labeled={labeled_rows}"
        )
    elif last_error:
        state = "error"
        reason = f"last_error={last_error}"
    elif not last_finished:
        state = "stale"
        reason = "training has never finished"
    elif last_finished[:10] >= latest_day:
        state = "fresh"
        reason = "trained for the latest report day"
    elif (
        trained_mtime is not None
        and current_mtime is not None
        and current_mtime <= trained_mtime + 1e-6
    ):
        state = "waiting_for_new_labels"
        reason = "ranker-eligible dataset watermark is unchanged"
    else:
        state = "stale"
        reason = "dataset advanced after the last completed training"
    return {
        "status": state,
        "reason": reason,
        "last_finished_at": last_finished,
        "last_rows_total": training.get("last_rows_total"),
        "min_new_rows": min_new_rows,
        "trained_dataset_mtime": trained_mtime,
        "current_dataset_mtime": current_mtime,
        "verified_rows": verified_rows,
        "labeled_rows": labeled_rows,
        "legacy_unknown_rows": int(provenance.get("legacy_unknown_rows") or 0),
    }


def _verdict(latest: DayMetrics, previous: list[DayMetrics], older: list[DayMetrics], status: dict[str, Any]) -> dict[str, str]:
    recent_top_days, older_top_days, _, _ = _paired_objective_windows([*older, *previous, latest])
    recent_counts = _count_rate(recent_top_days, "early")
    older_counts = _count_rate(older_top_days, "early")
    early_recent = _maybe_float(recent_counts.get("pct"))
    early_old = _maybe_float(older_counts.get("pct"))
    early_difference = _difference_interval_pp(recent_counts, older_counts)
    difference_low = _maybe_float(early_difference.get("low_pp"))
    difference_high = _maybe_float(early_difference.get("high_pp"))
    recent_denominator = sum(day.watchlist_top_count for day in recent_top_days)
    minimum_evidence = len(recent_top_days) >= 3 and len(older_top_days) >= 3 and recent_denominator >= 10
    stale_training = _ranker_training_state(status, latest.day)["status"] in {"stale", "error"}
    confidence, confidence_reason = _verdict_confidence(latest, previous, older)
    extra = {"confidence": confidence, "confidence_reason": confidence_reason}
    if not latest.critic_present:
        return {"label": "СТАТУС НЕПОЛНЫЙ", "emoji": "🟡", "operator_hint": "починить final top-gainer critic", **extra}
    if not latest.goal_present or not latest.goal_denominator_consistent:
        return {"label": "СТАТУС НЕПОЛНЫЙ", "emoji": "🟡", "operator_hint": "починить immutable goal denominator", **extra}
    if latest.coverage_status not in {"ok", "complete"} and not _coverage_is_safe_partial(latest):
        return {"label": "СТАТУС НЕПОЛНЫЙ", "emoji": "🟡", "operator_hint": "сначала проверь покрытие данных", **extra}
    if latest.watchlist_top_count <= 0:
        if minimum_evidence and difference_low is not None and difference_low >= 2.0:
            return {"label": 'ROLLING УЛУЧШАЕТСЯ, ДЕНЬ НЕИНФОРМАТИВЕН', "emoji": "🟡", "operator_hint": 'не принимать решений по пустому дню; фокус — exit', **extra}
        return {"label": 'ДЕНЬ НЕИНФОРМАТИВЕН', "emoji": "🟡", "operator_hint": 'ждать валидный denominator; проверять exit', **extra}
    if not minimum_evidence:
        return {
            "label": "НЕДОСТАТОЧНО ДАННЫХ",
            "emoji": "🟡",
            "operator_hint": "накопить paired objective evidence; направление не доказано",
            **extra,
        }
    if early_recent is None or early_old is None:
        return {"label": 'СТАТУС НЕПОЛНЫЙ', "emoji": "🟡", "operator_hint": 'нужно больше валидных top-mover дней', **extra}
    if difference_low is not None and difference_low >= 2.0:
        return {"label": "РАЗВИВАЕТСЯ ПО ЦЕЛЕВОЙ МЕТРИКЕ", "emoji": "📈", "operator_hint": "фокус — монетизация выходов", **extra}
    if difference_high is not None and difference_high <= -2.0:
        if confidence == "high":
            return {"label": "ДЕГРАДИРУЕТ", "emoji": "📉", "operator_hint": "остановить авто-изменения и проверить replay", **extra}
        return {"label": "УХУДШИЛСЯ ПО EARLY-CAPTURE", "emoji": "🟠", "operator_hint": "нужны replay-проверки, не авто-изменения", **extra}
    hint = "обновить learning evidence и продолжать pre-registered проверки" if stale_training else "продолжать pre-registered проверки"
    return {"label": "НЕТ ДОКАЗАННОГО ИЗМЕНЕНИЯ", "emoji": "➖", "operator_hint": hint, **extra}


def _verdict_confidence(latest: DayMetrics, previous: list[DayMetrics], older: list[DayMetrics]) -> tuple[str, str]:
    reasons: list[str] = []
    if not latest.critic_present:
        reasons.append("final top-gainer critic missing")
    if latest.watchlist_top_count < 5:
        reasons.append(f"малый denominator дня: watchlist_top={latest.watchlist_top_count}")
    if not latest.goal_present:
        reasons.append("immutable goal missing")
    elif not latest.goal_denominator_consistent:
        reasons.append("critic/goal denominator mismatch")
    recent, prior, recent_unpaired, prior_unpaired = _paired_objective_windows([*older, *previous, latest])
    recent_denominator = sum(day.watchlist_top_count for day in recent)
    if len(recent) < 3 or len(prior) < 3 or recent_denominator < 10:
        reasons.append(
            "недостаточная paired evidence: "
            f"days={len(prior)}+{len(recent)}, current_denominator={recent_denominator}, "
            f"valid_unpaired={len(prior_unpaired)}+{len(recent_unpaired)}"
        )
    report_days = [d.day for d in [*older, *previous, latest] if d.day and d.day != "unknown"]
    if len(report_days) >= 2:
        try:
            parsed_all = [date.fromisoformat(day) for day in report_days]
            anchor = max(parsed_all)
            parsed = [day for day in parsed_all if day >= anchor - timedelta(days=13)]
            span = (max(parsed) - min(parsed)).days + 1
            if span > len(set(parsed)) + 3:
                reasons.append(f"разреженные отчётные дни: reports={len(set(parsed))}/{span} calendar days")
        except Exception:
            pass
    if latest.coverage_status not in {"ok", "complete"} and not _coverage_is_safe_partial(latest):
        reasons.append(f"coverage={latest.coverage_status}")
    if reasons:
        return "medium" if len(reasons) == 1 else "low", "; ".join(reasons)
    return "high", "достаточный denominator и плотное rolling окно"


def _learning_components(
    status: dict[str, Any],
    feedback: dict[str, Any],
    latest_day: str,
    reports_dir: Path | None = None,
) -> dict[str, dict[str, str]]:
    training = status.get("training") or {}
    critic = status.get("top_gainer_critic") or {}
    sq = status.get("signal_quality_evaluator") or {}
    fb_policy = feedback.get("policy") or feedback
    ranker_state = _ranker_training_state(status, latest_day)
    last_train = str(ranker_state.get("last_finished_at") or "")
    critic_day = str(critic.get("last_target_day_local") or "")
    sq_day = str(sq.get("last_target_day_local") or "")
    if reports_dir is not None:
        if not critic_day and (reports_dir / f"top_gainer_critic_{latest_day}_final.json").exists():
            critic_day = latest_day
        if not sq_day and (reports_dir / f"signal_quality_{latest_day}_final.json").exists():
            sq_day = latest_day
    critic_piece = critic_day or "missing"
    sq_piece = sq_day or "missing"
    feedback_detail = str(feedback.get("reason") or fb_policy.get("reason") or "no active policy")
    feedback_detail = feedback_detail.replace(
        "top-mover miss pressure:",
        "signal-quality episode pressure:",
    )
    return {
        "measurement": {
            "label": "measurement",
            "status": "ok" if _day_not_older(critic_day, latest_day) and _day_not_older(sq_day, latest_day) else "stale/partial",
            "detail": f"critic={critic_piece}, signal_quality={sq_piece}",
        },
        "feedback": {
            "label": "feedback",
            "status": "active" if fb_policy.get("apply_cooldown_relaxation") else "watch-only",
            "detail": feedback_detail,
        },
        "ranker_training": {
            "label": "ML ranker training",
            "status": str(ranker_state.get("status") or "stale"),
            "detail": (
                f"last_finished={last_train or 'never'}, rows={training.get('last_rows_total')}; "
                f"{ranker_state.get('reason')}"
            ),
        },
    }


def _previous_decisions(feedback: dict[str, Any], status: dict[str, Any], latest_day: str) -> list[dict[str, str]]:
    out = []
    if (feedback.get("policy") or feedback).get("apply_cooldown_relaxation"):
        out.append({"name": "cooldown relaxation", "status": "оставлено cooldown=2", "impact": "первое forward-окно поддерживает решение; дальше не расслаблять без causal rollback warning"})
    out.append({"name": "top-gainer score gate 34", "status": "оставлен", "impact": "аудит score 32–33 завершён: доходность отрицательная, BUY/WATCH не расширять"})
    out.append({"name": "delayed +120m confirmation", "status": "отклонено", "impact": "правильно: top15 предсказывает, но вход после +120m убыточен"})
    ranker_state = _ranker_training_state(status, latest_day)
    if ranker_state["status"] in {"stale", "error"}:
        out.append({"name": "ML ranker retraining", "status": "не обновляется", "impact": "это не self-improvement; нужен repair"})
    elif ranker_state["status"] == "waiting_for_new_labels":
        out.append({
            "name": "ML ranker retraining",
            "status": "ожидает новые labels",
            "impact": "dataset watermark не изменился; retraining trigger не достигнут, текущий ranker не прошёл portfolio gate",
        })
    elif ranker_state["status"] == "accumulating_verified_cohort":
        out.append({
            "name": "ML ranker retraining",
            "status": "копит доказательную когорту",
            "impact": (
                f"verified={ranker_state['verified_rows']}; legacy/unknown="
                f"{ranker_state['legacy_unknown_rows']} не допускаются к обучению"
            ),
        })
    return out


def _data_confidence(
    latest: DayMetrics,
    reports_dir: Path,
    shadow_tail_selector: dict[str, Any],
    shadow_entry_admission: dict[str, Any],
    blocker_reward: dict[str, Any],
    portfolio_replacement: dict[str, Any],
) -> dict[str, Any]:
    critic_path = reports_dir / f"top_gainer_critic_{latest.day}_final.json"
    signal_path = reports_dir / f"signal_quality_{latest.day}_final.json"
    if not latest.critic_present:
        denominator_status = "unknown"
        denominator_detail = "final critic missing; watchlist_top_count нельзя трактовать как 0"
    elif not latest.goal_present or not latest.goal_denominator_consistent:
        denominator_status = "unknown"
        denominator_detail = "immutable goal missing or inconsistent with final critic"
    elif latest.watchlist_top_count <= 0:
        denominator_status = "empty"
        denominator_detail = "critic fresh enough, но watchlist top movers отсутствуют"
    else:
        denominator_status = "ok"
        denominator_detail = f"watchlist_top={latest.watchlist_top_count}"
    research_stale = [
        name
        for name, component in (
            ("tail_selector", shadow_tail_selector),
            ("entry_admission", shadow_entry_admission),
            ("blocker_reward", blocker_reward),
            ("portfolio_replacement", portfolio_replacement),
        )
        if (component or {}).get("stale")
    ]
    items = [
        {
            "label": "top-gainer critic",
            "status": "fresh" if latest.critic_present else "missing",
            "detail": str(critic_path.name if latest.critic_present else "нет final critic за день"),
        },
        {
            "label": "signal-quality",
            "status": str(latest.coverage_status or "unknown"),
            "detail": str(signal_path.name if latest.signal_quality_present else "нет signal-quality final за день"),
        },
        {
            "label": "top-mover denominator",
            "status": denominator_status,
            "detail": denominator_detail,
        },
        {
            "label": "research replays",
            "status": "stale" if research_stale else "fresh",
            "detail": ", ".join(research_stale) if research_stale else "optional research artifacts fresh enough",
        },
    ]
    return {
        "status": "decision_grade" if latest.critic_present and latest.goal_present and latest.goal_denominator_consistent and latest.signal_quality_present and denominator_status == "ok" and not research_stale else "diagnostic_only",
        "items": items,
        "research_stale_components": research_stale,
    }


def _alerts(
    latest: DayMetrics,
    status: dict[str, Any],
    feedback: dict[str, Any],
    focus_findings: list[dict[str, Any]],
    shadow_reentry: dict[str, Any],
    shadow_tail_selector: dict[str, Any] | None = None,
    shadow_entry_admission: dict[str, Any] | None = None,
    blocker_reward: dict[str, Any] | None = None,
    portfolio_replacement: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    out = []
    if not latest.critic_present:
        out.append({"severity": "serious", "text": "top-gainer critic final missing; watchlist_top denominator unknown"})
    elif not latest.goal_present:
        out.append({"severity": "serious", "text": "immutable top-gainer goal missing; objective denominator unknown"})
    elif not latest.goal_denominator_consistent:
        out.append({"severity": "serious", "text": "final critic and immutable goal disagree; objective denominator unknown"})
    if latest.coverage_status not in {"ok", "complete"}:
        if _coverage_is_safe_partial(latest):
            counts = latest.missing_symbol_status_counts or {}
            out.append({
                "severity": "warn",
                "text": (
                    f"coverage={latest.coverage_status}, но triage={latest.coverage_assessment}; "
                    f"missing={latest.missing_series_count}, statuses={counts}"
                ),
            })
        else:
            out.append({"severity": "serious", "text": f"coverage={latest.coverage_status}: {', '.join(latest.coverage_reasons[:2])}"})
    if latest.watchlist_top_count > 0 and latest.early_pct < 15.0:
        out.append({"severity": "serious", "text": f"early capture only {latest.early_pct:.1f}% vs 25%+ target"})
    if latest.miss_rate is not None and latest.miss_rate > 0.80:
        out.append({"severity": "serious", "text": f"broad signal-quality trend miss-rate {latest.miss_rate * 100:.1f}%"})
    if latest.blocked_winner_count >= 5:
        out.append({"severity": "warn", "text": f"blocked winners={latest.blocked_winner_count}: {', '.join(latest.blocked_symbols[:6])}"})
    ranker_state = _ranker_training_state(status, latest.day)
    if ranker_state["status"] in {"stale", "error"}:
        out.append({
            "severity": "serious",
            "text": f"ML ranker training {ranker_state['status']}: {ranker_state['reason']}",
        })
    elif ranker_state["status"] == "accumulating_verified_cohort":
        out.append({
            "severity": "warn",
            "text": f"ML ranker evidence is not decision-grade yet: {ranker_state['reason']}",
        })
    blocked_focus = [x["symbol"] for x in focus_findings if x.get("status") in {"blocked_rule", "missed", "not_bought"}]
    if blocked_focus:
        out.append({"severity": "warn", "text": "focus top movers blocked/missed: " + ", ".join(blocked_focus[:8])})
    reentry_summary = shadow_reentry.get("summary") or {}
    _, reentry_labeled, reentry_avg, _ = _reentry_outcome_cohort(reentry_summary)
    if reentry_labeled >= 5 and reentry_avg is not None and reentry_avg < 0:
        out.append({"severity": "warn", "text": f"shadow re-entry noisy: labeled={reentry_labeled}, avg_ret5={reentry_avg:+.2f}%"})
    tail = shadow_tail_selector or {}
    if tail.get("status") == "error":
        out.append({"severity": "warn", "text": f"shadow tail selector report failed: {tail.get('detail', 'unknown error')}"})
    entry = shadow_entry_admission or {}
    if entry.get("status") == "error":
        out.append({"severity": "warn", "text": f"shadow entry admission report failed: {entry.get('detail', 'unknown error')}"})
    blocker = blocker_reward or {}
    if blocker.get("status") == "error":
        out.append({"severity": "warn", "text": f"blocker reward report failed: {blocker.get('detail', 'unknown error')}"})
    replacement = portfolio_replacement or {}
    if replacement.get("status") == "error":
        out.append({"severity": "warn", "text": f"portfolio replacement report failed: {replacement.get('detail', 'unknown error')}"})
    return out


def _next_actions(
    latest: DayMetrics,
    status: dict[str, Any],
    feedback: dict[str, Any],
    focus_findings: list[dict[str, Any]],
    shadow_reentry: dict[str, Any],
    shadow_tail_selector: dict[str, Any] | None = None,
    shadow_entry_admission: dict[str, Any] | None = None,
    blocker_reward: dict[str, Any] | None = None,
    portfolio_replacement: dict[str, Any] | None = None,
) -> list[str]:
    actions = []
    ranker_state = _ranker_training_state(status, latest.day)
    if not latest.critic_present:
        actions.append("▶️ Починить/перезапустить final top-gainer critic: без него watchlist_top=0 недостоверен.")
    elif not latest.goal_present or not latest.goal_denominator_consistent:
        actions.append("▶️ Восстановить immutable 22h goal и согласовать его с final critic; до этого objective verdict запрещён.")
    if ranker_state["status"] in {"stale", "error"}:
        actions.append("▶️ Проверить ML/ranker worker: dataset продвинулся после последнего обучения либо training завершился ошибкой.")
    elif ranker_state["status"] == "waiting_for_new_labels":
        actions.append(
            "⏳ ML ranker: ждать новых ranker-eligible labels; текущую модель не продвигать, "
            "она не прошла portfolio allocation gate."
        )
    elif ranker_state["status"] == "accumulating_verified_cohort":
        actions.append(
            "⏳ ML ranker: накапливать provenance-verified cohort; legacy/unknown строки "
            "не обучать и текущую модель не продвигать."
        )
    if latest.blocked_winner_count:
        actions.append("▶️ Запустить blocked-winner audit по top_gainer_score_gate / agent_mode_disabled / cooldown, без production relax.")
    if latest.top_median_exit_efficiency is not None and latest.top_median_exit_efficiency < 0:
        actions.append("▶️ Продолжить exit-quality auditor: входы монетизируются плохо, менять SELL только через replay.")
    if (
        latest.early_pct >= 25.0
        and latest.top_median_exit_efficiency is not None
        and latest.top_median_giveback_pct is not None
        and (latest.top_median_exit_efficiency < 0.25 or latest.top_median_giveback_pct >= 3.0)
    ):
        actions.append("▶️ Запустить exit monetization replay по вчерашним watchlist top movers: high-MFE/giveback, re-entry и partial-exit гипотезы без production SELL changes.")
    reentry_summary = shadow_reentry.get("summary") or {}
    reentry_cohort, reentry_labeled, reentry_avg, reentry_positive = _reentry_outcome_cohort(reentry_summary)
    if reentry_labeled < 10:
        cohort_piece = " registered-watch" if reentry_cohort == "registered_watch" else ""
        actions.append(f"⏳ Shadow re-entry: продолжать сбор{cohort_piece} labels; production re-entry не включать.")
    elif reentry_cohort == "registered_watch":
        actions.append(
            "⏸️ Shadow re-entry: registered-watch cohort измерим, но final confirmation не создаёт alerts; "
            "production re-entry не включать без отдельного replay-гейта."
        )
    elif reentry_avg is not None and reentry_positive is not None and reentry_avg > 0.25 and reentry_positive >= 0.55:
        actions.append("▶️ Shadow re-entry выглядит promising: подготовить replay-gated production spec, но не включать напрямую.")
    elif reentry_avg is not None and reentry_avg < 0:
        actions.append("⏸️ Shadow re-entry шумит: разобрать false re-entry before any production policy.")
    tail = shadow_tail_selector or {}
    if tail.get("status") == "passed_shadow_gate":
        actions.append("⏳ Shadow tail selector прошёл replay-gate: собирать daily labels, production SELL не менять.")
    elif tail.get("status") == "failed_gate":
        actions.append("▶️ Shadow tail selector пока не проходит gate: продолжить observable feature search для exit monetization.")
    elif tail.get("status") == "stale":
        actions.append("▶️ Пересобрать shadow tail selector с current-policy provenance; stale evidence не использовать для решений.")
    elif tail.get("status") in {"missing", "error"}:
        actions.append("▶️ Починить shadow tail selector report: exit-learning контур неполный.")
    entry = shadow_entry_admission or {}
    if entry.get("status") == "passed_shadow_gate":
        actions.append("▶️ Entry admission shadow reward положительный: готовить candle-level behavior replay, BUY не менять.")
    elif entry.get("status") == "no_positive_reward":
        actions.append("⏸️ Entry admission: текущие rescue-гипотезы не дают positive reward; BUY-гейты не расширять.")
    elif entry.get("status") == "stale":
        actions.append("▶️ Пересобрать entry admission на текущей policy; stale evidence не расширяет BUY-гейты.")
    elif entry.get("status") in {"missing", "error"}:
        actions.append("▶️ Починить entry admission shadow reward report: admission-learning контур неполный.")
    blocker = blocker_reward or {}
    if blocker.get("status") == "passed_harm_gate":
        top = blocker.get("top") or {}
        net_harm = _maybe_float(top.get("net_harm_pct"))
        if net_harm is not None and net_harm < 5.0:
            actions.append(
                "▶️ Blocker reward нашёл слабый blocker-кандидат: только targeted replay; "
                "гейты не расслаблять напрямую."
            )
        else:
            actions.append(
                "▶️ Blocker reward нашёл сильный blocker-кандидат: готовить targeted behavior replay; "
                "гейты не расслаблять напрямую."
            )
    elif blocker.get("status") == "monitor":
        actions.append("⏸️ Blocker reward: явного вредного blocker-а нет; не расслаблять blockers без targeted replay.")
    elif blocker.get("status") == "stale":
        actions.append("▶️ Пересобрать blocker reward на текущей policy; stale evidence не расслабляет blockers.")
    elif blocker.get("status") in {"missing", "error"}:
        actions.append("▶️ Починить blocker reward report: blocker-learning контур неполный.")
    replacement = portfolio_replacement or {}
    if replacement.get("status") == "policy_candidate":
        actions.append("▶️ Portfolio replacement: есть policy-кандидат; готовить behavior replay, live rotation не менять.")
    elif replacement.get("status") == "passed_shadow_gate":
        actions.append("▶️ Portfolio replacement shadow reward положительный: готовить counterfactual replay, live rotation не менять.")
    elif replacement.get("status") == "hurting":
        actions.append("⚠️ Portfolio replacement выглядит вредным: разобрать rotation outcomes перед любыми новыми заменами.")
    elif replacement.get("status") == "collecting":
        actions.append("⏳ Portfolio replacement: мало закрытых replacement outcomes; продолжить сбор без изменения live rotation.")
    elif replacement.get("status") == "stale":
        actions.append("▶️ Пересобрать portfolio replacement на текущей policy; stale evidence не меняет live rotation.")
    elif replacement.get("status") in {"missing", "error"}:
        actions.append("▶️ Починить portfolio replacement report: rotation-learning контур неполный.")
    if not actions:
        actions.append("⏸️ Пока одобрять нечего — ждём следующего final report и replay evidence.")
    return actions


def _build_shadow_tail_selector_summary(reports_dir: Path) -> dict[str, Any]:
    cached, stale = _load_cached_json_with_staleness(
        reports_dir / "observable_tail_selector_replay_latest.json",
        expected_builder="observable_tail_selector_replay_v1",
        expected_research_config=TAIL_SELECTOR_RESEARCH_CONFIG,
    )
    if cached:
        return _with_cache_staleness(_shadow_tail_selector_summary_from_report(cached), stale)
    try:
        report = replay_observable_tail_selector.build_replay(
            reports_dir=reports_dir,
            cache_dir=reports_dir.parent / "signal_quality_cache",
            output=reports_dir / "observable_tail_selector_replay_latest.json",
            text_output=reports_dir / "observable_tail_selector_replay_latest.txt",
            save=True,
        )
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
    return _shadow_tail_selector_summary_from_report(report)


def _shadow_tail_selector_summary_from_report(report: dict[str, Any]) -> dict[str, Any]:
    ranked = report.get("ranked_selectors") or []
    if not ranked:
        return {"status": "missing", "detail": "нет selector candidates"}
    top = ranked[0]
    test = top.get("test") or {}
    decision = str(report.get("decision") or "")
    passed = decision.startswith("advance_")
    avg = _maybe_float(test.get("avg_delta_pct"))
    med = _maybe_float(test.get("median_delta_pct"))
    worse = _maybe_float(test.get("worse_rate_pct"))
    allow = _maybe_float(test.get("allowed_rate_pct"))
    fp_allow = _maybe_float(test.get("false_positive_allowed_rate_pct"))
    def pct(value: float | None, digits: int = 2) -> str:
        return "н/д" if value is None else f"{value:.{digits}f}"
    detail = (
        f"top={top.get('name')}, test_avg={pct(avg)}%, med={pct(med)}%, "
        f"worse={pct(worse, 1)}%, allow={pct(allow, 1)}%, fp_allow={pct(fp_allow, 1)}%"
    )
    return {
        "status": "passed_shadow_gate" if passed else "failed_gate",
        "detail": detail,
        "decision": decision,
        "top_selector": top.get("name"),
        "test": test,
        "files": report.get("files") or {},
        "artifact_freshness": report.get("_artifact_freshness") or {},
    }


def _build_shadow_entry_admission_summary(reports_dir: Path) -> dict[str, Any]:
    workspace_dir = reports_dir.parent.parent
    cached, stale = _load_cached_json_with_staleness(
        reports_dir / "entry_admission_shadow_reward_latest.json",
        expected_builder="entry_admission_shadow_reward_v1",
        expected_research_config=ENTRY_ADMISSION_RESEARCH_CONFIG,
    )
    if cached:
        return _with_cache_staleness(_shadow_entry_admission_summary_from_report(cached), stale)
    try:
        report = report_entry_admission_shadow_reward.build_report(
            reports_dir=reports_dir,
            files_dir=workspace_dir / "files",
            output_json=reports_dir / "entry_admission_shadow_reward_latest.json",
            output_txt=reports_dir / "entry_admission_shadow_reward_latest.txt",
            save=True,
        )
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
    return _shadow_entry_admission_summary_from_report(report)


def _shadow_entry_admission_summary_from_report(report: dict[str, Any]) -> dict[str, Any]:
    best = report.get("best_variant") or {}
    if not best:
        return {"status": "missing", "detail": "нет admission candidates"}
    decision = str(report.get("decision") or "")
    net = _maybe_float(best.get("net_reward_pct"))
    precision = _maybe_float(best.get("top_precision"))
    candidates = int(best.get("candidate_count") or 0)
    top = int(best.get("top_candidates") or 0)
    false = int(best.get("false_candidates") or 0)
    status = "passed_shadow_gate" if decision.startswith("advance_") else "no_positive_reward"
    detail = (
        f"best={best.get('reason_set')}, net={_fmt(net, 2)}%, "
        f"precision={_fmt((precision or 0.0) * 100, 1)}%, candidates={candidates}, top={top}, false={false}"
    )
    return {
        "status": status,
        "detail": detail,
        "decision": decision,
        "best_variant": best,
        "files": report.get("files") or {},
        "artifact_freshness": report.get("_artifact_freshness") or {},
    }


def _build_blocker_reward_summary(reports_dir: Path) -> dict[str, Any]:
    workspace_dir = reports_dir.parent.parent
    cached, stale = _load_cached_json_with_staleness(
        reports_dir / "blocked_winner_causal_reward_latest.json",
        expected_builder="blocked_winner_causal_reward_v1",
        expected_research_config=BLOCKER_REWARD_RESEARCH_CONFIG,
    )
    if cached:
        return _with_cache_staleness(_blocker_reward_summary_from_report(cached), stale)
    try:
        report = report_blocked_winner_causal_reward.build_report(
            reports_dir=reports_dir,
            files_dir=workspace_dir / "files",
            output_json=reports_dir / "blocked_winner_causal_reward_latest.json",
            output_txt=reports_dir / "blocked_winner_causal_reward_latest.txt",
            save=True,
        )
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
    return _blocker_reward_summary_from_report(report)


def _blocker_reward_summary_from_report(report: dict[str, Any]) -> dict[str, Any]:
    table = report.get("reason_table") or []
    if not table:
        return {"status": "missing", "detail": "нет blocker rows"}
    top = table[0]
    decision = str(report.get("decision") or "")
    status = "passed_harm_gate" if decision.startswith("advance_") else "monitor"
    detail = (
        f"top={top.get('reason_code')}, net_harm={_fmt(top.get('net_harm_pct'), 2)}%, "
        f"harm={_fmt(top.get('harm_pct'), 2)}%, protect={_fmt(top.get('protection_credit_pct'), 2)}%, "
        f"decision={top.get('decision')}"
    )
    net_harm = _maybe_float(top.get("net_harm_pct"))
    evidence_strength = "weak" if net_harm is not None and net_harm < 5.0 else "strong"
    return {
        "status": status,
        "detail": detail,
        "evidence_strength": evidence_strength,
        "decision": decision,
        "top_reason": top.get("reason_code"),
        "top": top,
        "files": report.get("files") or {},
        "artifact_freshness": report.get("_artifact_freshness") or {},
    }


def _build_portfolio_replacement_summary(reports_dir: Path) -> dict[str, Any]:
    workspace_dir = reports_dir.parent.parent
    cached, stale = _load_cached_json_with_staleness(
        reports_dir / "portfolio_replacement_shadow_reward_latest.json",
        expected_builder="portfolio_replacement_shadow_reward_v1",
        expected_research_config=PORTFOLIO_REPLACEMENT_RESEARCH_CONFIG,
    )
    if cached:
        return _with_cache_staleness(_portfolio_replacement_summary_from_report(cached), stale)
    try:
        report = report_portfolio_replacement_shadow_reward.build_report(
            files_dir=workspace_dir / "files",
            reports_dir=reports_dir,
            output_json=reports_dir / "portfolio_replacement_shadow_reward_latest.json",
            output_txt=reports_dir / "portfolio_replacement_shadow_reward_latest.txt",
            save=True,
        )
    except Exception as exc:
        return {"status": "error", "detail": str(exc)}
    return _portfolio_replacement_summary_from_report(report)


def _portfolio_replacement_summary_from_report(report: dict[str, Any]) -> dict[str, Any]:
    summary = report.get("summary") or {}
    policies = report.get("policy_simulations") or []
    decision = str(report.get("decision") or "")
    replacements = int(summary.get("replacement_count") or 0)
    closed = int(summary.get("closed_incoming_count") or 0)
    if replacements <= 0:
        return {"status": "missing", "detail": "нет replacement events", "decision": decision}
    advanced_policy = next(
        (
            row for row in policies
            if row.get("kind") == "causal" and str(row.get("decision") or "").startswith("advance_")
        ),
        None,
    )
    if advanced_policy:
        status = "policy_candidate"
    elif decision.startswith("advance_"):
        status = "passed_shadow_gate"
    elif "hurting" in decision:
        status = "hurting"
    elif "collect_more" in decision:
        status = "collecting"
    else:
        status = "monitor"
    detail = (
        f"closed={closed}/{replacements}, avg_delta={_fmt(summary.get('avg_replacement_delta_pct'), 2)}%, "
        f"med_delta={_fmt(summary.get('median_replacement_delta_pct'), 2)}%, "
        f"positive={_fmt(summary.get('positive_delta_rate_pct'), 1)}%"
    )
    if advanced_policy:
        detail += (
            f"; candidate={advanced_policy.get('policy')}, "
            f"saved={_fmt(advanced_policy.get('net_saved_delta_pct'), 2)}%, "
            f"regret={_fmt(advanced_policy.get('regret_rate_pct'), 1)}%"
        )
    return {
        "status": status,
        "detail": detail,
        "decision": decision,
        "summary": summary,
        "advanced_policy": advanced_policy or {},
        "files": report.get("files") or {},
        "artifact_freshness": report.get("_artifact_freshness") or {},
    }


def _reentry_outcome_cohort(summary: dict[str, Any]) -> tuple[str, int, float | None, float | None]:
    labeled = int(summary.get("labeled_ret5") or 0)
    if labeled > 0:
        return (
            "alert",
            labeled,
            _maybe_float(summary.get("avg_ret5")),
            _maybe_float(summary.get("ret5_positive_rate")),
        )
    registered_labeled = int(summary.get("registered_labeled_ret5") or 0)
    if registered_labeled > 0:
        return (
            "registered_watch",
            registered_labeled,
            _maybe_float(summary.get("registered_avg_ret5")),
            _maybe_float(summary.get("registered_ret5_positive_rate")),
        )
    return "none", 0, None, None


def _shadow_reentry_summary(scorecard: dict[str, Any]) -> dict[str, str]:
    if not scorecard:
        return {"status": "missing", "detail": "scorecard ещё не создан"}
    summary = scorecard.get("summary") or {}
    alerts = int(summary.get("alerts_total") or 0)
    labeled = int(summary.get("labeled_ret5") or 0)
    pending = int(summary.get("pending") or 0)
    cohort, outcome_labeled, avg_ret5, pos_rate = _reentry_outcome_cohort(summary)
    status = str(scorecard.get("status") or "unknown")
    if alerts == 0 and cohort == "registered_watch":
        registered = int(summary.get("watch_registered") or outcome_labeled)
        pos_piece = "н/д" if pos_rate is None else f"{pos_rate * 100:.1f}%"
        ret_piece = "н/д" if avg_ret5 is None else f"{avg_ret5:+.2f}%"
        detail = (
            f"alerts=0; registered={registered}, labeled={outcome_labeled}, "
            f"avg_ret5={ret_piece}, positive={pos_piece}; final confirmation conversions=0"
        )
    elif alerts == 0:
        detail = "alerts=0; данных для оценки re-entry пока нет"
    elif labeled == 0:
        detail = f"alerts={alerts}, pending={pending}; ждём mature T+5/T+10 labels"
    else:
        pos_piece = "н/д" if pos_rate is None else f"{pos_rate * 100:.1f}%"
        ret_piece = "н/д" if avg_ret5 is None else f"{avg_ret5:+.2f}%"
        detail = f"alerts={alerts}, labeled={labeled}, avg_ret5={ret_piece}, positive={pos_piece}"
    return {"status": status, "detail": detail}


def _coverage_is_safe_partial(day: DayMetrics) -> bool:
    return (
        day.coverage_status == "partial"
        and day.coverage_assessment == "partial_safe_inactive_symbols_only"
    )


def _day_not_older(value: Any, reference: str) -> bool:
    text = str(value or "")
    return bool(text) and text[:10] >= str(reference)


def _focus_findings(reports_dir: Path, latest_day: str, focus: list[str]) -> list[dict[str, Any]]:
    if not focus or latest_day == "unknown":
        return []
    path = reports_dir / f"top_gainer_critic_{latest_day}_final.json"
    data = _load_json(path)
    rows = []
    for section in ("watchlist_top_gainers", "exchange_top_gainers"):
        for row in data.get(section) or []:
            if str(row.get("symbol")) in focus:
                rows.append({
                    "symbol": row.get("symbol"),
                    "section": section,
                    "status": row.get("status"),
                    "reason": row.get("reason") or row.get("missed_reason_code"),
                    "entries_count": row.get("entries_count"),
                    "blocked_count": row.get("blocked_count"),
                    "capture_ratio_at_entry": row.get("capture_ratio_at_entry"),
                })
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return {}


def _load_fresh_cached_json(path: Path, max_age_hours: float = 36.0) -> dict[str, Any]:
    try:
        if not path.exists():
            return {}
        age_seconds = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
        if age_seconds > max_age_hours * 3600:
            return {}
        return _load_json(path)
    except Exception:
        return {}


def _load_cached_json_with_staleness(
    path: Path,
    max_age_hours: float = 36.0,
    *,
    expected_builder: str = "",
    expected_research_config: Any = None,
) -> tuple[dict[str, Any], bool]:
    """Load cached research artifact without blocking the daily report on recompute.

    The morning learning report must be a fast aggregation layer. If an expensive
    research artifact is stale, keep the report moving and mark that component
    stale instead of recomputing heavy replay inline.
    """
    try:
        if not path.exists():
            return {}, False
        data = _load_json(path)
        if expected_builder:
            freshness = artifact_provenance.artifact_freshness(
                data,
                expected_builder=expected_builder,
                expected_research_config=expected_research_config,
                max_age_hours=max_age_hours,
            )
            data["_artifact_freshness"] = freshness
            return data, freshness.get("status") != "fresh"
        age_seconds = datetime.now(timezone.utc).timestamp() - path.stat().st_mtime
        return data, age_seconds > max_age_hours * 3600
    except Exception:
        return {}, False


def _with_cache_staleness(summary: dict[str, Any], stale: bool) -> dict[str, Any]:
    if not stale:
        return summary
    out = dict(summary)
    out["cached_status"] = out.get("status")
    out["status"] = "stale"
    out["stale"] = True
    freshness = out.get("artifact_freshness") or {}
    reasons = list(freshness.get("reasons") or [])
    out["stale_reasons"] = reasons
    detail = str(out.get("detail") or "")
    reason_piece = f" ({', '.join(reasons)})" if reasons else ""
    out["detail"] = f"stale cache{reason_piece}; {detail}" if detail else f"stale cache{reason_piece}"
    return out


def _day_from_signal_quality_path(path: Path, data: dict[str, Any]) -> str:
    name = path.name
    parts = name.split("_")
    for part in parts:
        if len(part) == 10 and part[4] == "-":
            return part
    window = data.get("window") or {}
    end = str(window.get("end") or "")[:10]
    return end


def _goal_matches_critic(goal: dict[str, Any], critic: dict[str, Any]) -> bool:
    goal_summary = goal.get("summary") or {}
    goal_day = str(goal.get("target_day_local") or "")
    critic_day = str(critic.get("target_day_local") or "")
    if not goal_day or goal_day != critic_day:
        return False
    if "watchlist_top_count" not in goal_summary:
        return False
    try:
        return int(goal_summary["watchlist_top_count"]) >= 0
    except (TypeError, ValueError):
        return False


def _row_values(rows: Iterable[dict[str, Any]], *keys: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = None
        for key in keys:
            value = _maybe_float(row.get(key))
            if value is not None:
                break
        if value is not None:
            values.append(value)
    return values


def _row_median(rows: Iterable[dict[str, Any]], *keys: str) -> float | None:
    values = _row_values(rows, *keys)
    return round(float(median(values)), 6) if values else None


def _row_value_count(rows: Iterable[dict[str, Any]], *keys: str) -> int:
    return len(_row_values(rows, *keys))


def _metric_median(summary: dict[str, Any], key: str) -> float | None:
    value = summary.get(key)
    if isinstance(value, dict) and value.get("median") is not None:
        return _maybe_float(value.get("median"))
    return None


def _maybe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        value = float(value)
        return value if value == value else None
    except Exception:
        return None


def _avg(values: list[float]) -> float:
    vals = [float(v) for v in values if v is not None]
    return round(mean(vals), 6) if vals else 0.0


def _fmt(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "н/д"


def _fmt_signed(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):+.{digits}f}"
    except Exception:
        return "н/д"


def _fmt_interval(low: Any, high: Any, digits: int = 1) -> str:
    if _maybe_float(low) is None or _maybe_float(high) is None:
        return "[н/д]"
    return f"[{_fmt_signed(low, digits)}, {_fmt_signed(high, digits)}]"


def _ratio_counts(numerator: Any, denominator: Any) -> str:
    try:
        denominator_int = int(denominator)
        if denominator_int <= 0:
            return "н/д"
        return f"{int(numerator)}/{denominator_int}"
    except Exception:
        return "н/д"


def _serious_suffix(alerts: list[dict[str, str]]) -> str:
    serious = sum(1 for a in alerts if a.get("severity") == "serious")
    return f" ({serious} серьёзн.)" if serious else ""


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--status-file", type=Path, default=STATUS_FILE)
    parser.add_argument("--feedback-file", type=Path, default=FEEDBACK_FILE)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-txt", type=Path, default=DEFAULT_OUTPUT_TXT)
    parser.add_argument("--focus-symbols", default="")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    focus = [s.strip() for s in args.focus_symbols.replace("/", "").split(",") if s.strip()]
    report = build_report(args.reports_dir, args.status_file, args.feedback_file, focus, args.output_json, args.output_txt)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.as_json else render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
