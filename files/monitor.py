# -*- coding: utf-8 -*-
from __future__ import annotations

"""
Live monitoring module.

Runs a background async loop that polls Binance every POLL_SEC seconds.
For each "hot" coin from morning analysis:
  - If no position: checks entry conditions on last closed bar
  - If in position: checks exit conditions + validates forward predictions
  
Sends Telegram messages via callback for all meaningful events.
"""

import asyncio
import json
import logging
import os
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import aiohttp
import numpy as np

import config
from indicators import compute_features
from strategy import (
    CoinReport, fetch_klines, analyze_coin,
    check_entry_conditions, check_exit_conditions,
    check_retest_conditions, check_breakout_conditions,
    check_impulse_conditions, check_alignment_conditions,
    check_trend_surge_conditions,
    get_effective_entry_mode,
    get_entry_mode,
)
import botlog
import critic_dataset
import ml_dataset
import signal_quality_feedback
import regime_start
from runtime_executors import run_cpu, run_evidence_io
from unified_portfolio import external_agent_symbol_count

log = logging.getLogger(__name__)


def _local_tz():
    try:
        return ZoneInfo("Europe/Budapest")
    except ZoneInfoNotFoundError:
        return timezone.utc


LOCAL_TZ = _local_tz()
_ML_MODEL_FILE = Path(__file__).resolve().parent / "ml_signal_model.json"
_ML_MODEL_CACHE: Optional[dict] = None
_RANKER_MODEL_FILE = Path(__file__).resolve().parent / str(
    getattr(config, "ML_CANDIDATE_RANKER_MODEL_FILE", "ml_candidate_ranker.json")
)
_RANKER_MODEL_CACHE: Optional[dict] = None
_BOT_EVENTS_FILE = Path(__file__).resolve().parent / "bot_events.jsonl"


def _aux_notifications_enabled() -> bool:
    return bool(getattr(config, "SEND_AUX_NOTIFICATIONS", False))


def _load_ml_model_payload() -> dict:
    global _ML_MODEL_CACHE
    if _ML_MODEL_CACHE is not None:
        return _ML_MODEL_CACHE
    try:
        payload = json.loads(_ML_MODEL_FILE.read_text(encoding="utf-8"))
        _ML_MODEL_CACHE = payload if isinstance(payload, dict) else {}
    except Exception:
        _ML_MODEL_CACHE = {}
    return _ML_MODEL_CACHE


def _load_ml_segment_payloads() -> dict:
    raw = _load_ml_model_payload()
    return raw.get("segment_model_payloads", {}) if isinstance(raw, dict) else {}


def _load_ml_general_payload() -> Optional[dict]:
    raw = _load_ml_model_payload()
    if not isinstance(raw, dict):
        return None
    if "feature_names" not in raw or "model" not in raw:
        return None
    return raw


def _select_ml_payload(signal_type: str, is_bull_day: bool) -> Optional[dict]:
    if getattr(config, "ML_GENERAL_USE_SEGMENT_WHEN_AVAILABLE", True):
        segment_key = f"{signal_type}|{'bull' if is_bull_day else 'nonbull'}"
        segment_payload = _load_ml_segment_payloads().get(segment_key)
        if isinstance(segment_payload, dict) and "feature_names" in segment_payload and "model" in segment_payload:
            return segment_payload
    return _load_ml_general_payload()


def _ml_general_score(
    sym: str,
    tf: str,
    signal_type: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    *,
    is_bull_day: bool,
) -> Optional[float]:
    if not getattr(config, "ML_ENABLE_GENERAL_RANKING", False):
        return None
    payload = _select_ml_payload(signal_type, is_bull_day)
    if not payload:
        return None
    try:
        from ml_signal_model import build_runtime_record, predict_proba_from_payload

        rec = build_runtime_record(
            sym=sym,
            tf=tf,
            signal_type=signal_type,
            is_bull_day=is_bull_day,
            bar_ts=int(data["t"][i]),
            feat=feat,
            data=data,
            i=i,
            btc_vs_ema50=float(getattr(config, "_btc_vs_ema50", 0.0)),
        )
        return float(predict_proba_from_payload(payload, rec))
    except Exception:
        return None


def _ml_trend_nonbull_score(sym: str, tf: str, feat: dict, data: np.ndarray, i: int) -> Optional[float]:
    if not getattr(config, "ML_ENABLE_TREND_NONBULL_FILTER", False):
        return None
    if getattr(config, "_bull_day_active", False):
        return None
    if tf != "15m":
        return None

    segment_key = str(getattr(config, "ML_TREND_NONBULL_SEGMENT_KEY", "trend|nonbull"))
    payload = _load_ml_segment_payloads().get(segment_key)
    if isinstance(payload, dict) and "feature_names" in payload and "model" in payload:
        try:
            from ml_signal_model import build_runtime_record, predict_proba_from_payload

            rec = build_runtime_record(
                sym=sym,
                tf=tf,
                signal_type="trend",
                is_bull_day=False,
                bar_ts=int(data["t"][i]),
                feat=feat,
                data=data,
                i=i,
                btc_vs_ema50=float(getattr(config, "_btc_vs_ema50", 0.0)),
            )
            return float(predict_proba_from_payload(payload, rec))
        except Exception:
            return None
    return _ml_general_score(sym, tf, "trend", feat, data, i, is_bull_day=False)


def _load_ranker_payload() -> Optional[dict]:
    global _RANKER_MODEL_CACHE
    if _RANKER_MODEL_CACHE is not None:
        return _RANKER_MODEL_CACHE
    try:
        payload = json.loads(_RANKER_MODEL_FILE.read_text(encoding="utf-8"))
        if (
            isinstance(payload, dict)
            and bool(getattr(config, "POLICY_PROVENANCE_REQUIRED_FOR_RANKER", True))
            and not bool(payload.get("runtime_eligible"))
        ):
            log.warning("Candidate ranker ignored: payload lacks decision-grade provenance")
            payload = {}
        _RANKER_MODEL_CACHE = payload if isinstance(payload, dict) else {}
    except Exception:
        _RANKER_MODEL_CACHE = {}
    return _RANKER_MODEL_CACHE or None


def _ranker_shadow_enabled() -> bool:
    return bool(getattr(config, "ML_CANDIDATE_RANKER_SHADOW_ENABLED", False))


def _ranker_shadow_threshold() -> float:
    payload = _load_ranker_payload()
    if payload:
        try:
            return float(payload.get("threshold", getattr(config, "ML_CANDIDATE_RANKER_NEUTRAL_PROBA", 0.50)))
        except Exception:
            pass
    return float(getattr(config, "ML_CANDIDATE_RANKER_NEUTRAL_PROBA", 0.50))


def _maybe_log_ranker_shadow(
    *,
    sym: str,
    tf: str,
    mode: str,
    price: float,
    candidate_score: float,
    score_floor: float,
    ranker_proba: Optional[float],
    ranker_info: Optional[Dict[str, float]] = None,
    bot_action: str,
    reason: str = "",
) -> None:
    if ranker_proba is None or not _ranker_shadow_enabled():
        return
    threshold = _ranker_shadow_threshold()
    ranker_take = ranker_proba >= threshold
    disagreement = (bot_action == "take" and not ranker_take) or (bot_action != "take" and ranker_take)
    if not disagreement and not bool(getattr(config, "ML_CANDIDATE_RANKER_SHADOW_LOG_ALL", False)):
        return
    try:
        botlog.log_ranker_shadow(
            sym=sym,
            tf=tf,
            mode=mode,
            price=price,
            candidate_score=candidate_score,
            score_floor=score_floor,
            ranker_proba=ranker_proba,
            ranker_threshold=threshold,
            bot_action=bot_action,
            reason=reason,
            ranker_final_score=None if not ranker_info else ranker_info.get("final_score"),
            ranker_ev=None if not ranker_info else ranker_info.get("ev_raw"),
            ranker_expected_return=None if not ranker_info else ranker_info.get("expected_return"),
            ranker_expected_drawdown=None if not ranker_info else ranker_info.get("expected_drawdown"),
        )
    except Exception:
        return


def _ml_candidate_ranker_components(
    *,
    sym: str,
    tf: str,
    signal_type: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    is_bull_day: bool,
    candidate_score: float,
    base_score: float,
    score_floor: float,
    forecast_return_pct: float,
    today_change_pct: float,
    ml_proba: Optional[float],
    mtf_soft_penalty: float,
    fresh_priority: bool,
    catchup: bool,
    continuation_profile: bool,
    near_miss: bool = False,
    signal_flags: Optional[Dict[str, bool]] = None,
) -> Optional[Dict[str, float]]:
    if not getattr(config, "ML_CANDIDATE_RANKER_RUNTIME_ENABLED", False) and not _ranker_shadow_enabled():
        return None
    payload = _load_ranker_payload()
    if not payload:
        return None
    try:
        from ml_candidate_ranker import build_runtime_candidate_record, predict_components_from_candidate_payload

        rec = build_runtime_candidate_record(
            sym=sym,
            tf=tf,
            signal_type=signal_type,
            is_bull_day=is_bull_day,
            bar_ts=int(data["t"][i]),
            feat=feat,
            data=data,
            i=i,
            candidate_score=candidate_score,
            base_score=base_score,
            score_floor=score_floor,
            forecast_return_pct=forecast_return_pct,
            today_change_pct=today_change_pct,
            ml_proba=ml_proba,
            mtf_soft_penalty=mtf_soft_penalty,
            fresh_priority=fresh_priority,
            catchup=catchup,
            continuation_profile=continuation_profile,
            near_miss=near_miss,
            signal_flags=signal_flags,
            btc_vs_ema50=float(getattr(config, "_btc_vs_ema50", 0.0)),
        )
        comps = predict_components_from_candidate_payload(payload, rec)
        comps["payload_version"] = float(int(payload.get("payload_version", 1) or 1))
        # Certified overlay changes only the score delta, not EV/replacement
        # components or legacy model files. Revalidate authorization each decision.
        if bool(getattr(config, "VALIDATED_RANKER_ROLLOUT_ENABLED", False)):
            from validated_ranker_rollout import ROOT, select, bounded_bonus
            try:
                champion_raw = _RANKER_MODEL_FILE.read_bytes()
                selected = (select(ROOT, champion_raw, sym,
                            os.environ.get("RANKER_EVALUATOR_KEY", "").encode(), enabled=True)
                            if json.loads(champion_raw) == payload else None)
                if selected:
                    challenger, ticket = selected
                    alternate = predict_components_from_candidate_payload(challenger, rec)
                    alternate["payload_version"] = float(int(challenger.get("payload_version", 1) or 1))
                    delta = _ml_candidate_ranker_runtime_bonus(alternate)-_ml_candidate_ranker_runtime_bonus(comps)
                    comps["validated_overlay_bonus"] = bounded_bonus(delta)
                    log.info("Validated ranker %s stage=%s symbol=%s tf=%s bar=%s delta=%.4f",
                             ticket['candidate_sha256'], ticket['stage'], sym, tf, int(data['t'][i]),
                             comps["validated_overlay_bonus"])
            except Exception:
                log.warning("Validated overlay failed; retaining champion components", exc_info=True)
        return {str(k): float(v) for k, v in comps.items()}
    except Exception:
        return None


def _ml_candidate_ranker_score(
    **kwargs,
) -> Optional[float]:
    comps = _ml_candidate_ranker_components(**kwargs)
    if not comps:
        return None
    return float(comps.get("quality_proba", 0.0))


def _ml_candidate_ranker_runtime_bonus(ranker_info: Optional[Dict[str, float]]) -> float:
    if not ranker_info or not getattr(config, "ML_CANDIDATE_RANKER_RUNTIME_ENABLED", False):
        return 0.0
    weight = float(getattr(config, "ML_CANDIDATE_RANKER_SCORE_WEIGHT", 0.0))
    if weight == 0.0:
        return 0.0
    overlay = 0.0
    if bool(getattr(config, "VALIDATED_RANKER_ROLLOUT_ENABLED", False)):
        from validated_ranker_rollout import bounded_bonus
        overlay = bounded_bonus(ranker_info.get("validated_overlay_bonus", 0.0))
    if bool(getattr(config, "ML_CANDIDATE_RANKER_USE_FINAL_SCORE", True)) and int(ranker_info.get("payload_version", 1.0)) >= 2:
        clip = max(0.1, float(getattr(config, "ML_CANDIDATE_RANKER_SCORE_CLIP", 2.0)))
        raw = float(ranker_info.get("final_score", 0.0))
        raw = max(-clip, min(clip, raw))
        return raw * weight + overlay
    neutral = float(getattr(config, "ML_CANDIDATE_RANKER_NEUTRAL_PROBA", 0.50))
    return ((float(ranker_info.get("quality_proba", neutral)) - neutral) * weight
            + overlay)


def _candidate_signal_flags(
    *,
    entry_ok: bool,
    brk_ok: bool,
    ret_ok: bool,
    surge_ok: bool,
    imp_ok: bool,
    aln_ok: bool,
) -> Dict[str, bool]:
    return {
        "entry_ok": bool(entry_ok),
        "breakout_ok": bool(brk_ok),
        "retest_ok": bool(ret_ok),
        "surge_ok": bool(surge_ok),
        "impulse_ok": bool(imp_ok),
        "alignment_ok": bool(aln_ok),
    }


def _near_miss_score_deficit_max(tf: str) -> float:
    if tf == "1h":
        return float(getattr(config, "NEAR_MISS_SCORE_DEFICIT_MAX_1H", 8.0))
    return float(getattr(config, "NEAR_MISS_SCORE_DEFICIT_MAX_15M", 6.0))


def _early_leader_watchlist_gate_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    is_bull_day: bool,
    today_change_pct: float,
    forecast_return_pct: float,
) -> bool:
    if not getattr(config, "EARLY_LEADER_NEAR_MISS_ENABLED", False):
        return False
    watchlist = {
        str(item).strip().upper()
        for item in config.load_watchlist()
        if str(item).strip()
    }
    if not watchlist or str(sym).strip().upper() not in watchlist:
        return False
    allowed_tf = tuple(str(x) for x in getattr(config, "EARLY_LEADER_NEAR_MISS_TF", ()))
    if allowed_tf and tf not in allowed_tf:
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "EARLY_LEADER_NEAR_MISS_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return False
    if getattr(config, "EARLY_LEADER_REQUIRE_BULL_DAY", True) and not is_bull_day:
        return False
    if float(getattr(config, "_btc_vs_ema50", 0.0)) < float(
        getattr(config, "EARLY_LEADER_BTC_VS_EMA50_MIN", 0.75)
    ):
        return False
    if today_change_pct < float(getattr(config, "EARLY_LEADER_MIN_DAY_CHANGE_PCT", 1.0)):
        return False
    if forecast_return_pct < float(getattr(config, "EARLY_LEADER_MIN_FORECAST_RETURN_PCT", 0.10)):
        return False
    return True


def _early_leader_near_miss_precheck_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    near_miss: Dict[str, Any],
    is_bull_day: bool,
    today_change_pct: float,
    forecast_return_pct: float,
) -> bool:
    if not _early_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    score_floor = float(near_miss.get("score_floor", 0.0))
    candidate_score = float(near_miss.get("candidate_score", 0.0))
    deficit = max(0.0, score_floor - candidate_score)
    limit = float(
        getattr(
            config,
            "EARLY_LEADER_PRECHECK_MAX_DEFICIT_1H" if tf == "1h" else "EARLY_LEADER_PRECHECK_MAX_DEFICIT_15M",
            8.0 if tf == "1h" else 6.0,
        )
    )
    return deficit <= limit


def _early_leader_entry_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    candidate_score: float,
    min_score: float,
    is_bull_day: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    promoted_from_near_miss: bool,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not promoted_from_near_miss:
        return False
    if candidate_score >= min_score:
        return False
    if not _early_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    deficit = max(0.0, min_score - candidate_score)
    limit = float(
        getattr(
            config,
            "EARLY_LEADER_ENTRY_BYPASS_MAX_DEFICIT_1H" if tf == "1h" else "EARLY_LEADER_ENTRY_BYPASS_MAX_DEFICIT_15M",
            6.0 if tf == "1h" else 4.0,
        )
    )
    if deficit > limit or not ranker_info:
        return False
    top_gainer_prob = float(ranker_info.get("top_gainer_prob", 0.0))
    capture_ratio_pred = float(ranker_info.get("capture_ratio_pred", 0.0))
    final_score = float(ranker_info.get("final_score", 0.0))
    quality_proba = float(ranker_info.get("quality_proba", 0.0))
    if top_gainer_prob >= float(getattr(config, "EARLY_LEADER_MIN_TOP_GAINER_PROB", 0.22)):
        return True
    if capture_ratio_pred >= float(getattr(config, "EARLY_LEADER_MIN_CAPTURE_RATIO_PRED", 0.08)):
        return True
    return (
        final_score >= float(getattr(config, "EARLY_LEADER_MIN_FINAL_SCORE", -0.35))
        and quality_proba >= float(getattr(config, "EARLY_LEADER_MIN_QUALITY_PROBA", 0.46))
    )


def _early_leader_trend_guard_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    price: float,
    ema20: float,
    rsi: float,
    daily_range: float,
    is_bull_day: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    promoted_from_near_miss: bool,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not promoted_from_near_miss:
        return False
    if not getattr(config, "EARLY_LEADER_TREND_GUARD_BYPASS_ENABLED", False):
        return False
    if tf != "15m":
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "EARLY_LEADER_TREND_GUARD_MODES", ("trend",)))
    if allowed_modes and mode not in allowed_modes:
        return False
    if not _early_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    if ema20 <= 0 or not ranker_info:
        return False
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge > float(getattr(config, "EARLY_LEADER_TREND_GUARD_PRICE_EDGE_MAX_PCT", 3.0)):
        return False
    if daily_range > float(getattr(config, "EARLY_LEADER_TREND_GUARD_DAILY_RANGE_MAX", 12.5)):
        return False
    if rsi > float(getattr(config, "EARLY_LEADER_TREND_GUARD_RSI_MAX", 74.5)):
        return False
    top_gainer_prob = float(ranker_info.get("top_gainer_prob", 0.0))
    capture_ratio_pred = float(ranker_info.get("capture_ratio_pred", 0.0))
    final_score = float(ranker_info.get("final_score", 0.0))
    quality_proba = float(ranker_info.get("quality_proba", 0.0))
    if top_gainer_prob >= float(getattr(config, "EARLY_LEADER_MIN_TOP_GAINER_PROB", 0.22)):
        return True
    if capture_ratio_pred >= float(getattr(config, "EARLY_LEADER_MIN_CAPTURE_RATIO_PRED", 0.08)):
        return True
    return (
        final_score >= float(getattr(config, "EARLY_LEADER_MIN_FINAL_SCORE", -0.35))
        and quality_proba >= float(getattr(config, "EARLY_LEADER_MIN_QUALITY_PROBA", 0.46))
    )


def _confirmed_leader_watchlist_gate_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
) -> bool:
    if not getattr(config, "CONFIRMED_LEADER_CONTINUATION_ENABLED", False):
        return False
    watchlist = {
        str(item).strip().upper()
        for item in config.load_watchlist()
        if str(item).strip()
    }
    if not watchlist or str(sym).strip().upper() not in watchlist:
        return False
    allowed_tf = tuple(str(x) for x in getattr(config, "CONFIRMED_LEADER_CONTINUATION_TF", ()))
    if allowed_tf and tf not in allowed_tf:
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "CONFIRMED_LEADER_CONTINUATION_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return False
    if getattr(config, "CONFIRMED_LEADER_CONTINUATION_REQUIRE_CONFIRMED", True) and not today_confirmed:
        return False
    if getattr(config, "CONFIRMED_LEADER_CONTINUATION_REQUIRE_BULL_DAY", True) and not is_bull_day:
        return False
    if float(getattr(config, "_btc_vs_ema50", 0.0)) < float(
        getattr(config, "CONFIRMED_LEADER_CONTINUATION_BTC_VS_EMA50_MIN", 1.0)
    ):
        return False
    if today_change_pct < float(
        getattr(config, "CONFIRMED_LEADER_CONTINUATION_MIN_DAY_CHANGE_PCT", 3.0)
    ):
        return False
    if forecast_return_pct < float(
        getattr(config, "CONFIRMED_LEADER_CONTINUATION_MIN_FORECAST_RETURN_PCT", 0.10)
    ):
        return False
    return True


def _confirmed_leader_ranker_ok(
    *,
    tf: str,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not ranker_info:
        return False
    final_score = float(ranker_info.get("final_score", 0.0))
    ev_raw = float(ranker_info.get("ev_raw", 0.0))
    quality_proba = float(ranker_info.get("quality_proba", 0.0))
    if tf == "1h":
        final_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_FINAL_MIN_1H", -0.90))
        ev_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_EV_MIN_1H", -0.70))
        quality_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_QUALITY_MIN_1H", 0.38))
    else:
        final_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_FINAL_MIN_15M", -1.00))
        ev_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_EV_MIN_15M", -0.80))
        quality_min = float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_QUALITY_MIN_15M", 0.38))
    return final_score >= final_min and ev_raw >= ev_min and quality_proba >= quality_min


def _confirmed_leader_entry_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    candidate_score: float,
    min_score: float,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if candidate_score >= min_score:
        return False
    if not _confirmed_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_confirmed=today_confirmed,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    deficit = max(0.0, min_score - candidate_score)
    limit = float(
        getattr(
            config,
            "CONFIRMED_LEADER_CONTINUATION_ENTRY_BYPASS_MAX_DEFICIT_1H"
            if tf == "1h"
            else "CONFIRMED_LEADER_CONTINUATION_ENTRY_BYPASS_MAX_DEFICIT_15M",
            6.0 if tf == "1h" else 8.0,
        )
    )
    if deficit > limit:
        return False
    return _confirmed_leader_ranker_ok(tf=tf, ranker_info=ranker_info)


def _confirmed_leader_impulse_guard_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    price: float,
    ema20: float,
    rsi: float,
    daily_range: float,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
) -> bool:
    if mode != "impulse_speed":
        return False
    if not getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_BYPASS_ENABLED", False):
        return False
    if ema20 <= 0:
        return False
    if not _confirmed_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_confirmed=today_confirmed,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if tf == "1h":
        if rsi > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_1H_RSI_MAX", 76.0)):
            return False
        if daily_range > float(
            getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_1H_DAILY_RANGE_MAX", 18.0)
        ):
            return False
        if price_edge > float(
            getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_1H_PRICE_EDGE_MAX_PCT", 3.0)
        ):
            return False
    else:
        if rsi > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_15M_RSI_MAX", 82.0)):
            return False
        if daily_range > float(
            getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_15M_DAILY_RANGE_MAX", 14.0)
        ):
            return False
        if price_edge > float(
            getattr(config, "CONFIRMED_LEADER_CONTINUATION_IMPULSE_GUARD_15M_PRICE_EDGE_MAX_PCT", 4.2)
        ):
            return False
    return True


def _confirmed_leader_trend_guard_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    price: float,
    ema20: float,
    rsi: float,
    daily_range: float,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not getattr(config, "CONFIRMED_LEADER_CONTINUATION_TREND_GUARD_BYPASS_ENABLED", False):
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "CONFIRMED_LEADER_CONTINUATION_TREND_GUARD_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return False
    if ema20 <= 0:
        return False
    if not _confirmed_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_confirmed=today_confirmed,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    if not _confirmed_leader_ranker_ok(tf=tf, ranker_info=ranker_info):
        return False
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_TREND_GUARD_PRICE_EDGE_MAX_PCT", 3.5)):
        return False
    if daily_range > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_TREND_GUARD_DAILY_RANGE_MAX", 14.0)):
        return False
    if rsi > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_TREND_GUARD_RSI_MAX", 82.0)):
        return False
    return True


def _confirmed_leader_ranker_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not getattr(config, "CONFIRMED_LEADER_CONTINUATION_RANKER_BYPASS_ENABLED", False):
        return False
    if not _confirmed_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_confirmed=today_confirmed,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    return _confirmed_leader_ranker_ok(tf=tf, ranker_info=ranker_info)


def _confirmed_leader_rotation_bypass_ok(
    *,
    sym: str,
    tf: str,
    mode: str,
    rsi: float,
    daily_range: float,
    is_bull_day: bool,
    today_confirmed: bool,
    today_change_pct: float,
    forecast_return_pct: float,
    ranker_info: Optional[Dict[str, float]],
) -> bool:
    if not getattr(config, "CONFIRMED_LEADER_CONTINUATION_ROTATION_BYPASS_ENABLED", False):
        return False
    if not _confirmed_leader_watchlist_gate_ok(
        sym=sym,
        tf=tf,
        mode=mode,
        is_bull_day=is_bull_day,
        today_confirmed=today_confirmed,
        today_change_pct=today_change_pct,
        forecast_return_pct=forecast_return_pct,
    ):
        return False
    if not _confirmed_leader_ranker_ok(tf=tf, ranker_info=ranker_info):
        return False
    if tf == "1h":
        if rsi > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_ROTATION_1H_RSI_MAX", 76.0)):
            return False
        if daily_range > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_ROTATION_1H_DAILY_RANGE_MAX", 20.0)):
            return False
    else:
        if rsi > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_ROTATION_15M_RSI_MAX", 82.0)):
            return False
        if daily_range > float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_ROTATION_15M_DAILY_RANGE_MAX", 14.0)):
            return False
    return True


def _near_miss_candidate_snapshot(
    *,
    tf: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
    forecast_return_pct: float,
    today_change_pct: float,
) -> Optional[Dict[str, Any]]:
    if not getattr(config, "NEAR_MISS_LOGGING_ENABLED", False):
        return None
    if i <= 0 or ema20 <= 0 or price <= 0:
        return None
    if forecast_return_pct < float(getattr(config, "NEAR_MISS_FORECAST_MIN", 0.05)):
        return None
    if vol_x < float(getattr(config, "NEAR_MISS_VOL_MIN", 0.85)):
        return None
    if rsi < float(getattr(config, "NEAR_MISS_RSI_MIN", 46.0)):
        return None
    if rsi > float(getattr(config, "NEAR_MISS_RSI_MAX", 74.0)):
        return None
    if adx < float(getattr(config, "NEAR_MISS_ADX_MIN", 12.0)):
        return None
    daily_range_cap = float(
        getattr(
            config,
            "NEAR_MISS_DAILY_RANGE_MAX_1H" if tf == "1h" else "NEAR_MISS_DAILY_RANGE_MAX_15M",
            11.0 if tf == "1h" else 9.0,
        )
    )
    if daily_range > daily_range_cap:
        return None

    score_floor = _entry_score_floor(tf) if getattr(config, "ENTRY_SCORE_MIN_ENABLED", False) else 0.0
    deficit_max = _near_miss_score_deficit_max(tf)
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    macd_hist_arr = feat.get("macd_hist")
    macd_hist = (
        float(macd_hist_arr[i])
        if macd_hist_arr is not None and i < len(macd_hist_arr) and np.isfinite(macd_hist_arr[i])
        else 0.0
    )
    ema_slow_arr = feat.get("ema_slow")
    ema_slow = (
        float(ema_slow_arr[i])
        if ema_slow_arr is not None and i < len(ema_slow_arr) and np.isfinite(ema_slow_arr[i])
        else 0.0
    )
    ema_sep_pct = ((ema20 - ema_slow) / ema_slow * 100.0) if ema_slow > 0 else 0.0
    recent_high = float(np.max(data["h"][max(0, i - int(getattr(config, "NEAR_MISS_BREAKOUT_LOOKBACK", 6))):i])) if i > 0 else price
    breakout_gap_pct = ((recent_high / price) - 1.0) * 100.0 if recent_high > 0 else 0.0

    candidates: List[Dict[str, Any]] = []

    def _append_candidate(mode: str, tag: str, extra_ok: bool) -> None:
        if not extra_ok:
            return
        base_score = _entry_signal_score(
            mode=mode,
            price=price,
            ema20=ema20,
            slope=slope,
            adx=adx,
            rsi=rsi,
            vol_x=vol_x,
            daily_range=daily_range,
        )
        cand_score = base_score
        cand_score += _top_mover_score_bonus(today_change_pct)
        cand_score += _forecast_return_score_bonus(forecast_return_pct)
        continuation_profile = _time_block_1h_continuation_profile(
            tf=tf,
            mode=mode,
            slope=slope,
            adx=adx,
            rsi=rsi,
            vol_x=vol_x,
            daily_range=daily_range,
        )
        cand_score += _time_block_1h_continuation_bonus(
            tf=tf,
            mode=mode,
            slope=slope,
            adx=adx,
            rsi=rsi,
            vol_x=vol_x,
            daily_range=daily_range,
        )
        if score_floor > 0.0 and cand_score >= score_floor:
            return
        if score_floor > 0.0 and cand_score < (score_floor - deficit_max):
            return
        candidates.append(
            {
                "mode": mode,
                "tag": tag,
                "candidate_score": float(cand_score),
                "base_score": float(base_score),
                "score_floor": float(score_floor),
                "continuation_profile": bool(continuation_profile),
            }
        )

    _append_candidate(
        "breakout",
        "pre_breakout",
        breakout_gap_pct >= -0.05
        and breakout_gap_pct <= float(getattr(config, "NEAR_MISS_BREAKOUT_GAP_MAX_PCT", 0.45))
        and vol_x >= float(getattr(config, "NEAR_MISS_BREAKOUT_VOL_MIN", 0.95))
        and slope >= float(getattr(config, "NEAR_MISS_BREAKOUT_SLOPE_MIN", 0.05))
        and macd_hist >= 0.0,
    )
    _append_candidate(
        "retest",
        "soft_retest",
        price >= ema20 * (1.0 - float(getattr(config, "NEAR_MISS_RETEST_UNDER_EMA20_MAX_PCT", 0.12)) / 100.0)
        and price_edge <= float(getattr(config, "NEAR_MISS_RETEST_PRICE_EDGE_MAX_PCT", 0.35))
        and slope >= float(getattr(config, "NEAR_MISS_RETEST_SLOPE_MIN", 0.05))
        and macd_hist >= price * float(getattr(config, "NEAR_MISS_RETEST_MACD_MIN_REL", -0.00005)),
    )
    _append_candidate(
        "alignment",
        "early_continuation",
        price >= ema20 * (1.0 - float(getattr(config, "NEAR_MISS_ALIGNMENT_UNDER_EMA20_MAX_PCT", 0.15)) / 100.0)
        and slope >= float(getattr(config, "NEAR_MISS_ALIGNMENT_SLOPE_MIN", 0.04))
        and ema_sep_pct >= float(getattr(config, "NEAR_MISS_ALIGNMENT_EMA_SEP_MIN", -0.05)),
    )
    trend_mode = get_entry_mode(feat, i)
    if trend_mode not in {"trend", "impulse_speed", "strong_trend"}:
        trend_mode = "trend"
    _append_candidate(
        trend_mode,
        "proto_trend",
        price_edge >= float(getattr(config, "NEAR_MISS_TREND_PRICE_EDGE_MIN_PCT", 0.05))
        and price_edge <= float(getattr(config, "NEAR_MISS_TREND_PRICE_EDGE_MAX_PCT", 2.60))
        and slope >= float(getattr(config, "NEAR_MISS_TREND_SLOPE_MIN", 0.12))
        and adx >= float(getattr(config, "NEAR_MISS_TREND_ADX_MIN", 16.0))
        and vol_x >= float(getattr(config, "NEAR_MISS_TREND_VOL_MIN", 0.90)),
    )

    if not candidates:
        return None
    best = max(candidates, key=lambda row: (float(row["candidate_score"]), _signal_priority(str(row["mode"]))))
    deficit = max(0.0, float(best["score_floor"]) - float(best["candidate_score"]))
    best["reason"] = (
        f"near miss {best['tag']}: score {float(best['candidate_score']):.2f} "
        f"< floor {float(best['score_floor']):.2f} by {deficit:.2f}"
    )
    return best


def _early_top_mover_scout_shadow_snapshot(
    *,
    tf: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
    forecast_return_pct: float,
    today_change_pct: float,
) -> Optional[Dict[str, Any]]:
    if not getattr(config, "EARLY_TOP_MOVER_SCOUT_SHADOW_ENABLED", False):
        return None
    allowed_tf = tuple(str(x) for x in getattr(config, "EARLY_TOP_MOVER_SCOUT_TF", ("15m", "1h")))
    if allowed_tf and tf not in allowed_tf:
        return None
    if i <= 0 or price <= 0 or ema20 <= 0:
        return None
    if today_change_pct < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_MIN_TODAY_CHANGE_PCT", 0.0)):
        return None
    if forecast_return_pct < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_MIN_FORECAST_RETURN_PCT", 0.0)):
        return None
    if vol_x < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_VOL_X_MIN", 0.55)):
        return None
    if slope < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_SLOPE_MIN", 0.08)):
        return None
    if adx < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_ADX_MIN", 14.0)):
        return None
    if rsi < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_RSI_MIN", 50.0)):
        return None
    if rsi > float(getattr(config, "EARLY_TOP_MOVER_SCOUT_RSI_MAX", 75.5)):
        return None

    ema_slow_arr = feat.get("ema_slow")
    ema_slow = (
        float(ema_slow_arr[i])
        if ema_slow_arr is not None and i < len(ema_slow_arr) and np.isfinite(ema_slow_arr[i])
        else 0.0
    )
    ema_sep_pct = ((ema20 - ema_slow) / ema_slow * 100.0) if ema_slow > 0 else 0.0
    if ema_sep_pct < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_EMA_SEP_MIN_PCT", -0.18)):
        return None

    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge < float(getattr(config, "EARLY_TOP_MOVER_SCOUT_PRICE_EDGE_MIN_PCT", -0.25)):
        return None
    if price_edge > float(getattr(config, "EARLY_TOP_MOVER_SCOUT_PRICE_EDGE_MAX_PCT", 2.80)):
        return None
    if price < ema20 * 0.998:
        return None

    lookback = int(getattr(config, "EARLY_TOP_MOVER_SCOUT_RECENT_HIGH_LOOKBACK", 10))
    recent_high = float(np.max(data["h"][max(0, i - lookback):i])) if i > 0 else price
    recent_high_gap_pct = ((recent_high / price) - 1.0) * 100.0 if recent_high > 0 else 0.0
    if recent_high_gap_pct > float(getattr(config, "EARLY_TOP_MOVER_SCOUT_RECENT_HIGH_GAP_MAX_PCT", 1.10)):
        return None

    macd_hist_arr = feat.get("macd_hist")
    macd_hist = (
        float(macd_hist_arr[i])
        if macd_hist_arr is not None and i < len(macd_hist_arr) and np.isfinite(macd_hist_arr[i])
        else 0.0
    )
    if macd_hist < price * float(getattr(config, "EARLY_TOP_MOVER_SCOUT_MACD_MIN_REL", -0.00008)):
        return None

    mode = str(getattr(config, "EARLY_TOP_MOVER_SCOUT_MODE", "trend"))
    base_score = _entry_signal_score(
        mode=mode,
        price=price,
        ema20=ema20,
        slope=slope,
        adx=adx,
        rsi=rsi,
        vol_x=vol_x,
        daily_range=daily_range,
    )
    candidate_score = base_score
    candidate_score += _top_mover_score_bonus(today_change_pct)
    candidate_score += _forecast_return_score_bonus(forecast_return_pct)
    score_floor = _entry_score_floor(tf) if getattr(config, "ENTRY_SCORE_MIN_ENABLED", False) else 0.0
    if score_floor > 0.0:
        deficit = score_floor - candidate_score
        if deficit > float(getattr(config, "EARLY_TOP_MOVER_SCOUT_SCORE_DEFICIT_MAX", 10.0)):
            return None
    else:
        deficit = 0.0

    return {
        "mode": mode,
        "candidate_score": float(candidate_score),
        "base_score": float(base_score),
        "score_floor": float(score_floor),
        "macd_hist": float(macd_hist),
        "ema_sep_pct": float(ema_sep_pct),
        "price_edge_pct": float(price_edge),
        "recent_high_gap_pct": float(recent_high_gap_pct),
        "profile": str(getattr(config, "EARLY_TOP_MOVER_SCOUT_PROFILE", "precise_v1")),
        "reason": (
            "early top-mover scout shadow "
            f"{str(getattr(config, 'EARLY_TOP_MOVER_SCOUT_PROFILE', 'precise_v1'))}: "
            f"score {candidate_score:.2f}, floor {score_floor:.2f}, deficit {max(0.0, deficit):.2f}"
        ),
    }


async def _maybe_log_early_top_mover_scout_shadow(
    *,
    state: "MonitorState",
    sym: str,
    tf: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
    forecast_return_pct: float,
    today_change_pct: float,
) -> Optional[Dict[str, Any]]:
    scout = _early_top_mover_scout_shadow_snapshot(
        tf=tf,
        feat=feat,
        data=data,
        i=i,
        price=price,
        ema20=ema20,
        slope=slope,
        adx=adx,
        rsi=rsi,
        vol_x=vol_x,
        daily_range=daily_range,
        forecast_return_pct=forecast_return_pct,
        today_change_pct=today_change_pct,
    )
    if scout is None:
        return None

    bar_ts = int(data["t"][i])
    dedup_bars = max(1, int(getattr(config, "EARLY_TOP_MOVER_SCOUT_DEDUP_BARS", 4)))
    dedup_until = state.scout_shadow_logged.get(f"{sym}|{tf}", 0)
    if bar_ts < dedup_until:
        return None
    state.scout_shadow_logged[f"{sym}|{tf}"] = bar_ts + dedup_bars * _tf_bar_ms(tf)

    reason = str(scout["reason"])
    mode = str(scout["mode"])
    signal_flags = {"early_top_mover_scout": True}
    await _log_critic_candidate(
        sym=sym,
        tf=tf,
        bar_ts=bar_ts,
        signal_type=mode,
        feat=feat,
        data=data,
        i=i,
        action="shadow",
        reason_code="early_top_mover_scout_shadow",
        reason=reason,
        stage="early_top_mover_scout",
        candidate_score=float(scout["candidate_score"]),
        base_score=float(scout["base_score"]),
        score_floor=float(scout["score_floor"]),
        forecast_return_pct=forecast_return_pct,
        today_change_pct=today_change_pct,
        ml_proba=None,
        mtf_soft_penalty=0.0,
        fresh_priority=True,
        catchup=False,
        continuation_profile=True,
        signal_flags=signal_flags,
        near_miss=True,
    )
    botlog.log_scout_shadow(
        sym=sym,
        tf=tf,
        mode=mode,
        price=price,
        ema20=ema20,
        slope=slope,
        rsi=rsi,
        adx=adx,
        vol_x=vol_x,
        daily_range=daily_range,
        macd_hist=float(scout["macd_hist"]),
        candidate_score=float(scout["candidate_score"]),
        score_floor=float(scout["score_floor"]),
        reason=reason,
        scout_profile=str(scout["profile"]),
    )
    log.info("EARLY TOP-MOVER SCOUT SHADOW %s [%s]: %s", sym, tf, reason)
    return scout


async def _log_critic_candidate(
    *,
    sym: str,
    tf: str,
    bar_ts: int,
    signal_type: str,
    feat: dict,
    data: np.ndarray,
    i: int,
    action: str,
    reason_code: str = "",
    reason: str = "",
    stage: str = "",
    candidate_score: float = 0.0,
    base_score: float = 0.0,
    score_floor: float = 0.0,
    forecast_return_pct: float = 0.0,
    today_change_pct: float = 0.0,
    ml_proba: Optional[float] = None,
    mtf_soft_penalty: float = 0.0,
    fresh_priority: bool = False,
    catchup: bool = False,
    continuation_profile: bool = False,
    signal_flags: Optional[Dict[str, bool]] = None,
    near_miss: bool = False,
) -> str:
    if not getattr(config, "CRITIC_DATASET_ENABLED", False):
        return ""
    try:
        return await run_evidence_io(
            critic_dataset.log_candidate,
            sym=sym,
            tf=tf,
            bar_ts=bar_ts,
            signal_type=signal_type,
            is_bull_day=bool(getattr(config, "_bull_day_active", False)),
            feat=feat,
            i=i,
            data=data,
            action=action,
            reason_code=reason_code,
            reason=reason,
            stage=stage,
            candidate_score=candidate_score,
            base_score=base_score,
            score_floor=score_floor,
            forecast_return_pct=forecast_return_pct,
            today_change_pct=today_change_pct,
            ml_proba=ml_proba,
            mtf_soft_penalty=mtf_soft_penalty,
            fresh_priority=fresh_priority,
            catchup=catchup,
            continuation_profile=continuation_profile,
            signal_flags=signal_flags,
            near_miss=near_miss,
            btc_vs_ema50=float(getattr(config, "_btc_vs_ema50", 0.0)),
        )
    except Exception as exc:
        log.warning("critic_dataset.log_candidate failed for %s [%s]: %s", sym, tf, exc)
        return ""


def _compute_features_from_data_sync(data: np.ndarray) -> tuple[np.ndarray, dict]:
    c = data["c"].astype(float)
    feat = compute_features(data["o"], data["h"], data["l"], c, data["v"])
    return c, feat


async def _compute_features_from_data(data: np.ndarray) -> tuple[np.ndarray, dict]:
    return await run_cpu(_compute_features_from_data_sync, data)


async def _analyze_coin_live(sym: str, tf: str, data: np.ndarray) -> CoinReport:
    return await run_cpu(analyze_coin, sym, tf, data, False)


# ── Portfolio risk helpers ─────────────────────────────────────────────────────

def _get_coin_group(sym: str) -> Optional[str]:
    """Возвращает название группы монеты или None."""
    groups = getattr(config, "COIN_GROUPS", {})
    for grp, members in groups.items():
        if sym in members:
            return grp
    return None



def _signal_priority(mode: str) -> int:
    return {
        "breakout": 5,
        "retest": 4,
        "impulse_speed": 4,
        "strong_trend": 3,
        "trend": 2,
        "impulse": 2,
        "alignment": 1,
    }.get(mode, 0)


def _is_fresh_priority_candidate(mode: str, catchup_snapshot: Optional[dict] = None) -> bool:
    if catchup_snapshot is not None:
        return True
    return _is_fresh_priority_mode(mode)


def _is_fresh_priority_mode(mode: str) -> bool:
    priority_modes = tuple(
        getattr(config, "FRESH_SIGNAL_PRIORITY_MODES", ("breakout", "retest", "impulse_speed", "impulse"))
    )
    return mode in priority_modes


def _time_block_bypass_allowed(
    *,
    tf: str,
    mode: str,
    candidate_score: float,
    vol_x: float,
    catchup_snapshot: Optional[dict],
    continuation_profile: bool = False,
) -> bool:
    if not getattr(config, "TIME_BLOCK_BYPASS_ENABLED", True):
        return False
    if tf == "15m":
        bypass_modes = tuple(getattr(config, "TIME_BLOCK_BYPASS_MODES", ("breakout", "retest", "impulse_speed")))
        if mode not in bypass_modes and catchup_snapshot is None:
            return False
        min_score = float(getattr(config, "TIME_BLOCK_BYPASS_SCORE_MIN", 48.0))
        min_vol = float(getattr(config, "TIME_BLOCK_BYPASS_VOL_X_MIN", 1.1))
    elif tf == "1h":
        if not getattr(config, "TIME_BLOCK_BYPASS_1H_ENABLED", False):
            return False
        bypass_modes = tuple(getattr(config, "TIME_BLOCK_BYPASS_1H_MODES", ("alignment", "trend", "impulse_speed", "strong_trend")))
        if mode not in bypass_modes and not continuation_profile:
            return False
        min_score = float(getattr(config, "TIME_BLOCK_BYPASS_1H_SCORE_MIN", 60.0))
        min_vol = float(getattr(config, "TIME_BLOCK_BYPASS_1H_VOL_X_MIN", 1.0))
    else:
        return False
    return candidate_score >= min_score and vol_x >= min_vol


def _time_block_1h_continuation_profile(
    *,
    tf: str,
    mode: str,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
) -> bool:
    if tf != "1h" or not getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_ENABLED", False):
        return False
    allowed_modes = tuple(
        getattr(
            config,
            "TIME_BLOCK_BYPASS_1H_CONTINUATION_MODES",
            ("alignment", "trend", "impulse_speed", "strong_trend", "impulse"),
        )
    )
    if mode not in allowed_modes:
        return False
    return (
        slope >= float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_SLOPE_MIN", 0.08))
        and adx >= float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_ADX_MIN", 16.0))
        and float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_RSI_MIN", 62.0))
        <= rsi
        <= float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_RSI_MAX", 78.0))
        and vol_x >= float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_VOL_X_MIN", 1.0))
        and daily_range <= float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_RANGE_MAX", 6.5))
    )


def _time_block_1h_continuation_bonus(
    *,
    tf: str,
    mode: str,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
) -> float:
    if not _time_block_1h_continuation_profile(
        tf=tf,
        mode=mode,
        slope=slope,
        adx=adx,
        rsi=rsi,
        vol_x=vol_x,
        daily_range=daily_range,
    ):
        return 0.0
    return float(getattr(config, "TIME_BLOCK_BYPASS_1H_CONTINUATION_SCORE_BONUS", 0.0))


def _time_block_price_edge_pct(*, price: float, ema20: float) -> float:
    if ema20 <= 0:
        return 0.0
    return max(0.0, ((price / ema20) - 1.0) * 100.0)


def _time_block_1h_prebypass_allowed(
    *,
    tf: str,
    mode: str,
    candidate_score: float,
    vol_x: float,
    price: float,
    ema20: float,
    continuation_profile: bool,
    repeat_count: int,
) -> bool:
    if tf != "1h" or not getattr(config, "TIME_BLOCK_BYPASS_1H_PREBYPASS_ENABLED", False):
        return False
    allowed_modes = tuple(
        getattr(
            config,
            "TIME_BLOCK_BYPASS_1H_PREBYPASS_MODES",
            ("alignment", "trend", "impulse_speed", "strong_trend", "impulse"),
        )
    )
    if mode not in allowed_modes or not continuation_profile:
        return False
    if repeat_count < int(getattr(config, "TIME_BLOCK_BYPASS_1H_PREBYPASS_CONFIRMATIONS", 2)):
        return False
    if candidate_score < float(getattr(config, "TIME_BLOCK_BYPASS_1H_PREBYPASS_SCORE_MIN", 54.0)):
        return False
    if vol_x < float(getattr(config, "TIME_BLOCK_BYPASS_1H_PREBYPASS_VOL_X_MIN", 1.0)):
        return False
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge > float(getattr(config, "TIME_BLOCK_BYPASS_1H_PREBYPASS_PRICE_EDGE_MAX_PCT", 2.2)):
        return False
    return True


def _late_1h_continuation_guard(
    *,
    tf: str,
    mode: str,
    continuation_profile: bool,
    candidate_score: float,
    price: float,
    ema20: float,
    rsi: float,
    daily_range: float,
) -> bool:
    if tf != "1h" or not getattr(config, "LATE_1H_CONTINUATION_GUARD_ENABLED", False):
        return False
    if not continuation_profile:
        return False
    guard_modes = tuple(
        getattr(config, "LATE_1H_CONTINUATION_GUARD_MODES", ("trend", "alignment"))
    )
    if mode not in guard_modes:
        return False
    if rsi < float(getattr(config, "LATE_1H_CONTINUATION_GUARD_RSI_MIN", 72.0)):
        return False
    if daily_range < float(getattr(config, "LATE_1H_CONTINUATION_GUARD_RANGE_MIN", 5.0)):
        return False
    if _time_block_price_edge_pct(price=price, ema20=ema20) < float(
        getattr(config, "LATE_1H_CONTINUATION_GUARD_PRICE_EDGE_MIN_PCT", 1.5)
    ):
        return False
    if candidate_score > float(getattr(config, "LATE_1H_CONTINUATION_GUARD_SCORE_MAX", 68.0)):
        return False
    return True


def _one_hour_impulse_speed_entry_guard(
    *,
    tf: str,
    mode: str,
    rsi: float,
    adx: float,
    daily_range: float,
) -> Optional[str]:
    if tf != "1h" or mode != "impulse_speed":
        return None
    if not getattr(config, "IMPULSE_SPEED_1H_ENTRY_GUARD_ENABLED", False):
        return None
    rsi_max = float(getattr(config, "IMPULSE_SPEED_1H_RSI_MAX", 70.0))
    if rsi > rsi_max:
        return f"1h impulse_speed guard: RSI {rsi:.1f} > {rsi_max:.1f}"
    adx_min = float(getattr(config, "IMPULSE_SPEED_1H_ADX_MIN", 20.0))
    if adx < adx_min:
        return f"1h impulse_speed guard: ADX {adx:.1f} < {adx_min:.1f}"
    range_max = float(getattr(config, "IMPULSE_SPEED_1H_RANGE_MAX", 7.0))
    if daily_range > range_max:
        return f"1h impulse_speed guard: daily_range {daily_range:.2f}% > {range_max:.2f}%"
    return None


def _recent_positive_macd_peak(feat: dict, i: int, lookback: int) -> Optional[float]:
    macd_hist_arr = feat.get("macd_hist")
    if macd_hist_arr is None or i < 0:
        return None
    start = max(0, i - max(1, lookback) + 1)
    peak = None
    for j in range(start, i + 1):
        val = float(macd_hist_arr[j]) if np.isfinite(macd_hist_arr[j]) else np.nan
        if not np.isfinite(val) or val <= 0:
            continue
        peak = val if peak is None else max(peak, val)
    return peak


def _peak_risk_components(pos: "Position", feat: dict, i: int, close_now: float) -> tuple[float, float, bool]:
    if close_now <= 0 or pos.entry_price <= 0:
        return 0.0, 0.0, False
    pnl_pct = pos.pnl_pct(close_now)
    if pnl_pct <= 0:
        return 0.0, 0.0, False
    rsi_arr = feat.get("rsi")
    ema_arr = feat.get("ema_fast")
    macd_arr = feat.get("macd_hist")
    rsi = float(rsi_arr[i]) if rsi_arr is not None and i < len(rsi_arr) and np.isfinite(rsi_arr[i]) else 0.0
    ema20 = float(ema_arr[i]) if ema_arr is not None and i < len(ema_arr) and np.isfinite(ema_arr[i]) else 0.0
    price_edge_pct = ((close_now / ema20) - 1.0) * 100.0 if ema20 > 0 else 0.0
    macd_decelerating = bool(
        macd_arr is not None
        and i >= 1
        and i < len(macd_arr)
        and np.isfinite(macd_arr[i])
        and np.isfinite(macd_arr[i - 1])
        and float(macd_arr[i]) > 0
        and float(macd_arr[i]) < float(macd_arr[i - 1])
    )
    rsi_score = max(0.0, min(25.0, (rsi - float(getattr(config, "PEAK_RISK_RSI_FLOOR", 75.0))) * 2.0))
    edge_score = max(0.0, min(25.0, price_edge_pct - float(getattr(config, "PEAK_RISK_EDGE_FLOOR_PCT", 5.0))))
    macd_score = 25.0 if macd_decelerating else 0.0
    profit_score = 25.0 if pnl_pct >= 5.0 else max(0.0, min(25.0, (pnl_pct - 1.0) / 4.0 * 25.0))
    return rsi_score + edge_score + macd_score + profit_score, price_edge_pct, macd_decelerating


def _log_peak_risk_shadow_if_needed(pos: "Position", sym: str, tf: str, feat: dict, i: int, close_now: float) -> None:
    if not bool(getattr(config, "PEAK_RISK_SHADOW_ENABLED", True)):
        return
    score, price_edge_pct, macd_decelerating = _peak_risk_components(pos, feat, i, close_now)
    threshold = float(getattr(config, "PEAK_RISK_SHADOW_THRESHOLD", 50.0))
    if score < threshold:
        return
    bucket = int(score // 20 * 20)
    last_bucket = int(getattr(pos, "_peak_risk_last_bucket", -1))
    if bucket <= last_bucket:
        return
    pos._peak_risk_last_bucket = bucket
    rsi_arr = feat.get("rsi")
    rsi = float(rsi_arr[i]) if rsi_arr is not None and i < len(rsi_arr) and np.isfinite(rsi_arr[i]) else 0.0
    botlog.log_peak_risk_shadow(
        sym=sym,
        tf=tf,
        mode=getattr(pos, "signal_mode", "trend"),
        price=close_now,
        entry_price=pos.entry_price,
        pnl_pct=pos.pnl_pct(close_now),
        score=score,
        score_bucket=bucket,
        rsi=rsi,
        price_edge_pct=price_edge_pct,
        macd_decelerating=macd_decelerating,
    )


def _impulse_speed_entry_guard(
    *,
    tf: str,
    mode: str,
    feat: dict,
    i: int,
    price: float,
    ema20: float,
    rsi: float,
    adx: float,
    daily_range: float,
) -> Optional[str]:
    if mode != "impulse_speed":
        return None

    if tf == "1h":
        base_reason = _one_hour_impulse_speed_entry_guard(
            tf=tf,
            mode=mode,
            rsi=rsi,
            adx=adx,
            daily_range=daily_range,
        )
        if base_reason:
            return base_reason

    if not getattr(config, "IMPULSE_SPEED_LATE_GUARD_ENABLED", False):
        return None

    if tf == "15m":
        rsi_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_RSI_MIN", 66.0))
        range_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_RANGE_MIN", 5.0))
        edge_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_PRICE_EDGE_MIN_PCT", 1.8))
        fade_ratio_max = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_MACD_FADE_RATIO_MAX", 0.60))
        lookback = int(getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_MACD_PEAK_LOOKBACK", 8))
    elif tf == "1h":
        rsi_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_1H_RSI_MIN", 68.0))
        range_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_1H_RANGE_MIN", 8.0))
        edge_min = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_1H_PRICE_EDGE_MIN_PCT", 2.4))
        fade_ratio_max = float(getattr(config, "IMPULSE_SPEED_LATE_GUARD_1H_MACD_FADE_RATIO_MAX", 0.68))
        lookback = int(getattr(config, "IMPULSE_SPEED_LATE_GUARD_1H_MACD_PEAK_LOOKBACK", 6))
    else:
        return None

    if rsi < rsi_min or daily_range < range_min:
        return None

    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge < edge_min:
        return None

    if tf == "15m":
        spike_rsi_min = float(
            getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_FRESH_SPIKE_RSI_MIN", 75.0)
        )
        spike_range_min = float(
            getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_FRESH_SPIKE_RANGE_MIN", 10.0)
        )
        spike_edge_min = float(
            getattr(config, "IMPULSE_SPEED_LATE_GUARD_15M_FRESH_SPIKE_PRICE_EDGE_MIN_PCT", 4.0)
        )
        if rsi >= spike_rsi_min and daily_range >= spike_range_min and price_edge >= spike_edge_min:
            return (
                f"late impulse_speed: overstretched 15m spike, "
                f"RSI {rsi:.1f}, daily_range {daily_range:.2f}%, edge {price_edge:.2f}% > EMA20"
            )

    macd_hist_arr = feat.get("macd_hist")
    if macd_hist_arr is None or i < 0 or i >= len(macd_hist_arr):
        return None
    macd_hist = float(macd_hist_arr[i]) if np.isfinite(macd_hist_arr[i]) else np.nan
    if not np.isfinite(macd_hist):
        return None

    peak = _recent_positive_macd_peak(feat, i, lookback)
    if peak is None or peak <= 0:
        return None

    fade_ratio = macd_hist / peak
    if fade_ratio > fade_ratio_max:
        return None

    return (
        f"late impulse_speed: MACD {fade_ratio:.2f} of local peak, "
        f"edge {price_edge:.2f}% > EMA20"
    )


def _late_impulse_speed_rotation_reason(
    *,
    tf: str,
    mode: str,
    rsi: float,
    daily_range: float,
) -> Optional[str]:
    if mode != "impulse_speed":
        return None
    if not getattr(config, "IMPULSE_SPEED_ROTATION_GUARD_ENABLED", False):
        return None
    if tf == "15m":
        rsi_min = float(getattr(config, "IMPULSE_SPEED_ROTATION_GUARD_15M_RSI_MIN", 76.0))
        range_min = float(getattr(config, "IMPULSE_SPEED_ROTATION_GUARD_15M_RANGE_MIN", 5.0))
    elif tf == "1h":
        rsi_min = float(getattr(config, "IMPULSE_SPEED_ROTATION_GUARD_1H_RSI_MIN", 64.0))
        range_min = float(getattr(config, "IMPULSE_SPEED_ROTATION_GUARD_1H_RANGE_MIN", 16.0))
    else:
        return None
    if rsi >= rsi_min and daily_range >= range_min:
        return (
            f"late impulse_speed rotation guard: RSI {rsi:.1f} >= {rsi_min:.1f}, "
            f"daily_range {daily_range:.2f}% >= {range_min:.2f}%"
        )
    return None


def _top_gainer_chase_guard_reason(
    *,
    tf: str,
    mode: str,
    rsi: float,
    daily_range: float,
) -> Optional[str]:
    if not getattr(config, "TOP_GAINER_CHASE_GUARD_ENABLED", True):
        return None
    allowed_tf = tuple(str(x) for x in getattr(config, "TOP_GAINER_CHASE_GUARD_TIMEFRAMES", ("15m", "1h")))
    if tf not in allowed_tf:
        return None
    allowed_modes = tuple(
        str(x)
        for x in getattr(
            config,
            "TOP_GAINER_CHASE_GUARD_MODES",
            ("trend", "strong_trend", "impulse_speed", "impulse"),
        )
    )
    if mode not in allowed_modes:
        return None
    range_max = float(
        getattr(
            config,
            "TOP_GAINER_CHASE_GUARD_MAX_DAILY_RANGE_PCT",
            getattr(config, "AGENT_MAX_DAILY_RANGE_PCT", 14.0),
        )
    )
    if np.isfinite(daily_range) and daily_range > range_max:
        return f"top-gainer chase guard: daily_range {daily_range:.2f}% > {range_max:.2f}%"
    rsi_max = float(getattr(config, "TOP_GAINER_CHASE_GUARD_MAX_RSI", 76.0))
    rsi_range_min = float(getattr(config, "TOP_GAINER_CHASE_GUARD_RSI_RANGE_MIN_PCT", 8.0))
    if (
        np.isfinite(rsi)
        and np.isfinite(daily_range)
        and rsi > rsi_max
        and daily_range >= rsi_range_min
    ):
        return (
            f"top-gainer chase guard: RSI {rsi:.1f} > {rsi_max:.1f} "
            f"with daily_range {daily_range:.2f}% >= {rsi_range_min:.2f}%"
        )
    return None


def _candle_field(data: Any, name: str):
    if data is None:
        return None
    if isinstance(data, dict):
        return data.get(name)
    try:
        if hasattr(data, "dtype") and data.dtype.names and name in data.dtype.names:
            return data[name]
    except Exception:
        return None
    return None


def _local_day_start_utc_ms(ts_ms: int) -> int:
    dt_utc = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    dt_local = dt_utc.astimezone(LOCAL_TZ)
    start_local = datetime.combine(dt_local.date(), datetime.min.time(), tzinfo=LOCAL_TZ)
    return int(start_local.astimezone(timezone.utc).timestamp() * 1000)


def _intraday_change_pct_from_data(data: Any, i: int) -> float:
    try:
        t_arr = _candle_field(data, "t")
        c_arr = _candle_field(data, "c")
        o_arr = _candle_field(data, "o")
        if t_arr is None or c_arr is None or i < 0 or i >= len(c_arr):
            return 0.0
        ts = int(t_arr[i])
        day_start = _local_day_start_utc_ms(ts)
        start_idx = 0
        for j, raw_ts in enumerate(t_arr):
            if int(raw_ts) >= day_start:
                start_idx = min(i, j)
                break
        base_arr = o_arr if o_arr is not None else c_arr
        base = float(base_arr[start_idx])
        current = float(c_arr[i])
        if base <= 0 or not np.isfinite(base) or not np.isfinite(current):
            return 0.0
        return (current / base - 1.0) * 100.0
    except Exception:
        return 0.0


def _forecast_proxy_pct(
    *,
    today_change_pct: float,
    slope: float,
    adx: float,
    vol_x: float,
    rsi: float,
) -> float:
    upside = (
        max(0.0, today_change_pct) * 0.35
        + max(0.0, slope) * 1.8
        + max(0.0, adx - 18.0) * 0.06
        + max(0.0, vol_x - 1.0) * 0.45
    )
    downside = max(0.0, rsi - 70.0) * 0.20
    return max(-2.0, min(12.0, upside - downside))


def _ensure_report_move_features(
    report: CoinReport,
    *,
    data: Any,
    i: int,
    slope: float,
    adx: float,
    vol_x: float,
    rsi: float,
) -> tuple[float, float]:
    today_change = float(getattr(report, "today_change_pct", 0.0) or 0.0)
    if abs(today_change) < 1e-12:
        today_change = _intraday_change_pct_from_data(data, i)
        try:
            setattr(report, "today_change_pct", today_change)
        except Exception:
            pass
    forecast = float(getattr(report, "forecast_return_pct", 0.0) or 0.0)
    if abs(forecast) < 1e-12:
        forecast = _forecast_proxy_pct(
            today_change_pct=today_change,
            slope=slope,
            adx=adx,
            vol_x=vol_x,
            rsi=rsi,
        )
        try:
            setattr(report, "forecast_return_pct", forecast)
        except Exception:
            pass
    return today_change, forecast


def _top_gainer_objective_gate_reason(
    *,
    tf: str,
    mode: str,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    candidate_score: float,
    today_confirmed: bool,
) -> Optional[str]:
    if not getattr(config, "TOP_GAINER_OBJECTIVE_GATE_ENABLED", False):
        return None
    allowed_modes = tuple(
        str(x)
        for x in getattr(
            config,
            "TOP_GAINER_OBJECTIVE_GATE_MODES",
            ("breakout", "retest", "trend", "strong_trend", "impulse_speed", "impulse"),
        )
    )
    if allowed_modes and mode not in allowed_modes:
        return None
    if (
        today_confirmed
        and getattr(config, "TOP_GAINER_OBJECTIVE_ALLOW_CONFIRMED_LEADER", True)
    ):
        return None

    min_change = float(getattr(config, "TOP_GAINER_OBJECTIVE_MIN_INTRADAY_CHANGE_PCT", 0.35))
    if mode == "retest":
        min_change = float(getattr(config, "TOP_GAINER_OBJECTIVE_RETEST_MIN_INTRADAY_CHANGE_PCT", 0.75))
    elif mode in ("trend", "strong_trend", "impulse_speed", "impulse"):
        min_change = float(getattr(config, "TOP_GAINER_OBJECTIVE_MOMENTUM_MIN_INTRADAY_CHANGE_PCT", 1.0))

    strong_score = candidate_score >= float(getattr(config, "TOP_GAINER_OBJECTIVE_STRONG_SCORE_BYPASS", 115.0))
    strong_adx = adx >= float(getattr(config, "TOP_GAINER_OBJECTIVE_STRONG_ADX_BYPASS", 32.0))
    if strong_score and strong_adx and intraday_change_pct >= 0.0:
        return None

    if intraday_change_pct < min_change:
        return (
            f"top-gainer objective gate: intraday {intraday_change_pct:+.2f}% "
            f"< {min_change:.2f}%"
        )
    min_range = float(getattr(config, "TOP_GAINER_OBJECTIVE_MIN_DAILY_RANGE_PCT", 0.90))
    if daily_range < min_range:
        return f"top-gainer objective gate: daily_range {daily_range:.2f}% < {min_range:.2f}%"
    min_vol = float(getattr(config, "TOP_GAINER_OBJECTIVE_MIN_VOL_X", 1.20))
    if vol_x < min_vol:
        return f"top-gainer objective gate: vol_x {vol_x:.2f} < {min_vol:.2f}"
    min_adx = float(getattr(config, "TOP_GAINER_OBJECTIVE_MIN_ADX", 20.0))
    if adx < min_adx:
        return f"top-gainer objective gate: ADX {adx:.1f} < {min_adx:.1f}"
    return None


def _top_gainer_live_score(
    *,
    mode: str,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    rsi: float,
    ranker_info: Optional[Dict[str, float]],
) -> float:
    ranker_final_score = float((ranker_info or {}).get("final_score", 0.0))
    ranker_top_gainer_prob = float((ranker_info or {}).get("top_gainer_prob", 0.0))
    score = 0.0
    score += max(-8.0, min(45.0, intraday_change_pct * 6.0))
    score += max(0.0, min(18.0, daily_range * 1.1))
    score += max(0.0, min(14.0, (vol_x - 1.0) * 7.0))
    score += max(0.0, min(14.0, (adx - 18.0) * 0.7))
    score += max(-8.0, min(12.0, ranker_final_score * 6.0))
    score += max(0.0, min(18.0, ranker_top_gainer_prob * 45.0))
    if mode in ("impulse_speed", "impulse"):
        score += 5.0
    if mode == "retest":
        score += 1.5
    if mode == "breakout":
        score += 1.5
    if rsi > 76.0 and daily_range >= 8.0:
        score -= min(16.0, (rsi - 76.0) * 1.2 + (daily_range - 8.0) * 0.4)
    if daily_range > 25.0:
        score -= min(18.0, (daily_range - 25.0) * 0.6)
    if intraday_change_pct < -0.25:
        score -= 8.0
    return round(score, 4)


def _top_gainer_score_gate_reason(
    *,
    tf: str,
    mode: str,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    rsi: float,
    ranker_info: Optional[Dict[str, float]],
) -> Optional[str]:
    if not getattr(config, "TOP_GAINER_SCORE_GATE_ENABLED", False):
        return None
    allowed_modes = tuple(str(x) for x in getattr(config, "TOP_GAINER_SCORE_GATE_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return None
    score = _top_gainer_live_score(
        mode=mode,
        intraday_change_pct=intraday_change_pct,
        daily_range=daily_range,
        vol_x=vol_x,
        adx=adx,
        rsi=rsi,
        ranker_info=ranker_info,
    )
    min_score = _top_gainer_score_gate_min_for_mode(mode)
    if score >= min_score:
        return None
    return f"top-gainer score gate: score {score:.2f} < {min_score:.2f} for {tf} {mode}"


def _top_gainer_score_gate_min_for_mode(mode: str) -> float:
    mode_min_scores = getattr(config, "TOP_GAINER_SCORE_GATE_MODE_MIN_SCORE", {}) or {}
    try:
        return float(mode_min_scores.get(mode, getattr(config, "TOP_GAINER_SCORE_GATE_MIN_SCORE", 18.0)))
    except Exception:
        return float(getattr(config, "TOP_GAINER_SCORE_GATE_MIN_SCORE", 18.0))


async def _maybe_send_top_gainer_watch_alert(
    *,
    send: Callable[[str], Awaitable[None]],
    state: "MonitorState",
    sym: str,
    tf: str,
    mode: str,
    price: float,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    rsi: float,
    ranker_info: Optional[Dict[str, float]],
    reason: str,
    bar_ts: int,
) -> None:
    if not getattr(config, "TOP_GAINER_WATCH_ALERTS_ENABLED", False):
        return
    allowed_modes = tuple(str(x) for x in getattr(config, "TOP_GAINER_WATCH_ALERT_MODES", ("impulse_speed",)))
    if allowed_modes and mode not in allowed_modes:
        return
    score = _top_gainer_live_score(
        mode=mode,
        intraday_change_pct=intraday_change_pct,
        daily_range=daily_range,
        vol_x=vol_x,
        adx=adx,
        rsi=rsi,
        ranker_info=ranker_info,
    )
    min_score = _top_gainer_score_gate_min_for_mode(mode)
    if score >= min_score or score < float(getattr(config, "TOP_GAINER_WATCH_ALERT_MIN_SCORE", 30.0)):
        return
    day_key = _local_day_key(bar_ts)
    key = f"top_gainer_score|{sym}|{tf}|{mode}"
    logged = getattr(state, "watch_alert_logged", None)
    if logged is None:
        logged = {}
        setattr(state, "watch_alert_logged", logged)
    if logged.get(key) == day_key:
        return
    logged[key] = day_key
    await send(
        "WATCH ONLY - blocked top-gainer candidate\n\n"
        f"*{sym}*  `[{tf}]`  `{mode}`\n"
        f"Price: `{price:.6g}`\n"
        f"Top-gainer score: `{score:.2f}` / `{min_score:.2f}`\n"
        f"RSI: `{rsi:.1f}`  ADX: `{adx:.1f}`  Vol x: `{vol_x:.2f}`\n"
        f"Daily range: `{daily_range:.2f}%`\n"
        f"Blocked: `{reason}`\n"
        "No position opened."
    )


async def _maybe_send_top_gainer_score_gate_strong_alert(
    *,
    send: Callable[[str], Awaitable[None]],
    state: "MonitorState",
    sym: str,
    tf: str,
    mode: str,
    price: float,
    candidate_score: float,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    rsi: float,
    ranker_info: Optional[Dict[str, float]],
    reason: str,
    bar_ts: int,
) -> None:
    if not bool(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERTS_ENABLED", False)):
        return
    live_score = _top_gainer_live_score(
        mode=mode,
        intraday_change_pct=intraday_change_pct,
        daily_range=daily_range,
        vol_x=vol_x,
        adx=adx,
        rsi=rsi,
        ranker_info=ranker_info,
    )
    min_score = _top_gainer_score_gate_min_for_mode(mode)
    deficit = float(min_score) - float(live_score)
    if float(candidate_score) < float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MIN_CANDIDATE_SCORE", 100.0)):
        return
    if float(live_score) < float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MIN_LIVE_SCORE", 30.0)):
        return
    if deficit < 0.0 or deficit > float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MAX_DEFICIT", 2.0)):
        return
    key = f"top_gainer_score_strong|{sym}|{tf}|{mode}"
    logged = getattr(state, "score_gate_alert_logged", None)
    if logged is None:
        logged = {}
        setattr(state, "score_gate_alert_logged", logged)
    if logged.get(key) == int(bar_ts):
        return
    logged[key] = int(bar_ts)
    await send(
        "🟡 *РАННИЙ СИГНАЛ РОСТА* — STRONG SIGNAL\n\n"
        f"*{sym}*  `[{tf}]`  `{mode}`\n"
        f"💰 Цена: `{price:.6g}`\n"
        f"Candidate score: `{float(candidate_score):.1f}`\n"
        f"Top-gainer score: `{float(live_score):.2f}` / `{float(min_score):.2f}` "
        f"(deficit / не хватает `{float(deficit):.2f}`)\n"
        f"RSI: `{rsi:.1f}`  ADX: `{adx:.1f}`  Vol x: `{vol_x:.2f}`\n"
        f"Дневной диапазон: `{daily_range:.2f}%`  Внутри дня: `{intraday_change_pct:+.2f}%`\n"
        f"Блокировка BUY: `{reason}`\n"
        "Бот увидел возможное начало движения; автоматическая позиция не открыта."
    )


async def _maybe_send_top_gainer_chase_guard_alert(
    *,
    send: Callable[[str], Awaitable[None]],
    state: "MonitorState",
    sym: str,
    tf: str,
    mode: str,
    price: float,
    candidate_score: float,
    intraday_change_pct: float,
    daily_range: float,
    vol_x: float,
    adx: float,
    rsi: float,
    ranker_info: Optional[Dict[str, float]],
    reason: str,
    bar_ts: int,
) -> None:
    if not bool(getattr(config, "TOP_GAINER_CHASE_GUARD_ALERTS_ENABLED", False)):
        return
    live_score = _top_gainer_live_score(
        mode=mode,
        intraday_change_pct=intraday_change_pct,
        daily_range=daily_range,
        vol_x=vol_x,
        adx=adx,
        rsi=rsi,
        ranker_info=ranker_info,
    )
    if float(candidate_score) < float(getattr(config, "TOP_GAINER_CHASE_GUARD_ALERT_MIN_CANDIDATE_SCORE", 100.0)):
        return
    if float(live_score) < float(getattr(config, "TOP_GAINER_CHASE_GUARD_ALERT_MIN_LIVE_SCORE", 34.0)):
        return
    day_key = _local_day_key(bar_ts)
    key = f"top_gainer_chase|{sym}|{tf}|{mode}"
    logged = getattr(state, "chase_guard_alert_logged", None)
    if logged is None:
        logged = {}
        setattr(state, "chase_guard_alert_logged", logged)
    if logged.get(key) == day_key:
        return
    logged[key] = day_key
    await send(
        "STRONG SIGNAL - entry blocked by chase guard\n\n"
        f"*{sym}*  `[{tf}]`  `{mode}`\n"
        f"Price: `{price:.6g}`\n"
        f"Candidate score: `{float(candidate_score):.1f}`\n"
        f"Top-gainer score: `{float(live_score):.2f}`\n"
        f"RSI: `{rsi:.1f}`  ADX: `{adx:.1f}`  Vol x: `{vol_x:.2f}`\n"
        f"Daily range: `{daily_range:.2f}%`  Intraday: `{intraday_change_pct:+.2f}%`\n"
        f"Blocked: `{reason}`\n"
        "Signal delivered; no position opened automatically."
    )


async def _maybe_send_open_cluster_cap_watch_alert(
    *,
    send: Callable[[str], Awaitable[None]],
    state: "MonitorState",
    sym: str,
    tf: str,
    mode: str,
    price: float,
    candidate_score: float,
    score_floor: float,
    reason: str,
    bar_ts: int,
) -> None:
    if not bool(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_WATCH_ALERTS_ENABLED", False)):
        return
    bucket = _signal_cluster_bucket(tf, mode)
    allowed_buckets = tuple(
        str(x) for x in getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_WATCH_ALERT_BUCKETS", ())
    )
    if allowed_buckets and bucket not in allowed_buckets:
        return
    min_score = float(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_WATCH_ALERT_MIN_SCORE", 80.0))
    if float(candidate_score) < min_score:
        return
    day_key = _local_day_key(bar_ts)
    key = f"open_cluster_cap|{sym}|{tf}|{mode}|{bucket}"
    logged = getattr(state, "cluster_cap_alert_logged", None)
    if logged is None:
        logged = {}
        setattr(state, "cluster_cap_alert_logged", logged)
    if logged.get(key) == day_key:
        return
    logged[key] = day_key
    await send(
        "STRONG SIGNAL - auto-entry blocked by cluster cap\n\n"
        f"*{sym}*  `[{tf}]`  `{mode}`\n"
        f"Bucket: `{bucket}`\n"
        f"Price: `{price:.6g}`\n"
        f"Candidate score: `{float(candidate_score):.1f}` / floor `{float(score_floor):.1f}`\n"
        f"Blocked: `{reason}`\n"
        "Signal delivered; no position opened automatically."
    )


def _claim_blocked_learning_label(
    state: "MonitorState",
    *,
    sym: str,
    tf: str,
    label_type: str,
    bar_ts: int,
) -> bool:
    key = f"{label_type}|{sym}|{tf}"
    if state.blocked_learning_logged.get(key) == int(bar_ts):
        return False
    state.blocked_learning_logged[key] = int(bar_ts)
    return True


def _continuation_profit_lock_active(
    *,
    tf: str,
    mode: str,
    entry_rsi: float,
    bars_elapsed: int,
    current_pnl: float,
    predictions: Dict[int, Optional[bool]],
) -> bool:
    if not getattr(config, "CONTINUATION_PROFIT_LOCK_ENABLED", False):
        return False
    allowed_tf = tuple(getattr(config, "CONTINUATION_PROFIT_LOCK_TF", ("1h",)))
    if tf not in allowed_tf:
        return False
    allowed_modes = tuple(
        getattr(
            config,
            "CONTINUATION_PROFIT_LOCK_MODES",
            ("trend", "alignment", "impulse_speed", "strong_trend", "impulse"),
        )
    )
    if mode not in allowed_modes:
        return False
    if bars_elapsed < int(getattr(config, "CONTINUATION_PROFIT_LOCK_MIN_BARS", 3)):
        return False
    entry_rsi_min = float(getattr(config, "CONTINUATION_PROFIT_LOCK_ENTRY_RSI_MIN", 70.0))
    continuation_pnl_min = float(
        getattr(config, "CONTINUATION_PROFIT_LOCK_CONTINUATION_PNL_PCT", 0.60)
    )
    if entry_rsi < entry_rsi_min and current_pnl < continuation_pnl_min:
        return False
    if predictions.get(3) is True:
        return True
    return current_pnl >= float(getattr(config, "CONTINUATION_PROFIT_LOCK_ACTIVATE_PNL_PCT", 0.20))


def _continuation_micro_exit_reason(
    *,
    tf: str,
    mode: str,
    bars_elapsed: int,
    data_15m: np.ndarray,
    feat_15m: dict,
) -> Optional[str]:
    if not getattr(config, "CONTINUATION_MICRO_EXIT_ENABLED", False):
        return None
    allowed_tf = tuple(getattr(config, "CONTINUATION_MICRO_EXIT_TF", ("1h",)))
    if tf not in allowed_tf:
        return None
    allowed_modes = tuple(
        getattr(
            config,
            "CONTINUATION_MICRO_EXIT_MODES",
            ("trend", "alignment", "impulse_speed", "strong_trend", "impulse"),
        )
    )
    if mode not in allowed_modes:
        return None
    if bars_elapsed < int(getattr(config, "CONTINUATION_MICRO_EXIT_MIN_BARS", 3)):
        return None
    idx = len(data_15m["c"]) - 2
    neg_bars = int(getattr(config, "CONTINUATION_MICRO_EXIT_MACD_NEG_BARS", 4))
    if idx < neg_bars - 1:
        return None
    macd_hist = feat_15m["macd_hist"]
    for j in range(idx - neg_bars + 1, idx + 1):
        if not np.isfinite(macd_hist[j]) or macd_hist[j] >= 0:
            return None
    close_15m = float(data_15m["c"][idx])
    ema20_15m = float(feat_15m["ema_fast"][idx]) if np.isfinite(feat_15m["ema_fast"][idx]) else np.nan
    rsi_15m = float(feat_15m["rsi"][idx]) if np.isfinite(feat_15m["rsi"][idx]) else np.nan
    if not all(np.isfinite([close_15m, ema20_15m, rsi_15m])):
        return None
    if rsi_15m > float(getattr(config, "CONTINUATION_MICRO_EXIT_RSI_MAX", 72.0)):
        return None
    if _time_block_price_edge_pct(price=close_15m, ema20=ema20_15m) > float(
        getattr(config, "CONTINUATION_MICRO_EXIT_PRICE_EDGE_MAX_PCT", 0.50)
    ):
        return None
    return f"15m micro-weakness after profit-lock: MACD<0 {neg_bars} bars, RSI {rsi_15m:.1f}"


def _short_mode_profit_lock_active(
    *,
    tf: str,
    mode: str,
    bars_elapsed: int,
    current_pnl: float,
    predictions: Dict[int, Optional[bool]],
) -> bool:
    if not getattr(config, "SHORT_MODE_PROFIT_LOCK_ENABLED", False):
        return False
    allowed_tf = tuple(getattr(config, "SHORT_MODE_PROFIT_LOCK_TF", ("15m",)))
    if tf not in allowed_tf:
        return False
    allowed_modes = tuple(getattr(config, "SHORT_MODE_PROFIT_LOCK_MODES", ("breakout", "retest")))
    if mode not in allowed_modes:
        return False
    if bars_elapsed < int(getattr(config, "SHORT_MODE_PROFIT_LOCK_MIN_BARS", 2)):
        return False
    if predictions.get(3) is True:
        return True
    return current_pnl >= float(getattr(config, "SHORT_MODE_PROFIT_LOCK_ACTIVATE_PNL_PCT", 0.30))


def _bump_time_block_streak(
    state: "MonitorState",
    *,
    sym: str,
    tf: str,
    mode: str,
    bar_ts: int,
) -> int:
    key = f"{sym}|{tf}"
    prev = state.time_block_streaks.get(key)
    bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
    if (
        prev
        and prev.get("mode") == mode
        and int(bar_ts) <= int(prev.get("bar_ts", 0)) + bar_ms * 2
    ):
        count = int(prev.get("count", 0)) + 1
    else:
        count = 1
    state.time_block_streaks[key] = {"mode": mode, "bar_ts": int(bar_ts), "count": count}
    return count


def _clear_time_block_streak(state: "MonitorState", *, sym: str, tf: str) -> None:
    state.time_block_streaks.pop(f"{sym}|{tf}", None)


def _remember_time_block(
    state: "MonitorState",
    *,
    sym: str,
    tf: str,
    mode: str,
    bar_ts: int,
) -> None:
    state.time_block_recent[sym] = {"tf": tf, "mode": mode, "bar_ts": int(bar_ts)}


def _time_block_retest_bonus(
    state: "MonitorState",
    *,
    sym: str,
    tf: str,
    mode: str,
    current_bar_ts: int,
    is_bull_day: bool,
) -> float:
    if mode != "retest" or is_bull_day:
        return 0.0
    recent = state.time_block_recent.get(sym)
    if not recent or str(recent.get("tf")) != tf:
        return 0.0
    grace_bars = int(getattr(config, "TIME_BLOCK_RETEST_GRACE_BARS", 0))
    if grace_bars <= 0:
        return 0.0
    bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
    blocked_ts = int(recent.get("bar_ts", 0))
    if blocked_ts <= 0:
        state.time_block_recent.pop(sym, None)
        return 0.0
    if current_bar_ts <= blocked_ts:
        return 0.0
    if current_bar_ts - blocked_ts > grace_bars * bar_ms:
        state.time_block_recent.pop(sym, None)
        return 0.0
    return float(getattr(config, "TIME_BLOCK_RETEST_SCORE_BONUS", 0.0))


def _is_weak_exit_reason(reason: Optional[str]) -> bool:
    return bool(reason) and "WEAK:" in str(reason)


def _min_weak_exit_bars(mode: Optional[str]) -> int:
    mode_name = str(mode or "")
    if mode_name == "impulse_speed":
        return int(getattr(config, "MIN_WEAK_EXIT_BARS_IMPULSE_SPEED", getattr(config, "MIN_WEAK_EXIT_BARS", 2)))
    if mode_name == "retest":
        return int(getattr(config, "MIN_WEAK_EXIT_BARS_RETEST", getattr(config, "MIN_WEAK_EXIT_BARS", 2)))
    if mode_name == "breakout":
        return int(getattr(config, "MIN_WEAK_EXIT_BARS_BREAKOUT", getattr(config, "MIN_WEAK_EXIT_BARS", 2)))
    if mode_name == "trend":
        return int(getattr(config, "MIN_WEAK_EXIT_BARS_TREND", getattr(config, "MIN_WEAK_EXIT_BARS", 2)))
    return int(getattr(config, "MIN_WEAK_EXIT_BARS", 2))


def _trend_hold_weak_exit_active(
    *,
    pos: "OpenPosition",
    feat: dict,
    idx: int,
    close_now: float,
    current_pnl: float,
    tf: str,
) -> bool:
    if not getattr(config, "TREND_HOLD_WEAK_EXIT_ENABLED", False):
        return False
    if tf not in tuple(getattr(config, "TREND_HOLD_WEAK_EXIT_TF", ("15m",))):
        return False
    if str(getattr(pos, "signal_mode", "")) not in tuple(
        getattr(config, "TREND_HOLD_WEAK_EXIT_MODES", ("impulse_speed", "trend", "alignment"))
    ):
        return False
    if int(getattr(pos, "bars_elapsed", 0)) < int(getattr(config, "TREND_HOLD_WEAK_EXIT_MIN_BARS", 5)):
        return False
    if current_pnl < float(getattr(config, "TREND_HOLD_WEAK_EXIT_MIN_PNL_PCT", 0.75)):
        return False
    if float(getattr(pos, "candidate_score_at_entry", 0.0)) < float(
        getattr(config, "TREND_HOLD_WEAK_EXIT_MIN_ENTRY_SCORE", 70.0)
    ):
        return False

    ema20_arr = feat.get("ema_fast")
    ema50_arr = feat.get("ema_slow")
    ema200_arr = feat.get("ema200")
    adx_arr = feat.get("adx")
    slope_arr = feat.get("slope")
    if any(arr is None or idx >= len(arr) for arr in (ema20_arr, ema50_arr, ema200_arr, adx_arr, slope_arr)):
        return False

    ema20 = float(ema20_arr[idx])
    ema50 = float(ema50_arr[idx])
    ema200 = float(ema200_arr[idx])
    adx = float(adx_arr[idx])
    slope = float(slope_arr[idx])
    if not all(np.isfinite(v) for v in (ema20, ema50, ema200, adx, slope, close_now)):
        return False
    if close_now < ema20:
        return False
    if not (ema20 >= ema50 >= ema200):
        return False
    if adx < float(getattr(config, "TREND_HOLD_WEAK_EXIT_MIN_ADX", 24.0)):
        return False
    if slope < float(getattr(config, "TREND_HOLD_WEAK_EXIT_MIN_SLOPE_PCT", 0.10)):
        return False
    return True


def _apply_trend_hold_weak_exit_override(
    *,
    pos: "OpenPosition",
    feat: dict,
    idx: int,
    close_now: float,
    current_pnl: float,
    tf: str,
) -> bool:
    if not _trend_hold_weak_exit_active(
        pos=pos,
        feat=feat,
        idx=idx,
        close_now=close_now,
        current_pnl=current_pnl,
        tf=tf,
    ):
        return False
    atr_arr = feat.get("atr")
    if atr_arr is None or idx >= len(atr_arr) or not np.isfinite(atr_arr[idx]):
        return False
    atr_now = float(atr_arr[idx])
    if atr_now <= 0:
        return False
    tight_k = min(
        float(getattr(pos, "trail_k", 2.0)),
        float(getattr(config, "TREND_HOLD_WEAK_EXIT_TIGHTEN_ATR_K", 1.4)),
    )
    new_trail = close_now - tight_k * atr_now
    if new_trail > float(getattr(pos, "trail_stop", 0.0)):
        pos.trail_stop = new_trail
    return True


def _cooldown_bars_after_exit(
    mode: str,
    reason: Optional[str],
    *,
    tf: Optional[str] = None,
    pnl_pct: Optional[float] = None,
) -> int:
    base = int(getattr(config, "COOLDOWN_BARS", 8))
    if (
        getattr(config, "PROFITABLE_WEAK_EXIT_SKIP_COOLDOWN", False)
        and _is_weak_exit_reason(reason)
        and pnl_pct is not None
        and pnl_pct >= float(getattr(config, "PROFITABLE_WEAK_EXIT_COOLDOWN_PNL_MIN", 0.0))
        and (tf is None or tf in tuple(getattr(config, "PROFITABLE_WEAK_EXIT_TF", ("1h",))))
    ):
        return 0
    if _is_weak_exit_reason(reason) and mode in ("trend", "alignment"):
        base = max(base, int(getattr(config, "WEAK_REENTRY_COOLDOWN_BARS", base)))
    return signal_quality_feedback.effective_cooldown_bars(
        base,
        mode=mode,
        reason=reason,
        tf=tf,
        pnl_pct=pnl_pct,
    )


def _exit_reason_bucket(reason: Optional[str]) -> str:
    text = str(reason or "").lower()
    if not text:
        return "unknown"
    if "weak:" in text:
        return "weak"
    if "atr" in text or "trail" in text or "трейл" in text:
        return "atr_trail"
    if "ema20" in text or "ema" in text:
        return "ema_break"
    if "stop" in text or "стоп" in text:
        return "stop_loss_or_trail"
    if "rsi" in text:
        return "rsi"
    if "time" in text or "время" in text:
        return "time_exit"
    return "other"


def _suspicious_reentry_exit_score(
    *,
    mode: str,
    reason: Optional[str],
    current_pnl: float,
    max_favorable_pct: float,
    bars_held: int,
) -> float:
    score = 0.0
    bucket = _exit_reason_bucket(reason)
    if bucket in {"weak", "stop_loss_or_trail", "atr_trail"}:
        score += 0.24
    if bucket == "weak":
        score += 0.08
    if mode in {"trend", "strong_trend", "impulse_speed", "alignment"}:
        score += 0.16
    if max_favorable_pct >= 3.0:
        score += 0.18
    elif max_favorable_pct >= 1.5:
        score += 0.10
    giveback_now = max(0.0, max_favorable_pct - current_pnl)
    if giveback_now >= 1.5:
        score += 0.14
    elif giveback_now >= 0.5:
        score += 0.07
    if current_pnl > 0.0:
        score += 0.08
    if bars_held <= int(getattr(config, "EXIT_DISCRIMINATOR_EARLY_BARS", 6)):
        score += 0.10
    return round(min(score, 1.0), 4)


def _suspicious_reentry_candidate_ok(
    *,
    mode: str,
    candidate_score: float,
    adx: float,
) -> bool:
    if mode not in {"trend", "strong_trend", "impulse_speed", "alignment", "trend_start", "retest", "breakout"}:
        return False
    if candidate_score < float(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_MIN_CANDIDATE_SCORE", 38.0)):
        return False
    if adx < float(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_MIN_ADX", 18.0)):
        return False
    return True


def _fast_loss_ema_exit_reason(
    *,
    tf: str,
    mode: str,
    bars_elapsed: int,
    current_pnl: float,
    close_now: float,
    ema20: float,
    rsi: float,
) -> Optional[str]:
    if not getattr(config, "FAST_LOSS_EMA_EXIT_ENABLED", False):
        return None
    if tf not in tuple(getattr(config, "FAST_LOSS_EMA_EXIT_TF", ("15m",))):
        return None
    if mode not in tuple(getattr(config, "FAST_LOSS_EMA_EXIT_MODES", ("retest", "alignment", "trend", "breakout"))):
        return None
    if bars_elapsed < int(getattr(config, "FAST_LOSS_EMA_EXIT_MIN_BARS", 1)):
        return None
    if not np.isfinite(ema20) or close_now >= ema20:
        return None
    if current_pnl > float(getattr(config, "FAST_LOSS_EMA_EXIT_PNL_MAX", 0.0)):
        return None
    if not np.isfinite(rsi) or rsi > float(getattr(config, "FAST_LOSS_EMA_EXIT_RSI_MAX", 55.0)):
        return None
    return f"первое закрытие ниже EMA20 ({ema20:.6g}) в убыточной сделке"


def _time_exit_should_wait(feat: dict, idx: int, close_now: float) -> bool:
    if not getattr(config, "TIME_EXIT_TREND_CONTINUATION_ENABLED", False):
        return False
    ema20_arr = feat.get("ema20", feat.get("ema_fast"))
    ema20 = float(ema20_arr[idx]) if ema20_arr is not None and np.isfinite(ema20_arr[idx]) else np.nan
    slope_arr = feat.get("ema20_slope", feat.get("slope"))
    slope = float(slope_arr[idx]) if slope_arr is not None and np.isfinite(slope_arr[idx]) else np.nan
    rsi = float(feat["rsi"][idx]) if np.isfinite(feat["rsi"][idx]) else np.nan
    macd_hist_arr = feat.get("macd_hist")
    macd_hist = float(macd_hist_arr[idx]) if macd_hist_arr is not None and np.isfinite(macd_hist_arr[idx]) else np.nan
    if bool(getattr(config, "TIME_EXIT_CONTINUE_CLOSE_ABOVE_EMA20", True)):
        if not np.isfinite(ema20) or close_now < ema20:
            return False
    if not np.isfinite(slope) or slope < float(getattr(config, "TIME_EXIT_CONTINUE_SLOPE_MIN", 0.0)):
        return False
    if not np.isfinite(rsi) or rsi < float(getattr(config, "TIME_EXIT_CONTINUE_RSI_MIN", 50.0)):
        return False
    if np.isfinite(macd_hist) and macd_hist < float(getattr(config, "TIME_EXIT_CONTINUE_MACD_HIST_MIN", 0.0)):
        return False
    return True


def _post_entry_quality_recheck_reason(
    pos: "OpenPosition",
    feat: dict,
    i: int,
) -> Optional[str]:
    if not getattr(config, "ENTRY_QUALITY_RECHECK_ENABLED", False):
        return None
    mode = str(getattr(pos, "signal_mode", "trend"))
    if mode not in tuple(getattr(config, "ENTRY_QUALITY_RECHECK_MODES", ())):
        return None
    if int(getattr(pos, "bars_elapsed", 0)) > int(getattr(config, "ENTRY_QUALITY_RECHECK_MAX_BARS", 0)):
        return None

    marker_set = tuple(str(x).lower() for x in getattr(config, "ENTRY_QUALITY_RECHECK_REASON_MARKERS", ()))
    if not marker_set:
        return None

    if mode == "alignment":
        ok, reason = check_alignment_conditions(feat, i, tf=str(getattr(pos, "tf", "")))
    else:
        return None

    if ok or not reason:
        return None

    reason_lc = str(reason).lower()
    if not any(marker in reason_lc for marker in marker_set):
        return None
    return f"WEAK: quality recheck failed - {reason}"


def _ranker_position_cleanup_reason(
    pos: "OpenPosition",
    feat: dict,
    i: int,
    *,
    close_now: float,
) -> Optional[str]:
    if not getattr(config, "RANKER_POSITION_CLEANUP_ENABLED", False):
        return None

    tf = str(getattr(pos, "tf", ""))
    mode = str(getattr(pos, "signal_mode", ""))
    bars_elapsed = int(getattr(pos, "bars_elapsed", 0))
    ranker_final = float(getattr(pos, "ranker_final_score", 0.0))
    ranker_ev = float(getattr(pos, "ranker_ev", 0.0))
    top_gainer_prob = float(getattr(pos, "ranker_top_gainer_prob", 0.0))
    capture_ratio_pred = float(getattr(pos, "ranker_capture_ratio_pred", 0.0))
    quality_proba = float(getattr(pos, "ranker_quality_proba", 0.0))
    current_pnl = pos.pnl_pct(float(close_now))
    ema20_arr = feat.get("ema20", feat.get("ema_fast"))
    ema20_now = (
        float(ema20_arr[i])
        if ema20_arr is not None and i < len(ema20_arr) and np.isfinite(ema20_arr[i])
        else np.nan
    )

    if (
        tf == "15m"
        and mode in tuple(str(x) for x in getattr(config, "RANKER_POSITION_CLEANUP_15M_MODES", ("impulse_speed",)))
    ):
        horizon_bars = max((int(h) for h in (getattr(pos, "prediction_horizons", ()) or (0,))), default=0)
        min_bars = max(
            int(getattr(config, "RANKER_POSITION_CLEANUP_15M_MIN_BARS", 8)),
            horizon_bars,
        )
        if bars_elapsed < min_bars:
            return None
        below_ema20 = bool(np.isfinite(ema20_now) and close_now < ema20_now)
        if (
            ranker_final <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_FINAL_MAX", -0.50))
            and ranker_ev <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_EV_MAX", -0.60))
            and top_gainer_prob <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_TOP_GAINER_MAX", 0.28))
            and capture_ratio_pred <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_CAPTURE_MAX", 0.05))
        ):
            require_below_ema20 = bool(getattr(config, "RANKER_POSITION_CLEANUP_15M_REQUIRE_BELOW_EMA20", True))
            if (not require_below_ema20) or below_ema20:
                return (
                    f"ranker cleanup: stale 15m {mode} "
                    f"(final {ranker_final:.2f}, EV {ranker_ev:.2f}, TG {top_gainer_prob:.2f}, "
                    f"CAP {capture_ratio_pred:.2f}, close<EMA20)"
                )
        if (
            getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_ENABLED", False)
            and bars_elapsed >= max(min_bars, horizon_bars)
            and ranker_final <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_FINAL_MAX", -0.60))
            and ranker_ev <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_EV_MAX", -0.70))
            and quality_proba <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_QUALITY_MAX", 0.50))
            and top_gainer_prob <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_TOP_GAINER_MAX", 0.26))
            and capture_ratio_pred <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_CAPTURE_MAX", 0.05))
            and current_pnl <= float(getattr(config, "RANKER_POSITION_CLEANUP_15M_PROACTIVE_PNL_MAX", 1.25))
        ):
            return (
                f"ranker cleanup: stale 15m {mode} after fast horizons "
                f"(final {ranker_final:.2f}, EV {ranker_ev:.2f}, Q {quality_proba:.2f}, "
                f"TG {top_gainer_prob:.2f}, CAP {capture_ratio_pred:.2f}, pnl {current_pnl:+.2f}%)"
            )

    if (
        tf == "1h"
        and getattr(config, "RANKER_POSITION_CLEANUP_1H_RETEST_ENABLED", False)
        and mode == "retest"
    ):
        if bars_elapsed < int(getattr(config, "RANKER_POSITION_CLEANUP_1H_RETEST_MIN_BARS", 3)):
            return None
        pred3 = getattr(pos, "predictions", {}).get(3)
        below_ema20 = bool(np.isfinite(ema20_now) and close_now < ema20_now)
        if not (pred3 is False or below_ema20):
            return None
        if (
            ranker_final <= float(getattr(config, "RANKER_POSITION_CLEANUP_1H_RETEST_FINAL_MAX", -1.50))
            and quality_proba <= float(getattr(config, "RANKER_POSITION_CLEANUP_1H_RETEST_QUALITY_MAX", 0.35))
            and current_pnl <= float(getattr(config, "RANKER_POSITION_CLEANUP_1H_RETEST_PNL_MAX", 0.50))
        ):
            return (
                f"ranker cleanup: weak 1h retest "
                f"(final {ranker_final:.2f}, Q {quality_proba:.2f}, pnl {current_pnl:+.2f}%)"
            )
    return None


def _entry_signal_score(
    *,
    mode: str,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
) -> float:
    price_edge = max(0.0, ((price / ema20) - 1.0) * 100.0) if ema20 > 0 else 0.0
    range_room = max(0.0, 10.0 - daily_range)
    rsi_balance = max(0.0, 20.0 - abs(rsi - 60.0))
    return (
        _signal_priority(mode) * 10.0 +
        max(0.0, slope) * 25.0 +
        max(0.0, adx - 15.0) * 0.6 +
        max(0.0, vol_x) * 2.5 +
        price_edge * 2.0 +
        range_room * 0.2 +
        rsi_balance * 0.05
    )


def _top_mover_score_bonus(today_change_pct: float) -> float:
    if not getattr(config, "TOP_MOVER_SCORE_ENABLED", False):
        return 0.0
    min_move = float(getattr(config, "TOP_MOVER_MIN_DAY_CHANGE_PCT", 1.5))
    cap_move = float(getattr(config, "TOP_MOVER_DAY_CHANGE_CAP_PCT", 8.0))
    if today_change_pct <= min_move:
        return 0.0
    capped_move = min(today_change_pct, cap_move)
    return max(0.0, capped_move - min_move) * float(getattr(config, "TOP_MOVER_SCORE_WEIGHT", 1.6))


def _forecast_return_score_bonus(forecast_return_pct: float) -> float:
    if forecast_return_pct >= 0:
        return forecast_return_pct * float(getattr(config, "FORECAST_RETURN_SCORE_WEIGHT", 18.0))
    return forecast_return_pct * float(getattr(config, "FORECAST_RETURN_NEGATIVE_WEIGHT", 10.0))


async def _four_h_context_score(session: aiohttp.ClientSession, sym: str) -> tuple[float, str]:
    if not bool(getattr(config, "FOUR_H_CONTEXT_SCORE_ENABLED", True)):
        return 0.0, "disabled"
    try:
        data = await fetch_klines(session, sym, "4h", limit=120)
        c = data["c"].astype(float)
        if len(c) < 60:
            return 0.0, "4h_insufficient"
        feat = compute_features(data["o"], data["h"], data["l"], c, data["v"])
        i = len(c) - 2
        price = float(c[i])
        ema20 = float(feat["ema_fast"][i]) if np.isfinite(feat["ema_fast"][i]) else 0.0
        ema50 = float(feat["ema_slow"][i]) if np.isfinite(feat["ema_slow"][i]) else 0.0
        slope = float(feat["slope"][i]) if np.isfinite(feat["slope"][i]) else 0.0
        rsi = float(feat["rsi"][i]) if np.isfinite(feat["rsi"][i]) else 50.0
        vol_x = float(feat["vol_x"][i]) if np.isfinite(feat["vol_x"][i]) else 0.0
        macd_hist = float(feat["macd_hist"][i]) if np.isfinite(feat["macd_hist"][i]) else 0.0
        greens = sum(1 for j in range(max(0, i - 2), i + 1) if float(data["c"][j]) > float(data["o"][j]))

        score = 0.0
        score += 2.0 if price > ema20 > 0 else -1.5
        score += 1.2 if price > ema50 > 0 else -0.8
        score += 1.3 if ema20 > ema50 > 0 else -0.8
        score += max(-3.0, min(3.0, slope * 1.6))
        score += 0.8 * greens
        score += 1.0 if macd_hist > 0 else -1.0
        if 45.0 <= rsi <= 68.0:
            score += 0.8
        elif rsi < 42.0 or rsi > 75.0:
            score -= 0.8
        score += 0.5 if vol_x >= 0.8 else -0.5
        score = max(
            float(getattr(config, "FOUR_H_CONTEXT_MAX_PENALTY", -6.0)),
            min(float(getattr(config, "FOUR_H_CONTEXT_MAX_BONUS", 8.0)), score),
        )
        if score >= 4.0:
            label = "4h_bull_context"
        elif score >= 1.0:
            label = "4h_recovery_context"
        elif score <= -2.0:
            label = "4h_weak_context"
        else:
            label = "4h_neutral_context"
        return round(score, 4), label
    except Exception as exc:
        log.debug("4h context score failed for %s: %s", sym, exc)
        return 0.0, "4h_error"


def _entry_score_floor(tf: str) -> float:
    if tf == "1h":
        return float(getattr(config, "ENTRY_SCORE_MIN_1H", 0.0))
    return float(getattr(config, "ENTRY_SCORE_MIN_15M", 0.0))


def _entry_score_borderline_bypass_ok(
    *,
    tf: str,
    mode: str,
    candidate_score: float,
    min_score: float,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
) -> bool:
    if not getattr(config, "ENTRY_SCORE_BORDERLINE_BYPASS_ENABLED", False):
        return False
    if tf == "1h" and not getattr(config, "ENTRY_SCORE_BORDERLINE_ALLOW_1H", False):
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "ENTRY_SCORE_BORDERLINE_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return False
    max_deficit = float(
        getattr(
            config,
            "ENTRY_SCORE_BORDERLINE_MAX_DEFICIT_1H" if tf == "1h" else "ENTRY_SCORE_BORDERLINE_MAX_DEFICIT_15M",
            0.0,
        )
    )
    if candidate_score < (min_score - max_deficit):
        return False
    if ema20 <= 0:
        return False
    price_edge = ((price / ema20) - 1.0) * 100.0
    if price_edge > float(getattr(config, "ENTRY_SCORE_BORDERLINE_PRICE_EDGE_MAX_PCT", 2.8)):
        return False
    if slope < float(getattr(config, "ENTRY_SCORE_BORDERLINE_SLOPE_MIN", 0.35)):
        return False
    if adx < float(getattr(config, "ENTRY_SCORE_BORDERLINE_ADX_MIN", 28.0)):
        return False
    if vol_x < float(getattr(config, "ENTRY_SCORE_BORDERLINE_VOL_MIN", 1.2)):
        return False
    if daily_range > float(getattr(config, "ENTRY_SCORE_BORDERLINE_DAILY_RANGE_MAX", 6.5)):
        return False
    if rsi < float(getattr(config, "ENTRY_SCORE_BORDERLINE_RSI_MIN", 52.0)):
        return False
    if rsi > float(getattr(config, "ENTRY_SCORE_BORDERLINE_RSI_MAX", 74.5)):
        return False
    return True


def _entry_score_continuation_bypass_ok(
    *,
    tf: str,
    mode: str,
    candidate_score: float,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
    continuation_profile: bool,
    is_bull_day: bool,
) -> bool:
    if not getattr(config, "ENTRY_SCORE_CONTINUATION_BYPASS_ENABLED", False):
        return False
    if tf != "1h" or not getattr(config, "ENTRY_SCORE_CONTINUATION_1H_ENABLED", False):
        return False
    if not continuation_profile:
        return False
    if getattr(config, "ENTRY_SCORE_CONTINUATION_REQUIRE_BULL_DAY", True) and not is_bull_day:
        return False
    allowed_modes = tuple(str(x) for x in getattr(config, "ENTRY_SCORE_CONTINUATION_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return False
    if candidate_score < float(getattr(config, "ENTRY_SCORE_CONTINUATION_SCORE_MIN_1H", 42.0)):
        return False
    if ema20 <= 0:
        return False
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    if price_edge > float(getattr(config, "ENTRY_SCORE_CONTINUATION_PRICE_EDGE_MAX_PCT", 2.0)):
        return False
    if slope < float(getattr(config, "ENTRY_SCORE_CONTINUATION_SLOPE_MIN", 0.30)):
        return False
    if adx < float(getattr(config, "ENTRY_SCORE_CONTINUATION_ADX_MIN", 16.0)):
        return False
    if vol_x < float(getattr(config, "ENTRY_SCORE_CONTINUATION_VOL_MIN", 0.90)):
        return False
    if daily_range > float(getattr(config, "ENTRY_SCORE_CONTINUATION_DAILY_RANGE_MAX", 8.5)):
        return False
    if rsi < float(getattr(config, "ENTRY_SCORE_CONTINUATION_RSI_MIN", 54.0)):
        return False
    if rsi > float(getattr(config, "ENTRY_SCORE_CONTINUATION_RSI_MAX", 72.0)):
        return False
    return True


def _retest_1h_mtf_confirm_reason(
    *,
    mode: Optional[str],
    close_val: float,
    ema20_15m: float,
    macd_hist: float,
    macd_prev: float,
    rsi_val: float,
) -> Optional[str]:
    if mode != "retest" or not getattr(config, "RETEST_1H_MTF_CONFIRM_ENABLED", False):
        return None
    if ema20_15m <= 0:
        return None
    ema_slip_pct = float(getattr(config, "RETEST_1H_MTF_EMA20_SLIP_PCT", 0.15))
    if close_val < ema20_15m * (1.0 - ema_slip_pct / 100.0):
        return (
            f"15m retest micro weak: close {close_val:.6g} below EMA20 {ema20_15m:.6g} "
            f"by > {ema_slip_pct:.2f}%"
        )
    macd_floor = close_val * float(getattr(config, "RETEST_1H_MTF_MACD_MIN_REL", 0.0))
    if macd_hist < macd_floor:
        return f"15m retest micro weak: MACD {macd_hist:.4g} < floor {macd_floor:.4g}"
    if bool(getattr(config, "RETEST_1H_MTF_REQUIRE_MACD_RISING", True)) and macd_hist < macd_prev:
        return f"15m retest micro weak: MACD {macd_hist:.4g} < prev {macd_prev:.4g}"
    rsi_min = float(getattr(config, "RETEST_1H_MTF_RSI_MIN", 48.0))
    rsi_max = float(getattr(config, "RETEST_1H_MTF_RSI_MAX", 72.0))
    if rsi_val < rsi_min:
        return f"15m retest micro weak: RSI {rsi_val:.1f} < {rsi_min:.1f}"
    if rsi_val > rsi_max:
        return f"15m retest micro weak: RSI {rsi_val:.1f} > {rsi_max:.1f}"
    return None


def _trend_entry_quality_guard_reason(
    *,
    tf: str,
    mode: str,
    price: float,
    ema20: float,
    slope: float,
    adx: float,
    rsi: float,
    vol_x: float,
    daily_range: float,
    forecast_return_pct: float,
) -> Optional[str]:
    if tf != "15m" or mode != "trend":
        return None
    if not getattr(config, "TREND_15M_QUALITY_GUARD_ENABLED", False):
        return None
    if ema20 <= 0:
        return None
    price_edge = _time_block_price_edge_pct(price=price, ema20=ema20)
    price_edge_max = float(getattr(config, "TREND_15M_QUALITY_PRICE_EDGE_MAX_PCT", 2.40))
    if price_edge > price_edge_max:
        return f"trend quality guard: price edge {price_edge:.2f}% > {price_edge_max:.2f}%"
    daily_range_max = float(getattr(config, "TREND_15M_QUALITY_DAILY_RANGE_MAX", 8.0))
    if daily_range > daily_range_max:
        return f"trend quality guard: daily_range {daily_range:.2f}% > {daily_range_max:.2f}%"
    rsi_max = float(getattr(config, "TREND_15M_QUALITY_RSI_MAX", 68.0))
    if rsi > rsi_max:
        return f"trend quality guard: RSI {rsi:.1f} > {rsi_max:.1f}"
    forecast_min = float(getattr(config, "TREND_15M_QUALITY_FORECAST_MIN", 0.25))
    if forecast_return_pct >= forecast_min:
        return None
    alt_vol_min = float(getattr(config, "TREND_15M_QUALITY_ALT_VOL_MIN", 1.20))
    alt_adx_min = float(getattr(config, "TREND_15M_QUALITY_ALT_ADX_MIN", 24.0))
    alt_slope_min = float(getattr(config, "TREND_15M_QUALITY_ALT_SLOPE_MIN", 0.35))
    if vol_x >= alt_vol_min and adx >= alt_adx_min and slope >= alt_slope_min:
        return None
    return (
        "trend quality guard: weak 15m trend "
        f"(forecast {forecast_return_pct:.3f} < {forecast_min:.3f}, "
        f"vol {vol_x:.2f}, ADX {adx:.1f}, slope {slope:.3f})"
    )


def _ranker_entry_veto_reason(
    *,
    tf: str,
    mode: str,
    ranker_proba: Optional[float],
    candidate_score: float,
    forecast_return_pct: float,
) -> Optional[str]:
    if ranker_proba is None or not getattr(config, "ML_CANDIDATE_RANKER_VETO_ENABLED", False):
        return None
    allowed_tf = tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_VETO_TF", ()))
    if allowed_tf and tf not in allowed_tf:
        return None
    allowed_modes = tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_VETO_MODES", ()))
    if allowed_modes and mode not in allowed_modes:
        return None
    proba_max = float(getattr(config, "ML_CANDIDATE_RANKER_VETO_PROBA_MAX", 0.20))
    if ranker_proba > proba_max:
        return None
    score_max = float(getattr(config, "ML_CANDIDATE_RANKER_VETO_SCORE_MAX", 60.0))
    if candidate_score > score_max:
        return None
    forecast_max = float(getattr(config, "ML_CANDIDATE_RANKER_VETO_FORECAST_MAX", 0.25))
    if forecast_return_pct > forecast_max:
        return None
    return (
        f"ranker veto: proba {ranker_proba:.2f} <= {proba_max:.2f} "
        f"for weak {tf} {mode}"
    )


def _ranker_hard_veto_reason(
    *,
    tf: str,
    mode: str,
    ranker_info: Optional[Dict[str, float]],
) -> Optional[str]:
    if not ranker_info or not getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_ENABLED", False):
        return None

    ranker_final = float(ranker_info.get("final_score", 0.0))
    top_gainer_prob = float(ranker_info.get("top_gainer_prob", 0.0))
    quality_proba = float(ranker_info.get("quality_proba", 0.0))
    ev_raw = float(ranker_info.get("ev_raw", 0.0))
    capture_ratio_pred = float(ranker_info.get("capture_ratio_pred", 0.0))

    if tf in tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_TF", ())):
        allowed_modes = tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_MODES", ()))
        if allowed_modes and mode not in allowed_modes:
            return None
        if (
            getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_ENABLED", False)
            and mode in tuple(
                str(x)
                for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_MODES", ("impulse_speed",))
            )
        ):
            final_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_FINAL_MAX", -0.50))
            ev_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_EV_MAX", -0.60))
            quality_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_QUALITY_MAX", 0.50))
            tg_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_TOP_GAINER_MAX", 0.28))
            cap_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_IMPULSE_CAPTURE_MAX", 0.05))
            if (
                ranker_final <= final_max
                and ev_raw <= ev_max
                and quality_proba <= quality_max
                and top_gainer_prob <= tg_max
                and capture_ratio_pred <= cap_max
            ):
                return (
                    f"ranker hard veto: weak 15m impulse "
                    f"(final {ranker_final:.2f}, EV {ev_raw:.2f}, Q {quality_proba:.2f}, "
                    f"TG {top_gainer_prob:.2f}, CAP {capture_ratio_pred:.2f})"
                )
        final_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_FINAL_MAX", -0.75))
        tg_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_15M_TOP_GAINER_MAX", 0.20))
        if ranker_final <= final_max and top_gainer_prob <= tg_max:
            return (
                f"ranker hard veto: final {ranker_final:.2f} <= {final_max:.2f} "
                f"and TG {top_gainer_prob:.2f} <= {tg_max:.2f}"
            )
        return None

    if tf in tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_TF", ())):
        allowed_modes = tuple(str(x) for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_MODES", ()))
        if allowed_modes and mode not in allowed_modes:
            return None
        if (
            getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_RETEST_ENABLED", False)
            and mode in tuple(
                str(x)
                for x in getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_RETEST_MODES", ("retest",))
            )
        ):
            final_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_RETEST_FINAL_MAX", -1.20))
            quality_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_RETEST_QUALITY_MAX", 0.35))
            ev_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_RETEST_EV_MAX", -1.25))
            if ranker_final <= final_max and quality_proba <= quality_max and ev_raw <= ev_max:
                return (
                    f"ranker hard veto: weak 1h retest "
                    f"(final {ranker_final:.2f}, EV {ev_raw:.2f}, Q {quality_proba:.2f})"
                )
        final_max = float(getattr(config, "ML_CANDIDATE_RANKER_HARD_VETO_1H_FINAL_MAX", -1.50))
        if ranker_final <= final_max:
            return f"ranker hard veto: final {ranker_final:.2f} <= {final_max:.2f} for {tf} {mode}"
    return None


def _mtf_soft_penalty_from_reason(reason: str) -> float:
    if reason.startswith("15m soft-pass:") or reason.startswith("15Рј soft-pass:"):
        return float(getattr(config, "MTF_SOFT_PASS_PENALTY", 0.0))
    return 0.0


def _position_signal_score(pos: "OpenPosition") -> float:
    base_score = _entry_signal_score(
        mode=getattr(pos, "signal_mode", "trend"),
        price=float(getattr(pos, "entry_price", 0.0)),
        ema20=float(getattr(pos, "entry_ema20", 0.0)),
        slope=float(getattr(pos, "entry_slope", 0.0)),
        adx=float(getattr(pos, "entry_adx", 0.0)),
        rsi=float(getattr(pos, "entry_rsi", 50.0)),
        vol_x=float(getattr(pos, "entry_vol_x", 1.0)),
        daily_range=0.0,
    )
    return (
        base_score
        + _top_mover_score_bonus(float(getattr(pos, "today_change_pct", 0.0)))
        + _forecast_return_score_bonus(float(getattr(pos, "forecast_return_pct", 0.0)))
    )


def _ranker_rotation_bonus(*, final_score: float, top_gainer_prob: float) -> float:
    return (
        float(final_score) * float(getattr(config, "PORTFOLIO_REPLACE_RANKER_FINAL_WEIGHT", 6.0))
        + float(top_gainer_prob) * float(getattr(config, "PORTFOLIO_REPLACE_TOP_GAINER_WEIGHT", 10.0))
    )


def _position_rotation_score(pos: "OpenPosition") -> float:
    return _position_signal_score(pos) + _ranker_rotation_bonus(
        final_score=float(getattr(pos, "ranker_final_score", 0.0)),
        top_gainer_prob=float(getattr(pos, "ranker_top_gainer_prob", 0.0)),
    )


def _candidate_rotation_score(candidate_score: float, ranker_info: Optional[Dict[str, float]]) -> float:
    if not ranker_info or not getattr(config, "PORTFOLIO_REPLACE_RANKER_ENABLED", True):
        return float(candidate_score)
    return float(candidate_score) + _ranker_rotation_bonus(
        final_score=float(ranker_info.get("final_score", 0.0)),
        top_gainer_prob=float(ranker_info.get("top_gainer_prob", 0.0)),
    )


def _replacement_extra_delta(pos: "OpenPosition", current_price: Optional[float]) -> Optional[float]:
    bars_elapsed = int(getattr(pos, "bars_elapsed", 0))
    min_bars = int(getattr(config, "PORTFOLIO_REPLACE_MIN_BARS", 2))
    if bars_elapsed < min_bars:
        return None

    extra_delta = 0.0
    grace_bars = int(getattr(config, "PORTFOLIO_REPLACE_TREND_GRACE_BARS", 5))
    if bars_elapsed < grace_bars:
        extra_delta += float(getattr(config, "PORTFOLIO_REPLACE_PROFIT_EXTRA_DELTA", 12.0))

    mode = getattr(pos, "signal_mode", "trend")
    if mode in ("strong_trend", "retest", "breakout", "impulse_speed"):
        extra_delta += float(getattr(config, "PORTFOLIO_REPLACE_STRONG_EXTRA_DELTA", 10.0))

    entry_adx = float(getattr(pos, "entry_adx", 0.0))
    if entry_adx >= float(getattr(config, "PORTFOLIO_REPLACE_ADX_PROTECT_MIN", 30.0)):
        extra_delta += float(getattr(config, "PORTFOLIO_REPLACE_STRONG_EXTRA_DELTA", 10.0))

    if current_price is not None:
        pnl_pct = pos.pnl_pct(float(current_price))
        if pnl_pct >= float(getattr(config, "PORTFOLIO_REPLACE_HARD_PROFIT_PROTECT_PCT", 0.80)):
            return None
        if pnl_pct >= float(getattr(config, "PORTFOLIO_REPLACE_PROFIT_PROTECT_PCT", 0.35)):
            extra_delta += float(getattr(config, "PORTFOLIO_REPLACE_PROFIT_EXTRA_DELTA", 12.0))

    return extra_delta


def _find_replaceable_position(
    state: "MonitorState",
    candidate_score: float,
    candidate_mode: str,
    *,
    candidate_ranker_info: Optional[Dict[str, float]] = None,
    restrict_tf: Optional[str] = None,
    restrict_mode: Optional[str] = None,
    min_delta_override: Optional[float] = None,
) -> Optional["OpenPosition"]:
    if not getattr(config, "PORTFOLIO_REPLACE_ENABLED", True):
        return None
    if not state.positions:
        return None

    min_delta = float(
        min_delta_override
        if min_delta_override is not None
        else getattr(config, "PORTFOLIO_REPLACE_MIN_DELTA", 8.0)
    )
    last_prices = state.__dict__.get("last_prices", {})
    use_ranker_rotation = bool(
        getattr(config, "PORTFOLIO_REPLACE_RANKER_ENABLED", True)
        and isinstance(candidate_ranker_info, dict)
    )
    candidate_rotation_score = float(candidate_score)
    if use_ranker_rotation:
        candidate_ranker_final = float(candidate_ranker_info.get("final_score", 0.0))
        candidate_top_gainer_prob = float(candidate_ranker_info.get("top_gainer_prob", 0.0))
        if (
            candidate_ranker_final <= float(getattr(config, "PORTFOLIO_REPLACE_CANDIDATE_MIN_FINAL", -0.50))
            and candidate_top_gainer_prob <= float(getattr(config, "PORTFOLIO_REPLACE_CANDIDATE_MIN_TOP_GAINER", 0.10))
        ):
            return None
        candidate_rotation_score = _candidate_rotation_score(candidate_score, candidate_ranker_info)

    replaceable: List[tuple[float, OpenPosition]] = []
    for pos in state.positions.values():
        if restrict_tf is not None and getattr(pos, "tf", "") != restrict_tf:
            continue
        if restrict_mode is not None and getattr(pos, "signal_mode", "") != restrict_mode:
            continue
        extra_delta = _replacement_extra_delta(pos, last_prices.get(pos.symbol))
        if extra_delta is None:
            continue
        if _signal_priority(candidate_mode) < _signal_priority(getattr(pos, "signal_mode", "trend")):
            continue
        weakest_score = _position_signal_score(pos)
        weakest_rotation_score = weakest_score
        if use_ranker_rotation:
            position_ranker_final = float(getattr(pos, "ranker_final_score", 0.0))
            position_top_gainer_prob = float(getattr(pos, "ranker_top_gainer_prob", 0.0))
            if (
                position_ranker_final > float(getattr(config, "PORTFOLIO_REPLACE_POSITION_FINAL_MAX", 0.0))
                and position_top_gainer_prob > float(getattr(config, "PORTFOLIO_REPLACE_POSITION_TOP_GAINER_MAX", 0.20))
            ):
                continue
            weakest_rotation_score = _position_rotation_score(pos)
        score_to_compare = candidate_rotation_score if use_ranker_rotation else float(candidate_score)
        baseline_score = weakest_rotation_score if use_ranker_rotation else weakest_score
        if score_to_compare < baseline_score + min_delta + extra_delta:
            continue
        replaceable.append((baseline_score, pos))

    if not replaceable:
        return None
    replaceable.sort(key=lambda item: item[0])
    return replaceable[0][1]


def _replacement_min_delta_for_candidate(mode: str) -> float:
    if _is_fresh_priority_mode(mode):
        return float(getattr(config, "PORTFOLIO_REPLACE_FRESH_MIN_DELTA", 4.0))
    return float(getattr(config, "PORTFOLIO_REPLACE_MIN_DELTA", 8.0))


def _count_open_positions(
    state: "MonitorState",
    *,
    tf: Optional[str] = None,
    mode: Optional[str] = None,
) -> int:
    count = 0
    for pos in state.positions.values():
        if tf is not None and getattr(pos, "tf", "") != tf:
            continue
        if mode is not None and getattr(pos, "signal_mode", "") != mode:
            continue
        count += 1
    return count


def _check_strategy_position_caps(
    state: "MonitorState",
    *,
    tf: str,
    mode: str,
) -> tuple[bool, str]:
    if tf == "1h" and mode == "impulse_speed":
        cap = int(getattr(config, "MAX_CONCURRENT_1H_IMPULSE_SPEED_POSITIONS", 0))
        if cap > 0:
            n_open = _count_open_positions(state, tf="1h", mode="impulse_speed")
            if n_open >= cap:
                return False, f"лимит 1h impulse_speed: {n_open}/{cap} позиций"
    return True, ""


def _mtf_relaxed_1h_candidate_ok(
    *,
    mode: Optional[str],
    candidate_score: Optional[float],
    slope: Optional[float],
    adx: Optional[float],
    rsi: Optional[float],
    vol_x: Optional[float],
    daily_range: Optional[float],
) -> bool:
    if not getattr(config, "MTF_1H_CONTINUATION_RELAX_ENABLED", False):
        return False
    if mode not in tuple(
        getattr(
            config,
            "MTF_1H_CONTINUATION_RELAX_MODES",
            ("alignment", "trend", "impulse_speed", "strong_trend", "impulse"),
        )
    ):
        return False
    if candidate_score is None or candidate_score < float(
        getattr(config, "MTF_1H_CONTINUATION_RELAX_SCORE_MIN", 68.0)
    ):
        return False
    if slope is None or slope < float(getattr(config, "MTF_1H_CONTINUATION_RELAX_SLOPE_MIN", 0.18)):
        return False
    if adx is None or adx < float(getattr(config, "MTF_1H_CONTINUATION_RELAX_ADX_MIN", 22.0)):
        return False
    if rsi is None:
        return False
    rsi_min = float(getattr(config, "MTF_1H_CONTINUATION_RELAX_RSI_MIN", 56.0))
    rsi_max = float(getattr(config, "MTF_1H_CONTINUATION_RELAX_RSI_MAX", 78.0))
    if rsi < rsi_min or rsi > rsi_max:
        return False
    if vol_x is None or vol_x < float(getattr(config, "MTF_1H_CONTINUATION_RELAX_VOL_X_MIN", 0.80)):
        return False
    if daily_range is None or daily_range > float(
        getattr(config, "MTF_1H_CONTINUATION_RELAX_RANGE_MAX", 8.0)
    ):
        return False
    return True


async def _check_mtf(
    session: aiohttp.ClientSession,
    sym: str,
    *,
    mode: Optional[str] = None,
    candidate_score: Optional[float] = None,
    slope: Optional[float] = None,
    adx: Optional[float] = None,
    rsi: Optional[float] = None,
    vol_x: Optional[float] = None,
    daily_range: Optional[float] = None,
) -> tuple[bool, str]:
    """
    MTF (Multi-TimeFrame) фильтр: перед входом по 1h проверяет 15м индикаторы.
    Защищает от запоздавших входов когда 1h ещё «красивый», но 15м уже в коррекции.

    Возвращает (True, "OK") если 15м подтверждает вход,
    или (False, причина) если 15м показывает коррекцию.

    Примеры ложных 1h входов без MTF:
      ETH 13.03 — пик 14:15, 1h вход 16:00, 15м MACD=-6.78, RSI=41.
    """
    if not getattr(config, "MTF_ENABLED", True):
        return True, "MTF disabled"

    # Грузим 15м данные (достаточно 100 баров для EMA50/MACD)
    data_15m = await fetch_klines(session, sym, "15m", limit=100)
    if data_15m is None or len(data_15m) < 40:
        # Нет данных → не блокируем (fail-open: лучше ложный вход, чем пропуск)
        return True, "no 15m data"

    c = data_15m["c"].astype(float)
    feat_15m = await run_cpu(
        compute_features,
        data_15m["o"],
        data_15m["h"],
        data_15m["l"],
        c,
        data_15m["v"],
    )
    i = len(c) - 2  # последний закрытый 15м бар

    macd_hist = float(feat_15m["macd_hist"][i]) if np.isfinite(feat_15m["macd_hist"][i]) else 0.0
    macd_prev = float(feat_15m["macd_hist"][i - 1]) if i >= 1 and np.isfinite(feat_15m["macd_hist"][i - 1]) else macd_hist
    rsi_val   = float(feat_15m["rsi"][i])       if np.isfinite(feat_15m["rsi"][i])       else 50.0
    close_val = float(c[i]) if np.isfinite(c[i]) else 0.0
    ema_fast_15m = feat_15m.get("ema_fast") if isinstance(feat_15m, dict) else None
    if ema_fast_15m is not None and len(ema_fast_15m) > i and np.isfinite(ema_fast_15m[i]):
        ema20_15m = float(ema_fast_15m[i])
    else:
        ema20_15m = close_val
    macd_floor = close_val * float(getattr(config, "MTF_MACD_SOFT_FLOOR_REL", -0.00005))
    macd_hard_floor = close_val * float(getattr(config, "MTF_MACD_HARD_FLOOR_REL", -0.00120))
    macd_rising = macd_hist >= macd_prev
    soft_rsi_min = float(getattr(config, "MTF_RSI_SOFT_MIN", max(getattr(config, "MTF_RSI_MIN", 45.0), 48.0)))
    relaxed_candidate = _mtf_relaxed_1h_candidate_ok(
        mode=mode,
        candidate_score=candidate_score,
        slope=slope,
        adx=adx,
        rsi=rsi,
        vol_x=vol_x,
        daily_range=daily_range,
    )
    relaxed_floor = close_val * float(getattr(config, "MTF_1H_CONTINUATION_RELAX_MACD_FLOOR_REL", -0.00075))
    relaxed_rsi_min = float(getattr(config, "MTF_1H_CONTINUATION_RELAX_15M_RSI_MIN", 46.0))
    relaxed_ema_slip_pct = float(getattr(config, "MTF_1H_CONTINUATION_RELAX_15M_EMA20_SLIP_PCT", 0.30))
    relaxed_require_rising = bool(getattr(config, "MTF_1H_CONTINUATION_RELAX_REQUIRE_MACD_RISING", True))
    hard_rsi_min = float(getattr(config, "MTF_RSI_HARD_MIN", 38.0))
    deep_negative = (
        macd_hist < 0
        and rsi_val < hard_rsi_min
        and close_val < ema20_15m
    )

    # Проверка 1: MACD hist > 0 на 15м
    retest_reason = _retest_1h_mtf_confirm_reason(
        mode=mode,
        close_val=close_val,
        ema20_15m=ema20_15m,
        macd_hist=macd_hist,
        macd_prev=macd_prev,
        rsi_val=rsi_val,
    )
    if retest_reason is not None:
        return False, retest_reason

    if getattr(config, "MTF_MACD_POSITIVE", True) and macd_hist <= 0:
        if (
            relaxed_candidate
            and macd_hist > relaxed_floor
            and (not relaxed_require_rising or macd_rising)
            and rsi_val >= relaxed_rsi_min
            and close_val >= ema20_15m * (1.0 - relaxed_ema_slip_pct / 100.0)
        ):
            return True, (
                f"15m relax-pass: MACD={macd_hist:.4g} vs prev {macd_prev:.4g}, "
                f"RSI={rsi_val:.1f}"
            )
        if deep_negative:
            return False, (
                f"15m deep correction: MACD={macd_hist:.4g} <= hard floor {macd_hard_floor:.4g}, "
                f"RSI={rsi_val:.1f} < {hard_rsi_min:.1f}, close<EMA20"
            )
        if macd_hist <= macd_floor:
            return True, (
                f"15m soft-pass: MACD={macd_hist:.4g} <= soft floor {macd_floor:.4g}, "
                f"RSI={rsi_val:.1f}"
            )
        if False and macd_hist <= macd_floor:
            return False, f"15м MACD hist={macd_hist:.4g} <= floor {macd_floor:.4g} (коррекция)"
        hard_rsi_min = float(getattr(config, "MTF_RSI_HARD_MIN", 38.0))
        if rsi_val < hard_rsi_min:
            return True, (
                f"15m soft-pass: MACD={macd_hist:.4g} and RSI={rsi_val:.1f} "
                f"below hard floor {hard_rsi_min:.1f}"
            )
        if False and rsi_val < hard_rsi_min:
            return False, f"15m MACD={macd_hist:.4g} and RSI={rsi_val:.1f} < hard floor {hard_rsi_min:.1f}"
        if False and getattr(config, "MTF_REQUIRE_MACD_RISING", True) and not macd_rising:
            return True, f"15m soft-pass: MACD={macd_hist:.4g} still below 0 and weaker than prev {macd_prev:.4g}"
        if rsi_val < soft_rsi_min:
            return True, f"15m soft-pass: RSI={rsi_val:.1f} below soft floor {soft_rsi_min:.1f}"
        if False and getattr(config, "MTF_REQUIRE_MACD_RISING", True) and not macd_rising:
            return False, f"15м MACD hist={macd_hist:.4g} < 0 и падает vs prev {macd_prev:.4g}"
        if False and rsi_val < soft_rsi_min:
            return False, f"15м MACD near 0, но RSI={rsi_val:.1f} < {soft_rsi_min:.1f}"
        return True, (
            f"15м soft-pass: MACD={macd_hist:.4g} vs prev {macd_prev:.4g}, "
            f"RSI={rsi_val:.1f}"
        )

    # Проверка 2: RSI >= MTF_RSI_MIN на 15м
    mtf_rsi_min = getattr(config, "MTF_RSI_MIN", 45.0)
    if rsi_val < mtf_rsi_min:
        hard_rsi_min = float(getattr(config, "MTF_RSI_HARD_MIN", 38.0))
        if deep_negative:
            return False, (
                f"15m deep correction: RSI={rsi_val:.1f} < {hard_rsi_min:.1f}, "
                f"MACD={macd_hist:.4g}, close<EMA20"
            )
        if True or rsi_val >= hard_rsi_min:
            return True, f"15m soft-pass: RSI={rsi_val:.1f} below MTF floor {mtf_rsi_min}"
        return False, f"15м RSI={rsi_val:.1f} < {mtf_rsi_min} (коррекция)"

    return True, f"15м OK: MACD={macd_hist:.4g} RSI={rsi_val:.1f}"


# ── Position persistence ───────────────────────────────────────────────────────
import os as _os_pers
import json as _json_pers


def _parse_event_ts_ms(raw: object) -> Optional[int]:
    text = str(raw or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S.%fZ"):
        try:
            return int(datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)
        except ValueError:
            continue
    return None


def _read_ranker_shadow_tail() -> deque:
    if not _BOT_EVENTS_FILE.exists():
        return deque()
    try:
        tail = deque(maxlen=8000)
        with _BOT_EVENTS_FILE.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.strip():
                    tail.append(line)
        return tail
    except Exception:
        return deque()


def _select_ranker_shadow_snapshot_for_position(
    pos: "OpenPosition",
    tail: deque,
) -> Optional[dict]:
    try:
        best: Optional[dict] = None
        best_delta: Optional[int] = None
        expected_candidate_score = float(getattr(pos, "candidate_score_at_entry", 0.0))
        expected_price = float(getattr(pos, "entry_price", 0.0))
        max_delta_ms = max(5 * 60_000, 2 * _tf_bar_ms(str(getattr(pos, "tf", "15m"))))
        for line in reversed(tail):
            try:
                rec = _json_pers.loads(line)
            except Exception:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("event") != "ranker_shadow" or rec.get("bot_action") != "take":
                continue
            if str(rec.get("sym") or "") != str(getattr(pos, "symbol", "")):
                continue
            if str(rec.get("tf") or "") != str(getattr(pos, "tf", "")):
                continue
            if str(rec.get("mode") or "") != str(getattr(pos, "signal_mode", "")):
                continue
            event_ts_ms = _parse_event_ts_ms(rec.get("ts"))
            if event_ts_ms is None:
                continue
            delta = abs(event_ts_ms - int(getattr(pos, "entry_ts", 0)))
            if delta > max_delta_ms:
                continue
            try:
                event_price = float(rec.get("price"))
            except Exception:
                event_price = 0.0
            if expected_price > 0 and event_price > 0 and abs(event_price - expected_price) / expected_price > 0.05:
                continue
            if expected_candidate_score:
                try:
                    event_score = float(rec.get("candidate_score"))
                except Exception:
                    event_score = 0.0
                if abs(event_score - expected_candidate_score) > 1.0:
                    continue
            if best is None or best_delta is None or delta < best_delta:
                best = rec
                best_delta = delta
                if delta == 0:
                    break
        return best
    except Exception:
        return None


def _load_ranker_shadow_snapshot_for_position(pos: "OpenPosition") -> Optional[dict]:
    return _select_ranker_shadow_snapshot_for_position(pos, _read_ranker_shadow_tail())


def _load_ranker_shadow_snapshots_for_positions(
    positions: dict[str, "OpenPosition"],
) -> dict[str, dict]:
    """Resolve restored-position ranker snapshots from one bot-events scan."""
    if not positions:
        return {}
    tail = _read_ranker_shadow_tail()
    snapshots: dict[str, dict] = {}
    for symbol, pos in positions.items():
        snapshot = _select_ranker_shadow_snapshot_for_position(pos, tail)
        if isinstance(snapshot, dict):
            snapshots[symbol] = snapshot
    return snapshots


def _needs_ranker_metadata_backfill(pos: "OpenPosition") -> bool:
    return (
        abs(float(getattr(pos, "ranker_quality_proba", 0.0))) < 1e-12
        and abs(float(getattr(pos, "ranker_final_score", 0.0))) < 1e-12
        and abs(float(getattr(pos, "ranker_ev", 0.0))) < 1e-12
        and abs(float(getattr(pos, "ranker_expected_return", 0.0))) < 1e-12
        and abs(float(getattr(pos, "ranker_expected_drawdown", 0.0))) < 1e-12
    )


_BACKFILL_UNSET = object()


def _maybe_backfill_position_metadata(
    pos: "OpenPosition",
    *,
    critic_record: object = _BACKFILL_UNSET,
    ranker_snapshot: object = _BACKFILL_UNSET,
) -> bool:
    changed = False
    record_id = str(getattr(pos, "critic_record_id", "") or "")
    if record_id:
        rec = (
            critic_dataset.get_record(record_id)
            if critic_record is _BACKFILL_UNSET
            else critic_record
        )
        if isinstance(rec, dict):
            decision = rec.get("decision") if isinstance(rec.get("decision"), dict) else {}
            if abs(float(getattr(pos, "candidate_score_at_entry", 0.0))) < 1e-12:
                value = decision.get("candidate_score")
                if value is not None:
                    pos.candidate_score_at_entry = float(value)
                    changed = True
            if abs(float(getattr(pos, "score_floor_at_entry", 0.0))) < 1e-12:
                value = decision.get("score_floor")
                if value is not None:
                    pos.score_floor_at_entry = float(value)
                    changed = True
            if abs(float(getattr(pos, "entry_ml_proba", 0.0))) < 1e-12:
                value = decision.get("ml_proba")
                if value is not None:
                    pos.entry_ml_proba = float(value)
                    changed = True
            if abs(float(getattr(pos, "forecast_return_pct", 0.0))) < 1e-12:
                value = decision.get("forecast_return_pct")
                if value is not None:
                    pos.forecast_return_pct = float(value)
                    changed = True
            if abs(float(getattr(pos, "today_change_pct", 0.0))) < 1e-12:
                value = decision.get("today_change_pct")
                if value is not None:
                    pos.today_change_pct = float(value)
                    changed = True

    if _needs_ranker_metadata_backfill(pos):
        snap = (
            _load_ranker_shadow_snapshot_for_position(pos)
            if ranker_snapshot is _BACKFILL_UNSET
            else ranker_snapshot
        )
        if isinstance(snap, dict):
            for attr, key in (
                ("ranker_quality_proba", "ranker_proba"),
                ("ranker_final_score", "ranker_final_score"),
                ("ranker_ev", "ranker_ev"),
                ("ranker_expected_return", "ranker_expected_return"),
                ("ranker_expected_drawdown", "ranker_expected_drawdown"),
            ):
                value = snap.get(key)
                if value is not None:
                    setattr(pos, attr, float(value))
                    changed = True
    return changed

def _pos_to_dict(pos: "OpenPosition") -> dict:
    return {
        "symbol": pos.symbol, "tf": pos.tf,
        "entry_price": pos.entry_price, "entry_bar": pos.entry_bar,
        "entry_ts": pos.entry_ts, "entry_ema20": pos.entry_ema20,
        "entry_slope": pos.entry_slope, "entry_adx": pos.entry_adx,
        "entry_rsi": pos.entry_rsi, "entry_vol_x": pos.entry_vol_x,
        "forecast_return_pct": getattr(pos, "forecast_return_pct", 0.0),
        "today_change_pct": getattr(pos, "today_change_pct", 0.0),
        "candidate_score_at_entry": getattr(pos, "candidate_score_at_entry", 0.0),
        "score_floor_at_entry": getattr(pos, "score_floor_at_entry", 0.0),
        "entry_ml_proba": getattr(pos, "entry_ml_proba", 0.0),
        "ranker_quality_proba": getattr(pos, "ranker_quality_proba", 0.0),
        "ranker_final_score": getattr(pos, "ranker_final_score", 0.0),
        "ranker_ev": getattr(pos, "ranker_ev", 0.0),
        "ranker_expected_return": getattr(pos, "ranker_expected_return", 0.0),
        "ranker_expected_drawdown": getattr(pos, "ranker_expected_drawdown", 0.0),
        "ranker_top_gainer_prob": getattr(pos, "ranker_top_gainer_prob", 0.0),
        "ranker_capture_ratio_pred": getattr(pos, "ranker_capture_ratio_pred", 0.0),
        "leader_continuation": getattr(pos, "leader_continuation", False),
        "four_h_context_score": getattr(pos, "four_h_context_score", 0.0),
        "four_h_context_label": getattr(pos, "four_h_context_label", ""),
        "prediction_horizons": list(
            getattr(pos, "prediction_horizons", ()) or _position_forward_horizons(pos.tf, pos.signal_mode)
        ),
        "predictions": {str(k): v for k, v in pos.predictions.items()},
        "bars_elapsed": pos.bars_elapsed, "ml_record_id": pos.ml_record_id,
        "max_price_since_entry": getattr(pos, "max_price_since_entry", 0.0),
        "critic_record_id": pos.critic_record_id,
        "signal_mode": pos.signal_mode, "trail_k": pos.trail_k,
        "max_hold_bars": pos.max_hold_bars, "trail_stop": pos.trail_stop,
        "macd_warn_streak": pos.macd_warn_streak, "macd_warned": pos.macd_warned,
        "last_macd_bar_i": pos.last_macd_bar_i,
    }

def _pos_from_dict(d: dict) -> "OpenPosition":
    tf = d["tf"]
    signal_mode = d.get("signal_mode", "trend")
    prediction_horizons = _normalize_forward_horizons(
        d.get("prediction_horizons", _position_forward_horizons(tf, signal_mode))
    )
    return OpenPosition(
        symbol=d["symbol"], tf=tf, entry_price=d["entry_price"],
        entry_bar=d["entry_bar"], entry_ts=d["entry_ts"],
        entry_ema20=d.get("entry_ema20", 0.0), entry_slope=d.get("entry_slope", 0.0),
        entry_adx=d.get("entry_adx", 0.0), entry_rsi=d.get("entry_rsi", 50.0),
        entry_vol_x=d.get("entry_vol_x", 1.0),
        forecast_return_pct=d.get("forecast_return_pct", 0.0),
        today_change_pct=d.get("today_change_pct", 0.0),
        candidate_score_at_entry=d.get("candidate_score_at_entry", 0.0),
        score_floor_at_entry=d.get("score_floor_at_entry", 0.0),
        entry_ml_proba=d.get("entry_ml_proba", 0.0),
        ranker_quality_proba=d.get("ranker_quality_proba", 0.0),
        ranker_final_score=d.get("ranker_final_score", 0.0),
        ranker_ev=d.get("ranker_ev", 0.0),
        ranker_expected_return=d.get("ranker_expected_return", 0.0),
        ranker_expected_drawdown=d.get("ranker_expected_drawdown", 0.0),
        ranker_top_gainer_prob=d.get("ranker_top_gainer_prob", 0.0),
        ranker_capture_ratio_pred=d.get("ranker_capture_ratio_pred", 0.0),
        leader_continuation=d.get("leader_continuation", False),
        four_h_context_score=d.get("four_h_context_score", 0.0),
        four_h_context_label=d.get("four_h_context_label", ""),
        prediction_horizons=prediction_horizons,
        predictions={int(k): v for k, v in d.get("predictions", {}).items()},
        bars_elapsed=d.get("bars_elapsed", 0), ml_record_id=d.get("ml_record_id", ""),
        max_price_since_entry=d.get("max_price_since_entry", d.get("entry_price", 0.0)),
        critic_record_id=d.get("critic_record_id", ""),
        signal_mode=signal_mode, trail_k=d.get("trail_k", 2.0),
        max_hold_bars=d.get("max_hold_bars", 16), trail_stop=d.get("trail_stop", 0.0),
        macd_warn_streak=d.get("macd_warn_streak", 0),
        macd_warned=d.get("macd_warned", False),
        last_macd_bar_i=d.get("last_macd_bar_i", -1),
    )

def _write_snapshot(path, positions):
    data = {sym: _pos_to_dict(pos) for sym, pos in positions.items()}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        _json_pers.dump(data, f, ensure_ascii=False, indent=2)
    _os_pers.replace(tmp, path)


def _commit_exit(positions, pos):
    """Commit before Telegram or label I/O. A stale task cannot close a re-entry."""
    if positions.get(pos.symbol) is not pos:
        return False
    remaining = positions.copy()
    del remaining[pos.symbol]
    try:
        _write_snapshot(getattr(config, "POSITIONS_FILE", "positions.json"), remaining)
    except Exception:
        log.exception("Exit deferred for %s: snapshot unavailable", pos.symbol)
        return False
    del positions[pos.symbol]
    return True


def save_positions(positions: dict) -> None:
    """Атомарно сохраняет позиции на диск."""
    path = getattr(config, "POSITIONS_FILE", "positions.json")
    try:
        _write_snapshot(path, positions)
        try:
            from actual_canary_outcomes import runtime as canary_observation
            canary_observation('finalize',path)
        except Exception as observation_error:
            log.warning('Canary exit observation unavailable: %s',observation_error)
    except Exception as e:
        log.warning("save_positions failed: %s", e)


def _local_day_key(ts_ms: int) -> str:
    if ts_ms <= 0:
        return ""
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).astimezone(LOCAL_TZ).strftime("%Y-%m-%d")


def _register_entry_alert_context(
    state: MonitorState,
    *,
    sym: str,
    entry_ts_ms: int,
) -> Dict[str, Any]:
    """Classify an accepted entry for truthful operator-facing labeling only."""
    local_dt = datetime.fromtimestamp(entry_ts_ms / 1000, tz=timezone.utc).astimezone(LOCAL_TZ)
    day = local_dt.strftime("%Y-%m-%d")
    current = state.entry_alert_history.get(sym) or {}
    if str(current.get("day") or "") == day:
        ordinal = int(current.get("count") or 1) + 1
        first_ts_ms = int(current.get("first_entry_ts_ms") or entry_ts_ms)
        is_reentry = True
    else:
        ordinal = 1
        first_ts_ms = int(entry_ts_ms)
        is_reentry = False
    state.entry_alert_history[sym] = {
        "day": day,
        "count": ordinal,
        "first_entry_ts_ms": first_ts_ms,
        "latest_entry_ts_ms": int(entry_ts_ms),
    }
    first_local = datetime.fromtimestamp(first_ts_ms / 1000, tz=timezone.utc).astimezone(LOCAL_TZ)
    return {
        "is_reentry": is_reentry,
        "ordinal": ordinal,
        "first_entry_local_time": first_local.strftime("%H:%M"),
    }


def _current_local_day_key() -> str:
    return datetime.now(timezone.utc).astimezone(LOCAL_TZ).strftime("%Y-%m-%d")


def _position_priority(pos: "OpenPosition") -> tuple[float, float, float, float]:
    prediction_score = 0.0
    for value in (getattr(pos, "predictions", {}) or {}).values():
        if value is True:
            prediction_score += 1.0
        elif value is False:
            prediction_score -= 1.0
    return (
        float(getattr(pos, "ranker_final_score", 0.0) or 0.0),
        float(getattr(pos, "candidate_score_at_entry", 0.0) or 0.0),
        prediction_score,
        float(getattr(pos, "entry_slope", 0.0) or 0.0),
    )


def _trim_restored_positions(positions: dict) -> tuple[dict, list[str]]:
    removed: list[str] = []
    kept = {}
    for sym, pos in positions.items():
        if (
            str(getattr(pos, "signal_mode", "")) == "alignment"
            and not bool(getattr(config, "ALIGNMENT_BUY_ENABLED", False))
        ):
            removed.append(f"{sym}: alignment entries disabled")
            continue
        kept[sym] = pos

    max_pos = int(getattr(config, "MAX_OPEN_POSITIONS", 6))
    if max_pos > 0 and len(kept) > max_pos:
        ranked = sorted(kept.items(), key=lambda item: _position_priority(item[1]), reverse=True)
        keep_symbols = {sym for sym, _ in ranked[:max_pos]}
        for sym in list(kept):
            if sym not in keep_symbols:
                removed.append(f"{sym}: restored portfolio over limit {len(kept)}/{max_pos}")
                del kept[sym]
    return kept, removed


def load_positions() -> dict:
    """Восстанавливает позиции при старте бота."""
    path = getattr(config, "POSITIONS_FILE", "positions.json")
    if not _os_pers.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = _json_pers.load(f)
        positions = {sym: _pos_from_dict(d) for sym, d in data.items()}
        critic_record_ids = {
            str(getattr(pos, "critic_record_id", "") or "")
            for pos in positions.values()
            if str(getattr(pos, "critic_record_id", "") or "")
        }
        critic_records = critic_dataset.get_records(critic_record_ids)
        ranker_positions = {
            symbol: pos
            for symbol, pos in positions.items()
            if _needs_ranker_metadata_backfill(pos)
        }
        ranker_snapshots = _load_ranker_shadow_snapshots_for_positions(ranker_positions)
        backfilled = False
        for symbol, pos in positions.items():
            record_id = str(getattr(pos, "critic_record_id", "") or "")
            if _maybe_backfill_position_metadata(
                pos,
                critic_record=critic_records.get(record_id),
                ranker_snapshot=ranker_snapshots.get(symbol),
            ):
                backfilled = True
        positions, removed = _trim_restored_positions(positions)
        if removed:
            log.info("Dropped restored position(s): %s", removed)
        if backfilled or removed:
            save_positions(positions)
        log.info("Restored %d position(s) from %s: %s",
                 len(positions), path, list(positions.keys()))
        return positions
    except Exception as e:
        log.warning("load_positions failed: %s — starting empty", e)
        return {}


async def _fill_trade_outcome_labels(
    pos: "OpenPosition",
    *,
    exit_pnl: float,
    exit_reason: str,
    bars_held: int,
) -> None:
    bar_minutes = 15 if str(getattr(pos, "tf", "15m")) == "15m" else 60
    held_minutes = int(bars_held) * bar_minutes
    early_exit = held_minutes < int(getattr(config, "EXIT_LEARNING_EARLY_EXIT_MAX_MINUTES", 60))
    learning_labels = {
        "held_minutes": int(held_minutes),
        "early_exit_under_1h": bool(early_exit),
        "entry_quality_negative_early_exit": bool(early_exit),
    }
    if pos.ml_record_id:
        await run_evidence_io(
            ml_dataset.fill_labels,
            pos.ml_record_id,
            exit_pnl=exit_pnl,
            exit_reason=exit_reason,
            bars_held=bars_held,
        )
        await run_evidence_io(ml_dataset.fill_learning_labels, pos.ml_record_id, learning_labels)
    if getattr(pos, "critic_record_id", ""):
        await run_evidence_io(
            critic_dataset.fill_trade_outcome,
            pos.critic_record_id,
            exit_pnl=exit_pnl,
            exit_reason=exit_reason,
            bars_held=bars_held,
        )
        await run_evidence_io(
            critic_dataset.fill_learning_labels,
            pos.critic_record_id,
            learning_labels,
        )
    if early_exit:
        botlog.log_exit_learning(
            sym=str(getattr(pos, "symbol", "")),
            tf=str(getattr(pos, "tf", "")),
            mode=str(getattr(pos, "signal_mode", "")),
            label_type="early_exit_under_1h",
            record_id=str(getattr(pos, "ml_record_id", "")),
            critic_record_id=str(getattr(pos, "critic_record_id", "")),
            exit_reason=str(exit_reason),
            exit_pnl_pct=float(exit_pnl),
            bars_held=int(bars_held),
        )


async def _fill_forward_labels(pos: "OpenPosition", horizon: int, ret_pct: float) -> None:
    if pos.ml_record_id:
        await run_evidence_io(ml_dataset.fill_forward_label, pos.ml_record_id, horizon, ret_pct)
    if getattr(pos, "critic_record_id", ""):
        await run_evidence_io(
            critic_dataset.fill_forward_label,
            pos.critic_record_id,
            horizon,
            ret_pct,
        )


def _portfolio_position_capacity(max_positions_override: Optional[int] = None) -> int:
    max_pos_cfg = int(
        getattr(
            config,
            "UNIFIED_PORTFOLIO_MAX_POSITIONS",
            getattr(config, "MAX_OPEN_POSITIONS", 6),
        )
        if bool(getattr(config, "UNIFIED_PORTFOLIO_ENABLED", True))
        else getattr(config, "MAX_OPEN_POSITIONS", 6)
    )
    return int(max_positions_override if max_positions_override is not None else max_pos_cfg)


def _portfolio_open_count(state: "MonitorState") -> int:
    main_symbols = set(state.positions)
    n_external = (
        external_agent_symbol_count(main_symbols)
        if bool(getattr(config, "UNIFIED_PORTFOLIO_ENABLED", True))
        else 0
    )
    return len(state.positions) + n_external


async def _capacity_notice(state, send, sym, tf, bar_ts, mode, price):
    """Observe a qualified candidate without admitting a portfolio position."""
    if not getattr(config, "CAPACITY_WATCH_ALERTS", False):
        return
    seen = state.__dict__.setdefault("capacity_notices", {})
    key = (sym, tf)
    if bar_ts <= seen.get(key, -1):
        return
    seen[key] = bar_ts
    try:
        await send(
            f"🔎 *Наблюдение* — {sym} `[{tf}]`\n"
            f"Цена `{price:.8g}` · режим `{mode}`\n"
            "Достигнут лимит портфеля или группы. Позиция не открыта."
        )
        log.info("CAPACITY WATCH dispatched %s [%s] bar=%s", sym, tf, bar_ts)
    except Exception as exc:
        if seen.get(key) == bar_ts:
            seen.pop(key)
        log.warning("CAPACITY WATCH failed %s [%s] %s", sym, tf, type(exc).__name__)


def _check_portfolio_limits(
    sym: str,
    state: "MonitorState",
    *,
    max_positions_override: Optional[int] = None,
    reserve_fresh_slots: int = 0,
) -> tuple[bool, str]:
    """
    Проверяет портфельные лимиты перед входом в позицию.

    Возвращает (ok: bool, reason: str).

    Лимиты:
      1. MAX_OPEN_POSITIONS — не более N одновременных позиций
      2. MAX_POSITIONS_PER_GROUP — не более M позиций в одной группе монет
         (защита от ситуации 11.03.2026 когда 12 L1/AI вошли одновременно)
    """
    max_pos = _portfolio_position_capacity(max_positions_override)
    max_grp  = getattr(config, "MAX_POSITIONS_PER_GROUP", 2)

    # Лимит 1: общее число позиций
    n_open = _portfolio_open_count(state)
    if n_open >= max_pos:
        return False, f"единый портфель полон: {n_open}/{max_pos} позиций"

    # Лимит 2: группа монеты
    my_group = _get_coin_group(sym)
    if my_group:
        group_count = sum(
            1 for s in state.positions
            if _get_coin_group(s) == my_group
        )
        if group_count >= max_grp:
            return False, (
                f"группа '{my_group}' уже {group_count}/{max_grp} позиций "
                f"({', '.join(s for s in state.positions if _get_coin_group(s) == my_group)})"
            )

    return True, ""


def _clone_signal_guard_reason(
    sym: str,
    state: "MonitorState",
    *,
    tf: str,
    mode: str,
    bar_ts: int,
    candidate_score: float = 0.0,
    ranker_info: Optional[Dict[str, float]] = None,
) -> str:
    if not bool(getattr(config, "CLONE_SIGNAL_GUARD_ENABLED", False)):
        return ""
    guard_tfs = tuple(getattr(config, "CLONE_SIGNAL_GUARD_TF", ("15m",)))
    guard_modes = tuple(
        getattr(
            config,
            "CLONE_SIGNAL_GUARD_MODES",
            ("impulse_speed", "breakout", "retest", "alignment", "trend"),
        )
    )
    if tf not in guard_tfs or mode not in guard_modes:
        return ""

    override_score = float(getattr(config, "CLONE_SIGNAL_GUARD_OVERRIDE_SCORE", 90.0))
    override_rank = float(getattr(config, "CLONE_SIGNAL_GUARD_OVERRIDE_RANKER_FINAL", 0.50))
    score_override_min_rank = float(
        getattr(config, "CLONE_SIGNAL_GUARD_SCORE_OVERRIDE_MIN_RANKER_FINAL", -0.25)
    )
    ranker_final = 0.0 if not ranker_info else float(ranker_info.get("final_score", 0.0))
    if ranker_final >= override_rank:
        return ""
    if candidate_score >= override_score and ranker_final >= score_override_min_rank:
        return ""

    window_bars = max(1, int(getattr(config, "CLONE_SIGNAL_GUARD_WINDOW_BARS", 8)))
    max_similar = max(1, int(getattr(config, "CLONE_SIGNAL_GUARD_MAX_SIMILAR", 2)))
    max_same_group = max(0, int(getattr(config, "CLONE_SIGNAL_GUARD_MAX_SAME_GROUP", 1)))
    window_ms = window_bars * _tf_bar_ms(tf)
    my_group = _get_coin_group(sym)

    recent_similar: list[str] = []
    same_group_recent: list[str] = []
    for open_sym, pos in state.positions.items():
        if open_sym == sym:
            continue
        if str(getattr(pos, "tf", "")) != tf:
            continue
        pos_mode = str(getattr(pos, "signal_mode", ""))
        if pos_mode not in guard_modes:
            continue
        pos_ts = int(getattr(pos, "entry_ts", 0) or 0)
        if bar_ts > 0 and pos_ts > 0:
            if max(0, bar_ts - pos_ts) > window_ms:
                continue
        elif int(getattr(pos, "bars_elapsed", window_bars + 1)) > window_bars:
            continue

        recent_similar.append(open_sym)
        if my_group and _get_coin_group(open_sym) == my_group:
            same_group_recent.append(open_sym)

    if my_group and max_same_group > 0 and len(same_group_recent) >= max_same_group:
        names = ", ".join(same_group_recent[:3])
        return (
            f"clone signal guard: recent {tf} setups in group '{my_group}' already "
            f"{len(same_group_recent)}/{max_same_group} ({names})"
        )
    if len(recent_similar) >= max_similar:
        names = ", ".join(recent_similar[:4])
        return (
            f"clone signal guard: recent similar {tf} setups already "
            f"{len(recent_similar)}/{max_similar} ({names})"
        )
    return ""


SendFn = Callable[[str], Awaitable[None]]


# ── Position tracking ──────────────────────────────────────────────────────────

@dataclass
class OpenPosition:
    symbol:      str
    tf:          str
    entry_price: float
    entry_bar:   int          # index within the candle array at entry time
    entry_ts:    int          # unix ms timestamp of entry bar

    # Snapshot of indicators at entry (for context in messages)
    entry_ema20: float
    entry_slope: float
    entry_adx:   float
    entry_rsi:   float
    entry_vol_x: float
    forecast_return_pct: float = 0.0
    today_change_pct: float = 0.0
    candidate_score_at_entry: float = 0.0
    score_floor_at_entry: float = 0.0
    entry_ml_proba: float = 0.0
    ranker_quality_proba: float = 0.0
    ranker_final_score: float = 0.0
    ranker_ev: float = 0.0
    ranker_expected_return: float = 0.0
    ranker_expected_drawdown: float = 0.0
    ranker_top_gainer_prob: float = 0.0
    ranker_capture_ratio_pred: float = 0.0
    leader_continuation: bool = False
    four_h_context_score: float = 0.0
    four_h_context_label: str = ""

    # Forward prediction tracking: {horizon_bars: True/False/None}
    prediction_horizons: tuple[int, ...] = field(default_factory=tuple)
    predictions: Dict[int, Optional[bool]] = field(default_factory=dict)
    bars_elapsed: int = 0
    max_price_since_entry: float = 0.0

    # ML: id записи в ml_dataset.jsonl для обновления меток
    ml_record_id:  str   = ""
    critic_record_id: str = ""

    # П1: режим сигнала определяет trail_k и max_hold_bars
    signal_mode:   str   = "trend"    # "trend"/"strong_trend"/"retest"/"breakout"
    trail_k:       float = 2.0        # множитель ATR (берётся из config по режиму)
    max_hold_bars: int   = 16         # лимит баров в позиции (по режиму)

    # ATR trailing stop — обновляется каждый бар вверх, никогда вниз
    # Выход срабатывает когда цена падает ниже trail_stop
    trail_stop: float = 0.0

    # MACD Exit Warning — счётчик баров подряд с падающей гистограммой
    macd_warn_streak: int = 0
    macd_warned:      bool = False  # не спамим одним предупреждением
    # ФИКС: streak обновляется только один раз на каждый новый закрытый бар,
    # а не при каждом поллинге (60с) — иначе через 3 минуты ложные алерты на 30 монетах.
    last_macd_bar_i: int = -1

    def pnl_pct(self, current_price: float) -> float:
        return (current_price / self.entry_price - 1.0) * 100.0

    def prediction_summary(self) -> str:
        parts = []
        horizons = self.prediction_horizons or _position_forward_horizons(self.tf, self.signal_mode)
        for h in horizons:
            result = self.predictions.get(h)
            if result is None:
                parts.append(f"T+{h}: ⏳")
            elif result:
                parts.append(f"T+{h}: ✅")
            else:
                parts.append(f"T+{h}: ❌")
        return "  ".join(parts)


# ── Shared monitor state ───────────────────────────────────────────────────────

@dataclass
class MonitorState:
    hot_coins:  List[CoinReport] = field(default_factory=list)
    positions:  Dict[str, OpenPosition] = field(default_factory=dict)
    running:    bool = False
    task:       Optional[asyncio.Task] = None
    # П3: cooldown после выхода — {symbol: unix_ms_until_which_skip}
    # Хранит unix-timestamp в мс до которого повторный вход заблокирован.
    # Всегда устанавливается как: data["t"][i] + COOLDOWN_BARS * bar_ms
    cooldowns:     Dict[str, int]  = field(default_factory=dict)
    # Флаг «cooldown уже залогирован» — отдельный dict чтобы не мешать типам
    cd_logged:     Dict[str, bool] = field(default_factory=dict)
    # Деdup для portfolio BLOCK логов: {symbol: последний_ts_ms когда логировали}.
    # Портфельный лимит проверяется каждые 60с → без dedup = 100+ строк на монету.
    # Логируем не чаще 1 раза в BLOCK_LOG_INTERVAL_BARS баров (по умолчанию 4 = 1ч на 15m).
    block_logged:  Dict[str, int]  = field(default_factory=dict)
    watch_alert_logged: Dict[str, int] = field(default_factory=dict)
    cluster_cap_alert_logged: Dict[str, str] = field(default_factory=dict)
    chase_guard_alert_logged: Dict[str, str] = field(default_factory=dict)
    score_gate_alert_logged: Dict[str, int] = field(default_factory=dict)
    # Notification-only local-day history. It distinguishes the first accepted
    # entry from later same-day re-entries and never participates in admission.
    entry_alert_history: Dict[str, dict] = field(default_factory=dict)
    blocked_learning_logged: Dict[str, int] = field(default_factory=dict)
    scout_shadow_logged: Dict[str, int] = field(default_factory=dict)
    wakeup_shadow_logged: Dict[str, int] = field(default_factory=dict)
    regime_start_logged: Dict[str, int] = field(default_factory=dict)
    suspicious_reentry_watch: Dict[str, dict] = field(default_factory=dict)
    suspicious_reentry_shadow_logged: Dict[str, int] = field(default_factory=dict)
    observable_tail_shadow_watch: Dict[str, dict] = field(default_factory=dict)
    time_block_recent: Dict[str, dict] = field(default_factory=dict)
    time_block_streaks: Dict[str, dict] = field(default_factory=dict)
    last_discovery_ts: int = 0
    last_wakeup_ts: int = 0
    last_regime_start_ts: int = 0
    recent_discoveries: Dict[str, dict] = field(default_factory=dict)
    discovery_task: Optional[asyncio.Task] = None
    wakeup_task: Optional[asyncio.Task] = None
    regime_start_task: Optional[asyncio.Task] = None
    poll_cursor: int = 0


def _tf_bar_ms(tf: str) -> int:
    return 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000


def _select_poll_coins(
    coins: List[CoinReport],
    position_symbols: set[str],
    cap: int,
    cursor: int,
) -> tuple[List[CoinReport], int]:
    """Select one bounded, starvation-free poll slice.

    Open positions are included on every cycle. Remaining capacity rotates
    through the non-position population in stable list order.
    """
    unique: List[CoinReport] = []
    seen: set[str] = set()
    for report in coins:
        if report.symbol in seen:
            continue
        seen.add(report.symbol)
        unique.append(report)

    if cap <= 0 or len(unique) <= cap:
        return unique, cursor

    held = [report for report in unique if report.symbol in position_symbols]
    rest = [report for report in unique if report.symbol not in position_symbols]
    budget = max(0, cap - len(held))
    if not rest or budget <= 0:
        # Safety takes precedence over the request budget: if restored live
        # positions exceed the configured cap, poll every position and no
        # non-position symbol this cycle.
        return held, cursor % max(1, len(rest))

    budget = min(budget, len(rest))
    start = cursor % len(rest)
    selected = rest[start:start + budget]
    if len(selected) < budget:
        selected += rest[:budget - len(selected)]
    return held + selected, (start + budget) % len(rest)


def _build_full_watchlist_reports(
    watchlist: List[str],
    in_play: List[CoinReport],
    skipped: List[CoinReport],
    existing: List[CoinReport],
    default_tf: str = "15m",
) -> List[CoinReport]:
    """Build one stable report per watchlist symbol without losing scan state."""
    scanned: Dict[str, CoinReport] = {}
    for report in [*in_play, *skipped]:
        scanned.setdefault(report.symbol, report)
    previous = {report.symbol: report for report in existing}
    reports: List[CoinReport] = []
    seen: set[str] = set()
    for raw_symbol in watchlist:
        symbol = str(raw_symbol or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        seen.add(symbol)
        report = scanned.get(symbol) or previous.get(symbol)
        if report is None:
            report = CoinReport(
                symbol=symbol,
                tf=default_tf,
                today_signals=0,
                today_accuracy={},
                today_confirmed=False,
                best_horizon=0,
                best_accuracy=0.0,
                in_play=False,
                note="full-watchlist monitoring; awaiting analysis",
            )
        reports.append(report)
    return reports


def _build_shortlist_reports(
    in_play: List[CoinReport],
    skipped: List[CoinReport],
) -> List[CoinReport]:
    """Legacy rollback policy: confirmed reports plus active skipped signals."""
    reports = list(in_play)
    seen = {report.symbol for report in reports}
    for report in skipped:
        if report.signal_now and report.symbol not in seen:
            reports.append(report)
            seen.add(report.symbol)
    return reports


def _normalize_forward_horizons(values) -> tuple[int, ...]:
    seen: set[int] = set()
    result: list[int] = []
    for raw in values or ():
        try:
            horizon = int(raw)
        except Exception:
            continue
        if horizon <= 0 or horizon in seen:
            continue
        seen.add(horizon)
        result.append(horizon)
    if result:
        return tuple(result)
    return tuple(int(h) for h in getattr(config, "FORWARD_BARS", [3, 5, 10]))


def _position_forward_horizons(tf: str, mode: str) -> tuple[int, ...]:
    if tf == "15m" and mode in tuple(
        getattr(config, "FORWARD_BARS_15M_FAST_MODES", ("breakout", "retest", "impulse_speed"))
    ):
        return _normalize_forward_horizons(getattr(config, "FORWARD_BARS_15M_FAST", [2, 5, 7]))
    return _normalize_forward_horizons(getattr(config, "FORWARD_BARS", [3, 5, 10]))


def _signal_cluster_bucket(tf: str, mode: str) -> str:
    if tf == "15m" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_SHORT_BOUNCE_MODES", ("breakout", "retest"))
    ):
        return "15m_short_bounce"
    if tf == "15m" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_IMPULSE_MODES", ("impulse_speed",))
    ):
        return "15m_impulse"
    if tf == "15m" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_MOMENTUM_MODES", ("trend", "strong_trend", "impulse"))
    ):
        return "15m_momentum"
    if tf == "15m" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_ALIGNMENT_MODES", ("alignment",))
    ):
        return "15m_alignment"
    if tf == "1h" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_RETEST_MODES", ("retest",))
    ):
        return "1h_retest"
    if tf == "1h" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_MOMENTUM_MODES", ("trend", "strong_trend", "impulse_speed", "impulse"))
    ):
        return "1h_momentum"
    if tf == "1h" and mode in tuple(
        getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_ALIGNMENT_MODES", ("alignment",))
    ):
        return "1h_alignment"
    return ""


def _open_signal_cluster_cap_reason(
    sym: str,
    state: "MonitorState",
    *,
    tf: str,
    mode: str,
    max_positions_override: Optional[int] = None,
) -> str:
    if not bool(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_ENABLED", False)):
        return ""
    bucket = _signal_cluster_bucket(tf, mode)
    if not bucket:
        return ""
    if _portfolio_open_count(state) < _portfolio_position_capacity(max_positions_override):
        return ""

    if bucket == "15m_short_bounce":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_SHORT_BOUNCE_MAX", 2)))
    elif bucket == "15m_impulse":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_IMPULSE_MAX", 2)))
    elif bucket == "15m_momentum":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_MOMENTUM_MAX", 2)))
    elif bucket == "15m_alignment":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_15M_ALIGNMENT_MAX", 2)))
    elif bucket == "1h_retest":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_RETEST_MAX", 2)))
    elif bucket == "1h_momentum":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_MOMENTUM_MAX", 2)))
    elif bucket == "1h_alignment":
        max_open = max(1, int(getattr(config, "OPEN_SIGNAL_CLUSTER_CAP_1H_ALIGNMENT_MAX", 2)))
    else:
        return ""

    open_cluster: list[str] = []
    for open_sym, pos in state.positions.items():
        if open_sym == sym:
            continue
        if _signal_cluster_bucket(str(getattr(pos, "tf", "")), str(getattr(pos, "signal_mode", ""))) != bucket:
            continue
        open_cluster.append(open_sym)

    if len(open_cluster) >= max_open:
        names = ", ".join(open_cluster[:4])
        return f"open cluster cap: {bucket} already {len(open_cluster)}/{max_open} ({names})"
    return ""


def _signal_snapshot(feat: dict, c: np.ndarray, idx: int, tf: str = "") -> Optional[dict]:
    if idx < 0 or idx >= len(c):
        return None
    entry_ok, _ = check_entry_conditions(feat, idx, c, tf=tf)
    brk_ok, _ = check_breakout_conditions(feat, idx)
    ret_ok, _ = check_retest_conditions(feat, idx)
    surge_ok, _ = check_trend_surge_conditions(feat, idx)
    imp_ok, _ = check_impulse_conditions(feat, idx)
    aln_ok, _ = check_alignment_conditions(feat, idx, tf=tf)
    alignment_buy_enabled = bool(getattr(config, "ALIGNMENT_BUY_ENABLED", False))
    if not any((entry_ok, brk_ok, ret_ok, surge_ok, imp_ok, aln_ok and alignment_buy_enabled)):
        return None
    if brk_ok:
        mode = "breakout"
    elif ret_ok:
        mode = "retest"
    elif entry_ok:
        mode, _ = get_effective_entry_mode(feat, idx, c, tf=tf)
    elif surge_ok:
        mode = "impulse_speed"
    elif imp_ok:
        mode = "impulse"
    elif alignment_buy_enabled and aln_ok:
        mode = "alignment"
    else:
        return None
    return {
        "idx": idx,
        "mode": mode,
        "price": float(c[idx]),
    }


def _candidate_score_snapshot(
    *,
    report: CoinReport,
    feat: dict,
    data: np.ndarray,
    idx: int,
    tf: str,
    mode: str,
) -> dict:
    price = float(data["c"][idx])
    ema20 = float(feat["ema_fast"][idx]) if np.isfinite(feat["ema_fast"][idx]) else 0.0
    slope = float(feat["slope"][idx]) if np.isfinite(feat["slope"][idx]) else 0.0
    adx = float(feat["adx"][idx]) if np.isfinite(feat["adx"][idx]) else 0.0
    rsi = float(feat["rsi"][idx]) if np.isfinite(feat["rsi"][idx]) else 50.0
    vol_x = float(feat["vol_x"][idx]) if np.isfinite(feat["vol_x"][idx]) else 0.0
    daily_range = float(feat["daily_range_pct"][idx]) if np.isfinite(feat["daily_range_pct"][idx]) else 0.0
    today_change, forecast = _ensure_report_move_features(report, data=data, i=idx, feat=feat)
    base_score = _entry_signal_score(
        mode=mode,
        price=price,
        ema20=ema20,
        slope=slope,
        adx=adx,
        rsi=rsi,
        vol_x=vol_x,
        daily_range=daily_range,
    )
    candidate_score = (
        base_score
        + float(getattr(report, "wakeup_priority_bonus", 0.0))
        + _top_mover_score_bonus(today_change)
        + _forecast_return_score_bonus(forecast)
    )
    score_floor = _entry_score_floor(tf) if getattr(config, "ENTRY_SCORE_MIN_ENABLED", False) else 0.0
    return {
        "price": price,
        "ema20": ema20,
        "slope": slope,
        "adx": adx,
        "rsi": rsi,
        "vol_x": vol_x,
        "daily_range": daily_range,
        "today_change_pct": today_change,
        "forecast_return_pct": forecast,
        "base_score": base_score,
        "candidate_score": candidate_score,
        "score_floor": score_floor,
    }


def _register_observable_tail_shadow(
    state: MonitorState,
    pos: OpenPosition,
    *,
    exit_reason: str,
    exit_price: float,
    exit_ts: int,
    pnl_pct: float,
) -> None:
    if not bool(getattr(config, "OBSERVABLE_TAIL_SHADOW_ENABLED", False)):
        return
    selector = str(getattr(config, "OBSERVABLE_TAIL_SHADOW_SELECTOR", "non_ema_positive_giveback"))
    entry_price = float(getattr(pos, "entry_price", 0.0) or 0.0)
    peak_price = max(float(getattr(pos, "max_price_since_entry", 0.0) or 0.0), entry_price, float(exit_price))
    mfe_pct = (peak_price / entry_price - 1.0) * 100.0 if entry_price > 0.0 else 0.0
    giveback_pct = max(0.0, float(mfe_pct) - float(pnl_pct))
    if not _observable_tail_shadow_selector_matches(
        selector=selector,
        exit_reason=exit_reason,
        pnl_pct=float(pnl_pct),
        mfe_pct=float(mfe_pct),
        giveback_pct=float(giveback_pct),
    ):
        return
    horizons = _normalize_forward_horizons(getattr(config, "OBSERVABLE_TAIL_SHADOW_HORIZONS", (2, 5, 10)))
    if not horizons:
        return
    sell_fraction = min(1.0, max(0.0, float(getattr(config, "OBSERVABLE_TAIL_SHADOW_SELL_FRACTION", 0.5))))
    tf = str(getattr(pos, "tf", "15m"))
    mode = str(getattr(pos, "signal_mode", "trend"))
    state.observable_tail_shadow_watch[pos.symbol] = {
        "exit_ts": int(exit_ts),
        "until_ts": int(exit_ts) + max(horizons) * _tf_bar_ms(tf),
        "tf": tf,
        "mode": mode,
        "selector": selector,
        "exit_price": float(exit_price),
        "exit_pnl_pct": float(pnl_pct),
        "mfe_pct": float(mfe_pct),
        "giveback_pct": float(giveback_pct),
        "sell_fraction": float(sell_fraction),
        "horizons": horizons,
        "labeled": set(),
        "ml_record_id": str(getattr(pos, "ml_record_id", "") or ""),
        "critic_record_id": str(getattr(pos, "critic_record_id", "") or ""),
    }
    botlog.log_observable_tail_shadow_candidate(
        sym=pos.symbol,
        tf=tf,
        mode=mode,
        selector=selector,
        exit_price=float(exit_price),
        exit_pnl_pct=float(pnl_pct),
        mfe_pct=float(mfe_pct),
        giveback_pct=float(giveback_pct),
        exit_reason=str(exit_reason),
        sell_fraction=float(sell_fraction),
    )


def _observable_tail_shadow_selector_matches(
    *,
    selector: str,
    exit_reason: str,
    pnl_pct: float,
    mfe_pct: float,
    giveback_pct: float,
) -> bool:
    if _exit_reason_bucket(exit_reason) == "ema_break":
        return False
    if selector == "non_ema_positive_giveback":
        return float(pnl_pct) > float(
            getattr(config, "OBSERVABLE_TAIL_SHADOW_MIN_PNL_PCT", 0.0)
        ) and float(giveback_pct) >= float(
            getattr(config, "OBSERVABLE_TAIL_SHADOW_MIN_GIVEBACK_PCT", 0.5)
        )
    if selector == "exclude_ema_and_false_cleanup":
        return float(pnl_pct) > float(
            getattr(config, "OBSERVABLE_TAIL_SHADOW_MIN_PNL_PCT", -0.5)
        ) and float(mfe_pct) >= float(
            getattr(config, "OBSERVABLE_TAIL_SHADOW_MIN_MFE_PCT", 1.0)
        )
    if selector == "non_ema_mfe150":
        return float(mfe_pct) >= float(
            getattr(config, "OBSERVABLE_TAIL_SHADOW_MIN_MFE_PCT", 1.5)
        )
    return False


async def _update_observable_tail_shadow(
    *,
    state: MonitorState,
    sym: str,
    tf: str,
    data: np.ndarray,
    idx: int,
) -> None:
    watch = state.observable_tail_shadow_watch.get(sym)
    if not watch or str(watch.get("tf")) != str(tf):
        return
    current_ts = int(data["t"][idx])
    exit_ts = int(watch.get("exit_ts", 0) or 0)
    if current_ts <= exit_ts:
        return
    bar_ms = _tf_bar_ms(tf)
    bars_since_exit = int((current_ts - exit_ts) // bar_ms)
    labeled = watch.setdefault("labeled", set())
    exit_price = float(watch.get("exit_price", 0.0) or 0.0)
    if exit_price <= 0.0:
        state.observable_tail_shadow_watch.pop(sym, None)
        return
    for horizon in tuple(watch.get("horizons") or ()):
        horizon = int(horizon)
        if horizon in labeled or bars_since_exit < horizon:
            continue
        target_ts = exit_ts + horizon * bar_ms
        target_indices = np.flatnonzero((data["t"][: idx + 1] >= target_ts))
        if len(target_indices) == 0:
            continue
        forward_idx = int(target_indices[0])
        price = float(data["c"][forward_idx])
        tail_return_pct = (price / exit_price - 1.0) * 100.0
        partial_delta_pct = (1.0 - float(watch.get("sell_fraction", 0.5))) * tail_return_pct
        labeled.add(horizon)
        labels = {
            f"observable_tail_ret_{horizon}": round(float(tail_return_pct), 4),
            f"observable_tail_partial_delta_{horizon}": round(float(partial_delta_pct), 4),
        }
        ml_record_id = str(watch.get("ml_record_id", "") or "")
        critic_record_id = str(watch.get("critic_record_id", "") or "")
        if ml_record_id:
            await run_evidence_io(ml_dataset.fill_learning_labels, ml_record_id, labels)
        if critic_record_id:
            await run_evidence_io(critic_dataset.fill_learning_labels, critic_record_id, labels)
        botlog.log_observable_tail_shadow_label(
            sym=sym,
            tf=tf,
            mode=str(watch.get("mode", "trend")),
            selector=str(watch.get("selector", "")),
            horizon=horizon,
            exit_price=exit_price,
            forward_price=price,
            tail_return_pct=tail_return_pct,
            partial_delta_pct=partial_delta_pct,
        )
    horizons = tuple(int(value) for value in (watch.get("horizons") or ()))
    if (horizons and all(value in labeled for value in horizons)) or current_ts > int(watch.get("until_ts", 0) or 0):
        state.observable_tail_shadow_watch.pop(sym, None)


def _register_suspicious_reentry_watch(
    state: MonitorState,
    pos: OpenPosition,
    *,
    exit_reason: str,
    exit_price: float,
    exit_ts: int,
    pnl_pct: float,
) -> None:
    try:
        from actual_canary_outcomes import runtime as canary_observation
        canary_observation('request',pos.symbol,pos.tf,int(pos.entry_ts),int(exit_ts),
                           float(exit_price),str(exit_reason))
    except Exception as observation_error:
        log.warning('Canary exit request unavailable: %s',observation_error)
    _register_observable_tail_shadow(
        state,
        pos,
        exit_reason=exit_reason,
        exit_price=exit_price,
        exit_ts=exit_ts,
        pnl_pct=pnl_pct,
    )
    if not bool(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_ENABLED", False)):
        return
    max_price = max(float(getattr(pos, "max_price_since_entry", 0.0) or 0.0), float(getattr(pos, "entry_price", 0.0)), exit_price)
    mfe_pct = (max_price / pos.entry_price - 1.0) * 100.0 if pos.entry_price > 0 else 0.0
    score = _suspicious_reentry_exit_score(
        mode=str(getattr(pos, "signal_mode", "trend")),
        reason=exit_reason,
        current_pnl=pnl_pct,
        max_favorable_pct=mfe_pct,
        bars_held=int(getattr(pos, "bars_elapsed", 0)),
    )
    score_floor = float(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_EXIT_SCORE_MIN", 0.68))
    mfe_floor = float(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_MIN_MFE_PCT", 1.0))
    mode = str(getattr(pos, "signal_mode", "trend"))
    tf = str(getattr(pos, "tf", "15m"))
    decision = "registered"
    if score < score_floor:
        decision = "rejected_exit_score"
        botlog.log_suspicious_reentry_watch_decision(
            sym=pos.symbol,
            tf=tf,
            mode=mode,
            decision=decision,
            exit_score=float(score),
            score_floor=score_floor,
            mfe_pct=float(mfe_pct),
            mfe_floor=mfe_floor,
            exit_reason=str(exit_reason),
            exit_pnl_pct=float(pnl_pct),
            bars_held=int(getattr(pos, "bars_elapsed", 0)),
        )
        return
    if mfe_pct < mfe_floor:
        decision = "rejected_mfe"
        botlog.log_suspicious_reentry_watch_decision(
            sym=pos.symbol,
            tf=tf,
            mode=mode,
            decision=decision,
            exit_score=float(score),
            score_floor=score_floor,
            mfe_pct=float(mfe_pct),
            mfe_floor=mfe_floor,
            exit_reason=str(exit_reason),
            exit_pnl_pct=float(pnl_pct),
            bars_held=int(getattr(pos, "bars_elapsed", 0)),
        )
        return
    window_bars = int(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_WINDOW_BARS", 8))
    state.suspicious_reentry_watch[pos.symbol] = {
        "until_ts": int(exit_ts) + window_bars * _tf_bar_ms(str(getattr(pos, "tf", "15m"))),
        "exit_ts": int(exit_ts),
        "tf": tf,
        "mode": mode,
        "exit_reason": str(exit_reason),
        "exit_price": float(exit_price),
        "entry_price": float(getattr(pos, "entry_price", 0.0) or 0.0),
        "exit_pnl_pct": float(pnl_pct),
        "mfe_pct": float(mfe_pct),
        "exit_score": float(score),
        "ml_record_id": str(getattr(pos, "ml_record_id", "") or ""),
        "critic_record_id": str(getattr(pos, "critic_record_id", "") or ""),
        "bars_held": int(getattr(pos, "bars_elapsed", 0)),
    }
    botlog.log_suspicious_reentry_watch_decision(
        sym=pos.symbol,
        tf=tf,
        mode=mode,
        decision=decision,
        exit_score=float(score),
        score_floor=score_floor,
        mfe_pct=float(mfe_pct),
        mfe_floor=mfe_floor,
        exit_reason=str(exit_reason),
        exit_pnl_pct=float(pnl_pct),
        bars_held=int(getattr(pos, "bars_elapsed", 0)),
    )


async def _maybe_send_suspicious_reentry_shadow_alert(
    *,
    state: MonitorState,
    send: SendFn,
    report: CoinReport,
    sym: str,
    tf: str,
    data: np.ndarray,
    feat: dict,
    idx: int,
    cooldown_until_ms: int,
) -> None:
    if not bool(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_ENABLED", False)):
        return
    watch = state.suspicious_reentry_watch.get(sym)
    if not watch:
        return
    current_ts_ms = int(data["t"][idx])
    if current_ts_ms > int(watch.get("until_ts", 0)):
        state.suspicious_reentry_watch.pop(sym, None)
        return
    snapshot = _signal_snapshot(feat, data["c"].astype(float), idx, tf=tf)
    if snapshot is None:
        return
    mode = str(snapshot["mode"])
    metrics = _candidate_score_snapshot(report=report, feat=feat, data=data, idx=idx, tf=tf, mode=mode)
    if not _suspicious_reentry_candidate_ok(
        mode=mode,
        candidate_score=float(metrics["candidate_score"]),
        adx=float(metrics["adx"]),
    ):
        return
    dedup_bars = int(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_DEDUP_BARS", 8))
    last_ts = int(state.suspicious_reentry_shadow_logged.get(sym, 0) or 0)
    if current_ts_ms - last_ts < dedup_bars * _tf_bar_ms(tf):
        return
    state.suspicious_reentry_shadow_logged[sym] = current_ts_ms
    bar_ms = _tf_bar_ms(tf)
    bars_since_exit = max(0, (current_ts_ms - int(watch.get("exit_ts", 0))) // bar_ms)
    cooldown_bars_left = max(0, (int(cooldown_until_ms) - current_ts_ms) // bar_ms)
    botlog.log_suspicious_reentry_shadow(
        sym=sym,
        tf=tf,
        mode=mode,
        price=float(metrics["price"]),
        candidate_score=float(metrics["candidate_score"]),
        exit_score=float(watch.get("exit_score", 0.0)),
        exit_reason=str(watch.get("exit_reason", "")),
        exit_pnl_pct=float(watch.get("exit_pnl_pct", 0.0)),
        mfe_pct=float(watch.get("mfe_pct", 0.0)),
        bars_since_exit=int(bars_since_exit),
        cooldown_bars_left=int(cooldown_bars_left),
    )
    exit_price = float(watch.get("exit_price", 0.0) or 0.0)
    continuation_pct = (float(metrics["price"]) / exit_price - 1.0) * 100.0 if exit_price > 0 else 0.0
    false_early_exit = continuation_pct >= float(
        getattr(config, "EXIT_LEARNING_POST_EXIT_CONTINUATION_MIN_PCT", 1.0)
    )
    continuation_labels = {
        "post_exit_continuation_pct": round(float(continuation_pct), 4),
        "post_exit_continuation_bars": int(bars_since_exit),
        "post_exit_continuation_price": round(float(metrics["price"]), 8),
        "post_exit_candidate_score": round(float(metrics["candidate_score"]), 4),
        "false_early_exit": bool(false_early_exit),
        "cooldown_harm_pct": round(float(max(0.0, continuation_pct)), 4),
    }
    ml_record_id = str(watch.get("ml_record_id", "") or "")
    critic_record_id = str(watch.get("critic_record_id", "") or "")
    if ml_record_id:
        await run_evidence_io(ml_dataset.fill_learning_labels, ml_record_id, continuation_labels)
    if critic_record_id:
        await run_evidence_io(
            critic_dataset.fill_learning_labels,
            critic_record_id,
            continuation_labels,
        )
    botlog.log_exit_learning(
        sym=sym,
        tf=tf,
        mode=mode,
        label_type="post_exit_continuation",
        record_id=ml_record_id,
        critic_record_id=critic_record_id,
        exit_reason=str(watch.get("exit_reason", "")),
        exit_pnl_pct=float(watch.get("exit_pnl_pct", 0.0)),
        bars_held=int(watch.get("bars_held", 0) or 0),
        continuation_pct=float(continuation_pct),
        continuation_bars=int(bars_since_exit),
        candidate_score=float(metrics["candidate_score"]),
    )
    if bool(getattr(config, "SUSPICIOUS_REENTRY_SHADOW_TELEGRAM_ENABLED", True)):
        await send(
            "🔁 *SHADOW RE-ENTRY* — не BUY\n\n"
            f"*{sym}*  `[{tf}]`  {mode}\n"
            f"Цена: `{float(metrics['price']):.6g}`\n"
            f"candidate score: `{float(metrics['candidate_score']):.1f}`  ADX: `{float(metrics['adx']):.1f}`\n"
            f"exit risk: `{float(watch.get('exit_score', 0.0)):.2f}`  MFE: `{float(watch.get('mfe_pct', 0.0)):.2f}%`\n"
            f"exit pnl: `{float(watch.get('exit_pnl_pct', 0.0)):+.2f}%`\n"
            f"exit reason: {watch.get('exit_reason')}\n"
            f"cooldown left: `{int(cooldown_bars_left)}` bars\n"
            "Action: observe only; no position opened."
        )


def _coin_report_priority(report: CoinReport) -> tuple:
    return (
        bool(report.signal_now),
        float(getattr(report, "wakeup_priority_bonus", 0.0)),
        _signal_priority(getattr(report, "signal_mode", "")),
        float(getattr(report, "forecast_return_pct", 0.0)),
        float(getattr(report, "today_change_pct", 0.0)),
        bool(report.today_confirmed),
        int(report.today_signals),
        float(report.best_accuracy),
    )


def _rolling_median_vol_x(values: np.ndarray, i: int, lookback: int = 20) -> float:
    if i < lookback:
        return 0.0
    base = float(np.median(values[i - lookback:i]))
    return float(values[i] / base) if base > 0 else 0.0


async def _wakeup_scout_snapshot(
    session: aiohttp.ClientSession,
    sym: str,
) -> Optional[tuple[CoinReport, int, dict]]:
    if not getattr(config, "WAKEUP_SCOUT_ENABLED", False):
        return None
    one_m = await fetch_klines(
        session, sym, "1m", limit=int(getattr(config, "WAKEUP_SCOUT_1M_LIMIT", 100))
    )
    if one_m is None or len(one_m) < 80:
        return None
    c1, f1 = await _compute_features_from_data(one_m)
    i1 = len(one_m) - 2
    ema20_1 = float(f1["ema_fast"][i1])
    ema50_1 = float(f1["ema_slow"][i1])
    slope_1 = float(f1["slope"][i1])
    rsi_1 = float(f1["rsi"][i1])
    adx_1 = float(f1["adx"][i1])
    vol_x_1 = _rolling_median_vol_x(one_m["v"], i1)
    if not all(np.isfinite([ema20_1, ema50_1, slope_1, rsi_1, adx_1, vol_x_1])):
        return None
    recent_high = float(np.max(one_m["h"][max(0, i1 - int(getattr(config, "WAKEUP_SCOUT_1M_RECENT_HIGH_LOOKBACK", 20))):i1]))
    high_gap_pct = ((recent_high / float(c1[i1])) - 1.0) * 100.0 if c1[i1] > 0 else 999.0
    persist_window = int(getattr(config, "WAKEUP_SCOUT_1M_PERSIST_WINDOW", 5))
    persist_count = sum(
        1
        for j in range(max(0, i1 - persist_window + 1), i1 + 1)
        if np.isfinite(f1["ema_fast"][j])
        and np.isfinite(f1["slope"][j])
        and float(c1[j]) > float(f1["ema_fast"][j])
        and float(f1["slope"][j]) > 0.0
    )
    if not (
        float(c1[i1]) > ema20_1 > ema50_1
        and slope_1 >= float(getattr(config, "WAKEUP_SCOUT_1M_SLOPE_MIN", 0.05))
        and adx_1 >= float(getattr(config, "WAKEUP_SCOUT_1M_ADX_MIN", 14.0))
        and float(getattr(config, "WAKEUP_SCOUT_1M_RSI_MIN", 52.0)) <= rsi_1 <= float(getattr(config, "WAKEUP_SCOUT_1M_RSI_MAX", 78.0))
        and vol_x_1 >= float(getattr(config, "WAKEUP_SCOUT_1M_VOL_X_MIN", 1.15))
        and high_gap_pct <= float(getattr(config, "WAKEUP_SCOUT_1M_RECENT_HIGH_GAP_MAX_PCT", 0.20))
        and persist_count >= int(getattr(config, "WAKEUP_SCOUT_1M_PERSIST_MIN", 3))
    ):
        return None
    fifteen_m = await fetch_klines(session, sym, "15m", limit=config.LIVE_LIMIT)
    if fifteen_m is None or len(fifteen_m) < 60:
        return None
    c15, f15 = await _compute_features_from_data(fifteen_m)
    i15 = len(fifteen_m) - 2
    ema20_15 = float(f15["ema_fast"][i15])
    ema50_15 = float(f15["ema_slow"][i15])
    slope_15 = float(f15["slope"][i15])
    rsi_15 = float(f15["rsi"][i15])
    adx_15 = float(f15["adx"][i15])
    if not all(np.isfinite([ema20_15, ema50_15, slope_15, rsi_15, adx_15])):
        return None
    if not (
        float(c15[i15]) > ema20_15 > ema50_15
        and slope_15 > float(getattr(config, "WAKEUP_SCOUT_15M_SLOPE_MIN", 0.0))
        and adx_15 >= float(getattr(config, "WAKEUP_SCOUT_15M_ADX_MIN", 10.0))
        and float(getattr(config, "WAKEUP_SCOUT_15M_RSI_MIN", 48.0)) <= rsi_15 <= float(getattr(config, "WAKEUP_SCOUT_15M_RSI_MAX", 80.0))
    ):
        return None
    report = replace(
        await _analyze_coin_live(sym, "15m", fifteen_m),
        wakeup_shadow=True,
        wakeup_ts=int(one_m["t"][i1]),
        wakeup_priority_bonus=float(getattr(config, "WAKEUP_SCOUT_PRIORITY_BONUS", 4.0)),
    )
    return report, int(fifteen_m["t"][i15]), {
        "price": float(c15[i15]),
        "ema20": ema20_15,
        "slope": slope_15,
        "rsi": rsi_15,
        "adx": adx_15,
        "vol_x": float(f15["vol_x"][i15]) if np.isfinite(f15["vol_x"][i15]) else 0.0,
        "daily_range": float(f15["daily_range_pct"][i15]) if np.isfinite(f15["daily_range_pct"][i15]) else 0.0,
        "macd_hist": float(f15["macd_hist"][i15]) if np.isfinite(f15["macd_hist"][i15]) else 0.0,
        "one_m_ts": int(one_m["t"][i1]),
    }


async def _discover_new_hot_coins(
    session: aiohttp.ClientSession,
    state: "MonitorState",
    send: SendFn,
) -> int:
    """
    Постоянный discovery-слой поверх основного мониторинга.
    Нужен чтобы новые сигналы не ждали редкого auto_reanalyze и не терялись между пересчётами.
    """
    watchlist = config.load_watchlist()
    if not watchlist:
        return 0
    existing_by_sym = {r.symbol: (idx, r) for idx, r in enumerate(state.hot_coins)}

    tasks = [
        (sym, tf, asyncio.create_task(fetch_klines(session, sym, tf, limit=config.LIVE_LIMIT)))
        for sym in watchlist
        for tf in config.TIMEFRAMES
    ]

    best: Dict[str, tuple[CoinReport, int]] = {}
    for idx, (sym, tf, task) in enumerate(tasks, start=1):
        data = await task
        if data is None:
            continue
        report = await _analyze_coin_live(sym, tf, data)
        if not report.signal_now and len(data) >= 2:
            try:
                _, feat = await _compute_features_from_data(data)
                i_now = len(data) - 2
                surge_ok, _ = check_trend_surge_conditions(feat, i_now)
                if surge_ok:
                    report = replace(
                        report,
                        signal_now=True,
                        signal_mode="impulse_speed",
                        no_signal_reason="",
                    )
            except Exception:
                pass
        if not report.signal_now:
            continue
        report_bar_ts = int(data["t"][-2]) if len(data["t"]) >= 2 else 0
        prev = best.get(sym)
        if prev is None or _coin_report_priority(report) > _coin_report_priority(prev[0]):
            best[sym] = (report, report_bar_ts)
        if idx % 12 == 0:
            await asyncio.sleep(0)

    added = 0
    for idx, (report, report_bar_ts) in enumerate(
        sorted(best.values(), key=lambda item: _coin_report_priority(item[0]), reverse=True),
        start=1,
    ):
        discovery_action = "add"
        existing = existing_by_sym.get(report.symbol)
        if existing is not None:
            idx, current = existing
            if _coin_report_priority(report) <= _coin_report_priority(current):
                # One unchanged hot symbol must not abort routing of the other
                # discovery candidates produced by the same market scan.
                continue
            state.hot_coins[idx] = report
            discovery_action = "upgrade"
        else:
            if report.symbol in state.positions:
                # Likewise, an already-open symbol is local to that candidate;
                # later candidates may still need to enter monitoring.
                continue
            state.hot_coins.append(report)
        state.recent_discoveries[report.symbol] = {
            "tf": report.tf,
            "mode": report.signal_mode,
            "price": float(report.current_price),
            "bar_ts": report_bar_ts,
        }
        added += 1
        log.info(
            "DISCOVERY %s %s [%s] mode=%s price=%.6g",
            discovery_action.upper(),
            report.symbol,
            report.tf,
            report.signal_mode,
            report.current_price,
        )
        if getattr(config, "SEND_DISCOVERY_NOTIFICATIONS", False):
            try:
                await send(
                    f"🛰 *Новый live-сигнал добавлен в мониторинг*\n\n"
                    f"*{report.symbol}*  `[{report.tf}]`\n"
                    f"режим: `{report.signal_mode or 'buy'}`\n"
                    f"цена: `{report.current_price:.6g}`\n"
                    f"RSI: `{report.current_rsi:.1f}`  ADX: `{report.current_adx:.1f}`  vol×: `{report.current_vol_x:.2f}`"
                )
            except Exception as e:
                log.warning("discovery send failed for %s: %s", report.symbol, e)
        if idx % 12 == 0:
            await asyncio.sleep(0)

    return added


async def _run_wakeup_scout(
    session: aiohttp.ClientSession,
    state: "MonitorState",
) -> int:
    watchlist = config.load_watchlist()
    if not watchlist or not getattr(config, "WAKEUP_SCOUT_ENABLED", False):
        return 0
    existing_by_sym = {r.symbol: (idx, r) for idx, r in enumerate(state.hot_coins)}
    wakeup_best: Dict[str, tuple[CoinReport, int, dict]] = {}
    for idx, sym in enumerate(watchlist, start=1):
        snapshot = await _wakeup_scout_snapshot(session, sym)
        if snapshot is not None:
            wakeup_best[sym] = snapshot
        if idx % 12 == 0:
            await asyncio.sleep(0)

    added = 0
    for report, report_bar_ts, snapshot in wakeup_best.values():
        dedup_until = state.wakeup_shadow_logged.get(report.symbol, 0)
        if int(snapshot["one_m_ts"]) < dedup_until:
            continue
        state.wakeup_shadow_logged[report.symbol] = int(snapshot["one_m_ts"]) + int(
            getattr(config, "WAKEUP_SCOUT_DEDUP_MINUTES", 60)
        ) * 60 * 1000
        reason = (
            f"wake-up scout {getattr(config, 'WAKEUP_SCOUT_PROFILE', 'wake_up_1m_light15_v1')}: "
            f"1m trigger -> soft 15m confirm, bonus {report.wakeup_priority_bonus:.1f}"
        )
        botlog.log_scout_shadow(
            sym=report.symbol,
            tf="15m",
            mode="trend",
            price=float(snapshot["price"]),
            ema20=float(snapshot["ema20"]),
            slope=float(snapshot["slope"]),
            rsi=float(snapshot["rsi"]),
            adx=float(snapshot["adx"]),
            vol_x=float(snapshot["vol_x"]),
            daily_range=float(snapshot["daily_range"]),
            macd_hist=float(snapshot["macd_hist"]),
            candidate_score=float(report.wakeup_priority_bonus),
            score_floor=0.0,
            reason=reason,
            scout_profile=str(getattr(config, "WAKEUP_SCOUT_PROFILE", "wake_up_1m_light15_v1")),
        )
        existing = existing_by_sym.get(report.symbol)
        if existing is None:
            state.hot_coins.append(report)
            existing_by_sym[report.symbol] = (len(state.hot_coins) - 1, report)
            added += 1
            log.info("WAKEUP ADD %s [15m]: %s", report.symbol, reason)
        else:
            existing_idx, current = existing
            if _coin_report_priority(report) > _coin_report_priority(current):
                state.hot_coins[existing_idx] = report
                existing_by_sym[report.symbol] = (existing_idx, report)
                log.info("WAKEUP UPGRADE %s [15m]: %s", report.symbol, reason)
    log.info("wake-up scout scan complete: matches=%d added=%d", len(wakeup_best), added)
    return added


def _closed_candles(data: np.ndarray, bar_ms: int, now_ms: int | None = None) -> np.ndarray:
    if data is None or len(data) == 0:
        return data
    current_ms = now_ms if now_ms is not None else int(datetime.now(timezone.utc).timestamp() * 1000)
    return data[np.asarray(data["t"], dtype=np.int64) + int(bar_ms) <= int(current_ms)]


async def _regime_start_snapshot(
    session: aiohttp.ClientSession,
    sym: str,
) -> Optional[regime_start.RegimeStartSignal]:
    four_h_task = asyncio.create_task(
        fetch_klines(session, sym, "4h", limit=int(getattr(config, "REGIME_START_4H_FETCH_LIMIT", 240)))
    )
    daily_task = asyncio.create_task(
        fetch_klines(session, sym, "1d", limit=int(getattr(config, "REGIME_START_1D_FETCH_LIMIT", 220)))
    )
    four_h, daily = await asyncio.gather(four_h_task, daily_task)
    if four_h is None or daily is None:
        return None
    closed_four_h = _closed_candles(four_h, regime_start.FOUR_H_MS)
    closed_daily = _closed_candles(daily, regime_start.DAY_MS)
    profile = regime_start.profile_from_config(config)
    return regime_start.detect_latest_regime_start(closed_four_h, closed_daily, profile)


async def _run_regime_start_scan(
    session: aiohttp.ClientSession,
    state: "MonitorState",
    send: SendFn,
) -> int:
    if not bool(getattr(config, "REGIME_START_SHADOW_ENABLED", False)):
        return 0
    watchlist = config.load_watchlist()
    if not watchlist:
        return 0

    matches = 0
    batch_size = 12
    for offset in range(0, len(watchlist), batch_size):
        batch = watchlist[offset:offset + batch_size]
        results = await asyncio.gather(
            *[_regime_start_snapshot(session, sym) for sym in batch],
            return_exceptions=True,
        )
        for sym, result in zip(batch, results):
            if isinstance(result, Exception):
                log.warning("regime-start snapshot failed for %s: %s", sym, result)
                continue
            if result is None:
                continue
            signal_ts = int(result.decision_ts_ms)
            if state.regime_start_logged.get(sym) == signal_ts:
                continue
            state.regime_start_logged[sym] = signal_ts
            payload = result.to_dict()
            botlog.log_regime_start_shadow(sym=sym, signal=payload)
            matches += 1
            log.info(
                "REGIME START SHADOW %s price=%.6g 4h_slope=%.3f ADX=%.1f 1d_RSI=%.1f",
                sym,
                result.price,
                result.slope_pct_4h,
                result.adx_4h,
                result.daily_rsi,
            )
            if bool(getattr(config, "REGIME_START_TELEGRAM_ENABLED", False)):
                try:
                    await send(
                        "🌱 *REGIME START — WATCH, не BUY*\n\n"
                        f"*{sym}*  `[4h + 1d]`\n"
                        f"Цена: `{result.price:.8g}`\n"
                        f"4h: slope `{result.slope_pct_4h:+.2f}%`, ADX `{result.adx_4h:.1f}`, "
                        f"RSI `{result.rsi_4h:.1f}`, vol× `{result.vol_x_4h:.2f}`\n"
                        f"1d: RSI `{result.daily_rsi:.1f}`, 3d `{result.daily_return_3d_pct:+.2f}%`\n"
                        f"Профиль: `{result.profile}`\n\n"
                        "Наблюдение начала возможного многодневного режима. Позиция не открыта."
                    )
                except Exception as exc:
                    log.warning("regime-start send failed for %s: %s", sym, exc)
        await asyncio.sleep(0)
    log.info("regime-start scan complete: symbols=%d matches=%d", len(watchlist), matches)
    return matches


# ── Per-coin polling ───────────────────────────────────────────────────────────

async def _poll_coin(
    session: aiohttp.ClientSession,
    report:  CoinReport,
    state:   MonitorState,
    send:    SendFn,
) -> None:
    sym = report.symbol
    tf  = report.tf
    pos = state.positions.get(sym)
    if pos is not None:
        # Open positions must be monitored on their original timeframe.
        # Otherwise a 1h position can later be processed as 15m after discovery changes.
        tf = getattr(pos, "tf", tf)

    data = await fetch_klines(session, sym, tf, limit=config.LIVE_LIMIT)
    if data is None or len(data) < 60:
        return

    c, feat = await _compute_features_from_data(data)
    i    = len(c) - 2  # last *closed* bar (index -1 is the forming bar)

    if i < 10:
        return

    state.__dict__.setdefault("last_prices", {})[sym] = float(c[i])
    if pos is not None:
        metrics_changed = False
        try:
            live_report = await _analyze_coin_live(sym, tf, data)
        except Exception:
            live_report = None
        if live_report is not None:
            new_forecast_return = float(
                getattr(live_report, "forecast_return_pct", getattr(pos, "forecast_return_pct", 0.0))
            )
            new_today_change = float(
                getattr(live_report, "today_change_pct", getattr(pos, "today_change_pct", 0.0))
            )
            metrics_changed = (
                abs(new_forecast_return - float(getattr(pos, "forecast_return_pct", 0.0))) > 1e-9
                or abs(new_today_change - float(getattr(pos, "today_change_pct", 0.0))) > 1e-9
            )
            pos.forecast_return_pct = new_forecast_return
            pos.today_change_pct = new_today_change
        old_peak = float(getattr(pos, "max_price_since_entry", 0.0) or 0.0)
        if old_peak <= 0.0:
            pos.max_price_since_entry = max(float(pos.entry_price), float(c[i]))
        else:
            pos.max_price_since_entry = max(old_peak, float(c[i]))
        peak_changed = abs(float(pos.max_price_since_entry) - old_peak) > 1e-9
        if metrics_changed or peak_changed:
            save_positions(state.positions)
        _log_peak_risk_shadow_if_needed(pos, sym, tf, feat, i, float(c[i]))



    # ── No open position: look for entry ────────────────────────────────────
    if pos is None:
        # П3: cooldown — не входим повторно N баров после выхода
        # cooldown хранит unix-ms время до которого вход заблокирован
        await _update_observable_tail_shadow(state=state, sym=sym, tf=tf, data=data, idx=i)
        cooldown_until_ms = state.cooldowns.get(sym, 0)
        current_ts_ms = int(data["t"][i])
        if current_ts_ms < cooldown_until_ms:
            bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
            bars_left = max(0, (cooldown_until_ms - current_ts_ms) // bar_ms)
            await _maybe_send_suspicious_reentry_shadow_alert(
                state=state,
                send=send,
                report=report,
                sym=sym,
                tf=tf,
                data=data,
                feat=feat,
                idx=i,
                cooldown_until_ms=cooldown_until_ms,
            )
            # Логируем только начало cooldown (когда bars_left максимальное)
            if not state.cd_logged.get(sym):
                botlog.log_cooldown(sym=sym, tf=tf, bars_remaining=int(bars_left), first=True)
                state.cd_logged[sym] = True
            return  # ещё в cooldown, пропускаем
        else:
            # Сбрасываем флаг «cooldown залогирован» когда cooldown истёк
            state.cd_logged.pop(sym, None)

        # ── Часовой фильтр (ML: 44K баров, 15.03.2026) ──────────────────
        # Блокируем входы в статистически убыточные часы UTC.
        # EV в часы [3,10-15] = -0.083%, в остальные = +0.200%.
        _block_hours = getattr(config, "ENTRY_BLOCK_HOURS", [])
        _bar_hour_utc = int(data["t"][i] // 3_600_000) % 24
        hour_blocked = bool(_block_hours and _bar_hour_utc in _block_hours)

        # Приоритет при выборе лучшего live-сигнала:
        # BREAKOUT > RETEST > strong_trend > trend > IMPULSE > ALIGNMENT
        entry_ok, _entry_reason = check_entry_conditions(feat, i, c, tf=tf)
        brk_ok,   _             = check_breakout_conditions(feat, i)
        ret_ok,   _             = check_retest_conditions(feat, i)
        surge_ok, _             = check_trend_surge_conditions(feat, i)
        imp_ok,   _             = check_impulse_conditions(feat, i)
        aln_ok,   _             = check_alignment_conditions(feat, i, tf=tf)

        alignment_buy_enabled = bool(getattr(config, "ALIGNMENT_BUY_ENABLED", False))
        any_signal = entry_ok or brk_ok or ret_ok or surge_ok or imp_ok or (aln_ok and alignment_buy_enabled)
        catchup_snapshot = None
        recent_disc = state.recent_discoveries.get(sym)
        if not any_signal and recent_disc and recent_disc.get("tf") == tf:
            grace_bars = int(getattr(config, "DISCOVERY_ENTRY_GRACE_BARS", 2))
            max_slip = float(getattr(config, "DISCOVERY_ENTRY_MAX_SLIPPAGE_PCT", 0.45))
            bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
            recent_bar_ts = int(recent_disc.get("bar_ts", 0))
            current_bar_ts = int(data["t"][i]) if len(data["t"]) > i else 0
            if recent_bar_ts and current_bar_ts - recent_bar_ts > grace_bars * bar_ms:
                state.recent_discoveries.pop(sym, None)
                recent_disc = None
        if not any_signal and recent_disc and recent_disc.get("tf") == tf:
            grace_bars = int(getattr(config, "DISCOVERY_ENTRY_GRACE_BARS", 2))
            max_slip = float(getattr(config, "DISCOVERY_ENTRY_MAX_SLIPPAGE_PCT", 0.45))
            for lookback in range(1, grace_bars + 1):
                j = i - lookback
                snap = _signal_snapshot(feat, c, j, tf=tf)
                if snap is None:
                    continue
                signal_price = float(snap["price"])
                current_price = float(c[i])
                if signal_price <= 0:
                    continue
                slippage_pct = (current_price / signal_price - 1.0) * 100.0
                if slippage_pct > max_slip:
                    break
                catchup_snapshot = snap | {"slippage_pct": slippage_pct, "lookback": lookback}
                any_signal = True
                break
        if not any_signal:
            preview_price = float(c[i])
            preview_ema20 = float(feat["ema_fast"][i])
            preview_slope = float(feat["slope"][i])
            preview_adx = float(feat["adx"][i])
            preview_rsi = float(feat["rsi"][i])
            preview_vol = float(feat["vol_x"][i])
            preview_range = float(feat["daily_range_pct"][i]) if np.isfinite(feat["daily_range_pct"][i]) else 0.0
            promoted_near_miss = None
            near_miss = _near_miss_candidate_snapshot(
                tf=tf,
                feat=feat,
                data=data,
                i=i,
                price=preview_price,
                ema20=preview_ema20,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
            )
            if near_miss is not None:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=str(near_miss["mode"]),
                    feat=feat,
                    data=data,
                    i=i,
                    action="candidate",
                    reason_code="near_miss",
                    reason=str(near_miss["reason"]),
                    stage="near_miss",
                    candidate_score=float(near_miss["candidate_score"]),
                    base_score=float(near_miss["base_score"]),
                    score_floor=float(near_miss["score_floor"]),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=None,
                    mtf_soft_penalty=0.0,
                    fresh_priority=False,
                    catchup=False,
                    continuation_profile=bool(near_miss.get("continuation_profile", False)),
                    signal_flags={},
                    near_miss=True,
                )
                log.info("NEAR MISS %s [%s]: %s", sym, tf, str(near_miss["reason"]))
                if _early_leader_near_miss_precheck_ok(
                    sym=sym,
                    tf=tf,
                    mode=str(near_miss["mode"]),
                    near_miss=near_miss,
                    is_bull_day=bool(getattr(config, "_bull_day_active", False)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                ):
                    promoted_near_miss = near_miss
                    any_signal = True
                    log.info(
                        "EARLY LEADER PROMOTION %s [%s]: %s",
                        sym,
                        tf,
                        str(near_miss["reason"]),
                    )
            await _maybe_log_early_top_mover_scout_shadow(
                state=state,
                sym=sym,
                tf=tf,
                feat=feat,
                data=data,
                i=i,
                price=preview_price,
                ema20=preview_ema20,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
            )
            if not any_signal:
                return
        else:
            promoted_near_miss = None
        if any_signal:
            early_15m_continuation = False
            promoted_from_near_miss = promoted_near_miss is not None
            confirmed_leader_continuation = False
            today_confirmed_now = bool(getattr(report, "today_confirmed", False))
            if promoted_near_miss is not None:
                preview_mode = str(promoted_near_miss["mode"])
            elif catchup_snapshot is not None:
                preview_mode = str(catchup_snapshot["mode"])
            elif brk_ok:
                preview_mode = "breakout"
            elif ret_ok:
                preview_mode = "retest"
            elif entry_ok:
                preview_mode, early_15m_continuation = get_effective_entry_mode(feat, i, c, tf=tf)
            elif surge_ok:
                preview_mode = "impulse_speed"
            elif imp_ok:
                preview_mode = "impulse"
            elif alignment_buy_enabled and aln_ok:
                preview_mode = "alignment"
            else:
                return

            preview_price = float(c[i])
            preview_ema20 = float(feat["ema_fast"][i])
            preview_slope = float(feat["slope"][i])
            preview_adx = float(feat["adx"][i])
            preview_rsi = float(feat["rsi"][i])
            preview_vol = float(feat["vol_x"][i])
            preview_range = float(feat["daily_range_pct"][i]) if np.isfinite(feat["daily_range_pct"][i]) else 0.0
            report_today_change_pct, report_forecast_return_pct = _ensure_report_move_features(
                report,
                data=data,
                i=i,
                slope=preview_slope,
                adx=preview_adx,
                vol_x=preview_vol,
                rsi=preview_rsi,
            )
            signal_flags = _candidate_signal_flags(
                entry_ok=entry_ok,
                brk_ok=brk_ok,
                ret_ok=ret_ok,
                surge_ok=surge_ok,
                imp_ok=imp_ok,
                aln_ok=aln_ok,
            )
            base_score = _entry_signal_score(
                mode=preview_mode,
                price=preview_price,
                ema20=preview_ema20,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
            )
            candidate_score = base_score
            candidate_score += float(getattr(report, "wakeup_priority_bonus", 0.0))
            mtf_soft_penalty = 0.0
            score_floor = _entry_score_floor(tf) if getattr(config, "ENTRY_SCORE_MIN_ENABLED", False) else 0.0
            candidate_score += _top_mover_score_bonus(float(getattr(report, "today_change_pct", 0.0)))
            candidate_score += _forecast_return_score_bonus(float(getattr(report, "forecast_return_pct", 0.0)))
            four_h_context_score, four_h_context_label = await _four_h_context_score(session, sym)
            candidate_score += four_h_context_score * float(getattr(config, "FOUR_H_CONTEXT_SCORE_WEIGHT", 1.0))
            continuation_profile = _time_block_1h_continuation_profile(
                tf=tf,
                mode=preview_mode,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
            )
            if early_15m_continuation:
                continuation_profile = True
                candidate_score += float(getattr(config, "EARLY_15M_CONTINUATION_ENTRY_SCORE_BONUS", 10.0))
            candidate_score += _time_block_1h_continuation_bonus(
                tf=tf,
                mode=preview_mode,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
            )
            if _is_fresh_priority_candidate(preview_mode, catchup_snapshot):
                candidate_score += float(getattr(config, "FRESH_SIGNAL_SCORE_BONUS", 7.0))
            if catchup_snapshot is not None:
                candidate_score += float(getattr(config, "DISCOVERY_CATCHUP_SCORE_BONUS", 6.0))
            if _late_1h_continuation_guard(
                tf=tf,
                mode=preview_mode,
                continuation_profile=continuation_profile,
                candidate_score=candidate_score,
                price=preview_price,
                ema20=preview_ema20,
                rsi=preview_rsi,
                daily_range=preview_range,
            ):
                reason = (
                    f"late 1h continuation: RSI {preview_rsi:.1f}, "
                    f"price {_time_block_price_edge_pct(price=preview_price, ema20=preview_ema20):.2f}% > EMA20"
                )
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="late_continuation",
                    reason=reason,
                    stage="pre_entry_filter",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=None,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("LATE CONTINUATION BLOCK %s [%s]: %s", sym, tf, reason)
                botlog.log_blocked(sym, tf, float(c[i]), reason, signal_type="late_continuation")
                return
            impulse_speed_reason = _impulse_speed_entry_guard(
                tf=tf,
                mode=preview_mode,
                feat=feat,
                i=i,
                price=preview_price,
                ema20=preview_ema20,
                rsi=preview_rsi,
                adx=preview_adx,
                daily_range=preview_range,
            )
            if impulse_speed_reason:
                if _confirmed_leader_impulse_guard_bypass_ok(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=preview_price,
                    ema20=preview_ema20,
                    rsi=preview_rsi,
                    daily_range=preview_range,
                    is_bull_day=bool(getattr(config, "_bull_day_active", False)),
                    today_confirmed=today_confirmed_now,
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                ):
                    confirmed_leader_continuation = True
                    log.info("CONFIRMED LEADER IMPULSE BYPASS %s [%s]: %s", sym, tf, impulse_speed_reason)
                else:
                    await _log_critic_candidate(
                        sym=sym,
                        tf=tf,
                        bar_ts=int(data["t"][i]),
                        signal_type=preview_mode,
                        feat=feat,
                        data=data,
                        i=i,
                        action="blocked",
                        reason_code="impulse_guard",
                        reason=impulse_speed_reason,
                        stage="pre_entry_filter",
                        candidate_score=candidate_score,
                        base_score=base_score,
                        score_floor=score_floor,
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        ml_proba=None,
                        mtf_soft_penalty=mtf_soft_penalty,
                        fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                        catchup=catchup_snapshot is not None,
                        continuation_profile=continuation_profile,
                        signal_flags=signal_flags,
                    )
                    log.info("IMPULSE GUARD BLOCK %s [%s]: %s", sym, tf, impulse_speed_reason)
                    botlog.log_blocked(sym, tf, float(c[i]), impulse_speed_reason, signal_type="impulse_guard")
                    return

            if hour_blocked:
                repeat_count = _bump_time_block_streak(
                    state,
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    bar_ts=int(data["t"][i]) if len(data["t"]) > i else 0,
                )
                if _time_block_bypass_allowed(
                    tf=tf,
                        mode=preview_mode,
                        candidate_score=candidate_score,
                        vol_x=preview_vol,
                        catchup_snapshot=catchup_snapshot,
                        continuation_profile=continuation_profile,
                    ):
                    log.info(
                        "TIME BLOCK BYPASS %s [%s]: mode=%s score=%.2f vol_x=%.2f",
                        sym, tf, preview_mode, candidate_score, preview_vol,
                    )
                    _clear_time_block_streak(state, sym=sym, tf=tf)
                elif _time_block_1h_prebypass_allowed(
                    tf=tf,
                    mode=preview_mode,
                    candidate_score=candidate_score,
                    vol_x=preview_vol,
                    price=preview_price,
                    ema20=preview_ema20,
                    continuation_profile=continuation_profile,
                    repeat_count=repeat_count,
                ):
                    log.info(
                        "TIME BLOCK PRE-BYPASS %s [%s]: mode=%s score=%.2f repeats=%s price_edge=%.2f%%",
                        sym,
                        tf,
                        preview_mode,
                        candidate_score,
                        repeat_count,
                        _time_block_price_edge_pct(price=preview_price, ema20=preview_ema20),
                    )
                    _clear_time_block_streak(state, sym=sym, tf=tf)
                else:
                    _remember_time_block(
                        state,
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        bar_ts=int(data["t"][i]) if len(data["t"]) > i else 0,
                    )
                    time_block_logged = state.__dict__.setdefault("time_block_logged", {})
                    _block_interval = getattr(config, "BLOCK_LOG_INTERVAL_BARS", 4)
                    bar_ms_tb = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
                    _until_tb = time_block_logged.get(sym, 0)
                    _now_tb = int(data["t"][i]) if len(data["t"]) > i else 0
                    if _now_tb >= _until_tb:
                        reason = f"time block: UTC hour {_bar_hour_utc} filtered"
                        await _log_critic_candidate(
                            sym=sym,
                            tf=tf,
                            bar_ts=int(data["t"][i]),
                            signal_type=preview_mode,
                            feat=feat,
                            data=data,
                            i=i,
                            action="blocked",
                            reason_code="time_block",
                            reason=reason,
                            stage="time_filter",
                            candidate_score=candidate_score,
                            base_score=base_score,
                            score_floor=score_floor,
                            forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                            today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                            ml_proba=None,
                            mtf_soft_penalty=mtf_soft_penalty,
                            fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                            catchup=catchup_snapshot is not None,
                            continuation_profile=continuation_profile,
                            signal_flags=signal_flags,
                        )
                        log.info("TIME BLOCK %s [%s]: %s", sym, tf, reason)
                        botlog.log_blocked(sym, tf, float(c[i]), reason, signal_type="time_block")
                        time_block_logged[sym] = _now_tb + _block_interval * bar_ms_tb
                    return
            else:
                _clear_time_block_streak(state, sym=sym, tf=tf)
            candidate_score += _time_block_retest_bonus(
                state,
                sym=sym,
                tf=tf,
                mode=preview_mode,
                current_bar_ts=int(data["t"][i]) if len(data["t"]) > i else 0,
                is_bull_day=bool(getattr(config, "_bull_day_active", False)),
            )
            # ── MTF-фильтр: для 1h сигналов проверяем 15м индикаторы ─────────
            # Защита от запоздавших 1h входов (пик на 15м уже давно прошёл).
            if tf == "1h" and getattr(config, "MTF_ENABLED", True):
                mtf_ok, mtf_reason = await _check_mtf(
                    session,
                    sym,
                    mode=preview_mode,
                    candidate_score=candidate_score,
                    slope=preview_slope,
                    adx=preview_adx,
                    rsi=preview_rsi,
                    vol_x=preview_vol,
                    daily_range=preview_range,
                )
                if not mtf_ok:
                    await _log_critic_candidate(
                        sym=sym,
                        tf=tf,
                        bar_ts=int(data["t"][i]),
                        signal_type=preview_mode,
                        feat=feat,
                        data=data,
                        i=i,
                        action="blocked",
                        reason_code="mtf",
                        reason=mtf_reason,
                        stage="mtf_filter",
                        candidate_score=candidate_score,
                        base_score=base_score,
                        score_floor=score_floor,
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        ml_proba=None,
                        mtf_soft_penalty=mtf_soft_penalty,
                        fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                        catchup=catchup_snapshot is not None,
                        continuation_profile=continuation_profile,
                        signal_flags=signal_flags,
                    )
                    log.info("MTF BLOCK %s [1h->15m]: %s", sym, mtf_reason)
                    botlog.log_blocked(sym, tf, 0.0, f"MTF: {mtf_reason}")
                    return
                mtf_soft_penalty = _mtf_soft_penalty_from_reason(mtf_reason)
                candidate_score -= mtf_soft_penalty

            # ── Портфельный лимит ─────────────────────────────────────────────
            is_bull_day_now = bool(getattr(config, "_bull_day_active", False))
            ml_proba = _ml_general_score(
                sym,
                tf,
                preview_mode,
                feat,
                data,
                i,
                is_bull_day=is_bull_day_now,
            )
            if ml_proba is not None:
                candidate_score += (
                    ml_proba - float(getattr(config, "ML_GENERAL_NEUTRAL_PROBA", 0.50))
                ) * float(getattr(config, "ML_GENERAL_SCORE_WEIGHT", 10.0))
            ranker_kwargs = dict(
                sym=sym,
                tf=tf,
                signal_type=preview_mode,
                feat=feat,
                data=data,
                i=i,
                is_bull_day=is_bull_day_now,
                candidate_score=candidate_score,
                base_score=base_score,
                score_floor=score_floor,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                ml_proba=ml_proba,
                mtf_soft_penalty=mtf_soft_penalty,
                fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                catchup=catchup_snapshot is not None,
                continuation_profile=continuation_profile,
                near_miss=promoted_from_near_miss,
                signal_flags=signal_flags,
            )
            ranker_info = _ml_candidate_ranker_components(**ranker_kwargs)
            ranker_proba = None if ranker_info is None else float(ranker_info.get("quality_proba", 0.0))
            candidate_score += _ml_candidate_ranker_runtime_bonus(ranker_info)
            from certified_rule_score_policy import bonus as certified_score_bonus
            candidate_score += certified_score_bonus(_live_receipts=True, **ranker_kwargs)
            if preview_mode == "trend" and not is_bull_day_now:
                if ml_proba is None:
                    ml_proba = _ml_trend_nonbull_score(sym, tf, feat, data, i)
                if ml_proba is not None:
                    min_proba = float(getattr(config, "ML_TREND_NONBULL_MIN_PROBA", 0.35))
                    if ml_proba < min_proba:
                        candidate_score -= float(
                            getattr(config, "ML_TREND_NONBULL_LOW_PROBA_PENALTY", 6.0)
                        )
                        if getattr(config, "ML_TREND_NONBULL_HARD_BLOCK", False):
                            reason = f"ML trend|nonbull quality {ml_proba:.2f} < {min_proba:.2f}"
                            await _log_critic_candidate(
                                sym=sym,
                                tf=tf,
                                bar_ts=int(data["t"][i]),
                                signal_type=preview_mode,
                                feat=feat,
                                data=data,
                                i=i,
                                action="blocked",
                                reason_code="ml_filter",
                                reason=reason,
                                stage="quality_floor",
                                candidate_score=candidate_score,
                                base_score=base_score,
                                score_floor=score_floor,
                                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                                ml_proba=ml_proba,
                                mtf_soft_penalty=mtf_soft_penalty,
                                fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                                catchup=catchup_snapshot is not None,
                                continuation_profile=continuation_profile,
                                signal_flags=signal_flags,
                            )
                            log.info("ML BLOCK %s [%s]: %s", sym, tf, reason)
                            _maybe_log_ranker_shadow(
                                sym=sym,
                                tf=tf,
                                mode=preview_mode,
                                price=float(c[i]),
                                candidate_score=candidate_score,
                                score_floor=score_floor,
                                ranker_proba=ranker_proba,
                                ranker_info=ranker_info,
                                bot_action="blocked",
                                reason=reason,
                            )
                            botlog.log_blocked(sym, tf, float(c[i]), reason, signal_type="ml_filter")
                            return
            chase_guard_reason = _top_gainer_chase_guard_reason(
                tf=tf,
                mode=preview_mode,
                rsi=preview_rsi,
                daily_range=preview_range,
            )
            if chase_guard_reason:
                critic_record_id = await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="top_gainer_chase_guard",
                    reason=chase_guard_reason,
                    stage="quality_floor",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                intraday_change_pct_now = _intraday_change_pct_from_data(data, i)
                chase_live_score = _top_gainer_live_score(
                    mode=preview_mode,
                    intraday_change_pct=intraday_change_pct_now,
                    daily_range=preview_range,
                    vol_x=preview_vol,
                    adx=preview_adx,
                    rsi=preview_rsi,
                    ranker_info=ranker_info,
                )
                if (
                    bool(getattr(config, "TOP_GAINER_CHASE_GUARD_LEARNING_LABEL_ENABLED", True))
                    and _claim_blocked_learning_label(
                        state,
                        sym=sym,
                        tf=tf,
                        label_type="blocked_strong_chase_guard",
                        bar_ts=int(data["t"][i]),
                    )
                ):
                    chase_labels = {
                        "blocked_strong_chase_guard": True,
                        "blocked_chase_guard_candidate_score": round(float(candidate_score), 4),
                        "blocked_chase_guard_live_score": round(float(chase_live_score), 4),
                        "blocked_chase_guard_rsi": round(float(preview_rsi), 4),
                        "blocked_chase_guard_daily_range": round(float(preview_range), 4),
                    }
                    if critic_record_id:
                        await run_evidence_io(
                            critic_dataset.fill_learning_labels,
                            critic_record_id,
                            chase_labels,
                        )
                    botlog.log_blocked_learning(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        label_type="blocked_strong_chase_guard",
                        reason_code="top_gainer_chase_guard",
                        reason=chase_guard_reason,
                        critic_record_id=critic_record_id,
                        price=float(c[i]),
                        candidate_score=float(candidate_score),
                        live_score=float(chase_live_score),
                        rsi=float(preview_rsi),
                        adx=float(preview_adx),
                        vol_x=float(preview_vol),
                        daily_range=float(preview_range),
                    )
                log.info("TOP GAINER CHASE BLOCK %s [%s]: %s", sym, tf, chase_guard_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=chase_guard_reason,
                )
                botlog.log_blocked(
                    sym,
                    tf,
                    float(c[i]),
                    chase_guard_reason,
                    signal_type="top_gainer_chase_guard",
                    candidate_score=round(candidate_score, 4),
                    score_floor=round(score_floor, 4),
                    base_score=round(base_score, 4),
                    ml_proba=None if ml_proba is None else round(float(ml_proba), 6),
                    ranker_proba=ranker_proba,
                    today_change_pct=round(float(getattr(report, "today_change_pct", 0.0)), 4),
                    forecast_return_pct=round(float(getattr(report, "forecast_return_pct", 0.0)), 4),
                )
                try:
                    await _maybe_send_top_gainer_chase_guard_alert(
                        send=send,
                        state=state,
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        price=float(c[i]),
                        candidate_score=candidate_score,
                        intraday_change_pct=intraday_change_pct_now,
                        daily_range=preview_range,
                        vol_x=preview_vol,
                        adx=preview_adx,
                        rsi=preview_rsi,
                        ranker_info=ranker_info,
                        reason=chase_guard_reason,
                        bar_ts=int(data["t"][i]),
                    )
                except Exception as exc:
                    log.warning("top-gainer chase guard alert failed for %s [%s]: %s", sym, tf, exc)
                return
            intraday_change_pct_now = _intraday_change_pct_from_data(data, i)
            objective_gate_reason = _top_gainer_objective_gate_reason(
                tf=tf,
                mode=preview_mode,
                intraday_change_pct=intraday_change_pct_now,
                daily_range=preview_range,
                vol_x=preview_vol,
                adx=preview_adx,
                candidate_score=candidate_score,
                today_confirmed=today_confirmed_now,
            )
            if objective_gate_reason:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="top_gainer_objective_gate",
                    reason=objective_gate_reason,
                    stage="quality_floor",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("TOP GAINER OBJECTIVE BLOCK %s [%s]: %s", sym, tf, objective_gate_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=objective_gate_reason,
                )
                botlog.log_blocked(
                    sym,
                    tf,
                    float(c[i]),
                    objective_gate_reason,
                    signal_type="top_gainer_objective_gate",
                    candidate_score=round(candidate_score, 4),
                    score_floor=round(score_floor, 4),
                    base_score=round(base_score, 4),
                    ml_proba=None if ml_proba is None else round(float(ml_proba), 6),
                    ranker_proba=ranker_proba,
                    today_change_pct=round(float(getattr(report, "today_change_pct", 0.0)), 4),
                    forecast_return_pct=round(float(getattr(report, "forecast_return_pct", 0.0)), 4),
                )
                return
            top_gainer_score_gate_reason = _top_gainer_score_gate_reason(
                tf=tf,
                mode=preview_mode,
                intraday_change_pct=intraday_change_pct_now,
                daily_range=preview_range,
                vol_x=preview_vol,
                adx=preview_adx,
                rsi=preview_rsi,
                ranker_info=ranker_info,
            )
            if top_gainer_score_gate_reason:
                critic_record_id = await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="top_gainer_score_gate",
                    reason=top_gainer_score_gate_reason,
                    stage="quality_floor",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                top_gainer_live_score = _top_gainer_live_score(
                    mode=preview_mode,
                    intraday_change_pct=intraday_change_pct_now,
                    daily_range=preview_range,
                    vol_x=preview_vol,
                    adx=preview_adx,
                    rsi=preview_rsi,
                    ranker_info=ranker_info,
                )
                top_gainer_min_score = _top_gainer_score_gate_min_for_mode(preview_mode)
                top_gainer_score_deficit = float(top_gainer_min_score) - float(top_gainer_live_score)
                score_gate_strong_block = (
                    float(candidate_score)
                    >= float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MIN_CANDIDATE_SCORE", 100.0))
                    and float(top_gainer_live_score)
                    >= float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MIN_LIVE_SCORE", 30.0))
                    and 0.0
                    <= float(top_gainer_score_deficit)
                    <= float(getattr(config, "TOP_GAINER_SCORE_GATE_STRONG_ALERT_MAX_DEFICIT", 2.0))
                )
                if (
                    score_gate_strong_block
                    and bool(getattr(config, "TOP_GAINER_SCORE_GATE_LEARNING_LABEL_ENABLED", True))
                    and _claim_blocked_learning_label(
                        state,
                        sym=sym,
                        tf=tf,
                        label_type="blocked_strong_score_gate",
                        bar_ts=int(data["t"][i]),
                    )
                ):
                    score_gate_labels = {
                        "blocked_strong_score_gate": True,
                        "blocked_score_gate_candidate_score": round(float(candidate_score), 4),
                        "blocked_score_gate_live_score": round(float(top_gainer_live_score), 4),
                        "blocked_score_gate_min_score": round(float(top_gainer_min_score), 4),
                        "blocked_score_gate_deficit": round(float(top_gainer_score_deficit), 4),
                        "blocked_score_gate_rsi": round(float(preview_rsi), 4),
                        "blocked_score_gate_adx": round(float(preview_adx), 4),
                        "blocked_score_gate_vol_x": round(float(preview_vol), 4),
                        "blocked_score_gate_daily_range": round(float(preview_range), 4),
                    }
                    if critic_record_id:
                        await run_evidence_io(
                            critic_dataset.fill_learning_labels,
                            critic_record_id,
                            score_gate_labels,
                        )
                    botlog.log_blocked_learning(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        label_type="blocked_strong_score_gate",
                        reason_code="top_gainer_score_gate",
                        reason=top_gainer_score_gate_reason,
                        critic_record_id=critic_record_id,
                        price=float(c[i]),
                        candidate_score=float(candidate_score),
                        live_score=float(top_gainer_live_score),
                        rsi=float(preview_rsi),
                        adx=float(preview_adx),
                        vol_x=float(preview_vol),
                        daily_range=float(preview_range),
                    )
                log.info("TOP GAINER SCORE BLOCK %s [%s]: %s", sym, tf, top_gainer_score_gate_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=top_gainer_score_gate_reason,
                )
                botlog.log_blocked(
                    sym,
                    tf,
                    float(c[i]),
                    top_gainer_score_gate_reason,
                    signal_type="top_gainer_score_gate",
                    candidate_score=round(candidate_score, 4),
                    score_floor=round(score_floor, 4),
                    base_score=round(base_score, 4),
                    ml_proba=None if ml_proba is None else round(float(ml_proba), 6),
                    ranker_proba=ranker_proba,
                    today_change_pct=round(float(getattr(report, "today_change_pct", 0.0)), 4),
                    forecast_return_pct=round(float(getattr(report, "forecast_return_pct", 0.0)), 4),
                )
                try:
                    await _maybe_send_top_gainer_score_gate_strong_alert(
                        send=send,
                        state=state,
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        price=float(c[i]),
                        candidate_score=candidate_score,
                        intraday_change_pct=intraday_change_pct_now,
                        daily_range=preview_range,
                        vol_x=preview_vol,
                        adx=preview_adx,
                        rsi=preview_rsi,
                        ranker_info=ranker_info,
                        reason=top_gainer_score_gate_reason,
                        bar_ts=int(data["t"][i]),
                    )
                    await _maybe_send_top_gainer_watch_alert(
                        send=send,
                        state=state,
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        price=float(c[i]),
                        intraday_change_pct=intraday_change_pct_now,
                        daily_range=preview_range,
                        vol_x=preview_vol,
                        adx=preview_adx,
                        rsi=preview_rsi,
                        ranker_info=ranker_info,
                        reason=top_gainer_score_gate_reason,
                        bar_ts=int(data["t"][i]),
                    )
                except Exception as exc:
                    log.warning("top-gainer watch alert failed for %s [%s]: %s", sym, tf, exc)
                return
            if getattr(config, "ENTRY_SCORE_MIN_ENABLED", False):
                min_score = score_floor
                if candidate_score < min_score:
                    if _entry_score_borderline_bypass_ok(
                        tf=tf,
                        mode=preview_mode,
                        candidate_score=candidate_score,
                        min_score=min_score,
                        price=preview_price,
                        ema20=preview_ema20,
                        slope=preview_slope,
                        adx=preview_adx,
                        rsi=preview_rsi,
                        vol_x=preview_vol,
                        daily_range=preview_range,
                    ):
                        log.info(
                            "ENTRY SCORE BYPASS %s [%s]: borderline quality candidate %.2f < %.2f",
                            sym,
                            tf,
                            candidate_score,
                            min_score,
                        )
                    elif _entry_score_continuation_bypass_ok(
                        tf=tf,
                        mode=preview_mode,
                        candidate_score=candidate_score,
                        price=preview_price,
                        ema20=preview_ema20,
                        slope=preview_slope,
                        adx=preview_adx,
                        rsi=preview_rsi,
                        vol_x=preview_vol,
                        daily_range=preview_range,
                        continuation_profile=continuation_profile,
                        is_bull_day=is_bull_day_now,
                    ):
                        log.info(
                            "ENTRY SCORE CONTINUATION BYPASS %s [%s]: continuation candidate %.2f < %.2f",
                            sym,
                            tf,
                            candidate_score,
                            min_score,
                        )
                    elif _early_leader_entry_bypass_ok(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        candidate_score=candidate_score,
                        min_score=min_score,
                        is_bull_day=is_bull_day_now,
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        promoted_from_near_miss=promoted_from_near_miss,
                        ranker_info=ranker_info,
                    ):
                        log.info(
                            "EARLY LEADER ENTRY BYPASS %s [%s]: promoted near-miss %.2f < %.2f",
                            sym,
                            tf,
                            candidate_score,
                            min_score,
                        )
                    elif _confirmed_leader_entry_bypass_ok(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        candidate_score=candidate_score,
                        min_score=min_score,
                        is_bull_day=is_bull_day_now,
                        today_confirmed=today_confirmed_now,
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        ranker_info=ranker_info,
                    ):
                        confirmed_leader_continuation = True
                        log.info(
                            "CONFIRMED LEADER ENTRY BYPASS %s [%s]: %.2f < %.2f",
                            sym,
                            tf,
                            candidate_score,
                            min_score,
                        )
                    else:
                        reason = f"entry score {candidate_score:.2f} < floor {min_score:.2f}"
                        await _log_critic_candidate(
                            sym=sym,
                            tf=tf,
                            bar_ts=int(data["t"][i]),
                            signal_type=preview_mode,
                            feat=feat,
                            data=data,
                            i=i,
                            action="blocked",
                            reason_code="entry_score",
                            reason=reason,
                            stage="quality_floor",
                            candidate_score=candidate_score,
                            base_score=base_score,
                            score_floor=score_floor,
                            forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                            today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                            ml_proba=ml_proba,
                            mtf_soft_penalty=mtf_soft_penalty,
                            fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                            catchup=catchup_snapshot is not None,
                            continuation_profile=continuation_profile,
                            signal_flags=signal_flags,
                        )
                        log.info("ENTRY SCORE BLOCK %s [%s]: %s", sym, tf, reason)
                        _maybe_log_ranker_shadow(
                            sym=sym,
                            tf=tf,
                            mode=preview_mode,
                            price=float(c[i]),
                            candidate_score=candidate_score,
                            score_floor=score_floor,
                            ranker_proba=ranker_proba,
                            ranker_info=ranker_info,
                            bot_action="blocked",
                            reason=reason,
                        )
                        botlog.log_blocked(sym, tf, float(c[i]), reason, signal_type="entry_score")
                        return

            trend_guard_reason = _trend_entry_quality_guard_reason(
                tf=tf,
                mode=preview_mode,
                price=preview_price,
                ema20=preview_ema20,
                slope=preview_slope,
                adx=preview_adx,
                rsi=preview_rsi,
                vol_x=preview_vol,
                daily_range=preview_range,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
            )
            if trend_guard_reason:
                if _early_leader_trend_guard_bypass_ok(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=preview_price,
                    ema20=preview_ema20,
                    rsi=preview_rsi,
                    daily_range=preview_range,
                    is_bull_day=is_bull_day_now,
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    promoted_from_near_miss=promoted_from_near_miss,
                    ranker_info=ranker_info,
                ):
                    log.info(
                        "EARLY LEADER TREND BYPASS %s [%s]: %s",
                        sym,
                        tf,
                        trend_guard_reason,
                    )
                elif _confirmed_leader_trend_guard_bypass_ok(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=preview_price,
                    ema20=preview_ema20,
                    rsi=preview_rsi,
                    daily_range=preview_range,
                    is_bull_day=is_bull_day_now,
                    today_confirmed=today_confirmed_now,
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    ranker_info=ranker_info,
                ):
                    confirmed_leader_continuation = True
                    log.info(
                        "CONFIRMED LEADER TREND BYPASS %s [%s]: %s",
                        sym,
                        tf,
                        trend_guard_reason,
                    )
                else:
                    await _log_critic_candidate(
                        sym=sym,
                        tf=tf,
                        bar_ts=int(data["t"][i]),
                        signal_type=preview_mode,
                        feat=feat,
                        data=data,
                        i=i,
                        action="blocked",
                        reason_code="trend_quality",
                        reason=trend_guard_reason,
                        stage="quality_floor",
                        candidate_score=candidate_score,
                        base_score=base_score,
                        score_floor=score_floor,
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        ml_proba=ml_proba,
                        mtf_soft_penalty=mtf_soft_penalty,
                        fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                        catchup=catchup_snapshot is not None,
                        continuation_profile=continuation_profile,
                        signal_flags=signal_flags,
                    )
                    log.info("TREND QUALITY BLOCK %s [%s]: %s", sym, tf, trend_guard_reason)
                    _maybe_log_ranker_shadow(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        price=float(c[i]),
                        candidate_score=candidate_score,
                        score_floor=score_floor,
                        ranker_proba=ranker_proba,
                        ranker_info=ranker_info,
                        bot_action="blocked",
                        reason=trend_guard_reason,
                    )
                    botlog.log_blocked(sym, tf, float(c[i]), trend_guard_reason, signal_type="trend_quality")
                    return

            ranker_veto_reason = _ranker_entry_veto_reason(
                tf=tf,
                mode=preview_mode,
                ranker_proba=ranker_proba,
                candidate_score=candidate_score,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
            )
            if ranker_veto_reason:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="ranker_veto",
                    reason=ranker_veto_reason,
                    stage="quality_floor",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("RANKER VETO BLOCK %s [%s]: %s", sym, tf, ranker_veto_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=ranker_veto_reason,
                )
                botlog.log_blocked(
                    sym,
                    tf,
                    float(c[i]),
                    ranker_veto_reason,
                    signal_type="ranker_veto",
                    candidate_score=round(candidate_score, 4),
                    score_floor=round(score_floor, 4),
                    base_score=round(base_score, 4),
                    ml_proba=None if ml_proba is None else round(float(ml_proba), 6),
                    ranker_proba=ranker_proba,
                    ranker_final_score=None if ranker_info is None else ranker_info.get("final_score"),
                    ranker_ev=None if ranker_info is None else ranker_info.get("ev"),
                )
                return
            ranker_hard_veto_reason = _ranker_hard_veto_reason(
                tf=tf,
                mode=preview_mode,
                ranker_info=ranker_info,
            )
            if ranker_hard_veto_reason:
                if _confirmed_leader_ranker_bypass_ok(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    is_bull_day=is_bull_day_now,
                    today_confirmed=today_confirmed_now,
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    ranker_info=ranker_info,
                ):
                    confirmed_leader_continuation = True
                    log.info("CONFIRMED LEADER RANKER BYPASS %s [%s]: %s", sym, tf, ranker_hard_veto_reason)
                else:
                    await _log_critic_candidate(
                        sym=sym,
                        tf=tf,
                        bar_ts=int(data["t"][i]),
                        signal_type=preview_mode,
                        feat=feat,
                        data=data,
                        i=i,
                        action="blocked",
                        reason_code="ranker_hard_veto",
                        reason=ranker_hard_veto_reason,
                        stage="quality_floor",
                        candidate_score=candidate_score,
                        base_score=base_score,
                        score_floor=score_floor,
                        forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                        today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                        ml_proba=ml_proba,
                        mtf_soft_penalty=mtf_soft_penalty,
                        fresh_priority=_is_fresh_priority_candidate(preview_mode, catchup_snapshot),
                        catchup=catchup_snapshot is not None,
                        continuation_profile=continuation_profile,
                        signal_flags=signal_flags,
                    )
                    log.info("RANKER HARD VETO BLOCK %s [%s]: %s", sym, tf, ranker_hard_veto_reason)
                    _maybe_log_ranker_shadow(
                        sym=sym,
                        tf=tf,
                        mode=preview_mode,
                        price=float(c[i]),
                        candidate_score=candidate_score,
                        score_floor=score_floor,
                        ranker_proba=ranker_proba,
                        ranker_info=ranker_info,
                        bot_action="blocked",
                        reason=ranker_hard_veto_reason,
                    )
                    botlog.log_blocked(
                        sym,
                        tf,
                        float(c[i]),
                        ranker_hard_veto_reason,
                        signal_type="ranker_hard_veto",
                        candidate_score=round(candidate_score, 4),
                        score_floor=round(score_floor, 4),
                        base_score=round(base_score, 4),
                        ml_proba=None if ml_proba is None else round(float(ml_proba), 6),
                        ranker_proba=ranker_proba,
                        ranker_final_score=None if ranker_info is None else ranker_info.get("final_score"),
                        ranker_ev=None if ranker_info is None else ranker_info.get("ev"),
                    )
                    return

            fresh_priority = _is_fresh_priority_candidate(preview_mode, catchup_snapshot)
            if promoted_from_near_miss and getattr(config, "EARLY_LEADER_FRESH_PRIORITY", True):
                fresh_priority = True
            if confirmed_leader_continuation and getattr(config, "CONFIRMED_LEADER_CONTINUATION_FRESH_PRIORITY", True):
                fresh_priority = True
            max_pos_cfg = int(getattr(config, "MAX_OPEN_POSITIONS", 6))
            reserve_slots = int(getattr(config, "FRESH_SIGNAL_RESERVED_SLOTS", 0))
            effective_max_pos = max_pos_cfg
            if reserve_slots > 0 and not fresh_priority:
                effective_max_pos = max(1, max_pos_cfg - reserve_slots)
            cap_ok, cap_reason = _check_strategy_position_caps(
                state,
                tf=tf,
                mode=preview_mode,
            )
            if not cap_ok:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="strategy_cap",
                    reason=cap_reason,
                    stage="portfolio",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=fresh_priority,
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("STRATEGY CAP BLOCK %s [%s]: %s", sym, tf, cap_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=cap_reason,
                )
                botlog.log_blocked(sym, tf, float(c[i]), cap_reason, signal_type="strategy_cap")
                return
            clone_guard_reason = _clone_signal_guard_reason(
                sym,
                state,
                tf=tf,
                mode=preview_mode,
                bar_ts=int(data["t"][i]),
                candidate_score=candidate_score,
                ranker_info=ranker_info,
            )
            if clone_guard_reason:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="clone_signal_guard",
                    reason=clone_guard_reason,
                    stage="portfolio",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=fresh_priority,
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("CLONE SIGNAL BLOCK %s [%s]: %s", sym, tf, clone_guard_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=clone_guard_reason,
                )
                botlog.log_blocked(sym, tf, float(c[i]), clone_guard_reason, signal_type="clone_guard")
                return
            cluster_cap_reason = _open_signal_cluster_cap_reason(
                sym,
                state,
                tf=tf,
                mode=preview_mode,
                max_positions_override=effective_max_pos,
            )
            if cluster_cap_reason:
                await _log_critic_candidate(
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=preview_mode,
                    feat=feat,
                    data=data,
                    i=i,
                    action="blocked",
                    reason_code="open_cluster_cap",
                    reason=cluster_cap_reason,
                    stage="portfolio",
                    candidate_score=candidate_score,
                    base_score=base_score,
                    score_floor=score_floor,
                    forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                    today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                    ml_proba=ml_proba,
                    mtf_soft_penalty=mtf_soft_penalty,
                    fresh_priority=fresh_priority,
                    catchup=catchup_snapshot is not None,
                    continuation_profile=continuation_profile,
                    signal_flags=signal_flags,
                )
                log.info("OPEN CLUSTER CAP BLOCK %s [%s]: %s", sym, tf, cluster_cap_reason)
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="blocked",
                    reason=cluster_cap_reason,
                )
                botlog.log_blocked(sym, tf, float(c[i]), cluster_cap_reason, signal_type="open_cluster_cap")
                await _maybe_send_open_cluster_cap_watch_alert(
                    send=send,
                    state=state,
                    sym=sym,
                    tf=tf,
                    mode=preview_mode,
                    price=float(c[i]),
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    reason=cluster_cap_reason,
                    bar_ts=int(data["t"][i]),
                )
                return
            port_ok, port_reason = _check_portfolio_limits(
                sym,
                state,
                max_positions_override=effective_max_pos,
                reserve_fresh_slots=reserve_slots if not fresh_priority else 0,
            )
            if not port_ok:
                replace_pos = None
                max_pos = max_pos_cfg
                if len(state.positions) >= max_pos:
                    late_rotation_reason = _late_impulse_speed_rotation_reason(
                        tf=tf,
                        mode=preview_mode,
                        rsi=preview_rsi,
                        daily_range=preview_range,
                    )
                    if late_rotation_reason:
                        if _confirmed_leader_rotation_bypass_ok(
                            sym=sym,
                            tf=tf,
                            mode=preview_mode,
                            rsi=preview_rsi,
                            daily_range=preview_range,
                            is_bull_day=is_bull_day_now,
                            today_confirmed=today_confirmed_now,
                            today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                            forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                            ranker_info=ranker_info,
                        ):
                            confirmed_leader_continuation = True
                            log.info("CONFIRMED LEADER ROTATION BYPASS %s [%s]: %s", sym, tf, late_rotation_reason)
                        else:
                            await _log_critic_candidate(
                                sym=sym,
                                tf=tf,
                                bar_ts=int(data["t"][i]),
                                signal_type=preview_mode,
                                feat=feat,
                                data=data,
                                i=i,
                                action="blocked",
                                reason_code="late_impulse_rotation",
                                reason=late_rotation_reason,
                                stage="portfolio",
                                candidate_score=candidate_score,
                                base_score=base_score,
                                score_floor=score_floor,
                                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                                ml_proba=ml_proba,
                                mtf_soft_penalty=mtf_soft_penalty,
                                fresh_priority=fresh_priority,
                                catchup=catchup_snapshot is not None,
                                continuation_profile=continuation_profile,
                                signal_flags=signal_flags,
                            )
                            log.info("LATE IMPULSE ROTATION BLOCK %s [%s]: %s", sym, tf, late_rotation_reason)
                            _maybe_log_ranker_shadow(
                                sym=sym,
                                tf=tf,
                                mode=preview_mode,
                                price=float(c[i]),
                                candidate_score=candidate_score,
                                score_floor=score_floor,
                                ranker_proba=ranker_proba,
                                ranker_info=ranker_info,
                                bot_action="blocked",
                                reason=late_rotation_reason,
                            )
                            botlog.log_blocked(sym, tf, float(c[i]), late_rotation_reason, signal_type="late_impulse_rotation")
                            await _capacity_notice(state, send, sym, tf, int(data["t"][i]), preview_mode, float(c[i]))
                            return
                    replace_pos = _find_replaceable_position(
                        state,
                        candidate_score,
                        preview_mode,
                        candidate_ranker_info=ranker_info,
                        min_delta_override=_replacement_min_delta_for_candidate(preview_mode),
                    )
                if replace_pos is not None:
                    last_prices = state.__dict__.setdefault("last_prices", {})
                    replace_price = last_prices.get(replace_pos.symbol)
                    if replace_price is not None:
                        candidate_ranker_final = float((ranker_info or {}).get("final_score", 0.0))
                        replaced_ranker_final = float(getattr(replace_pos, "ranker_final_score", 0.0))
                        replace_reason = (
                            f"portfolio rotation -> {sym} [{preview_mode}] "
                            f"(ranker {replaced_ranker_final:.2f}->{candidate_ranker_final:.2f})"
                        )
                        replace_pnl = replace_pos.pnl_pct(float(replace_price))
                        replace_icon = "??" if replace_pnl >= 0 else "??"
                        if not _commit_exit(state.positions, replace_pos):
                            return
                        if _aux_notifications_enabled():
                            await send(
                                f"PORTFOLIO ROTATION\n\n"
                                f"replace {replace_pos.symbol} [{replace_pos.tf}] -> {sym} [{tf}]\n"
                                f"reason: stronger {preview_mode} candidate by rotation score\n"
                                f"exit {replace_pos.symbol}: `{float(replace_price):.6g}` ({replace_icon} `{replace_pnl:+.2f}%`)"
                            )
                        botlog.log_exit(
                            sym=replace_pos.symbol,
                            tf=replace_pos.tf,
                            mode=getattr(replace_pos, "signal_mode", "trend"),
                            entry_price=replace_pos.entry_price,
                            exit_price=float(replace_price),
                            reason=replace_reason,
                            bars_held=replace_pos.bars_elapsed,
                            trail_k=getattr(replace_pos, "trail_k", 2.0),
                        )
                        await _fill_trade_outcome_labels(
                            replace_pos,
                            exit_pnl=replace_pos.pnl_pct(float(replace_price)),
                            exit_reason=replace_reason,
                            bars_held=replace_pos.bars_elapsed,
                        )
                        _register_observable_tail_shadow(
                            state,
                            replace_pos,
                            exit_reason=replace_reason,
                            exit_price=float(replace_price),
                            exit_ts=int(data["t"][i]),
                            pnl_pct=replace_pnl,
                        )
                        try:
                            from actual_canary_outcomes import runtime as canary_observation
                            canary_observation('request',replace_pos.symbol,replace_pos.tf,
                                               int(replace_pos.entry_ts),int(data['t'][i]),
                                               float(replace_price),replace_reason)
                        except Exception as observation_error:
                            log.warning('Canary rotation observation unavailable: %s',observation_error)
                        old_tf = replace_pos.tf
                        save_positions(state.positions)
                        old_bar_ms = 15 * 60 * 1000 if old_tf == "15m" else 60 * 60 * 1000
                        state.cooldowns[replace_pos.symbol] = int(data["t"][i]) + getattr(config, "COOLDOWN_BARS", 8) * old_bar_ms
                        state.cd_logged.pop(replace_pos.symbol, None)
                        port_ok = True
                        port_reason = ""
                if not port_ok:
                    await _capacity_notice(state, send, sym, tf, int(data["t"][i]), preview_mode, float(c[i]))
                    _block_interval = getattr(config, "BLOCK_LOG_INTERVAL_BARS", 4)
                    bar_ms_b = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
                    _block_until = state.block_logged.get(sym, 0)
                    _now_ms = int(data["t"][i]) if len(data["t"]) > i else 0
                    if _now_ms >= _block_until:
                        await _log_critic_candidate(
                            sym=sym,
                            tf=tf,
                            bar_ts=int(data["t"][i]),
                            signal_type=preview_mode,
                            feat=feat,
                            data=data,
                            i=i,
                            action="blocked",
                            reason_code="portfolio",
                            reason=port_reason,
                            stage="portfolio",
                            candidate_score=candidate_score,
                            base_score=base_score,
                            score_floor=score_floor,
                            forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                            today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                            ml_proba=ml_proba,
                            mtf_soft_penalty=mtf_soft_penalty,
                            fresh_priority=fresh_priority,
                            catchup=catchup_snapshot is not None,
                            continuation_profile=continuation_profile,
                            signal_flags=signal_flags,
                        )
                        log.info("PORTFOLIO BLOCK %s [%s]: %s", sym, tf, port_reason)
                        _maybe_log_ranker_shadow(
                            sym=sym,
                            tf=tf,
                            mode=preview_mode,
                            price=float(c[i]) if len(c) > i else 0.0,
                            candidate_score=candidate_score,
                            score_floor=score_floor,
                            ranker_proba=ranker_proba,
                            ranker_info=ranker_info,
                            bot_action="blocked",
                            reason=port_reason,
                        )
                        botlog.log_blocked(sym, tf, 0.0, f"блок: {port_reason}")
                        state.block_logged[sym] = _now_ms + _block_interval * bar_ms_b
                    return
            if catchup_snapshot is not None:
                sig_mode = str(catchup_snapshot["mode"])
                if sig_mode == "breakout":
                    trail_k = getattr(config, "ATR_TRAIL_K_BREAKOUT", 1.5)
                    max_hold = getattr(config, "MAX_HOLD_BARS_BREAKOUT", 6)
                elif sig_mode == "retest":
                    trail_k = getattr(config, "ATR_TRAIL_K_RETEST", 1.8)
                    max_hold = getattr(config, "MAX_HOLD_BARS_RETEST", 10)
                elif sig_mode in ("strong_trend", "impulse_speed"):
                    trail_k = getattr(config, "ATR_TRAIL_K_STRONG", 2.5)
                    max_hold = (getattr(config, 'MAX_HOLD_BARS_15M', 48) if tf == '15m' else config.MAX_HOLD_BARS)
                else:
                    trail_k = config.ATR_TRAIL_K
                    max_hold = (getattr(config, 'MAX_HOLD_BARS_15M', 48) if tf == '15m' else config.MAX_HOLD_BARS)
            elif brk_ok:
                sig_mode  = "breakout"
                trail_k   = getattr(config, "ATR_TRAIL_K_BREAKOUT",  1.5)
                max_hold  = getattr(config, "MAX_HOLD_BARS_BREAKOUT", 6)
            elif ret_ok:
                sig_mode  = "retest"
                trail_k   = getattr(config, "ATR_TRAIL_K_RETEST",    1.8)
                max_hold  = getattr(config, "MAX_HOLD_BARS_RETEST",   10)
            elif entry_ok:
                mode, _  = get_effective_entry_mode(feat, i, c, tf=tf)
                sig_mode = mode  # "trend" / "strong_trend" / "impulse_speed"
                # impulse_speed: ADX ещё не вырос, но цена уже летит → широкий стоп как у strong_trend
                if mode in ("strong_trend", "impulse_speed"):
                    trail_k = getattr(config, "ATR_TRAIL_K_STRONG", 2.5)
                else:
                    trail_k = config.ATR_TRAIL_K
                max_hold = (getattr(config, 'MAX_HOLD_BARS_15M', 48)
                            if tf == '15m' else config.MAX_HOLD_BARS)
            elif surge_ok:
                sig_mode = "impulse_speed"
                trail_k  = getattr(config, "ATR_TRAIL_K_STRONG", 2.5)
                max_hold = (getattr(config, "MAX_HOLD_BARS_15M", 48)
                            if tf == "15m" else getattr(config, "MAX_HOLD_BARS", 16))
            elif imp_ok:
                sig_mode = "impulse"
                trail_k  = getattr(config, "ATR_TRAIL_K", 2.0)
                max_hold = (getattr(config, "MAX_HOLD_BARS_15M", 48)
                            if tf == "15m" else getattr(config, "MAX_HOLD_BARS", 16))
            else:  # aln_ok
                sig_mode = "alignment"
                trail_k  = getattr(config, "ATR_TRAIL_K", 2.0)
                max_hold = (getattr(config, "MAX_HOLD_BARS_15M", 48)
                            if tf == "15m" else getattr(config, "MAX_HOLD_BARS", 16))

            if confirmed_leader_continuation:
                trail_k *= float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_TRAIL_K_MULT", 0.85))
                max_hold = max(
                    3,
                    int(round(
                        max_hold * float(getattr(config, "CONFIRMED_LEADER_CONTINUATION_MAX_HOLD_MULT", 0.70))
                    )),
                )

            price = float(c[i])
            ef    = float(feat["ema_fast"][i])
            slp   = float(feat["slope"][i])
            adx   = float(feat["adx"][i])
            rsi   = float(feat["rsi"][i])
            vx    = float(feat["vol_x"][i])

            atr_val    = float(feat["atr"][i]) if np.isfinite(feat["atr"][i]) else 0.0
            init_trail = price - trail_k * atr_val if atr_val > 0 else 0.0
            prediction_horizons = _position_forward_horizons(tf, sig_mode)

            pos = OpenPosition(
                symbol=sym, tf=tf,
                entry_price=price,
                entry_bar=i,
                entry_ts=int(data["t"][i]),
                entry_ema20=ef,
                entry_slope=slp,
                entry_adx=adx,
                entry_rsi=rsi,
                entry_vol_x=vx,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                candidate_score_at_entry=float(candidate_score),
                score_floor_at_entry=float(score_floor),
                entry_ml_proba=float(ml_proba or 0.0),
                ranker_quality_proba=float((ranker_info or {}).get("quality_proba", 0.0)),
                ranker_final_score=float((ranker_info or {}).get("final_score", 0.0)),
                ranker_ev=float((ranker_info or {}).get("ev_raw", 0.0)),
                ranker_expected_return=float((ranker_info or {}).get("expected_return", 0.0)),
                ranker_expected_drawdown=float((ranker_info or {}).get("expected_drawdown", 0.0)),
                ranker_top_gainer_prob=float((ranker_info or {}).get("top_gainer_prob", 0.0)),
                ranker_capture_ratio_pred=float((ranker_info or {}).get("capture_ratio_pred", 0.0)),
                leader_continuation=confirmed_leader_continuation,
                four_h_context_score=float(four_h_context_score),
                four_h_context_label=str(four_h_context_label),
                prediction_horizons=prediction_horizons,
                predictions={h: None for h in prediction_horizons},
                trail_stop=init_trail,
                signal_mode=sig_mode,
                trail_k=trail_k,
                max_hold_bars=max_hold,
                max_price_since_entry=price,
            )
            # ── КРИТИЧНО: позиция сохраняется ПЕРВОЙ, до любых внешних вызовов.
            # Если ml_dataset или botlog выбросят исключение — позиция уже в state
            # и не потеряется. Именно это было причиной "нет позиций при сигналах".
            state.positions[sym] = pos
            save_positions(state.positions)
            try:
                from certified_rule_score_policy import record_admission
                record_admission(sym,tf,int(data['t'][i]),getattr(config,'POSITIONS_FILE','positions.json'))
            except Exception as receipt_error:
                log.warning('Policy admission receipt unavailable: %s',receipt_error)
            pos.critic_record_id = await _log_critic_candidate(
                sym=sym,
                tf=tf,
                bar_ts=int(data["t"][i]),
                signal_type=sig_mode,
                feat=feat,
                data=data,
                i=i,
                action="take",
                reason_code="take",
                reason=(
                    "early leader near-miss promotion"
                    if promoted_from_near_miss
                    else "confirmed leader continuation"
                    if confirmed_leader_continuation
                    else "candidate accepted"
                ),
                stage="entry",
                candidate_score=candidate_score,
                base_score=base_score,
                score_floor=score_floor,
                forecast_return_pct=float(getattr(report, "forecast_return_pct", 0.0)),
                today_change_pct=float(getattr(report, "today_change_pct", 0.0)),
                ml_proba=ml_proba,
                mtf_soft_penalty=mtf_soft_penalty,
                fresh_priority=fresh_priority,
                catchup=catchup_snapshot is not None,
                continuation_profile=continuation_profile,
                signal_flags=signal_flags,
            )
            if pos.critic_record_id:
                save_positions(state.positions)
            state.block_logged.pop(sym, None)  # сбросить dedup при входе
            state.time_block_recent.pop(sym, None)
            state.recent_discoveries.pop(sym, None)
            log.info(
                "ENTRY %s [%s] %s price=%.6g rsi=%.1f adx=%.1f vol_x=%.2f",
                sym, tf, sig_mode, price, rsi, adx, vx,
            )

            # ML Dataset (некритично — ошибка не должна блокировать вход)
            _btc_vs_ema50 = getattr(config, "_btc_vs_ema50", 0.0)
            try:
                ml_id = await run_evidence_io(
                    ml_dataset.log_signal_candidate,
                    sym=sym,
                    tf=tf,
                    bar_ts=int(data["t"][i]),
                    signal_type=sig_mode,
                    is_bull_day=getattr(config, "_bull_day_active", False),
                    feat=feat,
                    i=i,
                    data=data,
                    btc_vs_ema50=_btc_vs_ema50,
                )
                pos.ml_record_id = ml_id
                if pos.critic_record_id:
                    await run_evidence_io(
                        critic_dataset.mark_trade_taken,
                        pos.critic_record_id,
                        linked_ml_record_id=ml_id,
                    )
                save_positions(state.positions)
            except Exception as _ml_err:
                log.warning("ml_dataset.log_signal_candidate failed for %s: %s", sym, _ml_err)

            # Операционный лог (некритично)
            try:
                _dr = float(feat["daily_range_pct"][i])
                _mh = float(feat["macd_hist"][i]) if np.isfinite(feat["macd_hist"][i]) else 0.0
                _maybe_log_ranker_shadow(
                    sym=sym,
                    tf=tf,
                    mode=sig_mode,
                    price=price,
                    candidate_score=candidate_score,
                    score_floor=score_floor,
                    ranker_proba=ranker_proba,
                    ranker_info=ranker_info,
                    bot_action="take",
                    reason="candidate accepted",
                )
            except Exception as _log_err:
                log.warning("ranker shadow log failed for %s: %s", sym, _log_err)

            try:
                botlog.log_entry(
                    sym=sym, tf=tf, mode=sig_mode,
                    price=price, ema20=ef, slope=slp,
                    rsi=rsi, adx=adx, vol_x=vx,
                    macd_hist=_mh,
                    daily_range=_dr if np.isfinite(_dr) else 0.0,
                    trail_k=trail_k, max_hold_bars=max_hold,
                    ml_proba=ml_proba,
                )
            except Exception as _log_err:
                log.warning("botlog.log_entry failed for %s: %s", sym, _log_err)

            # П7: метка типа сигнала
            _mode_labels = {
                "trend":        "📈 Тренд",
                "strong_trend": "💪 Сильный тренд",
                "impulse_speed":"⚡ Быстрое движение",
                "retest":       "🔄 Ретест EMA20",
                "breakout":     "⚡ Пробой флэта",
                "impulse":      "🚀 Импульс",
                "impulse_cross":"🚀 Импульс (кросс)",
                "alignment":    "🌊 Выравнивание тренда",
            }
            mode_label = _mode_labels.get(sig_mode, "📈 Тренд")

            catchup_note = ""
            if catchup_snapshot is not None:
                catchup_note = (
                    f"\n⚠️ catch-up after discovery: signal was {int(catchup_snapshot['lookback'])} bar(s) ago, "
                    f"price drift `{float(catchup_snapshot['slippage_pct']):+.2f}%`"
                )
            entry_alert = _register_entry_alert_context(
                state,
                sym=sym,
                entry_ts_ms=int(data["t"][i]),
            )
            if entry_alert["is_reentry"]:
                alert_heading = f"🔁 *ПОВТОРНЫЙ ВХОД #{int(entry_alert['ordinal'])}*"
                reentry_note = (
                    "\nℹ️ Это не первое обнаружение движения сегодня: "
                    f"первый принятый вход был в `{entry_alert['first_entry_local_time']}`."
                )
            else:
                alert_heading = "🟢 *СИГНАЛ ПОКУПКИ*"
                reentry_note = ""
            await send(
                f"{alert_heading} — {mode_label}\n\n"
                f"*{sym}*  `[{tf}]`\n"
                f"💰 Цена: `{price:.6g}`\n"
                f"📐 EMA20: `{ef:.6g}`\n"
                f"📈 Наклон EMA20: `{slp:+.2f}%`\n"
                f"💪 ADX: `{adx:.1f}`\n"
                f"📊 RSI: `{rsi:.1f}`\n"
                f"🔊 Объём ×: `{vx:.2f}`\n"
                f"⚙️ Стоп: ATR×`{trail_k}`  |  Лимит: `{max_hold}` баров"
                f"{catchup_note}{reentry_note}\n\n"
                f"🎯 Буду проверять прогноз: {pos.prediction_summary()}"
            )
        return

    # ── Open position: track predictions and check exit ──────────────────────

    # ИСПРАВЛЕНИЕ: entry_idx определяется ЗДЕСЬ, до любого использования.
    # Ищем бар входа по timestamp в текущем окне свечей.
    entry_idx: Optional[int] = None
    for k in range(len(data["t"])):
        if int(data["t"][k]) == pos.entry_ts:
            entry_idx = k
            break
    current_bar_ts = int(data["t"][i])
    bar_ms = _tf_bar_ms(tf)
    if entry_idx is None:
        pos.bars_elapsed = max(0, (current_bar_ts - int(pos.entry_ts)) // bar_ms)

    # bars_elapsed: реальное число баров с момента входа
    if entry_idx is not None:
        pos.bars_elapsed = max(0, i - entry_idx)

    # Не проверяем выходы и форварды на том же самом закрытом баре, где вошли.
    # Иначе после перезапуска/следующего poll можно мгновенно получить fake exit при bars_elapsed=0.
    if pos.bars_elapsed <= 0:
        return

    # ── ATR Trailing Stop: обновляем уровень каждый бар вверх ────────────────
    close_now = float(c[i])
    atr_now   = float(feat["atr"][i]) if np.isfinite(feat["atr"][i]) else 0.0
    current_pnl = pos.pnl_pct(close_now)
    effective_trail_k = pos.trail_k
    continuation_profit_lock_active = _continuation_profit_lock_active(
        tf=tf,
        mode=getattr(pos, "signal_mode", "trend"),
        entry_rsi=float(getattr(pos, "entry_rsi", 50.0)),
        bars_elapsed=int(getattr(pos, "bars_elapsed", 0)),
        current_pnl=current_pnl,
        predictions=getattr(pos, "predictions", {}),
    )
    short_mode_profit_lock_active = _short_mode_profit_lock_active(
        tf=tf,
        mode=getattr(pos, "signal_mode", "trend"),
        bars_elapsed=int(getattr(pos, "bars_elapsed", 0)),
        current_pnl=current_pnl,
        predictions=getattr(pos, "predictions", {}),
    )
    if continuation_profit_lock_active or short_mode_profit_lock_active:
        trail_candidates = [pos.trail_k]
        floor_pcts: List[float] = []
        if continuation_profit_lock_active:
            trail_candidates.append(float(getattr(config, "CONTINUATION_PROFIT_LOCK_TRAIL_K", 1.4)))
            floor_pcts.append(float(getattr(config, "CONTINUATION_PROFIT_LOCK_FLOOR_PCT", 0.10)))
        if short_mode_profit_lock_active:
            trail_candidates.append(float(getattr(config, "SHORT_MODE_PROFIT_LOCK_TRAIL_K", 1.2)))
            floor_pcts.append(float(getattr(config, "SHORT_MODE_PROFIT_LOCK_FLOOR_PCT", 0.05)))
        effective_trail_k = min(trail_candidates)
        protect_floor_pct = max(floor_pcts) if floor_pcts else 0.0
        protect_floor = pos.entry_price * (1.0 + protect_floor_pct / 100.0)
        if protect_floor > pos.trail_stop:
            pos.trail_stop = protect_floor
        if continuation_profit_lock_active and tf == "1h":
            micro_data = await fetch_klines(session, sym, "15m", limit=config.LIVE_LIMIT)
            if micro_data is not None and len(micro_data) >= 60:
                micro_feat = await run_cpu(
                    compute_features,
                    micro_data["o"],
                    micro_data["h"],
                    micro_data["l"],
                    micro_data["c"].astype(float),
                    micro_data["v"],
                )
                micro_reason = _continuation_micro_exit_reason(
                    tf=tf,
                    mode=getattr(pos, "signal_mode", "trend"),
                    bars_elapsed=int(getattr(pos, "bars_elapsed", 0)),
                    data_15m=micro_data,
                    feat_15m=micro_feat,
                )
                if micro_reason:
                    micro_idx = len(micro_data["c"]) - 2
                    micro_close = float(micro_data["c"][micro_idx])
                    pnl = pos.pnl_pct(micro_close)
                    pnl_icon = "🟢" if pnl >= 0 else "🔴"
                    if not _commit_exit(state.positions, pos):
                        return
                    await send(
                        f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
                        f"*{sym}*  `[{tf}]`\n"
                        f"💰 Выход: `{micro_close:.6g}`\n"
                        f"📉 Причина: {micro_reason}\n"
                        f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
                        f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
                        f"⏱️ Баров в позиции: {pos.bars_elapsed}"
                    )
                    botlog.log_exit(
                        sym=sym,
                        tf=tf,
                        mode=getattr(pos, "signal_mode", "trend"),
                        entry_price=pos.entry_price,
                        exit_price=micro_close,
                        reason=micro_reason,
                        bars_held=pos.bars_elapsed,
                        trail_k=getattr(pos, "trail_k", 2.0),
                    )
                    await _fill_trade_outcome_labels(
                        pos,
                        exit_pnl=pos.pnl_pct(micro_close),
                        exit_reason=micro_reason,
                        bars_held=pos.bars_elapsed,
                    )
                    _register_suspicious_reentry_watch(
                        state,
                        pos,
                        exit_reason=micro_reason,
                        exit_price=micro_close,
                        exit_ts=int(micro_data["t"][micro_idx]),
                        pnl_pct=pnl,
                    )
                    save_positions(state.positions)
                    bar_ms_cd = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
                    cooldown_bars = _cooldown_bars_after_exit(
                        getattr(pos, "signal_mode", "trend"),
                        micro_reason,
                        tf=tf,
                        pnl_pct=pnl,
                    )
                    state.cooldowns[sym] = int(micro_data["t"][micro_idx]) + cooldown_bars * bar_ms_cd
                    state.cd_logged.pop(sym, None)
                    return
    if atr_now > 0:
        new_trail = close_now - pos.trail_k * atr_now  # П1: trail_k зависит от режима
        if effective_trail_k < pos.trail_k:
            new_trail = max(new_trail, close_now - effective_trail_k * atr_now)
        if new_trail > pos.trail_stop:
            pos.trail_stop = new_trail

    # Выход по ATR-трейлу
    if pos.trail_stop > 0 and close_now < pos.trail_stop:
        pnl      = pos.pnl_pct(close_now)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"
        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{close_now:.6g}`\n"
            f"📉 Причина: ATR-трейлинг пробит (стоп `{pos.trail_stop:.6g}`)\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        _exit_reason_atr = f"ATR-трейл пробит (стоп {pos.trail_stop:.6g})"
        botlog.log_exit(sym=sym, tf=tf, mode=getattr(pos,"signal_mode","trend"),
                        entry_price=pos.entry_price, exit_price=close_now,
                        reason=_exit_reason_atr,
                        bars_held=pos.bars_elapsed, trail_k=getattr(pos,"trail_k",2.0))
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(close_now),
            exit_reason=_exit_reason_atr,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=_exit_reason_atr,
            exit_price=close_now,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)  # персистируем при выходе
        bar_ms_cd = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            _exit_reason_atr,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms_cd
        state.cd_logged.pop(sym, None)
        return

    # ── MACD Exit Warning: гистограмма падает N баров подряд ─────────────────
    # ФИКС Bug 8: streak обновляется только на НОВОМ закрытом баре (i != last_macd_bar_i).
    # Без этого при поллинге каждые 60с streak рос по тем же двум барам.
    macd_now  = feat["macd_hist"][i]
    macd_prev = feat["macd_hist"][i - 1] if i > 0 else np.nan
    if np.isfinite(macd_now) and np.isfinite(macd_prev) and i != pos.last_macd_bar_i:
        pos.last_macd_bar_i = i
        if macd_now < macd_prev:
            pos.macd_warn_streak += 1
        else:
            pos.macd_warn_streak = 0
            pos.macd_warned      = False  # сброс если MACD восстановился

    # Предупреждение только если: порог достигнут + ещё не предупреждали + прошло ≥ MACDWARN_BARS баров
    if (pos.macd_warn_streak >= config.MACDWARN_BARS
            and not pos.macd_warned
            and pos.bars_elapsed >= config.MACDWARN_BARS):
        pos.macd_warned = True
        cur_pnl = pos.pnl_pct(close_now)
        if _aux_notifications_enabled():
            await send(
                f"⚠️ *Предупреждение о развороте*\n\n"
                f"*{sym}*  `[{tf}]`\n"
                f"MACD гистограмма падает {pos.macd_warn_streak} баров подряд\n"
                f"Текущий PnL: `{cur_pnl:+.2f}%`  Цена: `{close_now:.6g}`\n"
                f"_Сигнала продажи ещё нет — наблюдаем_"
            )

    # Check forward prediction horizons
    horizons = getattr(pos, "prediction_horizons", ()) or _position_forward_horizons(pos.tf, pos.signal_mode)
    for h in horizons:
        if pos.predictions.get(h) is not None:
            continue  # already evaluated

        if entry_idx is None:
            continue  # entry bar no longer in window, skip

        target_bar = entry_idx + h
        # Target bar must exist AND be a closed bar (not the forming one)
        if target_bar > i:
            continue  # not yet reached

        future_price = float(c[target_bar])
        correct = future_price > pos.entry_price
        pos.predictions[h] = correct
        _ret_pct = (future_price / pos.entry_price - 1) * 100 if pos.entry_price > 0 else 0.0
        botlog.log_forward(sym=sym, tf=tf, mode=getattr(pos,"signal_mode","trend"),
                           horizon=h, entry_price=pos.entry_price,
                           forward_price=future_price, correct=correct)
        # ML: заполняем метку горизонта
        await _fill_forward_labels(pos, h, _ret_pct)
        pnl = pos.pnl_pct(future_price)
        icon = "✅" if correct else "⚠️"
        if _aux_notifications_enabled():
            await send(
                f"{icon} *{sym}* — прогноз T+{h}\n"
                f"Вход: `{pos.entry_price:.6g}` → T+{h}: `{future_price:.6g}` "
                f"({pnl:+.2f}%)\n"
                f"{'✅ Предсказание верно' if correct else '❌ Предсказание НЕ подтвердилось'}\n"
                f"Статус: {pos.prediction_summary()}"
            )

    # П1: Принудительный выход — лимит баров зависит от режима сигнала
    if pos.bars_elapsed >= pos.max_hold_bars and not _time_exit_should_wait(feat, i, close_now):
        price    = float(c[i])
        pnl      = pos.pnl_pct(price)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"
        mins     = pos.max_hold_bars * (15 if tf == "15m" else 60)
        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"⏱ *ВЫХОД ПО ВРЕМЕНИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{price:.6g}`\n"
            f"📉 Причина: лимит {pos.max_hold_bars} баров ({mins} мин) истёк\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        _exit_reason_time = f"время ({pos.max_hold_bars} баров)"
        botlog.log_exit(sym=sym, tf=tf, mode=getattr(pos,"signal_mode","trend"),
                        entry_price=pos.entry_price, exit_price=price,
                        reason=_exit_reason_time,
                        bars_held=pos.bars_elapsed, trail_k=getattr(pos,"trail_k",2.0))
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(price),
            exit_reason=_exit_reason_time,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=_exit_reason_time,
            exit_price=price,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)  # персистируем при выходе
        # Cooldown: COOLDOWN_BARS * длина бара в мс
        bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            _exit_reason_time,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms
        state.cd_logged.pop(sym, None)
        return

    fast_loss_reason = _fast_loss_ema_exit_reason(
        tf=tf,
        mode=getattr(pos, "signal_mode", "trend"),
        bars_elapsed=int(getattr(pos, "bars_elapsed", 0)),
        current_pnl=current_pnl,
        close_now=close_now,
        ema20=float(feat["ema_fast"][i]) if np.isfinite(feat["ema_fast"][i]) else np.nan,
        rsi=float(feat["rsi"][i]) if np.isfinite(feat["rsi"][i]) else np.nan,
    )
    if fast_loss_reason:
        pnl = pos.pnl_pct(close_now)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"
        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{close_now:.6g}`\n"
            f"📉 Причина: {fast_loss_reason}\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        botlog.log_exit(
            sym=sym,
            tf=tf,
            mode=getattr(pos, "signal_mode", "trend"),
            entry_price=pos.entry_price,
            exit_price=close_now,
            reason=fast_loss_reason,
            bars_held=pos.bars_elapsed,
            trail_k=getattr(pos, "trail_k", 2.0),
        )
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(close_now),
            exit_reason=fast_loss_reason,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=fast_loss_reason,
            exit_price=close_now,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)
        bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            fast_loss_reason,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms
        state.cd_logged.pop(sym, None)
        return

    cleanup_reason = _ranker_position_cleanup_reason(pos, feat, i, close_now=close_now)
    if cleanup_reason:
        pnl = pos.pnl_pct(close_now)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"
        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{close_now:.6g}`\n"
            f"📉 Причина: ⚠️ {cleanup_reason}\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        botlog.log_exit(
            sym=sym,
            tf=tf,
            mode=getattr(pos, "signal_mode", "trend"),
            entry_price=pos.entry_price,
            exit_price=close_now,
            reason=cleanup_reason,
            bars_held=pos.bars_elapsed,
            trail_k=getattr(pos, "trail_k", 2.0),
        )
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(close_now),
            exit_reason=cleanup_reason,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=cleanup_reason,
            exit_price=close_now,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)
        bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            cleanup_reason,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms
        state.cd_logged.pop(sym, None)
        return

    quality_recheck_reason = _post_entry_quality_recheck_reason(pos, feat, i)
    if quality_recheck_reason:
        pnl = pos.pnl_pct(close_now)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"
        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{close_now:.6g}`\n"
            f"📉 Причина: ⚠️ {quality_recheck_reason}\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        botlog.log_exit(
            sym=sym,
            tf=tf,
            mode=getattr(pos, "signal_mode", "trend"),
            entry_price=pos.entry_price,
            exit_price=close_now,
            reason=quality_recheck_reason,
            bars_held=pos.bars_elapsed,
            trail_k=getattr(pos, "trail_k", 2.0),
        )
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(close_now),
            exit_reason=quality_recheck_reason,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=quality_recheck_reason,
            exit_price=close_now,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)
        bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            quality_recheck_reason,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms
        state.cd_logged.pop(sym, None)
        return

    # Check exit conditions
    # ФИКС: WEAK сигналы игнорируются первые MIN_WEAK_EXIT_BARS баров.
    # RSI дивергенция / vol exhaustion / EMA fan collapse могут существовать
    # ДО входа и немедленно выбивать позицию (AR 11.03.2026: выход на 0 баре).
    # Hard exits (ATR-трейл, время) защищены выше и не затронуты этим фильтром.
    min_weak_bars = _min_weak_exit_bars(getattr(pos, "signal_mode", "trend"))
    reason = check_exit_conditions(
        feat,
        i,
        c,
        mode=getattr(pos, "signal_mode", "trend"),
        bars_elapsed=int(getattr(pos, "bars_elapsed", 0)),
        tf=tf,
    )
    if reason:
        is_weak = reason.startswith("⚠️ WEAK:")
        if is_weak and pos.bars_elapsed < min_weak_bars:
            log.debug(
                "EXIT SUPPRESSED %s [%s] bars=%d < %d: %s",
                sym, tf, pos.bars_elapsed, min_weak_bars, reason
            )
            reason = None  # игнорируем WEAK на первых барах
        elif is_weak and _apply_trend_hold_weak_exit_override(
            pos=pos,
            feat=feat,
            idx=i,
            close_now=close_now,
            current_pnl=current_pnl,
            tf=tf,
        ):
            log.info(
                "TREND HOLD SUPPRESSED %s [%s] bars=%d pnl=%.2f score=%.1f trail=%.6g: %s",
                sym,
                tf,
                pos.bars_elapsed,
                current_pnl,
                float(getattr(pos, "candidate_score_at_entry", 0.0)),
                float(getattr(pos, "trail_stop", 0.0)),
                reason,
            )
            reason = None

    if reason:
        price = float(c[i])
        pnl   = pos.pnl_pct(price)
        pnl_icon = "🟢" if pnl >= 0 else "🔴"

        if not _commit_exit(state.positions, pos):
            return
        await send(
            f"🔴 *СИГНАЛ ПРОДАЖИ*\n\n"
            f"*{sym}*  `[{tf}]`\n"
            f"💰 Выход: `{price:.6g}`\n"
            f"📉 Причина: {reason}\n"
            f"{pnl_icon} Изменение от входа: `{pnl:+.2f}%`\n"
            f"🎯 Точность прогнозов: {pos.prediction_summary()}\n"
            f"⏱ Баров в позиции: {pos.bars_elapsed}"
        )
        botlog.log_exit(sym=sym, tf=tf, mode=getattr(pos,"signal_mode","trend"),
                        entry_price=pos.entry_price, exit_price=price,
                        reason=reason, bars_held=pos.bars_elapsed,
                        trail_k=getattr(pos,"trail_k",2.0))
        await _fill_trade_outcome_labels(
            pos,
            exit_pnl=pos.pnl_pct(price),
            exit_reason=reason,
            bars_held=pos.bars_elapsed,
        )
        _register_suspicious_reentry_watch(
            state,
            pos,
            exit_reason=reason,
            exit_price=price,
            exit_ts=int(data["t"][i]),
            pnl_pct=pnl,
        )
        save_positions(state.positions)  # персистируем при выходе
        bar_ms = 15 * 60 * 1000 if tf == "15m" else 60 * 60 * 1000
        cooldown_bars = _cooldown_bars_after_exit(
            getattr(pos, "signal_mode", "trend"),
            reason,
            tf=tf,
            pnl_pct=pnl,
        )
        state.cooldowns[sym] = int(data["t"][i]) + cooldown_bars * bar_ms
        state.cd_logged.pop(sym, None)


# ── Main monitoring loop ───────────────────────────────────────────────────────

async def monitoring_loop(state: MonitorState, send: SendFn) -> None:
    symbols_str = ", ".join(r.symbol for r in state.hot_coins)
    if _aux_notifications_enabled():
        try:
            await send(
                f"▶️ *Мониторинг запущен*\n"
                f"Слежу за *{len(state.hot_coins)}* монетами:\n"
                f"`{symbols_str}`\n"
                f"Интервал опроса: {config.POLL_SEC}с"
            )
        except Exception as e:
            log.warning("monitoring_loop: startup send failed: %s", e)

    _heartbeat_counter = 0
    async with aiohttp.ClientSession() as session:
        while state.running:
            try:
                trimmed_positions, removed_positions = _trim_restored_positions(state.positions)
                if removed_positions:
                    state.positions = trimmed_positions
                    save_positions(state.positions)
                    log.info("Trimmed live portfolio: %s", removed_positions)
                    try:
                        await send(
                            "🧹 *Портфель очищен*\n"
                            + "\n".join(f"- `{item}`" for item in removed_positions)
                        )
                    except Exception as exc:
                        log.warning("portfolio trim notification failed: %s", exc)

                poll_coins, state.poll_cursor = _select_poll_coins(
                    list(state.hot_coins),
                    set(state.positions),
                    int(getattr(config, "MAX_POLL_PER_CYCLE", 0) or 0),
                    state.poll_cursor,
                )
                tasks = [
                    _poll_coin(session, r, state, send)
                    for r in poll_coins
                ]
                results = await asyncio.gather(*tasks, return_exceptions=True)
                errors = [exc for exc in results if isinstance(exc, Exception)]
                if errors:
                    for exc in errors:
                        log.warning("Poll error: %s", exc)
                await asyncio.sleep(0)

                now_ms = int(asyncio.get_running_loop().time() * 1000)
                discovery_sec = int(getattr(config, "DISCOVERY_SCAN_SEC", 0))
                if discovery_sec > 0:
                    discovery_ms = discovery_sec * 1000
                    discovery_busy = state.discovery_task is not None and not state.discovery_task.done()
                    if not discovery_busy and now_ms >= state.last_discovery_ts + discovery_ms:
                        async def _run_discovery() -> None:
                            started = asyncio.get_running_loop().time()
                            added = 0
                            try:
                                added = await _discover_new_hot_coins(session, state, send)
                                if added:
                                    log.info("discovery scan added %d coin(s)", added)
                            except Exception as exc:
                                log.warning("discovery scan failed: %s", exc)
                            finally:
                                elapsed = asyncio.get_running_loop().time() - started
                                log.info(
                                    "discovery scan complete: duration=%.2fs added=%d hot=%d",
                                    elapsed,
                                    added,
                                    len(state.hot_coins),
                                )
                        state.last_discovery_ts = now_ms
                        state.discovery_task = asyncio.create_task(_run_discovery())

                wakeup_sec = int(getattr(config, "WAKEUP_SCOUT_SCAN_SEC", 0))
                if getattr(config, "WAKEUP_SCOUT_ENABLED", False) and wakeup_sec > 0:
                    wakeup_ms = wakeup_sec * 1000
                    wakeup_busy = state.wakeup_task is not None and not state.wakeup_task.done()
                    if not wakeup_busy and now_ms >= state.last_wakeup_ts + wakeup_ms:
                        async def _run_wakeup() -> None:
                            try:
                                added = await _run_wakeup_scout(session, state)
                                if added:
                                    log.info("wake-up scout added %d coin(s)", added)
                            except Exception as exc:
                                log.warning("wake-up scout failed: %s", exc)
                        state.last_wakeup_ts = now_ms
                        state.wakeup_task = asyncio.create_task(_run_wakeup())

                regime_start_sec = int(getattr(config, "REGIME_START_SCAN_SEC", 0))
                if getattr(config, "REGIME_START_SHADOW_ENABLED", False) and regime_start_sec > 0:
                    regime_start_ms = regime_start_sec * 1000
                    regime_start_busy = state.regime_start_task is not None and not state.regime_start_task.done()
                    if not regime_start_busy and now_ms >= state.last_regime_start_ts + regime_start_ms:
                        async def _run_regime_start() -> None:
                            try:
                                await _run_regime_start_scan(session, state, send)
                            except Exception as exc:
                                log.warning("regime-start scan failed: %s", exc)
                        state.last_regime_start_ts = now_ms
                        state.regime_start_task = asyncio.create_task(_run_regime_start())

                # Heartbeat каждые ~10 минут (600с / POLL_SEC итераций)
                _heartbeat_counter += 1
                if _heartbeat_counter % max(1, 600 // config.POLL_SEC) == 0:
                    log.info(
                        "monitoring_loop alive: %d coins, %d positions, errors=%d",
                        len(state.hot_coins), len(state.positions), len(errors),
                    )

            except Exception as e:
                log.error("Monitor loop error: %s", e)

            await asyncio.sleep(config.POLL_SEC)

    if state.discovery_task is not None and not state.discovery_task.done():
        state.discovery_task.cancel()
    state.discovery_task = None
    if state.wakeup_task is not None and not state.wakeup_task.done():
        state.wakeup_task.cancel()
    state.wakeup_task = None
    if state.regime_start_task is not None and not state.regime_start_task.done():
        state.regime_start_task.cancel()
    state.regime_start_task = None

    if _aux_notifications_enabled():
        try:
            await send("⏹ *Мониторинг остановлен*")
        except Exception as e:
            log.warning("monitoring_loop: shutdown send failed: %s", e)
