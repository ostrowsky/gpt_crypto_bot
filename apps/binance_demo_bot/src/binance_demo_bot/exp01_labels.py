"""Reference labels for EXP-01 simulations on closed five-minute OHLC bars."""
import math


STEP_MS = 300_000


def window_outcome(bars, *, available_ms, horizon_minutes, cost_bps, target, stop):
    """Measure fixed-horizon returns and first barrier, in two intrabar orders."""
    if horizon_minutes <= 0 or horizon_minutes % 5 or not 0 < stop < 1 or not target > 0:
        raise ValueError("Invalid horizon or barrier")
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Invalid round-trip cost")
    first = (available_ms // STEP_MS + 1) * STEP_MS
    end = first + horizon_minutes * 60_000
    expected = first
    barriers = None
    for ts, opening, high, low, close in bars:
        if ts < first:
            continue
        if ts != expected:
            break
        if not all(math.isfinite(v) for v in (opening, high, low, close)) or not (
                0 < low <= min(opening, close) <= max(opening, close) <= high):
            return {"state": "UNKNOWN", "reason": "INVALID_OHLC"}
        if ts == first:
            entry = opening
            peak = trough = opening
            peak_ms = trough_ms = first
        if high > peak:
            peak, peak_ms = high, ts
        if low < trough:
            trough, trough_ms = low, ts
        if barriers is None:
            upper, lower = entry * (1 + target), entry * (1 - stop)
            if opening >= upper or opening <= lower:
                side = "TARGET" if opening >= upper else "STOP"
                barriers = (side, side)
            elif high >= upper or low <= lower:
                barriers = ("STOP" if low <= lower else "TARGET",
                            "TARGET" if high >= upper else "STOP")
            if barriers:
                barrier_ms = ts
        expected += STEP_MS
        if expected == end:
            gross = (close / entry - 1) * 10000
            return dict(state="MATURE", entry_ms=first, mature_ms=end,
                        gross_bps=gross, net_bps=gross-cost_bps,
                        mfe_bps=(peak/entry-1)*10000, mae_bps=(trough/entry-1)*10000,
                        peak_bar_ms=peak_ms, trough_bar_ms=trough_ms,
                        first_barrier_bar_ms=barrier_ms if barriers else None,
                        barrier_orders=barriers or ("TIME", "TIME"))
    return {"state": "UNKNOWN", "reason": "MISSING_OR_IMMATURE_WINDOW"}
