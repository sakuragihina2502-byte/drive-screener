"""Classic Mark Minervini VCP (Volatility Contraction Pattern) wave detector.

Detects alternating swing highs and swing lows from daily OHLCV bars, counts
wave-by-wave contractions (T1 / T2 / T3 / ...), checks volume contraction, and
identifies the breakout pivot (neckline) and tight stop reference.

Zero external dependencies beyond pandas/numpy (already required by the project).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _empty_vcp_result() -> Dict[str, Any]:
    return {
        "vcp_classic_pass": False,
        "vcp_t_count": 0,
        "vcp_depths": "",
        "vcp_pivot": None,
        "vcp_dist_pivot_pct": None,
        "vcp_stop_ref": None,
        "vcp_risk_pct": None,
        "vcp_vol_contracting": False,
        "vcp_base_days": 0,
        "vcp_chart": None,
    }


def _extract_zigzag_swings(
    highs: List[float],
    lows: List[float],
    reversal_pct: float,
) -> List[Tuple[int, str, float]]:
    """
    Build alternating swing points: (bar_index, 'H'|'L', price).
    Uses a percentage reversal threshold so intra-base noise is ignored.
    """
    n = len(highs)
    if n < 5:
        return []

    swings: List[Tuple[int, str, float]] = []
    trend: Optional[str] = None
    last_hi_idx, last_hi = 0, highs[0]
    last_lo_idx, last_lo = 0, lows[0]

    for i in range(1, n):
        h = highs[i]
        l = lows[i]

        if trend is None:
            if h > last_hi:
                last_hi_idx, last_hi = i, h
            if l < last_lo:
                last_lo_idx, last_lo = i, l
            if last_hi > 0 and (last_hi - l) / last_hi >= reversal_pct:
                swings.append((last_hi_idx, "H", last_hi))
                trend = "down"
                last_lo_idx, last_lo = i, l
            elif last_lo > 0 and (h - last_lo) / last_lo >= reversal_pct:
                swings.append((last_lo_idx, "L", last_lo))
                trend = "up"
                last_hi_idx, last_hi = i, h
        elif trend == "up":
            if h >= last_hi:
                last_hi_idx, last_hi = i, h
            elif last_hi > 0 and (last_hi - l) / last_hi >= reversal_pct:
                swings.append((last_hi_idx, "H", last_hi))
                trend = "down"
                last_lo_idx, last_lo = i, l
        else:  # trend == "down"
            if l <= last_lo:
                last_lo_idx, last_lo = i, l
            elif last_lo > 0 and (h - last_lo) / last_lo >= reversal_pct:
                swings.append((last_lo_idx, "L", last_lo))
                trend = "up"
                last_hi_idx, last_hi = i, h

    # Append final active extreme so the latest contraction is captured
    if trend == "up":
        if not swings or swings[-1][0] != last_hi_idx:
            swings.append((last_hi_idx, "H", last_hi))
    elif trend == "down":
        if not swings or swings[-1][0] != last_lo_idx:
            swings.append((last_lo_idx, "L", last_lo))

    return swings


def _is_decreasing_series(depths: List[float]) -> bool:
    """Allow tiny tolerance (15%) on adjacent waves while requiring clear overall contraction."""
    if len(depths) < 2:
        return False
    if depths[-1] > 12.5:
        return False
    if depths[-1] >= depths[0] * 0.80:
        return False
    non_increasing_steps = 0
    for i in range(1, len(depths)):
        if depths[i] <= depths[i - 1] * 1.15:
            non_increasing_steps += 1
    return non_increasing_steps == (len(depths) - 1)


def detect_classic_vcp(
    df: Any,
    lookback_days: int = 100,
    min_contractions: int = 2,
    max_contractions: int = 5,
    chart_bars: int = 65,
) -> Dict[str, Any]:
    """
    Detect classic VCP contractions (T1/T2/T3...) and compute neckline/pivot & stop reference.
    Accepts a pandas DataFrame with columns High, Low, Close, Volume indexed by date.
    """
    if df is None or getattr(df, "empty", True) or len(df) < 35:
        return _empty_vcp_result()

    try:
        sub = df.tail(lookback_days).copy().sort_index()
        highs = [float(x) for x in sub["High"].astype(float).values]
        lows = [float(x) for x in sub["Low"].astype(float).values]
        closes = [float(x) for x in sub["Close"].astype(float).values]
        vols = [float(x) for x in sub["Volume"].astype(float).values]
        dates = [str(idx)[:10] for idx in sub.index]
    except Exception:
        return _empty_vcp_result()

    n = len(closes)
    if n < 30 or closes[-1] <= 0:
        return _empty_vcp_result()

    latest_close = closes[-1]

    # Adaptive ZigZag threshold scaled by median daily range (clamped 3.0% .. 6.5%)
    daily_ranges = [
        (highs[i] - lows[i]) / closes[i]
        for i in range(max(0, n - 30), n)
        if closes[i] > 0
    ]
    med_range = sum(daily_ranges) / len(daily_ranges) if daily_ranges else 0.025
    reversal_pct = max(0.030, min(0.065, med_range * 1.65))

    swings = _extract_zigzag_swings(highs, lows, reversal_pct=reversal_pct)
    if len(swings) < 3:
        # Retry with a slightly tighter threshold for quiet bases
        swings = _extract_zigzag_swings(highs, lows, reversal_pct=0.025)

    # Anchor base at the highest swing high that leaves at least 10 bars to the right
    high_swings = [(idx, p) for idx, kind, p in swings if kind == "H" and idx <= n - 8]
    if not high_swings:
        return _empty_vcp_result()

    # Prefer the highest peak within the last ~85 bars; fall back to any qualifying peak
    recent_highs = [(idx, p) for idx, p in high_swings if idx >= max(0, n - 85)]
    anchor_idx, anchor_price = max(recent_highs or high_swings, key=lambda x: x[1])
    base_days = (n - 1) - anchor_idx

    # Collect Peak -> Trough contractions starting from anchor_idx
    base_swings = [s for s in swings if s[0] >= anchor_idx]
    waves: List[Dict[str, Any]] = []
    i = 0
    while i < len(base_swings) - 1:
        p_idx, p_kind, p_val = base_swings[i]
        t_idx, t_kind, t_val = base_swings[i + 1]
        if p_kind == "H" and t_kind == "L" and p_val > 0 and t_val > 0 and t_val < p_val:
            depth_pct = round(((p_val - t_val) / p_val) * 100.0, 1)
            if depth_pct >= 2.0:
                seg_vols = vols[p_idx : t_idx + 1]
                avg_vol = (sum(seg_vols) / len(seg_vols)) if seg_vols else 0.0
                waves.append(
                    {
                        "label": f"T{len(waves) + 1}",
                        "peak_idx": p_idx,
                        "trough_idx": t_idx,
                        "peak_date": dates[p_idx],
                        "trough_date": dates[t_idx],
                        "peak_price": round(p_val, 2),
                        "trough_price": round(t_val, 2),
                        "depth_pct": depth_pct,
                        "avg_vol": avg_vol,
                    }
                )
            i += 2
        else:
            i += 1

    # Keep the most recent max_contractions waves
    if len(waves) > max_contractions:
        waves = waves[-max_contractions:]
        for w_i, w in enumerate(waves, start=1):
            w["label"] = f"T{w_i}"

    # Fallback: if no classic peak->trough pairs found yet, measure right-side box
    pivot_price: Optional[float] = None
    stop_ref: Optional[float] = None
    if waves:
        last_w = waves[-1]
        # Pivot / neckline is the right-side high of the final contraction (or post-trough high)
        pivot_price = round(float(last_w["peak_price"]), 2)
        stop_ref = round(float(last_w["trough_price"]), 2)
        # If multiple tight highs cluster right after the anchor, take the local right-side peak
        if len(waves) >= 2 and last_w["trough_idx"] >= n - 3 and closes[-1] < last_w["peak_price"]:
            pivot_price = round(float(last_w["peak_price"]), 2)
        elif last_w["trough_idx"] < n - 1:
            right_hi = max(highs[last_w["trough_idx"] :])
            if right_hi > pivot_price * 0.995 and right_hi <= anchor_price * 1.05:
                pivot_price = round(max(pivot_price, right_hi), 2)
    else:
        win = min(15, n)
        pivot_price = round(max(highs[-win:]), 2)
        stop_ref = round(min(lows[-win:]), 2)

    depths = [w["depth_pct"] for w in waves]
    t_count = len(waves)
    depths_str = "→".join(f"{d:.1f}%" for d in depths)

    # Volume contraction check: last wave avg vol < 50d avg vol * 0.85 OR < first wave avg vol
    vol_50 = vols[-50:] if len(vols) >= 50 else vols
    avg_vol_50 = (sum(vol_50) / len(vol_50)) if vol_50 else 0.0
    vol_contracting = False
    if waves:
        last_v = waves[-1]["avg_vol"]
        first_v = waves[0]["avg_vol"]
        if (avg_vol_50 > 0 and last_v <= avg_vol_50 * 0.85) or (first_v > 0 and last_v <= first_v * 0.82):
            vol_contracting = True

    contraction_ok = _is_decreasing_series(depths)
    classic_pass = bool(
        t_count >= min_contractions
        and contraction_ok
        and 12 <= base_days <= 90
    )

    dist_pivot_pct: Optional[float] = None
    if pivot_price and pivot_price > 0:
        dist_pivot_pct = round(((latest_close - pivot_price) / pivot_price) * 100.0, 2)

    risk_pct: Optional[float] = None
    if pivot_price and stop_ref and pivot_price > 0 and stop_ref < pivot_price:
        risk_pct = round(((pivot_price - stop_ref) / pivot_price) * 100.0, 2)

    # Build compact chart payload for the Web UI detail drawer
    start_idx = max(0, min(anchor_idx - 5, n - chart_bars))
    chart_dates = dates[start_idx:]
    chart_highs = [round(x, 2) for x in highs[start_idx:]]
    chart_lows = [round(x, 2) for x in lows[start_idx:]]
    chart_closes = [round(x, 2) for x in closes[start_idx:]]

    chart_waves = []
    for w in waves:
        if w["peak_idx"] >= start_idx:
            chart_waves.append(
                {
                    "label": w["label"],
                    "pi": w["peak_idx"] - start_idx,
                    "ti": w["trough_idx"] - start_idx,
                    "pp": w["peak_price"],
                    "tp": w["trough_price"],
                    "d": w["depth_pct"],
                }
            )

    vcp_chart = {
        "dates": chart_dates,
        "h": chart_highs,
        "l": chart_lows,
        "c": chart_closes,
        "pivot": pivot_price,
        "stop": stop_ref,
        "waves": chart_waves,
        "pass": classic_pass,
        "vol_ok": vol_contracting,
        "base_days": base_days,
    }

    return {
        "vcp_classic_pass": classic_pass,
        "vcp_t_count": t_count,
        "vcp_depths": depths_str,
        "vcp_pivot": pivot_price,
        "vcp_dist_pivot_pct": dist_pivot_pct,
        "vcp_stop_ref": stop_ref,
        "vcp_risk_pct": risk_pct,
        "vcp_vol_contracting": vol_contracting,
        "vcp_base_days": base_days,
        "vcp_chart": vcp_chart,
    }
