"""Classic VCP (Volatility Contraction Pattern) detector.

Directly references the algorithm from marco-hui-95/vcp_screener.github.io:
  1. Find local highs/lows with `order=10` (strictly greater/less than 10 bars
     on each side — pure Python, zero scipy dependency).
  2. Eliminate consecutive highs or lows to enforce alternating swings.
  3. Measure contraction depths from right to left (newest -> oldest).
  4. Count consecutive strictly tightening contractions (`num_of_contractions`).
  5. Verify all 6 classic VCP flags:
       - `flag_num`:           2 <= num_of_contractions <= 4
       - `flag_max`:           max_c <= 50%
       - `flag_min`:           min_c <= 15%
       - `flag_week`:          weeks_of_contraction >= 2  (>= 10 trading days)
       - `flag_vol`:           5-day avg volume < 30-day avg volume
       - `flag_consolidation`: latest High < latest local high (not yet broken out)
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


def _argrelextrema_indices(values: List[float], order: int = 10, mode: str = "max") -> List[int]:
    """Pure-Python equivalent of scipy.signal.argrelextrema(..., np.greater/np.less, order=10)."""
    n = len(values)
    out: List[int] = []
    if n < order * 2 + 1:
        return out
    for i in range(order, n - order):
        v = values[i]
        ok = True
        for k in range(1, order + 1):
            if mode == "max":
                if not (v > values[i - k] and v > values[i + k]):
                    ok = False
                    break
            else:
                if not (v < values[i - k] and v < values[i + k]):
                    ok = False
                    break
        if ok:
            out.append(i)
    return out


def _adjust_alternating_extrema(
    highs: List[float],
    lows: List[float],
    order: int = 10,
) -> Tuple[List[int], List[int]]:
    """
    Find alternating local highs and local lows matching Marco Hui's `local_high_low(df)`.
    Eliminates consecutive highs/lows by keeping the true extreme within each run.
    """
    local_high = _argrelextrema_indices(highs, order=order, mode="max")
    local_low = _argrelextrema_indices(lows, order=order, mode="min")

    if not local_high or not local_low:
        return local_high, local_low

    adj_high: List[int] = []
    adj_low: List[int] = []
    i = 0
    j = 0

    while i < len(local_high) and j < len(local_low):
        if local_high[i] < local_low[j]:
            best_idx = local_high[i]
            best_val = highs[best_idx]
            while i < len(local_high) and local_high[i] < local_low[j]:
                if highs[local_high[i]] >= best_val:
                    best_idx = local_high[i]
                    best_val = highs[best_idx]
                i += 1
            adj_high.append(best_idx)
        elif local_high[i] > local_low[j]:
            best_idx = local_low[j]
            best_val = lows[best_idx]
            while j < len(local_low) and local_low[j] < local_high[i]:
                if lows[local_low[j]] <= best_val:
                    best_idx = local_low[j]
                    best_val = lows[best_idx]
                j += 1
            adj_low.append(best_idx)
        else:
            i += 1
            j += 1

    # Flush any remaining trailing run on either side
    if i < len(local_high):
        best_idx = local_high[i]
        best_val = highs[best_idx]
        while i < len(local_high):
            if highs[local_high[i]] >= best_val:
                best_idx = local_high[i]
                best_val = highs[best_idx]
            i += 1
        adj_high.append(best_idx)

    if j < len(local_low):
        best_idx = local_low[j]
        best_val = lows[best_idx]
        while j < len(local_low):
            if lows[local_low[j]] <= best_val:
                best_idx = local_low[j]
                best_val = lows[best_idx]
            j += 1
        adj_low.append(best_idx)

    return adj_high, adj_low


def _measure_contractions(
    highs: List[float],
    lows: List[float],
    adj_high: List[int],
    adj_low: List[int],
) -> List[Dict[str, Any]]:
    """
    Measure contraction depths from newest to oldest (matches Marco Hui's `contractions()`).
    Returns list ordered newest -> oldest so `count_tightening_contractions` walks from index 0.
    """
    rev_high = list(reversed(adj_high))
    rev_low = list(reversed(adj_low))

    i = 0
    j = 0
    pairs: List[Dict[str, Any]] = []
    while i < len(rev_low) and j < len(rev_high):
        h_idx = rev_high[j]
        l_idx = rev_low[i]
        if l_idx > h_idx and highs[h_idx] > 0:
            depth = round(((highs[h_idx] - lows[l_idx]) / highs[h_idx]) * 100.0, 2)
            if depth > 0:
                pairs.append(
                    {
                        "peak_idx": h_idx,
                        "trough_idx": l_idx,
                        "peak_price": round(highs[h_idx], 2),
                        "trough_price": round(lows[l_idx], 2),
                        "depth_pct": depth,
                    }
                )
            i += 1
            j += 1
        else:
            j += 1
    return pairs


def _count_tightening_contractions(contractions_newest_first: List[Dict[str, Any]]) -> int:
    """Matches Marco Hui's `num_of_contractions()`: strictly increasing going backwards."""
    prev_c = 0.0
    count = 0
    for item in contractions_newest_first:
        c = item["depth_pct"]
        if c > prev_c:
            count += 1
            prev_c = c
        else:
            break
    return count


def detect_classic_vcp(
    df: Any,
    lookback_days: int = 160,
    order: int = 10,
    chart_bars: int = 65,
) -> Dict[str, Any]:
    """
    Detect classic VCP using Marco Hui's `order=10` local extrema & 6-flag rules.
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
    latest_high = highs[-1]

    adj_high, adj_low = _adjust_alternating_extrema(highs, lows, order=order)
    # Graceful fallback for shorter windows (~35-65 bars) where order=10 leaves too few swings
    if not adj_high or not adj_low:
        adj_high, adj_low = _adjust_alternating_extrema(highs, lows, order=5)

    pairs_newest = _measure_contractions(highs, lows, adj_high, adj_low)
    num_c = _count_tightening_contractions(pairs_newest)

    # Chronological wave list (T1 = leftmost widest, Tn = rightmost tightest)
    if num_c > 0:
        active_waves = list(reversed(pairs_newest[:num_c]))
        max_c = active_waves[0]["depth_pct"]
        min_c = active_waves[-1]["depth_pct"]
        base_start_idx = active_waves[0]["peak_idx"]
        weeks_of_contraction = (n - base_start_idx) / 5.0
        base_days = (n - 1) - base_start_idx
    else:
        active_waves = []
        max_c = 0.0
        min_c = 0.0
        base_start_idx = max(0, n - 20)
        weeks_of_contraction = 0.0
        base_days = 0

    for idx_w, w in enumerate(active_waves, start=1):
        w["label"] = f"T{idx_w}"

    # 6 classic Marco Hui flags
    flag_num = 2 <= num_c <= 4
    flag_max = num_c > 0 and max_c <= 50.0
    flag_min = num_c > 0 and min_c <= 15.0
    flag_week = weeks_of_contraction >= 2.0

    # Volume contraction: 5-day avg volume < 30-day avg volume
    avg_vol_5 = (sum(vols[-5:]) / min(5, len(vols))) if vols else 0.0
    avg_vol_30 = (sum(vols[-30:]) / min(30, len(vols))) if vols else 0.0
    flag_vol = bool(avg_vol_30 > 0 and avg_vol_5 < avg_vol_30)

    # Pivot neckline: latest local high (`df['High'][local_high][-1]`)
    if adj_high:
        pivot_price = round(highs[adj_high[-1]], 2)
    else:
        pivot_price = round(max(highs[-min(15, n) :]), 2)

    # Not yet broken out: latest High < latest local high
    flag_consolidation = bool(latest_high < pivot_price)

    classic_pass = bool(
        flag_num and flag_max and flag_min and flag_week and flag_vol and flag_consolidation
    )

    # Stop reference: trough low of the final tightest contraction (or recent 15d low)
    if active_waves:
        stop_ref = round(float(active_waves[-1]["trough_price"]), 2)
    else:
        stop_ref = round(min(lows[-min(15, n) :]), 2)

    depths_str = "→".join(f"{w['depth_pct']:.1f}%" for w in active_waves)

    dist_pivot_pct: Optional[float] = None
    if pivot_price and pivot_price > 0:
        dist_pivot_pct = round(((latest_close - pivot_price) / pivot_price) * 100.0, 2)

    risk_pct: Optional[float] = None
    if pivot_price and stop_ref and pivot_price > 0 and stop_ref < pivot_price:
        risk_pct = round(((pivot_price - stop_ref) / pivot_price) * 100.0, 2)

    # Compact chart payload for the Web UI detail drawer
    start_idx = max(0, min(base_start_idx - 5, n - chart_bars))
    chart_dates = dates[start_idx:]
    chart_highs = [round(x, 2) for x in highs[start_idx:]]
    chart_lows = [round(x, 2) for x in lows[start_idx:]]
    chart_closes = [round(x, 2) for x in closes[start_idx:]]

    chart_waves = []
    for w in active_waves:
        if w["peak_idx"] >= start_idx:
            chart_waves.append(
                {
                    "label": w["label"],
                    "pi": w["peak_idx"] - start_idx,
                    "ti": w["trough_idx"] - start_idx,
                    "pp": w["peak_price"],
                    "tp": w["trough_price"],
                    "d": round(w["depth_pct"], 1),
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
        "vol_ok": flag_vol,
        "consolidating": flag_consolidation,
        "base_days": base_days,
        "method": "marco-hui-order10",
    }

    return {
        "vcp_classic_pass": classic_pass,
        "vcp_t_count": num_c,
        "vcp_depths": depths_str,
        "vcp_pivot": pivot_price,
        "vcp_dist_pivot_pct": dist_pivot_pct,
        "vcp_stop_ref": stop_ref,
        "vcp_risk_pct": risk_pct,
        "vcp_vol_contracting": flag_vol,
        "vcp_base_days": base_days,
        "vcp_chart": vcp_chart,
    }
