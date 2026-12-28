"""External full-market breadth reference loader (thetrading.tools).

Fetches two public, zero-cost JSON datasets published daily after the US close:
  1. https://www.thetrading.tools/data/market_breadth/market_breadth.json
     - % of eligible US stocks above their 10-, 50-, 100-, and 200-day SMAs
       (All US, S&P 500, Nasdaq-100, Russell 2000-style, All Nasdaq).
  2. https://www.thetrading.tools/data/breadth_view/sliders.json
     - Composite Market Breadth percentile across 14 indicators (5Y / 10Y / All)
       and key sub-indicator readings (McClellan Oscillator, BPI, NH-NL, etc.).

All network calls are timeout-bounded, cached in memory, and fail gracefully
returning None so the core screener never breaks if the external host is slow
or unreachable.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any, Dict, List, Optional

MA_BREADTH_URL = "https://www.thetrading.tools/data/market_breadth/market_breadth.json"
SLIDERS_URL = "https://www.thetrading.tools/data/breadth_view/sliders.json"

PAGE_MA_BREADTH_URL = "https://www.thetrading.tools/stocks-above-moving-average"
PAGE_MARKET_BREADTH_URL = "https://www.thetrading.tools/market-breadth"

_USER_AGENT = "DRIVE-Momentum-Screener/2.0 (+https://github.com/sakuragihina2502-byte/drive-screener)"
_CACHE_TTL_SECONDS = 1800  # 30 minutes
_CACHE_LOCK = threading.Lock()
_CACHE_ENTRY: Optional[tuple[float, Dict[str, Any]]] = None

_KEY_SUB_INDICATORS = (
    "above50",
    "above200",
    "osc",
    "nhnl",
    "bpi",
    "up",
    "ew3m",
)

_UNIVERSE_LABELS = (
    ("all", "All US"),
    ("spx", "S&P 500"),
    ("ndx", "Nasdaq-100"),
    ("r2k", "Small Caps"),
    ("nasdaq", "All Nasdaq"),
)


def _round_or_none(val: Any, digits: int = 1) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _diff_pp(latest: Optional[float], prev: Optional[float]) -> Optional[float]:
    if latest is None or prev is None:
        return None
    return round(latest - prev, 1)


def _ma_tone_label(pct_50: Optional[float]) -> str:
    if pct_50 is None:
        return "UNKNOWN"
    if pct_50 >= 65.0:
        return "STRONG"
    if pct_50 >= 50.0:
        return "HEALTHY"
    if pct_50 >= 25.0:
        return "WEAK"
    return "WASHOUT"


def _composite_tone_label(pct: Optional[float]) -> str:
    if pct is None:
        return "UNKNOWN"
    if pct >= 70.0:
        return "STRONG"
    if pct >= 55.0:
        return "MIDDLING"
    if pct >= 35.0:
        return "SOFT"
    if pct >= 20.0:
        return "WEAK"
    return "WASHED OUT"


def parse_market_breadth_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse market_breadth.json into a compact, UI-ready summary dictionary."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return None

    latest = rows[-1]
    prev_5d = rows[-6] if len(rows) >= 6 else rows[0]

    p10 = _round_or_none(latest.get("pct_above_10d"))
    p50 = _round_or_none(latest.get("pct_above_50d"))
    p100 = _round_or_none(latest.get("pct_above_100d"))
    p200 = _round_or_none(latest.get("pct_above_200d"))

    ratio_50_200 = None
    if p50 is not None and p200 is not None and p200 > 0:
        ratio_50_200 = round(p50 / p200, 2)

    universes: List[Dict[str, Any]] = [
        {
            "key": "all",
            "label": "All US",
            "count": latest.get("market_stocks"),
            "pct_10d": p10,
            "pct_50d": p50,
            "pct_100d": p100,
            "pct_200d": p200,
            "chg_5d_50d": _diff_pp(p50, _round_or_none(prev_5d.get("pct_above_50d"))),
            "chg_5d_200d": _diff_pp(p200, _round_or_none(prev_5d.get("pct_above_200d"))),
        },
        {
            "key": "spx",
            "label": "S&P 500",
            "count": latest.get("spx_members"),
            "pct_10d": _round_or_none(latest.get("spx_pct_above_10d")),
            "pct_50d": _round_or_none(latest.get("spx_pct_above_50d")),
            "pct_100d": _round_or_none(latest.get("spx_pct_above_100d")),
            "pct_200d": _round_or_none(latest.get("spx_pct_above_200d")),
            "chg_5d_50d": _diff_pp(
                _round_or_none(latest.get("spx_pct_above_50d")),
                _round_or_none(prev_5d.get("spx_pct_above_50d")),
            ),
            "chg_5d_200d": _diff_pp(
                _round_or_none(latest.get("spx_pct_above_200d")),
                _round_or_none(prev_5d.get("spx_pct_above_200d")),
            ),
        },
        {
            "key": "ndx",
            "label": "Nasdaq-100",
            "count": latest.get("ndx_members"),
            "pct_10d": _round_or_none(latest.get("ndx_pct_above_10d")),
            "pct_50d": _round_or_none(latest.get("ndx_pct_above_50d")),
            "pct_100d": _round_or_none(latest.get("ndx_pct_above_100d")),
            "pct_200d": _round_or_none(latest.get("ndx_pct_above_200d")),
            "chg_5d_50d": _diff_pp(
                _round_or_none(latest.get("ndx_pct_above_50d")),
                _round_or_none(prev_5d.get("ndx_pct_above_50d")),
            ),
            "chg_5d_200d": _diff_pp(
                _round_or_none(latest.get("ndx_pct_above_200d")),
                _round_or_none(prev_5d.get("ndx_pct_above_200d")),
            ),
        },
        {
            "key": "r2k",
            "label": "Small Caps",
            "count": latest.get("r2k_members"),
            "pct_10d": _round_or_none(latest.get("r2k_pct_above_10d")),
            "pct_50d": _round_or_none(latest.get("r2k_pct_above_50d")),
            "pct_100d": _round_or_none(latest.get("r2k_pct_above_100d")),
            "pct_200d": _round_or_none(latest.get("r2k_pct_above_200d")),
            "chg_5d_50d": _diff_pp(
                _round_or_none(latest.get("r2k_pct_above_50d")),
                _round_or_none(prev_5d.get("r2k_pct_above_50d")),
            ),
            "chg_5d_200d": _diff_pp(
                _round_or_none(latest.get("r2k_pct_above_200d")),
                _round_or_none(prev_5d.get("r2k_pct_above_200d")),
            ),
        },
        {
            "key": "nasdaq",
            "label": "All Nasdaq",
            "count": latest.get("nasdaq_stocks"),
            "pct_10d": _round_or_none(latest.get("nasdaq_pct_above_10d")),
            "pct_50d": _round_or_none(latest.get("nasdaq_pct_above_50d")),
            "pct_100d": _round_or_none(latest.get("nasdaq_pct_above_100d")),
            "pct_200d": _round_or_none(latest.get("nasdaq_pct_above_200d")),
            "chg_5d_50d": _diff_pp(
                _round_or_none(latest.get("nasdaq_pct_above_50d")),
                _round_or_none(prev_5d.get("nasdaq_pct_above_50d")),
            ),
            "chg_5d_200d": _diff_pp(
                _round_or_none(latest.get("nasdaq_pct_above_200d")),
                _round_or_none(prev_5d.get("nasdaq_pct_above_200d")),
            ),
        },
    ]

    return {
        "as_of": latest.get("date"),
        "prev_5d_date": prev_5d.get("date"),
        "last_updated": payload.get("last_updated"),
        "source_url": PAGE_MA_BREADTH_URL,
        "all_us": {
            "market_stocks": latest.get("market_stocks"),
            "pct_above_10d": p10,
            "pct_above_50d": p50,
            "pct_above_100d": p100,
            "pct_above_200d": p200,
            "chg_5d_10d": _diff_pp(p10, _round_or_none(prev_5d.get("pct_above_10d"))),
            "chg_5d_50d": _diff_pp(p50, _round_or_none(prev_5d.get("pct_above_50d"))),
            "chg_5d_100d": _diff_pp(p100, _round_or_none(prev_5d.get("pct_above_100d"))),
            "chg_5d_200d": _diff_pp(p200, _round_or_none(prev_5d.get("pct_above_200d"))),
            "ratio_50_200": ratio_50_200,
            "tone": _ma_tone_label(p50),
        },
        "universes": universes,
    }


def parse_breadth_sliders_payload(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse sliders.json (14-indicator composite breadth) into a compact summary."""
    universes_raw = payload.get("universes") if isinstance(payload, dict) else None
    if not isinstance(universes_raw, dict) or "all" not in universes_raw:
        return None

    all_u = universes_raw["all"]
    cum = all_u.get("cumulative") or {}
    cum_5ago = all_u.get("cumulative_five_ago") or {}

    p5y = _round_or_none(cum.get("5y"))
    p5y_prev = _round_or_none(cum_5ago.get("5y"))

    universe_scores: List[Dict[str, Any]] = []
    for key, label in _UNIVERSE_LABELS:
        ud = universes_raw.get(key)
        if not isinstance(ud, dict):
            continue
        uc = ud.get("cumulative") or {}
        up = ud.get("cumulative_five_ago") or {}
        cur = _round_or_none(uc.get("5y"))
        prev = _round_or_none(up.get("5y"))
        universe_scores.append(
            {
                "key": key,
                "label": label,
                "pct_5y": cur,
                "pct_5y_prev": prev,
                "chg_5d": _diff_pp(cur, prev),
                "n_counted": ud.get("n_counted"),
            }
        )

    sub_by_key: Dict[str, Dict[str, Any]] = {}
    for ind in all_u.get("indicators") or []:
        k = ind.get("key")
        if k in _KEY_SUB_INDICATORS:
            w5 = ((ind.get("windows") or {}).get("5y") or {})
            sub_by_key[k] = {
                "key": k,
                "name": ind.get("name"),
                "display": ind.get("display"),
                "value": _round_or_none(ind.get("value"), 2),
                "pct_5y": _round_or_none(w5.get("pct"), 1),
            }

    sub_indicators = [sub_by_key[k] for k in _KEY_SUB_INDICATORS if k in sub_by_key]

    return {
        "as_of": all_u.get("as_of"),
        "generated_at": payload.get("generated_at"),
        "source_url": PAGE_MARKET_BREADTH_URL,
        "n_counted": all_u.get("n_counted"),
        "all_us": {
            "pct_5y": p5y,
            "pct_10y": _round_or_none(cum.get("10y")),
            "pct_all": _round_or_none(cum.get("all")),
            "pct_5y_prev": p5y_prev,
            "chg_5d": _diff_pp(p5y, p5y_prev),
            "tone": _composite_tone_label(p5y),
        },
        "universes": universe_scores,
        "sub_indicators": sub_indicators,
    }


def _fetch_json(url: str, timeout: float = 15.0) -> Optional[Dict[str, Any]]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def fetch_thetrading_tools_breadth(
    force_refresh: bool = False,
    timeout: float = 15.0,
) -> Optional[Dict[str, Any]]:
    """Fetch and cache both thetrading.tools breadth reference summaries."""
    global _CACHE_ENTRY
    now = time.time()
    if not force_refresh:
        with _CACHE_LOCK:
            if _CACHE_ENTRY is not None and (now - _CACHE_ENTRY[0]) < _CACHE_TTL_SECONDS:
                return _CACHE_ENTRY[1]

    ma_raw = _fetch_json(MA_BREADTH_URL, timeout=timeout)
    sl_raw = _fetch_json(SLIDERS_URL, timeout=timeout)

    ma_summary = parse_market_breadth_payload(ma_raw) if ma_raw else None
    sl_summary = parse_breadth_sliders_payload(sl_raw) if sl_raw else None

    if ma_summary is None and sl_summary is None:
        return None

    result: Dict[str, Any] = {
        "provider": "thetrading.tools",
        "as_of": (ma_summary or sl_summary or {}).get("as_of"),
        "ma_breadth": ma_summary,
        "market_breadth": sl_summary,
    }

    with _CACHE_LOCK:
        _CACHE_ENTRY = (now, result)
    return result


def format_external_breadth_line(ext: Optional[Dict[str, Any]]) -> Optional[str]:
    """Format a compact one-line summary for CLI/Markdown reports."""
    if not ext or not isinstance(ext, dict):
        return None
    parts: List[str] = []
    ma = ext.get("ma_breadth") or {}
    ma_all = ma.get("all_us") or {}
    if ma_all.get("pct_above_50d") is not None and ma_all.get("pct_above_200d") is not None:
        parts.append(
            f">50MA={ma_all['pct_above_50d']}% ({ma_all.get('tone', '')}) | "
            f">200MA={ma_all['pct_above_200d']}% | 50/200={ma_all.get('ratio_50_200')}"
        )
    mb = ext.get("market_breadth") or {}
    mb_all = mb.get("all_us") or {}
    if mb_all.get("pct_5y") is not None:
        chg = mb_all.get("chg_5d")
        chg_str = f" ({chg:+.1f}pt/5d)" if chg is not None else ""
        parts.append(
            f"Composite 5Y={mb_all['pct_5y']}th pct{chg_str} [{mb_all.get('tone', '')}]"
        )
    if not parts:
        return None
    as_of = ext.get("as_of") or "latest"
    return f"thetrading.tools ({as_of}): " + " | ".join(parts)
