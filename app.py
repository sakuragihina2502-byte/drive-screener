#!/usr/bin/env python3
"""
DRIVE Momentum Stock Screener — Cloud Run Web Application Backend (FastAPI)

Features:
- Instant Full US Market snapshot loading (`web/data/latest_full_us.json`)
- On-demand live Python screening via `drive_screener-v2.py` (Custom Tickers,
  Default 10, Nasdaq 100, S&P 500, or offline Demo mode)
- Async job polling with live progress streaming and single-job memory guard
- UTF-8-BOM CSV export for both Full US snapshot and live scan results
"""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
SNAPSHOT_PATH = WEB_DIR / "data" / "latest_full_us.json"
SCREENER_PATH = BASE_DIR / "drive_screener-v2.py"
REMOTE_SNAPSHOT_URL = os.getenv(
    "DRIVE_SNAPSHOT_URL",
    "https://raw.githubusercontent.com/sakuragihina2502-byte/drive-screener/main/web/data/latest_full_us.json",
)
_SNAPSHOT_CACHE_TTL_SECONDS = int(os.getenv("DRIVE_SNAPSHOT_TTL_SECONDS", "1800"))

app = FastAPI(
    title="DRIVE Momentum Stock Screener v2",
    description="5-Pillar DRIVE Momentum + Rank-of-Ranks RS Web App",
    version="2.3.0",
)

# Mount static assets (styles.css, app.js)
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# Lazy-loaded screener module (thread-safe)
_SCREENER_MOD: Any = None
_SCREENER_LOCK = threading.Lock()

# Snapshot cache (auto-syncs latest snapshot from GitHub Raw every TTL seconds)
_SNAPSHOT_CACHE: Optional[Dict[str, Any]] = None
_SNAPSHOT_CACHE_TS: float = 0.0
_SNAPSHOT_SOURCE: str = "unloaded"
_SNAPSHOT_LOCK = threading.Lock()

# Async job store (capped to last 5 jobs to keep RAM bounded on Starter Tier)
_JOBS: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_JOBS_LOCK = threading.Lock()
_ACTIVE_JOB_ID: Optional[str] = None

_TICKER_TOKEN_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def _load_screener_module() -> Any:
    """Lazily import `drive_screener-v2.py` safely under Python 3.12/3.13/3.14."""
    global _SCREENER_MOD
    if _SCREENER_MOD is not None:
        return _SCREENER_MOD
    with _SCREENER_LOCK:
        if _SCREENER_MOD is not None:
            return _SCREENER_MOD
        spec = importlib.util.spec_from_file_location("drive_screener_v2", str(SCREENER_PATH))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Unable to load {SCREENER_PATH}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _SCREENER_MOD = mod
        return _SCREENER_MOD


def _fetch_remote_snapshot(timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    if not REMOTE_SNAPSHOT_URL:
        return None
    req = urllib.request.Request(
        REMOTE_SNAPSHOT_URL,
        headers={
            "User-Agent": "DRIVE-Momentum-Screener-Web/2.3",
            "Accept": "application/json",
            "Cache-Control": "no-cache",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        if isinstance(data, dict) and "stocks" in data and "market" in data:
            return data
        return None
    except Exception:
        return None


def _load_snapshot(force_refresh: bool = False) -> Dict[str, Any]:
    global _SNAPSHOT_CACHE, _SNAPSHOT_CACHE_TS, _SNAPSHOT_SOURCE
    now = time.time()
    if not force_refresh and _SNAPSHOT_CACHE is not None and (now - _SNAPSHOT_CACHE_TS) < _SNAPSHOT_CACHE_TTL_SECONDS:
        return _SNAPSHOT_CACHE

    with _SNAPSHOT_LOCK:
        now = time.time()
        if not force_refresh and _SNAPSHOT_CACHE is not None and (now - _SNAPSHOT_CACHE_TS) < _SNAPSHOT_CACHE_TTL_SECONDS:
            return _SNAPSHOT_CACHE

        remote_data = _fetch_remote_snapshot()
        if remote_data is not None:
            _SNAPSHOT_CACHE = remote_data
            _SNAPSHOT_CACHE_TS = now
            _SNAPSHOT_SOURCE = "github_raw"
            return _SNAPSHOT_CACHE

        if _SNAPSHOT_CACHE is not None:
            return _SNAPSHOT_CACHE

        if not SNAPSHOT_PATH.exists():
            raise FileNotFoundError(f"Snapshot file missing: {SNAPSHOT_PATH}")
        _SNAPSHOT_CACHE = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        _SNAPSHOT_CACHE_TS = now
        _SNAPSHOT_SOURCE = "local_bundle"
        return _SNAPSHOT_CACHE


def _safe_num(val: Any, digits: int = 2) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    f = _safe_num(val, 4)
    return int(round(f)) if f is not None else None


class ScreenRequest(BaseModel):
    mode: str = Field(default="custom", description="custom | default10 | nasdaq100 | sp500 | demo")
    tickers: str = Field(default="", description="Comma or whitespace separated tickers for custom mode")
    benchmark: str = Field(default="SPY", description="Benchmark ticker (SPY or QQQ)")
    min_price: float = Field(default=5.0, ge=0.0, le=10000.0)
    min_dollar_vol: float = Field(default=5_000_000.0, ge=0.0, le=1e12)
    max_fundamentals: int = Field(default=60, ge=5, le=120)
    fundamentals_provider: str = Field(default="auto", description="auto | fmp | yfinance | yahooquery")


def _parse_custom_tickers(raw: str) -> List[str]:
    tokens = re.split(r"[\s,;]+", (raw or "").strip().upper())
    cleaned: List[str] = []
    seen = set()
    for tok in tokens:
        t = tok.strip().lstrip("$")
        if not t:
            continue
        if not _TICKER_TOKEN_RE.match(t):
            continue
        if t not in seen:
            seen.add(t)
            cleaned.append(t)
    return cleaned


def _serialize_market(market: Any, stats: Dict[str, Any]) -> Dict[str, Any]:
    qqq_obj = stats.get("qqq_timing") or stats.get("qqq_market")
    qqq_dict = None
    if qqq_obj is not None:
        qqq_dict = {
            "status_label": qqq_obj.status_label,
            "buy_window_open": bool(qqq_obj.buy_window_open),
            "close": _safe_num(qqq_obj.close, 2),
            "distribution_days_1m": int(qqq_obj.distribution_days_1m),
            "power_trend": bool(qqq_obj.power_trend),
        }

    risk_on = stats.get("risk_on_info") or stats.get("risk_on")
    risk_on_dict = None
    if isinstance(risk_on, dict):
        risk_on_dict = {
            "ratio": _safe_num(risk_on.get("ratio"), 3),
            "sma50": _safe_num(risk_on.get("sma50"), 3),
            "regime": risk_on.get("regime", "Neutral"),
        }

    breadth = stats.get("breadth") or stats.get("internal_breadth")
    breadth_dict = None
    if isinstance(breadth, dict):
        breadth_dict = {
            "pct_above_50ma": _safe_num(breadth.get("pct_above_50ma"), 1),
            "breadth_label": breadth.get("breadth_tone") or breadth.get("breadth_label", "Neutral"),
            "pct_above_200ma": _safe_num(breadth.get("pct_above_200ma"), 1),
            "pct_stage2_pass": _safe_num(breadth.get("pct_stage2_pass"), 1),
            "new_highs_52w": int(breadth.get("new_highs_52w", 0)),
            "new_lows_52w": int(breadth.get("new_lows_52w", 0)),
            "net_new_highs": int(breadth.get("net_new_highs", 0)),
            "hl_ratio_pct": _safe_num(breadth.get("high_low_pct") or breadth.get("hl_ratio_pct"), 1),
        }
        ext = breadth.get("external")
        if ext is None:
            try:
                from external_breadth import fetch_thetrading_tools_breadth
                ext = fetch_thetrading_tools_breadth()
            except Exception:
                ext = None
        if isinstance(ext, dict):
            breadth_dict["external"] = ext

    return {
        "benchmark": market.benchmark,
        "as_of_date": market.as_of_date,
        "status_label": market.status_label,
        "buy_window_open": bool(market.buy_window_open),
        "close": _safe_num(market.close, 2),
        "sma_20": _safe_num(market.sma_20, 2),
        "above_sma_20": bool(market.above_sma_20),
        "power_trend": bool(getattr(market, "power_trend", False)),
        "distribution_days_1m": int(market.distribution_days_1m),
        "expired_dist_days": int(getattr(market, "expired_dist_days", 0)),
        "ftd_detected": bool(market.ftd_detected),
        "ftd_date": market.ftd_date,
        "macd_bullish": bool(market.macd_bullish),
        "qqq": qqq_dict,
        "risk_on": risk_on_dict,
        "breadth": breadth_dict,
    }


def _serialize_stock_result(r: Any) -> Dict[str, Any]:
    return {
        "ticker": r.ticker,
        "peer_pool": getattr(r, "peer_pool", "INSTITUTIONAL_STOCK"),
        "drive_score": _safe_num(r.drive_score, 1) or 0.0,
        "sector": r.sector or "Unknown",
        "sector_rank": _safe_int(getattr(r, "sector_rank", None)),
        "is_sector_leader": bool(getattr(r, "is_sector_leader", False)),
        "gics_industry_group": getattr(r, "gics_industry_group", "Unknown") or "Unknown",
        "gics_code": getattr(r, "gics_code", "") or "",
        "industry": getattr(r, "industry", "Unknown") or "Unknown",
        "industry_group_rank": _safe_int(getattr(r, "industry_group_rank", None)),
        "industry_stock_rank": _safe_int(getattr(r, "industry_stock_rank", None)),
        "is_industry_leader": bool(getattr(r, "is_industry_leader", False)),
        "close": _safe_num(r.close, 2) or 0.0,
        "avg_dollar_vol_50": _safe_num(getattr(r, "avg_dollar_vol_50", 0.0), 0) or 0.0,
        "high_52w": _safe_num(r.high_52w, 2) or 0.0,
        "low_52w": _safe_num(getattr(r, "low_52w", 0.0), 2) or 0.0,
        "dist_from_52w_high_pct": _safe_num(r.dist_from_52w_high_pct, 1) or 0.0,
        "above_52w_low_pct": _safe_num(getattr(r, "above_52w_low_pct", 0.0), 1) or 0.0,
        "sma_50": _safe_num(r.sma_50, 2) or 0.0,
        "sma_150": _safe_num(getattr(r, "sma_150", 0.0), 2) or 0.0,
        "sma_200": _safe_num(r.sma_200, 2) or 0.0,
        "sma200_rising_days": _safe_int(getattr(r, "sma200_rising_days", 0)) or 0,
        "sma200_slope_tier": getattr(r, "sma200_slope_tier", "Weak (<1M)") or "Weak (<1M)",
        "sma200_slope_1m_pct": _safe_num(getattr(r, "sma200_slope_1m_pct", None), 2),
        "sma200_slope_3m_pct": _safe_num(getattr(r, "sma200_slope_3m_pct", None), 2),
        "uptrend_template_pass": bool(r.uptrend_template_pass),
        "rs_rating": int(r.rs_rating),
        "rs_6m": _safe_int(getattr(r, "rs_6m", None)),
        "rs_3m": _safe_int(getattr(r, "rs_3m", None)),
        "rs_1w_ago": _safe_int(getattr(r, "rs_1w_ago", None)),
        "rs_2w_ago": _safe_int(getattr(r, "rs_2w_ago", None)),
        "rs_1m_ago": _safe_int(getattr(r, "rs_1m_ago", None)),
        "rs_3m_ago": _safe_int(getattr(r, "rs_3m_ago", None)),
        "rs_delta_1w": _safe_int(getattr(r, "rs_delta_1w", None)),
        "rs_delta_1m": _safe_int(getattr(r, "rs_delta_1m", None)),
        "rs_trend": getattr(r, "rs_trend", "Neutral") or "Neutral",
        "rs_trajectory": getattr(r, "rs_trajectory", "") or "",
        "rs_line_new_high": bool(r.rs_line_new_high),
        "rs_new_high_before_price": bool(getattr(r, "rs_new_high_before_price", False)),
        "fip_id": _safe_num(getattr(r, "fip_id", None), 3),
        "fip_label": getattr(r, "fip_label", "N/A") or "N/A",
        "return_12m_pct": _safe_num(r.return_12m_pct, 1) or 0.0,
        "prior_gain_pct": _safe_num(r.prior_gain_pct, 1) or 0.0,
        "mvp_status": r.mvp_status or "None",
        "up_down_vol_ratio_50": _safe_num(getattr(r, "up_down_vol_ratio_50", 1.0), 2) or 1.0,
        "inst_accumulation_days_20d": int(r.inst_accumulation_days_20d),
        "breakout_volume_surge": bool(r.breakout_volume_surge),
        "atr_pct": _safe_num(getattr(r, "atr_pct", 0.0), 2) or 0.0,
        "range_10d_pct": _safe_num(getattr(r, "range_10d_pct", 0.0), 1) or 0.0,
        "vdu_ratio": _safe_num(getattr(r, "vdu_ratio", 1.0), 2) or 1.0,
        "vcp_tight": bool(getattr(r, "vcp_tight", False)),
        "pocket_pivot": bool(getattr(r, "pocket_pivot", False)),
        "ext_from_50ma_atr": _safe_num(getattr(r, "ext_from_50ma_atr", 0.0), 2) or 0.0,
        "ext_from_21ema_atr": _safe_num(getattr(r, "ext_from_21ema_atr", 0.0), 2) or 0.0,
        "is_extended": bool(getattr(r, "is_extended", False)),
        "latest_eps_yoy_pct": _safe_num(r.latest_eps_yoy_pct, 1),
        "latest_sales_yoy_pct": _safe_num(r.latest_sales_yoy_pct, 1),
        "eps_yoy_history": [_safe_num(v, 1) for v in (r.eps_yoy_history or []) if _safe_num(v, 1) is not None],
        "sales_yoy_history": [_safe_num(v, 1) for v in (r.sales_yoy_history or []) if _safe_num(v, 1) is not None],
        "margin_history": [_safe_num(v, 1) for v in (r.margin_history or []) if _safe_num(v, 1) is not None],
        "code_33": bool(r.code_33),
        "eps_turnaround": bool(getattr(r, "eps_turnaround", False)),
        "recent_eps_beats": int(r.recent_eps_beats),
        "latest_eps_surprise_pct": _safe_num(getattr(r, "latest_eps_surprise_pct", None), 1),
        "days_to_earnings": _safe_int(getattr(r, "days_to_earnings", None)),
        "earnings_soon": bool(getattr(r, "earnings_soon", False)),
        "fundamentals_provider": r.fundamentals_provider or "yfinance",
    }


def _build_industries_from_stocks(stocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in stocks:
        ind = s.get("industry") or "Unknown"
        if ind != "Unknown":
            groups[ind].append(s)
    ranked: List[Dict[str, Any]] = []
    for ind, items in groups.items():
        items_sorted = sorted(items, key=lambda x: (x.get("rs_rating") or 0, x.get("drive_score") or 0), reverse=True)
        avg_rs = round(sum((x.get("rs_rating") or 0) for x in items) / len(items), 1)
        avg_score = round(sum((x.get("drive_score") or 0) for x in items) / len(items), 1)
        ranked.append(
            {
                "rank": items_sorted[0].get("industry_group_rank") or 999,
                "industry": ind,
                "gics_code": items_sorted[0].get("gics_code") or "",
                "gics_industry_group": items_sorted[0].get("gics_industry_group") or "Unknown",
                "sector": items_sorted[0].get("sector") or "Unknown",
                "count": len(items),
                "avg_rs": avg_rs,
                "avg_score": avg_score,
                "leader": items_sorted[0]["ticker"],
                "top_tickers": [x["ticker"] for x in items_sorted[:5]],
            }
        )
    ranked.sort(key=lambda x: (x["rank"], -x["avg_rs"], -x["count"]))
    return ranked


def _extract_rs_history_dict(
    rs_panels_by_pool: Dict[str, Dict[str, Any]],
    keep_tickers: set,
    history_days: int = 60,
) -> Dict[str, Any]:
    dates_set = set()
    by_ticker: Dict[str, Dict[str, List[Optional[int]]]] = defaultdict(dict)

    for _pool, panels in (rs_panels_by_pool or {}).items():
        p12 = panels.get("12M")
        p6 = panels.get("6M")
        p3 = panels.get("3M")
        if p12 is None or p12.empty:
            continue
        tail_idx = p12.index[-history_days:]
        valid_cols = [c for c in p12.columns if c in keep_tickers]
        if not valid_cols:
            continue
        sub12 = p12.loc[tail_idx, valid_cols]
        sub6 = p6.loc[tail_idx, valid_cols] if (p6 is not None and not p6.empty) else None
        sub3 = p3.loc[tail_idx, valid_cols] if (p3 is not None and not p3.empty) else None
        for dt in tail_idx:
            dt_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
            dates_set.add(dt_str)
            for col in valid_cols:
                v12 = _safe_int(sub12.at[dt, col])
                v6 = _safe_int(sub6.at[dt, col]) if (sub6 is not None and col in sub6.columns) else None
                v3 = _safe_int(sub3.at[dt, col]) if (sub3 is not None and col in sub3.columns) else None
                if v12 is not None or v6 is not None or v3 is not None:
                    by_ticker[col][dt_str] = [v12, v6, v3]

    dates_sorted = sorted(dates_set)
    series = {t: [dt_map.get(d) for d in dates_sorted] for t, dt_map in by_ticker.items()}
    return {"dates": dates_sorted, "series": series}


def _execute_screen_job(job_id: str, req: ScreenRequest) -> None:
    global _ACTIVE_JOB_ID
    t0 = time.time()

    def set_progress(msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["message"] = msg
                _JOBS[job_id]["logs"].append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {msg}")

    try:
        set_progress("正在載入 DRIVE Screener v2 引擎...")
        mod = _load_screener_module()

        mode = req.mode.strip().lower()
        bench = (req.benchmark or "SPY").strip().upper()
        if not _TICKER_TOKEN_RE.match(bench):
            bench = "SPY"

        if mode == "demo":
            set_progress("正在生成離線示範市場與個股資料...")
            bench_df, stock_data, funds = mod.generate_demo_data()
            market, results = mod.run_drive_screener(stock_data, bench_df, funds, benchmark_name=bench)
            close_panel = mod.build_close_panel(stock_data, list(stock_data.keys()))
            rs_panels = mod.compute_rank_of_ranks_panels(close_panel)
            stocks = [_serialize_stock_result(r) for r in results]
            industries = _build_industries_from_stocks(stocks)
            step_downs = [
                {
                    "ticker": s["ticker"],
                    "close": s["close"],
                    "avg_dollar_vol_50": s["avg_dollar_vol_50"],
                    "return_12m_pct": s["return_12m_pct"],
                    "rs_rating": s["rs_rating"],
                    "rs_6m": s["rs_6m"],
                    "rs_3m": s["rs_3m"],
                    "rs_delta_1m": s["rs_delta_1m"] or 0,
                    "rs_trajectory": s["rs_trajectory"],
                    "uptrend_template_pass": s["uptrend_template_pass"],
                }
                for s in stocks
                if s["rs_trend"] == "Step-Down Warning"
            ]
            rs_history = _extract_rs_history_dict({"INSTITUTIONAL_STOCK": rs_panels}, {s["ticker"] for s in stocks})
            payload = {
                "meta": {
                    "mode": "demo",
                    "label": "Offline Demo Simulation",
                    "as_of_date": market.as_of_date,
                    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "elapsed_seconds": round(time.time() - t0, 1),
                    "is_full_us": False,
                },
                "market": _serialize_market(market, {}),
                "funnel": {
                    "universe_label": "Demo Synthetic Universe (8 Stocks)",
                    "inst_stocks": len(stocks),
                    "stage2_pass": sum(1 for s in stocks if s["uptrend_template_pass"]),
                    "dr_80_plus": sum(1 for s in stocks if s["uptrend_template_pass"] and s["rs_rating"] >= 80),
                    "vcp_tight": sum(1 for s in stocks if s["vcp_tight"]),
                    "pocket_pivots": sum(1 for s in stocks if s["pocket_pivot"]),
                    "blue_dots": sum(1 for s in stocks if s["rs_new_high_before_price"]),
                    "step_downs": len(step_downs),
                    "etfs_eligible": 0,
                    "etfs_dr_80": 0,
                    "excluded_total": 0,
                    "excluded_spacs": 0,
                    "excluded_illiquid": 0,
                    "enriched_finalists": len(stocks),
                    "elapsed_seconds": round(time.time() - t0, 1),
                },
                "industries": industries,
                "stocks": stocks,
                "etfs": [],
                "correlated_etfs": [],
                "step_downs": step_downs,
                "rs_history": rs_history,
            }
        else:
            custom_tickers: Optional[List[str]] = None
            universe_name = mode
            label_prefix = ""
            if mode == "custom":
                custom_tickers = _parse_custom_tickers(req.tickers)
                if not custom_tickers:
                    raise ValueError("請至少輸入 1 個有效的美股代號（例如 NVDA, SHOP, KNSA）。")
                if len(custom_tickers) > 300:
                    raise ValueError("單次線上即時自訂掃描上限為 300 檔，請精簡清單或切換回全美股快照。")
                label_prefix = f"Live Custom Scan ({len(custom_tickers)} tickers)"
                universe_name = "default10"
            elif mode in {"default10", "nasdaq100", "sp500"}:
                label_map = {
                    "default10": "Live Preset: Classic 10 Leaders",
                    "nasdaq100": "Live Preset: Nasdaq 100",
                    "sp500": "Live Preset: S&P 500",
                }
                label_prefix = label_map[mode]
            else:
                raise ValueError(f"不支援的掃描模式：{mode}")

            set_progress(f"正在解析股票池 ({label_prefix})...")
            tickers, asset_classes, spac_count, universe_label = mod.resolve_universe(
                universe=universe_name,
                custom_tickers=custom_tickers,
                include_etfs=True,
            )

            # For small custom watchlists, relax liquidity filter automatically unless user explicitly wants strict filtering
            effective_min_price = req.min_price if custom_tickers is None else min(req.min_price, 1.0)
            effective_min_dvol = req.min_dollar_vol if custom_tickers is None else min(req.min_dollar_vol, 0.0)
            if custom_tickers is not None and (req.min_price != 5.0 or req.min_dollar_vol != 5_000_000.0):
                effective_min_price = req.min_price
                effective_min_dvol = req.min_dollar_vol

            set_progress(f"[Stage 1/2] 下載 {len(tickers)} 檔 18 個月日線並計算 Rank-of-Ranks RS...")
            market, results, stock_pool_rows, etf_pool_rows, rs_panels_by_pool, stats = mod.run_two_stage_live_screener(
                tickers=tickers,
                asset_classes=asset_classes,
                benchmark=bench,
                period="18mo",
                batch_size=100,
                max_fundamentals=min(req.max_fundamentals, len(tickers)),
                provider=req.fundamentals_provider,
                workers=4,
                min_price=effective_min_price,
                min_dollar_vol=effective_min_dvol,
                spac_excluded_count=spac_count,
                bypass_pool_filter=(custom_tickers is not None and effective_min_dvol == 0.0),
            )

            set_progress("[Stage 2/2] 整理 MSCI GICS® 行業分類與 60 日 RS 滾動軌跡...")
            stocks = [_serialize_stock_result(r) for r in results]
            industries = _build_industries_from_stocks(stocks)

            etfs = [
                {
                    "ticker": e["ticker"],
                    "uptrend_template_pass": bool(e.get("uptrend_template_pass")),
                    "rs_rating": int(e.get("rs_rating", 0)),
                    "rs_6m": _safe_int(e.get("rs_6m")),
                    "rs_3m": _safe_int(e.get("rs_3m")),
                    "rs_trend": e.get("rs_trend") or "Neutral",
                    "rs_trajectory": e.get("rs_trajectory") or "",
                    "rs_delta_1m": _safe_int(e.get("rs_delta_1m")),
                    "close": _safe_num(e.get("close"), 2) or 0.0,
                    "avg_dollar_vol_50": _safe_num(e.get("avg_dollar_vol_50"), 0) or 0.0,
                    "return_12m_pct": _safe_num(e.get("return_12m_pct"), 1) or 0.0,
                    "ext_from_50ma_atr": _safe_num(e.get("ext_from_50ma_atr"), 2) or 0.0,
                    "vcp_tight": bool(e.get("vcp_tight", False)),
                    "is_extended": bool(e.get("is_extended", False)),
                    "tech_score": _safe_num(e.get("tech_score"), 1) or 0.0,
                }
                for e in sorted(
                    etf_pool_rows,
                    key=lambda x: (1 if x.get("uptrend_template_pass") else 0, x.get("rs_rating", 0), x.get("avg_dollar_vol_50", 0)),
                    reverse=True,
                )[:60]
            ]

            step_downs = [
                {
                    "ticker": r["ticker"],
                    "close": _safe_num(r.get("close"), 2) or 0.0,
                    "avg_dollar_vol_50": _safe_num(r.get("avg_dollar_vol_50"), 0) or 0.0,
                    "return_12m_pct": _safe_num(r.get("return_12m_pct"), 1) or 0.0,
                    "rs_rating": int(r.get("rs_rating", 0)),
                    "rs_6m": _safe_int(r.get("rs_6m")),
                    "rs_3m": _safe_int(r.get("rs_3m")),
                    "rs_delta_1m": _safe_int(r.get("rs_delta_1m")) or 0,
                    "rs_trajectory": r.get("rs_trajectory") or "",
                    "uptrend_template_pass": bool(r.get("uptrend_template_pass")),
                }
                for r in stock_pool_rows
                if r.get("rs_trend") == "Step-Down Warning"
            ]
            step_downs.sort(key=lambda x: (x["rs_delta_1m"], -x["avg_dollar_vol_50"]))
            step_downs = step_downs[:40]

            keep_tickers = (
                {s["ticker"] for s in stocks}
                | {e["ticker"] for e in etfs}
                | {d["ticker"] for d in step_downs}
            )
            rs_history = _extract_rs_history_dict(rs_panels_by_pool, keep_tickers)

            payload = {
                "meta": {
                    "mode": mode,
                    "label": label_prefix,
                    "as_of_date": market.as_of_date,
                    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "elapsed_seconds": round(time.time() - t0, 1),
                    "is_full_us": False,
                },
                "market": _serialize_market(market, stats),
                "funnel": {
                    "universe_label": universe_label,
                    "inst_stocks": len(stock_pool_rows),
                    "stage2_pass": int(stats.get("uptrend_pass_count", 0)),
                    "dr_80_plus": int(stats.get("uptrend_and_rs80_count", stats.get("uptrend_rs80_count", 0))),
                    "vcp_tight": int(stats.get("vcp_tight_count", stats.get("vcp_count", 0))),
                    "pocket_pivots": int(stats.get("pocket_pivot_count", 0)),
                    "blue_dots": int(stats.get("blue_dot_count", stats.get("bluedot_count", 0))),
                    "step_downs": int(stats.get("stepdown_warning_count", len(step_downs))),
                    "etfs_eligible": len(etf_pool_rows),
                    "etfs_dr_80": int(stats.get("etf_uptrend_and_rs80_count", stats.get("etf_uptrend_rs80_count", 0))),
                    "excluded_total": int(stats.get("excluded_total_count", 0)),
                    "excluded_spacs": int(stats.get("excluded_spac_count", 0)),
                    "excluded_illiquid": int(stats.get("excluded_liquidity_count", stats.get("excluded_illiquid_count", 0))),
                    "enriched_finalists": len(stocks),
                    "elapsed_seconds": round(time.time() - t0, 1),
                },
                "industries": industries,
                "stocks": stocks,
                "etfs": etfs,
                "correlated_etfs": [],
                "step_downs": step_downs,
                "rs_history": rs_history,
            }

        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "completed"
            _JOBS[job_id]["message"] = f"掃描完成（耗時 {payload['meta']['elapsed_seconds']}s，共 {len(payload['stocks'])} 檔結果）"
            _JOBS[job_id]["result"] = payload
            _JOBS[job_id]["finished_at"] = time.time()
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id]["status"] = "error"
            _JOBS[job_id]["error"] = str(exc)
            _JOBS[job_id]["message"] = f"掃描失敗：{exc}"
            _JOBS[job_id]["finished_at"] = time.time()
    finally:
        with _JOBS_LOCK:
            if _ACTIVE_JOB_ID == job_id:
                _ACTIVE_JOB_ID = None


@app.get("/")
def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found.")
    return FileResponse(
        str(index_path),
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    age_sec = int(time.time() - _SNAPSHOT_CACHE_TS) if _SNAPSHOT_CACHE_TS > 0 else None
    return {
        "status": "ok",
        "snapshot_ready": SNAPSHOT_PATH.exists(),
        "snapshot_source": _SNAPSHOT_SOURCE,
        "snapshot_age_sec": age_sec,
        "fmp_configured": bool(os.environ.get("FMP_API_KEY")),
        "active_job_id": _ACTIVE_JOB_ID,
    }


@app.get("/api/snapshot")
def get_snapshot(refresh: bool = False) -> JSONResponse:
    try:
        data = _load_snapshot(force_refresh=refresh)
        return JSONResponse(content=data)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/breadth")
def get_external_breadth(refresh: bool = False) -> JSONResponse:
    try:
        from external_breadth import fetch_thetrading_tools_breadth
        data = fetch_thetrading_tools_breadth(force_refresh=refresh)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to fetch external breadth: {exc}") from exc
    if not data:
        raise HTTPException(status_code=502, detail="External breadth source unavailable.")
    return JSONResponse(content=data)


@app.post("/api/screen")
def start_screen_job(req: ScreenRequest) -> Dict[str, Any]:
    global _ACTIVE_JOB_ID
    with _JOBS_LOCK:
        if _ACTIVE_JOB_ID is not None:
            active = _JOBS.get(_ACTIVE_JOB_ID)
            if active and active.get("status") == "running":
                raise HTTPException(
                    status_code=409,
                    detail="目前已有另一個即時掃描任務執行中，請稍候完成後再試。",
                )
        job_id = uuid.uuid4().hex[:12]
        _ACTIVE_JOB_ID = job_id
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "message": "任務已排入佇列...",
            "logs": [],
            "started_at": time.time(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        # Prune old jobs (keep last 5)
        while len(_JOBS) > 5:
            old_id, _ = _JOBS.popitem(last=False)
            if old_id == _ACTIVE_JOB_ID:
                break

    t = threading.Thread(target=_execute_screen_job, args=(job_id, req), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> JSONResponse:
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="找不到指定的掃描任務。")
        elapsed = round((job["finished_at"] or time.time()) - job["started_at"], 1)
        resp = {
            "job_id": job["job_id"],
            "status": job["status"],
            "message": job["message"],
            "logs": job["logs"][-12:],
            "elapsed_seconds": elapsed,
            "error": job["error"],
            "result": job["result"] if job["status"] == "completed" else None,
        }
    return JSONResponse(content=resp)


@app.get("/api/export/csv")
def export_csv_endpoint(job_id: Optional[str] = Query(default=None)) -> StreamingResponse:
    if job_id:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
            if not job or job.get("status") != "completed" or not job.get("result"):
                raise HTTPException(status_code=404, detail="指定的掃描結果尚未就緒或已過期。")
            data = job["result"]
            filename = f"drive_live_{job_id}.csv"
    else:
        data = _load_snapshot()
        as_of = data.get("meta", {}).get("as_of_date") or "latest"
        filename = f"drive_full_us_{as_of}.csv"

    stocks = data.get("stocks", [])
    buf = io.StringIO()
    cols = [
        "ticker", "drive_score", "sector", "gics_industry_group", "industry", "gics_code",
        "industry_group_rank", "is_industry_leader",
        "close", "avg_dollar_vol_50", "uptrend_template_pass", "rs_rating", "rs_6m", "rs_3m",
        "rs_delta_1m", "rs_trend", "rs_trajectory", "rs_new_high_before_price", "fip_label",
        "mvp_status", "vcp_tight", "pocket_pivot", "up_down_vol_ratio_50", "ext_from_50ma_atr",
        "is_extended", "latest_eps_yoy_pct", "latest_sales_yoy_pct", "code_33", "eps_turnaround",
        "fundamentals_provider",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for row in stocks:
        writer.writerow(row)

    csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
