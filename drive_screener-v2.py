#!/usr/bin/env python3
"""
DRIVE Momentum Stock Screening Framework (v2 - Full US Market + Multi-Quarter Fundamentals)
===========================================================================================
Automated stock screener implementing the 5-pillar DRIVE methodology:
  D - Direction (Market Timing Gatekeeper + Stock Uptrend Template)
  R - Relative Strength (Full-Market RS Rating >= 80, RS Line New Highs)
  I - Industry Group (Sector Strength & True Leader Ranking)
  V - Volume (Institutional Accumulation & MVP / Ants Indicator)
  E - Earnings (Multi-Quarter EPS/Sales Growth, Code 33, Earnings Surprises)

Built-in Default Stock Universe (`--universe us_all`):
  Automatically fetches the entire US stock market (NASDAQ + NYSE + NYSE American/AMEX
  common stocks & ADRs via the official NASDAQ Trader Symbol Directory, with SEC EDGAR
  fallback), runs a fast 2-stage screening funnel:
    Stage 1: Batch OHLCV download & full-market D/R/V technical + true market-wide RS Rating.
    Stage 2: Concurrent multi-quarter fundamental & sector enrichment (I & E) on top
             D + R finalists.

Usage:
  1. Full US Market Live Mode (default built-in universe, no API key required):
       python drive_screener-v2.py --live

  2. Demo mode (offline test with realistic sample data):
       python drive_screener-v2.py --demo

  3. Custom tickers override:
       python drive_screener-v2.py --live --tickers NVDA,AVGO,TSLA,HIMS,AMR

  4. Alternative built-in universes (us_all, sp500, nasdaq100, default10):
       python drive_screener-v2.py --live --universe sp500
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests



# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class MarketTimingResult:
    benchmark: str
    as_of_date: str
    close: float
    sma_20: float
    above_sma_20: bool
    ftd_detected: bool
    ftd_date: Optional[str]
    macd_bullish: bool
    distribution_days_1m: int
    buy_window_open: bool
    sell_signal_on: bool
    status_label: str


@dataclass
class StockFundamentals:
    ticker: str
    sector: str = "Unknown"
    eps_yoy_quarters: List[float] = field(default_factory=list)       # oldest -> newest (%)
    sales_yoy_quarters: List[float] = field(default_factory=list)     # oldest -> newest (%)
    margin_quarters: List[float] = field(default_factory=list)        # oldest -> newest (%)
    quarter_labels: List[str] = field(default_factory=list)           # e.g. ["2025-12-31", ...]
    annual_eps_growth_2_3y: Optional[float] = None                    # (%)
    forward_eps_growth_1_2y: Optional[float] = None                   # (%)
    recent_eps_beats: int = 0
    provider_used: str = "None"


@dataclass
class StockScreenResult:
    ticker: str
    sector: str
    close: float
    high_52w: float
    dist_from_52w_high_pct: float
    sma_50: float
    sma_200: float
    uptrend_template_pass: bool
    uptrend_checks: Dict[str, bool]
    return_12m_pct: float
    rs_rating: int
    rs_pass: bool
    rs_line_new_high: bool
    prior_gain_pct: float
    mvp_status: str
    mvp_details: Dict[str, bool]
    up_vol_gt_down_vol: bool
    inst_accumulation_days_20d: int
    breakout_volume_surge: bool
    latest_eps_yoy_pct: Optional[float]
    latest_sales_yoy_pct: Optional[float]
    eps_yoy_history: List[float]
    sales_yoy_history: List[float]
    margin_history: List[float]
    eps_50_plus: bool
    code_33: bool
    recent_eps_beats: int
    fundamentals_provider: str
    drive_score: float
    sector_rank: int = 0
    is_sector_leader: bool = False
    peer_pool: str = "INSTITUTIONAL_STOCK"
    avg_dollar_vol_50: float = 0.0
    rs_6m: Optional[int] = None
    rs_3m: Optional[int] = None
    rs_1w_ago: Optional[int] = None
    rs_2w_ago: Optional[int] = None
    rs_1m_ago: Optional[int] = None
    rs_3m_ago: Optional[int] = None
    rs_delta_1w: Optional[int] = None
    rs_delta_1m: Optional[int] = None
    rs_trend: str = "Neutral"
    rs_trajectory: str = ""


# ---------------------------------------------------------------------------
# D: Market Timing Gatekeeper (Follow Through Day, Distribution Days, MACD)
# ---------------------------------------------------------------------------

def evaluate_market_timing(
    index_df: pd.DataFrame,
    benchmark: str = "SPY",
) -> MarketTimingResult:
    """
    Evaluate broader market direction using:
      - Follow Through Day (FTD): gain >= 1.5% on higher volume than prior day.
      - MACD (12, 26, 9): bullish crossover / MACD > Signal.
      - Distribution Days: drop >= 0.2% on higher volume than prior day
        within the last ~21 trading days (1 month).
      - Sell Signal: >= 4 Distribution Days in 1 month OR close < 20-day SMA.
    """
    df = index_df.copy().sort_index()
    close = df["Close"]
    vol = df["Volume"]

    df["pct_chg"] = close.pct_change() * 100.0
    df["vol_up"] = vol > vol.shift(1)
    df["sma_20"] = close.rolling(20).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(macd.iloc[-1] > signal.iloc[-1])

    recent = df.tail(21)
    dist_mask = (recent["pct_chg"] <= -0.2) & recent["vol_up"]
    dist_days = int(dist_mask.sum())

    ftd_mask = (recent["pct_chg"] >= 1.5) & recent["vol_up"]
    ftd_detected = bool(ftd_mask.any())
    ftd_date = (
        str(recent.index[ftd_mask][-1].date())
        if ftd_detected and hasattr(recent.index[ftd_mask][-1], "date")
        else (str(recent.index[ftd_mask][-1]) if ftd_detected else None)
    )

    latest_close = float(close.iloc[-1])
    latest_sma20 = float(df["sma_20"].iloc[-1])
    above_sma20 = latest_close >= latest_sma20

    sell_signal_on = (dist_days >= 4) or (not above_sma20)
    buy_window_open = (not sell_signal_on) and (ftd_detected or macd_bullish)

    if buy_window_open:
        status_label = "BUY WINDOW OPEN"
    elif sell_signal_on:
        status_label = "BUY WINDOW CLOSED (SELL SIGNAL ON)"
    else:
        status_label = "NEUTRAL / WAIT FOR FTD"

    as_of = (
        str(df.index[-1].date())
        if hasattr(df.index[-1], "date")
        else str(df.index[-1])
    )

    return MarketTimingResult(
        benchmark=benchmark,
        as_of_date=as_of,
        close=round(latest_close, 2),
        sma_20=round(latest_sma20, 2),
        above_sma_20=above_sma20,
        ftd_detected=ftd_detected,
        ftd_date=ftd_date,
        macd_bullish=macd_bullish,
        distribution_days_1m=dist_days,
        buy_window_open=buy_window_open,
        sell_signal_on=sell_signal_on,
        status_label=status_label,
    )


# ---------------------------------------------------------------------------
# D, R, V: Individual Stock Technical & Volume Analysis
# ---------------------------------------------------------------------------

def compute_mvp_indicator(df: pd.DataFrame) -> Tuple[str, Dict[str, bool]]:
    """
    MVP (Ants) Indicator over the last 15 trading days:
      M (Momentum): >= 10 up days in 15 trading days
      V (Volume):   15-day avg volume >= 20% higher than previous 15-day avg volume
      P (Price):    15-day price gain >= 20%
    """
    if len(df) < 31:
        return "Insufficient Data", {"M": False, "V": False, "P": False}

    recent_15 = df.tail(15)
    prev_15 = df.iloc[-30:-15]

    daily_ret = df["Close"].pct_change().tail(15)
    up_days = int((daily_ret > 0).sum())

    m_ok = up_days >= 10
    v_ok = float(recent_15["Volume"].mean()) >= 1.20 * float(prev_15["Volume"].mean())
    p_start = float(df["Close"].iloc[-16])
    p_end = float(df["Close"].iloc[-1])
    p_ok = ((p_end - p_start) / p_start) >= 0.20 if p_start > 0 else False

    count = int(m_ok) + int(v_ok) + int(p_ok)
    if count == 3:
        status = "Green (Full MVP / Ants)"
    elif m_ok and v_ok:
        status = "Yellow (Momentum + Volume)"
    elif m_ok and p_ok:
        status = "Blue (Momentum + Price)"
    elif count == 1:
        status = "Gray (1 Condition)"
    else:
        status = "None"

    return status, {"M": m_ok, "V": v_ok, "P": p_ok}


def check_code_33(fund: StockFundamentals) -> bool:
    """
    Mark Minervini's Code 33:
      3 consecutive quarters of accelerating YoY EPS growth,
      YoY sales growth, and profit margins.
    """
    if (
        len(fund.eps_yoy_quarters) < 3
        or len(fund.sales_yoy_quarters) < 3
        or len(fund.margin_quarters) < 3
    ):
        return False

    e = fund.eps_yoy_quarters[-3:]
    s = fund.sales_yoy_quarters[-3:]
    m = fund.margin_quarters[-3:]

    eps_acc = e[0] < e[1] < e[2]
    sales_acc = s[0] < s[1] < s[2]
    margin_acc = m[0] < m[1] < m[2]
    return bool(eps_acc and sales_acc and margin_acc)


def analyze_stock_technicals(
    ticker: str,
    stock_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
) -> Dict:
    """Compute D (Uptrend Template), R (RS Line, 12m return), and V (Volume/MVP)."""
    required_cols = {"Close", "High", "Volume"}
    if not required_cols.issubset(stock_df.columns):
        raise ValueError(f"{ticker}: missing required OHLCV columns")

    df = stock_df[["Close", "High", "Volume"]].dropna().sort_index()
    if len(df) < 221:
        raise ValueError(f"{ticker}: need at least 221 trading days, got {len(df)}")

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    vol = df["Volume"].astype(float)

    sma_50 = close.rolling(50).mean()
    sma_200 = close.rolling(200).mean()
    vol_50 = vol.rolling(50).mean()

    latest_close = float(close.iloc[-1])
    latest_sma50 = float(sma_50.iloc[-1])
    latest_sma200 = float(sma_200.iloc[-1])
    prev_sma50 = float(sma_50.iloc[-21])
    prev_sma200 = float(sma_200.iloc[-21])

    if (
        latest_close <= 0
        or pd.isna(latest_sma50)
        or pd.isna(latest_sma200)
        or pd.isna(prev_sma50)
        or pd.isna(prev_sma200)
    ):
        raise ValueError(f"{ticker}: invalid price or moving average values")

    window_52w = min(252, len(df))
    high_52w = float(high.tail(window_52w).max())
    if high_52w <= 0 or pd.isna(high_52w):
        raise ValueError(f"{ticker}: invalid 52-week high")
    dist_52w_pct = ((high_52w - latest_close) / high_52w) * 100.0

    c1_above_50 = latest_close > latest_sma50
    c2_50_above_200 = latest_sma50 > latest_sma200
    c3_mas_rising = (latest_sma50 > prev_sma50) and (latest_sma200 > prev_sma200)

    last_50 = df.tail(50).copy()
    last_50["ret"] = last_50["Close"].pct_change()
    up_vol = last_50.loc[last_50["ret"] > 0, "Volume"].mean()
    down_vol = last_50.loc[last_50["ret"] < 0, "Volume"].mean()
    c4_up_vol_gt_down = bool(
        pd.notna(up_vol) and (pd.isna(down_vol) or up_vol > down_vol)
    )
    c5_near_52w_high = dist_52w_pct <= 25.0

    uptrend_checks = {
        "price_above_50ma": c1_above_50,
        "ma50_above_ma200": c2_50_above_200,
        "mas_trending_up": c3_mas_rising,
        "up_vol_gt_down_vol": c4_up_vol_gt_down,
        "within_25pct_of_52w_high": c5_near_52w_high,
    }
    uptrend_pass = all(uptrend_checks.values())

    lookback_12m = min(252, len(df) - 1)
    base_12m_price = float(close.iloc[-lookback_12m - 1])
    if base_12m_price <= 0 or pd.isna(base_12m_price):
        raise ValueError(f"{ticker}: invalid 12M base price")
    ret_12m_pct = ((latest_close - base_12m_price) / base_12m_price) * 100.0

    if len(df) >= 120:
        pre_consol_low = float(close.iloc[-120:-30].min())
        pre_consol_high = float(close.iloc[-60:-15].max())
        prior_gain_pct = (
            ((pre_consol_high - pre_consol_low) / pre_consol_low) * 100.0
            if pre_consol_low > 0
            else 0.0
        )
    else:
        prior_gain_pct = ret_12m_pct

    aligned = pd.concat(
        [close.rename("stock"), benchmark_df["Close"].astype(float).rename("bench")],
        axis=1,
        join="inner",
    ).dropna()
    aligned = aligned[aligned["bench"] > 0]
    if not aligned.empty:
        rs_line = aligned["stock"] / aligned["bench"]
        rs_window = min(252, len(rs_line))
        rs_line_new_high = bool(
            rs_line.iloc[-1] >= rs_line.tail(rs_window).max() * 0.995
        )
    else:
        rs_line_new_high = False

    mvp_status, mvp_details = compute_mvp_indicator(df)

    last_20 = df.tail(20).copy()
    last_20["ret"] = last_20["Close"].pct_change()
    inst_acc_days = int(
        ((last_20["ret"] > 0) & (last_20["Volume"] >= 1.5 * vol_50.tail(20))).sum()
    )

    prior_20_high = float(high.iloc[-21:-1].max())
    latest_vol = float(vol.iloc[-1])
    latest_vol50 = float(vol_50.iloc[-1]) if pd.notna(vol_50.iloc[-1]) else 0.0
    dollar_vol_50 = (close * vol).rolling(50).mean()
    latest_dollar_vol50 = (
        float(dollar_vol_50.iloc[-1]) if pd.notna(dollar_vol_50.iloc[-1]) else 0.0
    )
    breakout_vol_surge = bool(
        latest_vol50 > 0
        and latest_close > prior_20_high
        and latest_vol >= 1.5 * latest_vol50
    )

    return {
        "ticker": ticker,
        "close": round(latest_close, 2),
        "avg_vol_50": round(latest_vol50, 0),
        "avg_dollar_vol_50": round(latest_dollar_vol50, 0),
        "high_52w": round(high_52w, 2),
        "dist_from_52w_high_pct": round(dist_52w_pct, 2),
        "sma_50": round(latest_sma50, 2),
        "sma_200": round(latest_sma200, 2),
        "uptrend_template_pass": uptrend_pass,
        "uptrend_checks": uptrend_checks,
        "return_12m_pct": round(ret_12m_pct, 2),
        "rs_line_new_high": rs_line_new_high,
        "prior_gain_pct": round(prior_gain_pct, 2),
        "mvp_status": mvp_status,
        "mvp_details": mvp_details,
        "up_vol_gt_down_vol": c4_up_vol_gt_down,
        "inst_accumulation_days_20d": inst_acc_days,
        "breakout_volume_surge": breakout_vol_surge,
    }


# ---------------------------------------------------------------------------
# R: Rank-of-Ranks RS Rating Engine (4-Pillar Revision)
# ---------------------------------------------------------------------------
# Pillar 1: Independent peer pools (INSTITUTIONAL_STOCK vs ETF_ETN; EXCLUDED unrated)
# Pillar 2: Dense-Near / Sparse-Far multi-horizon sampling across 12M, 6M, and 3M:
#   - 12M: 1M(20%) + 2M(15%) + 3M(15%) [=50%] + 6M(20%) + 9M(15%) + 12M(15%) [=50%]
#   - 6M : 1W(15%) + 2W(15%) + 1M(20%) [=50%] + 2M(20%) + 3M(15%) + 6M(15%)  [=50%]
#   - 3M : 1W(20%) + 2W(20%) + 1M(25%) [=65%] + 2M(20%) + 3M(15%)            [=35%]
# Pillar 3: Two-stage Rank-of-Ranks (per-horizon 0-100 pct rank -> weighted sum -> 1-99 rank)
# Pillar 4: Vectorized daily rolling RS panels for dynamic trajectory & step-down alerts

RS_HORIZON_WEIGHTS: Dict[str, List[Tuple[int, float]]] = {
    "12m": [(21, 0.20), (42, 0.15), (63, 0.15), (126, 0.20), (189, 0.15), (252, 0.15)],
    "6m":  [(5, 0.15),  (10, 0.15), (21, 0.20), (42, 0.20),  (63, 0.15),  (126, 0.15)],
    "3m":  [(5, 0.20),  (10, 0.20), (21, 0.25), (42, 0.20),  (63, 0.15)],
}


def build_close_panel(
    stock_data: Dict[str, pd.DataFrame],
    tickers: List[str],
) -> pd.DataFrame:
    """Build a date-aligned 2D Close price panel (dates x tickers) for one peer pool."""
    series_map: Dict[str, pd.Series] = {}
    for t in tickers:
        df = stock_data.get(t)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        s = df["Close"].astype(float).dropna()
        if not s.empty:
            s = s[~s.index.duplicated(keep="last")].sort_index()
            series_map[t] = s
    if not series_map:
        return pd.DataFrame()
    panel = pd.DataFrame(series_map).sort_index()
    # Forward-fill tiny single-day exchange halts (limit=2) without inventing long histories
    return panel.ffill(limit=2)


def compute_rank_of_ranks_panels(
    close_panel: pd.DataFrame,
    min_weight_coverage: float = 0.80,
) -> Dict[str, pd.DataFrame]:
    """
    Compute vectorized daily rolling Rank-of-Ranks RS panels (1-99) for 12M, 6M, and 3M
    across a single homogeneous peer pool.
    """
    if close_panel.empty or close_panel.shape[1] == 0:
        return {h: pd.DataFrame() for h in RS_HORIZON_WEIGHTS}

    all_lookbacks = sorted({lb for spec in RS_HORIZON_WEIGHTS.values() for lb, _ in spec})
    pct_rank_by_lb: Dict[int, pd.DataFrame] = {}

    for lb in all_lookbacks:
        prev = close_panel.shift(lb)
        ret = (close_panel / prev.where(prev > 0)) - 1.0
        # Stage 1: Cross-sectional percentile rank (0-100) within peer pool at each lookback node
        pct_rank_by_lb[lb] = ret.rank(axis=1, pct=True, method="average") * 100.0

    panels: Dict[str, pd.DataFrame] = {}
    for horizon, spec in RS_HORIZON_WEIGHTS.items():
        weighted_sum = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
        valid_weight = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)

        for lb, weight in spec:
            rk = pct_rank_by_lb[lb]
            weighted_sum = weighted_sum + rk.fillna(0.0) * weight
            valid_weight = valid_weight + rk.notna().astype(float) * weight

        sufficient = valid_weight >= min_weight_coverage
        composite = weighted_sum.where(sufficient) / valid_weight.where(sufficient)

        # Stage 2: Second cross-sectional percentile rank of composite mapped to integer 1-99
        rs_panel = (composite.rank(axis=1, pct=True, method="average") * 98.0 + 1.0).round()
        panels[horizon] = rs_panel

    return panels


def extract_rs_snapshot_and_trajectory(
    ticker: str,
    rs_panels: Dict[str, pd.DataFrame],
) -> Dict[str, Any]:
    """
    Extract latest 12M / 6M / 3M Rank-of-Ranks RS Ratings plus rolling historical checkpoints
    (3M, 1M, 2W, 1W ago -> Now) and classify dynamic momentum trajectory / step-down warnings.
    """
    p12 = rs_panels.get("12m", pd.DataFrame())
    p6 = rs_panels.get("6m", pd.DataFrame())
    p3 = rs_panels.get("3m", pd.DataFrame())

    s12 = p12[ticker].dropna() if (not p12.empty and ticker in p12.columns) else pd.Series(dtype=float)
    s6 = p6[ticker].dropna() if (not p6.empty and ticker in p6.columns) else pd.Series(dtype=float)
    s3 = p3[ticker].dropna() if (not p3.empty and ticker in p3.columns) else pd.Series(dtype=float)

    rs_12m = int(round(float(s12.iloc[-1]))) if not s12.empty else 50
    rs_6m = int(round(float(s6.iloc[-1]))) if not s6.empty else None
    rs_3m = int(round(float(s3.iloc[-1]))) if not s3.empty else None

    def _lag(series: pd.Series, trading_days_ago: int) -> Optional[int]:
        if len(series) > trading_days_ago:
            val = series.iloc[-(trading_days_ago + 1)]
            if pd.notna(val):
                return int(round(float(val)))
        return None

    rs_1w_ago = _lag(s12, 5)
    rs_2w_ago = _lag(s12, 10)
    rs_1m_ago = _lag(s12, 21)
    rs_3m_ago = _lag(s12, 63)

    rs_delta_1w = (rs_12m - rs_1w_ago) if rs_1w_ago is not None else None
    rs_delta_2w = (rs_12m - rs_2w_ago) if rs_2w_ago is not None else None
    rs_delta_1m = (rs_12m - rs_1m_ago) if rs_1m_ago is not None else None

    # Detect dynamic trajectory & classic step-down leader roll-over warnings
    consecutive_stepdown = (
        rs_2w_ago is not None
        and rs_1w_ago is not None
        and rs_2w_ago > rs_1w_ago > rs_12m
        and (rs_2w_ago - rs_12m) >= 6
    )
    leader_rollover = (
        (rs_1m_ago is not None and rs_1m_ago >= 85 and (rs_12m - rs_1m_ago) <= -8)
        or (rs_2w_ago is not None and rs_2w_ago >= 85 and (rs_12m - rs_2w_ago) <= -6)
    )

    if consecutive_stepdown or leader_rollover:
        rs_trend = "Step-Down Warning"
    elif (rs_delta_1m is not None and rs_delta_1m <= -5) or (rs_delta_1w is not None and rs_delta_1w <= -5):
        rs_trend = "Weakening"
    elif rs_12m >= 80 and (rs_delta_1m is not None and rs_delta_1m >= 5) and (rs_delta_1w is None or rs_delta_1w >= 0):
        rs_trend = "Accelerating"
    elif rs_12m >= 80 and (rs_delta_1w is None or abs(rs_delta_1w) <= 3) and (rs_delta_1m is None or rs_delta_1m >= -3):
        rs_trend = "Stable Leader"
    elif rs_delta_1m is not None and rs_delta_1m >= 5:
        rs_trend = "Recovering"
    else:
        rs_trend = "Neutral"

    checkpoints: List[str] = []
    if rs_3m_ago is not None:
        checkpoints.append(f"3M:{rs_3m_ago}")
    if rs_1m_ago is not None:
        checkpoints.append(f"1M:{rs_1m_ago}")
    if rs_2w_ago is not None:
        checkpoints.append(f"2W:{rs_2w_ago}")
    if rs_1w_ago is not None:
        checkpoints.append(f"1W:{rs_1w_ago}")
    checkpoints.append(f"Now:{rs_12m}")

    return {
        "rs_rating": rs_12m,
        "rs_pass": rs_12m >= 80,
        "rs_6m": rs_6m,
        "rs_3m": rs_3m,
        "rs_1w_ago": rs_1w_ago,
        "rs_2w_ago": rs_2w_ago,
        "rs_1m_ago": rs_1m_ago,
        "rs_3m_ago": rs_3m_ago,
        "rs_delta_1w": rs_delta_1w,
        "rs_delta_2w": rs_delta_2w,
        "rs_delta_1m": rs_delta_1m,
        "rs_trend": rs_trend,
        "rs_trajectory": " -> ".join(checkpoints),
    }


# ---------------------------------------------------------------------------
# E: Multi-Quarter Fundamental History Helpers & Free Data Providers
# ---------------------------------------------------------------------------

def compute_yoy_growth_series(
    dated_values: List[Tuple[str, float]],
    max_quarters: int = 4,
) -> Tuple[List[str], List[float]]:
    """
    Given chronological (YYYY-MM-DD, value) quarterly observations (oldest -> newest),
    compute YoY % growth by matching each quarter to the prior year's same quarter
    (320 to 410 days earlier). Returns (labels, yoy_pct_list) for up to `max_quarters`.
    """
    if len(dated_values) < 5:
        return [], []

    parsed: List[Tuple[datetime, str, float]] = []
    for d_str, val in dated_values:
        try:
            dt = datetime.strptime(d_str[:10], "%Y-%m-%d")
            parsed.append((dt, d_str[:10], float(val)))
        except (ValueError, TypeError):
            continue

    parsed.sort(key=lambda x: x[0])
    labels: List[str] = []
    yoy_vals: List[float] = []

    for i, (dt_curr, lbl_curr, val_curr) in enumerate(parsed):
        best_prev: Optional[float] = None
        best_diff = 999
        for j in range(i):
            days_diff = (dt_curr - parsed[j][0]).days
            if 320 <= days_diff <= 410 and abs(days_diff - 365) < best_diff:
                best_diff = abs(days_diff - 365)
                best_prev = parsed[j][2]
        if best_prev is not None and abs(best_prev) > 1e-9:
            yoy = ((val_curr - best_prev) / abs(best_prev)) * 100.0
            labels.append(lbl_curr)
            yoy_vals.append(round(yoy, 1))

    return labels[-max_quarters:], yoy_vals[-max_quarters:]


def _extract_row_series(df: pd.DataFrame, candidate_names: List[str]) -> List[Tuple[str, float]]:
    """Extract chronological (date_str, float) pairs from a DataFrame with metric rows."""
    if df is None or df.empty:
        return []
    for name in candidate_names:
        matches = [idx for idx in df.index if str(idx).strip().lower() == name.lower()]
        if matches:
            row = df.loc[matches[0]].dropna()
            out: List[Tuple[str, float]] = []
            for col, val in row.items():
                d_str = col.strftime("%Y-%m-%d") if hasattr(col, "strftime") else str(col)[:10]
                try:
                    out.append((d_str, float(val)))
                except (ValueError, TypeError):
                    continue
            out.sort(key=lambda x: x[0])
            if out:
                return out
    return []


def fetch_fundamentals_yfinance(ticker: str) -> StockFundamentals:
    """
    Pull sector, multi-quarter income statement metrics (EPS, Revenue, Net Margin),
    and recent earnings surprises from Yahoo Finance (no API key required).
    """
    import yfinance as yf  # type: ignore

    tk = yf.Ticker(ticker)
    try:
        info = tk.info or {}
    except Exception:
        info = {}
    sector = info.get("sector") or "Unknown"

    fund = StockFundamentals(ticker=ticker, sector=sector, provider_used="yfinance")

    q_inc = None
    try:
        q_inc = getattr(tk, "quarterly_income_stmt", None)
        if q_inc is None or q_inc.empty:
            q_inc = getattr(tk, "quarterly_financials", None)
    except Exception:
        q_inc = None

    if q_inc is not None and not q_inc.empty:
        rev_series = _extract_row_series(q_inc, ["Total Revenue", "Operating Revenue", "Revenue"])
        eps_series = _extract_row_series(q_inc, ["Diluted EPS", "Basic EPS"])
        ni_series = _extract_row_series(q_inc, ["Net Income", "Net Income Common Stockholders"])

        rev_map = dict(rev_series)
        margins: List[float] = []
        for d_str, ni_val in ni_series:
            rev_val = rev_map.get(d_str)
            if rev_val and rev_val > 0:
                margins.append(round((ni_val / rev_val) * 100.0, 1))
        fund.margin_quarters = margins[-4:]

        _, eps_yoy = compute_yoy_growth_series(eps_series, max_quarters=4)
        lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4)
        fund.eps_yoy_quarters = eps_yoy
        fund.sales_yoy_quarters = rev_yoy
        fund.quarter_labels = lbls

    if not fund.eps_yoy_quarters:
        eps_g = info.get("earningsQuarterlyGrowth")
        if eps_g is not None:
            try:
                fund.eps_yoy_quarters = [round(float(eps_g) * 100.0, 1)]
            except (ValueError, TypeError):
                pass
    if not fund.sales_yoy_quarters:
        rev_g = info.get("revenueGrowth")
        if rev_g is not None:
            try:
                fund.sales_yoy_quarters = [round(float(rev_g) * 100.0, 1)]
            except (ValueError, TypeError):
                pass

    try:
        eh = getattr(tk, "earnings_history", None)
        if isinstance(eh, pd.DataFrame) and not eh.empty:
            if {"epsActual", "epsEstimate"}.issubset(eh.columns):
                recent_eh = eh.dropna(subset=["epsActual", "epsEstimate"]).tail(4)
                fund.recent_eps_beats = int(
                    (recent_eh["epsActual"] > recent_eh["epsEstimate"]).sum()
                )
    except Exception:
        pass

    return fund


def fetch_fundamentals_yahooquery(ticker: str) -> Optional[StockFundamentals]:
    """
    Pull sector, multi-quarter income statements & earnings history using `yahooquery`
    (no API key required; serves as both deep quarterly source and sector/beats fallback).
    """
    try:
        from yahooquery import Ticker as YQTicker  # type: ignore
    except ImportError:
        return None

    try:
        yq = YQTicker(ticker)
        sector = "Unknown"
        try:
            prof = yq.asset_profile
            if isinstance(prof, dict):
                entry = prof.get(ticker) or prof.get(ticker.upper()) or {}
                if isinstance(entry, dict) and entry.get("sector"):
                    sector = str(entry["sector"])
        except Exception:
            pass

        beats = 0
        try:
            eh = yq.earning_history
            if isinstance(eh, pd.DataFrame) and not eh.empty:
                if {"epsActual", "epsEstimate"}.issubset(eh.columns):
                    recent_eh = eh.dropna(subset=["epsActual", "epsEstimate"]).tail(4)
                    beats = int((recent_eh["epsActual"] > recent_eh["epsEstimate"]).sum())
        except Exception:
            pass

        eps_yoy: List[float] = []
        rev_yoy: List[float] = []
        margins: List[float] = []
        lbls: List[str] = []

        inc_df = yq.income_statement(frequency="q")
        if isinstance(inc_df, pd.DataFrame) and not inc_df.empty:
            inc_df = inc_df.reset_index()
            if "asOfDate" in inc_df.columns:
                inc_df["asOfDate"] = pd.to_datetime(inc_df["asOfDate"]).dt.strftime("%Y-%m-%d")
                inc_df = inc_df.sort_values("asOfDate")

                eps_series: List[Tuple[str, float]] = []
                rev_series: List[Tuple[str, float]] = []

                for _, row in inc_df.iterrows():
                    d = str(row.get("asOfDate", ""))[:10]
                    eps = row.get("DilutedEPS") if pd.notna(row.get("DilutedEPS")) else row.get("BasicEPS")
                    rev = row.get("TotalRevenue")
                    ni = row.get("NetIncome")
                    if d and pd.notna(eps):
                        eps_series.append((d, float(eps)))
                    if d and pd.notna(rev):
                        rev_series.append((d, float(rev)))
                    if pd.notna(rev) and pd.notna(ni) and float(rev) > 0:
                        margins.append(round((float(ni) / float(rev)) * 100.0, 1))

                _, eps_yoy = compute_yoy_growth_series(eps_series, max_quarters=4)
                lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4)

        if sector != "Unknown" or eps_yoy or rev_yoy or margins or beats > 0:
            return StockFundamentals(
                ticker=ticker,
                sector=sector,
                eps_yoy_quarters=eps_yoy,
                sales_yoy_quarters=rev_yoy,
                margin_quarters=margins[-4:],
                quarter_labels=lbls,
                recent_eps_beats=beats,
                provider_used="yahooquery",
            )
    except Exception as exc:
        print(f"[WARN] yahooquery lookup failed for {ticker}: {exc}", file=sys.stderr)
    return None


def fetch_fundamentals_alpha_vantage(
    ticker: str,
    api_key: str,
) -> Optional[StockFundamentals]:
    """
    Pull multi-quarter EPS surprises & income statement history using the
    `alpha_vantage` Python package (free tier API key).
    """
    try:
        from alpha_vantage.fundamentaldata import FundamentalData  # type: ignore
    except ImportError:
        return None

    try:
        fd = FundamentalData(key=api_key, output_format="pandas")
        inc_df, _ = fd.get_income_statement_quarterly(symbol=ticker)
        earn_df, _ = fd.get_earnings_quarterly(symbol=ticker)

        eps_series: List[Tuple[str, float]] = []
        beats = 0
        if isinstance(earn_df, pd.DataFrame) and not earn_df.empty:
            for idx, row in earn_df.head(10).iterrows():
                d = str(row.get("fiscalDateEnding", ""))[:10]
                rep = pd.to_numeric(row.get("reportedEPS"), errors="coerce")
                est = pd.to_numeric(row.get("estimatedEPS"), errors="coerce")
                if d and pd.notna(rep):
                    eps_series.append((d, float(rep)))
                if len(eps_series) <= 4 and pd.notna(rep) and pd.notna(est) and rep > est:
                    beats += 1

        rev_series: List[Tuple[str, float]] = []
        margins: List[Tuple[str, float]] = []
        if isinstance(inc_df, pd.DataFrame) and not inc_df.empty:
            for _, row in inc_df.head(10).iterrows():
                d = str(row.get("fiscalDateEnding", ""))[:10]
                rev = pd.to_numeric(row.get("totalRevenue"), errors="coerce")
                ni = pd.to_numeric(row.get("netIncome"), errors="coerce")
                if d and pd.notna(rev):
                    rev_series.append((d, float(rev)))
                if d and pd.notna(rev) and pd.notna(ni) and rev > 0:
                    margins.append((d, round((float(ni) / float(rev)) * 100.0, 1)))

        margins.sort(key=lambda x: x[0])
        _, eps_yoy = compute_yoy_growth_series(eps_series, max_quarters=4)
        lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4)

        return StockFundamentals(
            ticker=ticker,
            eps_yoy_quarters=eps_yoy,
            sales_yoy_quarters=rev_yoy,
            margin_quarters=[m[1] for m in margins[-4:]],
            quarter_labels=lbls,
            recent_eps_beats=beats,
            provider_used="alpha_vantage",
        )
    except Exception as exc:
        print(f"[WARN] Alpha Vantage lookup failed for {ticker}: {exc}", file=sys.stderr)
        return None


def fetch_fundamentals_finnhub(
    ticker: str,
    api_key: str,
) -> Optional[StockFundamentals]:
    """
    Pull multi-quarter EPS surprises & quarterly financials using the
    `finnhub-python` package (free tier API key).
    """
    try:
        import finnhub  # type: ignore
    except ImportError:
        return None

    try:
        client = finnhub.Client(api_key=api_key)
        surprises = client.company_earnings(ticker, limit=8) or []
        eps_series: List[Tuple[str, float]] = []
        beats = 0
        for idx, item in enumerate(surprises):
            d = str(item.get("period", ""))[:10]
            act = item.get("actual")
            est = item.get("estimate")
            if d and act is not None:
                eps_series.append((d, float(act)))
            if idx < 4 and act is not None and est is not None and float(act) > float(est):
                beats += 1

        financials = client.financials_reported(symbol=ticker, freq="quarterly") or {}
        rev_series: List[Tuple[str, float]] = []
        margins: List[Tuple[str, float]] = []
        for report in financials.get("data", [])[:10]:
            d = str(report.get("endDate", ""))[:10]
            ic = report.get("report", {}).get("ic", [])
            rev_val = None
            ni_val = None
            for row in ic:
                concept = str(row.get("concept", "")).lower()
                if "revenue" in concept and rev_val is None:
                    rev_val = row.get("value")
                if "netincome" in concept and ni_val is None:
                    ni_val = row.get("value")
            if d and rev_val is not None:
                rev_series.append((d, float(rev_val)))
            if d and rev_val and ni_val is not None and float(rev_val) > 0:
                margins.append((d, round((float(ni_val) / float(rev_val)) * 100.0, 1)))

        margins.sort(key=lambda x: x[0])
        _, eps_yoy = compute_yoy_growth_series(eps_series, max_quarters=4)
        lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4)

        return StockFundamentals(
            ticker=ticker,
            eps_yoy_quarters=eps_yoy,
            sales_yoy_quarters=rev_yoy,
            margin_quarters=[m[1] for m in margins[-4:]],
            quarter_labels=lbls,
            recent_eps_beats=beats,
            provider_used="finnhub",
        )
    except Exception as exc:
        print(f"[WARN] Finnhub lookup failed for {ticker}: {exc}", file=sys.stderr)
        return None


def merge_fundamentals(
    base: StockFundamentals,
    richer: Optional[StockFundamentals],
) -> StockFundamentals:
    """Merge multi-quarter history from `richer` while preserving sector/beats from `base`."""
    if richer is None:
        return base
    return StockFundamentals(
        ticker=base.ticker,
        sector=richer.sector if richer.sector != "Unknown" else base.sector,
        eps_yoy_quarters=richer.eps_yoy_quarters or base.eps_yoy_quarters,
        sales_yoy_quarters=richer.sales_yoy_quarters or base.sales_yoy_quarters,
        margin_quarters=richer.margin_quarters or base.margin_quarters,
        quarter_labels=richer.quarter_labels or base.quarter_labels,
        recent_eps_beats=richer.recent_eps_beats or base.recent_eps_beats,
        provider_used=(
            f"{richer.provider_used}+{base.provider_used}"
            if richer.provider_used != base.provider_used
            else richer.provider_used
        ),
    )


# ---------------------------------------------------------------------------
# Full DRIVE Screening & Sector Leader Ranking
# ---------------------------------------------------------------------------

def run_drive_screener(
    stock_data: Dict[str, pd.DataFrame],
    benchmark_df: pd.DataFrame,
    fundamentals: Dict[str, StockFundamentals],
    benchmark_name: str = "SPY",
) -> Tuple[MarketTimingResult, List[StockScreenResult]]:
    """Run the complete 5-pillar DRIVE pipeline using the Rank-of-Ranks RS engine."""
    market = evaluate_market_timing(benchmark_df, benchmark=benchmark_name)

    tech_rows = []
    for ticker, df in stock_data.items():
        try:
            tech_rows.append(analyze_stock_technicals(ticker, df, benchmark_df))
        except ValueError as exc:
            print(f"[WARN] Skipping {exc}", file=sys.stderr)

    if not tech_rows:
        return market, []

    valid_tickers = [r["ticker"] for r in tech_rows]
    close_panel = build_close_panel(stock_data, valid_tickers)
    rs_panels = compute_rank_of_ranks_panels(close_panel)

    results: List[StockScreenResult] = []
    for r in tech_rows:
        t = r["ticker"]
        rs_info = extract_rs_snapshot_and_trajectory(t, rs_panels)
        rs_rating = rs_info["rs_rating"]
        rs_pass = rs_info["rs_pass"]
        fund = fundamentals.get(t, StockFundamentals(ticker=t))

        latest_eps = fund.eps_yoy_quarters[-1] if fund.eps_yoy_quarters else None
        latest_sales = fund.sales_yoy_quarters[-1] if fund.sales_yoy_quarters else None
        eps_50_plus = latest_eps is not None and latest_eps >= 50.0
        code_33 = check_code_33(fund)

        score = _compute_preliminary_tech_score(r, rs_rating)
        score += 10.0 if eps_50_plus else 0.0
        score += 10.0 if code_33 else 0.0

        results.append(
            StockScreenResult(
                ticker=t,
                sector=fund.sector,
                close=r["close"],
                high_52w=r["high_52w"],
                dist_from_52w_high_pct=r["dist_from_52w_high_pct"],
                sma_50=r["sma_50"],
                sma_200=r["sma_200"],
                uptrend_template_pass=r["uptrend_template_pass"],
                uptrend_checks=r["uptrend_checks"],
                return_12m_pct=r["return_12m_pct"],
                rs_rating=rs_rating,
                rs_pass=rs_pass,
                rs_line_new_high=r["rs_line_new_high"],
                prior_gain_pct=r["prior_gain_pct"],
                mvp_status=r["mvp_status"],
                mvp_details=r["mvp_details"],
                up_vol_gt_down_vol=r["up_vol_gt_down_vol"],
                inst_accumulation_days_20d=r["inst_accumulation_days_20d"],
                breakout_volume_surge=r["breakout_volume_surge"],
                latest_eps_yoy_pct=latest_eps,
                latest_sales_yoy_pct=latest_sales,
                eps_yoy_history=fund.eps_yoy_quarters,
                sales_yoy_history=fund.sales_yoy_quarters,
                margin_history=fund.margin_quarters,
                eps_50_plus=eps_50_plus,
                code_33=code_33,
                recent_eps_beats=fund.recent_eps_beats,
                fundamentals_provider=fund.provider_used,
                drive_score=round(score, 1),
                peer_pool="INSTITUTIONAL_STOCK",
                avg_dollar_vol_50=r["avg_dollar_vol_50"],
                rs_6m=rs_info["rs_6m"],
                rs_3m=rs_info["rs_3m"],
                rs_1w_ago=rs_info["rs_1w_ago"],
                rs_2w_ago=rs_info["rs_2w_ago"],
                rs_1m_ago=rs_info["rs_1m_ago"],
                rs_3m_ago=rs_info["rs_3m_ago"],
                rs_delta_1w=rs_info["rs_delta_1w"],
                rs_delta_1m=rs_info["rs_delta_1m"],
                rs_trend=rs_info["rs_trend"],
                rs_trajectory=rs_info["rs_trajectory"],
            )
        )

    sectors: Dict[str, List[StockScreenResult]] = {}
    for res in results:
        sectors.setdefault(res.sector, []).append(res)

    for _sec, group in sectors.items():
        group.sort(
            key=lambda x: (
                x.rs_rating,
                -x.dist_from_52w_high_pct,
                x.prior_gain_pct,
                x.latest_eps_yoy_pct if x.latest_eps_yoy_pct is not None else -999.0,
            ),
            reverse=True,
        )
        for idx, item in enumerate(group, start=1):
            item.sector_rank = idx
            item.is_sector_leader = idx == 1 and item.uptrend_template_pass and item.rs_pass

    results.sort(key=lambda x: x.drive_score, reverse=True)
    return market, results


# ---------------------------------------------------------------------------
# Built-in Stock Universes & Asset Classification (Pillar 1: Peer Pools)
# ---------------------------------------------------------------------------

DEFAULT_10_TICKERS: List[str] = [
    "NVDA", "AVGO", "TSM", "TSLA", "MSTR", "AMR", "HCC", "HIMS", "PLTR", "SMCI",
]

# Non-common / structured securities excluded outright (warrants, rights, units, preferreds, debt)
_EXCLUDED_SECURITY_RE = re.compile(
    r"\b("
    r"warrants?|rights?|units?|preferred|pfd|depositary|debentures?|"
    r"notes\s+due|senior\s+notes|subordinated\s+notes|nextshares|"
    r"contingent\s+value|when\s+issued"
    r")\b",
    re.IGNORECASE,
)

# SPAC / Blank-check shells excluded from RS scoring per Pillar 1
_SPAC_NAME_RE = re.compile(
    r"\b("
    r"acquisition\s+corp\.?|acquisition\s+company|acquisition\s+co\.?|"
    r"acquisition\s+holdings|blank\s+check|special\s+purpose\s+acquisition|spac"
    r")\b",
    re.IGNORECASE,
)

# ETF / ETN identification for isolated fund peer-group ranking
_ETF_ETN_NAME_RE = re.compile(
    r"\b(etf|etn|exchange\s+traded\s+fund|exchange\s+traded\s+note|index\s+fund)\b",
    re.IGNORECASE,
)

_HTTP_HEADERS = {
    "User-Agent": "DRIVE-Momentum-Screener/2.1 (https://github.com/sakuragihina2502-byte/drive-screener)",
}


def _classify_and_normalize_us_symbol(
    raw_symbol: str,
    security_name: str = "",
    is_nasdaq: bool = False,
    etf_flag: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Normalize a US exchange ticker to Yahoo Finance format and classify into:
      - ("SYM", "ETF")   : ETF / ETN
      - ("SYM", "SPAC")  : SPAC / Blank Check (excluded from RS scoring)
      - ("SYM", "STOCK") : Common operating stock / ADR
      - (None, None)     : Warrant / Right / Unit / Preferred / Debt / Invalid
    """
    sym = raw_symbol.strip().upper()
    if not sym:
        return None, None

    if any(ch in sym for ch in ("$", "^", "/", "+", "~", " ")):
        return None, None

    if security_name:
        if "%" in security_name or _EXCLUDED_SECURITY_RE.search(security_name):
            return None, None

    if "." in sym:
        parts = sym.split(".")
        if len(parts) == 2 and parts[0].isalpha() and parts[1] in {"A", "B", "C"}:
            sym = f"{parts[0]}-{parts[1]}"
        else:
            return None, None

    if "-" in sym:
        parts = sym.split("-")
        if not (len(parts) == 2 and parts[0].isalpha() and parts[1] in {"A", "B", "C"}):
            return None, None

    # NASDAQ 5-letter 5th-letter special issue codes: Warrant, Right, Unit, Preferred, Bankrupt, When-Issued, Misc
    if is_nasdaq and len(sym) == 5 and sym.isalpha() and sym[-1] in {"W", "R", "U", "P", "Q", "V", "Z"}:
        return None, None

    if not re.match(r"^[A-Z]{1,5}(-[A-C])?$", sym):
        return None, None

    if etf_flag or (security_name and _ETF_ETN_NAME_RE.search(security_name)):
        return sym, "ETF"
    if security_name and _SPAC_NAME_RE.search(security_name):
        return sym, "SPAC"
    return sym, "STOCK"


def fetch_us_market_tickers(
    include_etfs: bool = True,
    timeout: int = 30,
) -> Tuple[List[str], Dict[str, str], int, str]:
    """
    Fetch the full US stock + ETF/ETN market universe from official NASDAQ Trader directories
    (with SEC EDGAR fallback) and tag each security by asset class (STOCK, ETF, SPAC).

    Returns:
      (downloadable_tickers, asset_classes, excluded_spac_count, source_description)
    """
    asset_classes: Dict[str, str] = {}
    spac_tickers: set[str] = set()
    sources_used: List[str] = []

    nasdaq_url = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
    other_url = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

    try:
        resp = requests.get(nasdaq_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        for line in resp.text.splitlines()[1:]:
            if not line or line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            raw_sym, sec_name, _cat, test_issue, _fin, _lot, etf_col, nextshares = parts[:8]
            if test_issue.strip().upper() == "Y" or nextshares.strip().upper() == "Y":
                continue
            is_etf = etf_col.strip().upper() == "Y"
            sym, cls = _classify_and_normalize_us_symbol(raw_sym, sec_name, is_nasdaq=True, etf_flag=is_etf)
            if not sym or not cls:
                continue
            if cls == "SPAC":
                spac_tickers.add(sym)
            elif cls == "ETF" and not include_etfs:
                continue
            else:
                asset_classes[sym] = cls
        sources_used.append("NASDAQ Trader (nasdaqlisted)")
    except Exception as exc:
        print(f"[WARN] Failed fetching nasdaqlisted.txt: {exc}", file=sys.stderr)

    try:
        resp = requests.get(other_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        for line in resp.text.splitlines()[1:]:
            if not line or line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            act_sym, sec_name, _exch, _cqs, etf_col, _lot, test_issue, _nasdaq_sym = parts[:8]
            if test_issue.strip().upper() == "Y":
                continue
            is_etf = etf_col.strip().upper() == "Y"
            sym, cls = _classify_and_normalize_us_symbol(act_sym, sec_name, is_nasdaq=False, etf_flag=is_etf)
            if not sym or not cls:
                continue
            if cls == "SPAC":
                spac_tickers.add(sym)
            elif cls == "ETF" and not include_etfs:
                continue
            else:
                asset_classes[sym] = cls
        sources_used.append("NASDAQ Trader (otherlisted: NYSE/AMEX/Arca/BATS/IEX)")
    except Exception as exc:
        print(f"[WARN] Failed fetching otherlisted.txt: {exc}", file=sys.stderr)

    if len(asset_classes) >= 500:
        return sorted(asset_classes.keys()), asset_classes, len(spac_tickers), " + ".join(sources_used)

    # Fallback: SEC EDGAR company_tickers.json
    try:
        sec_url = "https://www.sec.gov/files/company_tickers.json"
        resp = requests.get(sec_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.values():
            raw_sym = str(item.get("ticker", ""))
            title = str(item.get("title", ""))
            sym, cls = _classify_and_normalize_us_symbol(raw_sym, title, is_nasdaq=False, etf_flag=False)
            if not sym or not cls:
                continue
            if cls == "SPAC":
                spac_tickers.add(sym)
            elif cls == "ETF" and not include_etfs:
                continue
            else:
                asset_classes[sym] = cls
        if asset_classes:
            return sorted(asset_classes.keys()), asset_classes, len(spac_tickers), "SEC EDGAR (company_tickers.json)"
    except Exception as exc:
        print(f"[WARN] Failed fetching SEC EDGAR fallback: {exc}", file=sys.stderr)

    raise RuntimeError(
        "Unable to fetch US stock market ticker directory from NASDAQ Trader or SEC EDGAR."
    )


def fetch_wikipedia_index_tickers(index_name: str, timeout: int = 20) -> Tuple[List[str], Dict[str, str], str]:
    """Fetch S&P 500 or Nasdaq-100 constituent tickers from Wikipedia."""
    if index_name == "sp500":
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        syms = sorted(set(str(s).strip().upper().replace(".", "-") for s in tables[0]["Symbol"].dropna()))
        return syms, {s: "STOCK" for s in syms}, "Wikipedia S&P 500"
    if index_name == "nasdaq100":
        url = "https://en.wikipedia.org/wiki/Nasdaq-100"
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            for col in ("Ticker", "Symbol"):
                if col in tbl.columns and len(tbl) >= 90:
                    syms = sorted(set(str(s).strip().upper().replace(".", "-") for s in tbl[col].dropna()))
                    return syms, {s: "STOCK" for s in syms}, "Wikipedia Nasdaq-100"
    raise RuntimeError(f"Could not parse constituent list for universe '{index_name}'.")


def resolve_universe(
    universe: str,
    tickers_arg: Optional[str] = None,
    tickers_file: Optional[Path] = None,
    include_etfs: bool = True,
) -> Tuple[List[str], Dict[str, str], int, str, bool]:
    """
    Resolve the ticker universe and per-ticker asset class map.
    Returns (tickers, asset_classes, excluded_spac_count, description, is_custom_list).
    """
    if tickers_file and tickers_file.exists():
        tickers = list(dict.fromkeys(
            line.strip().upper()
            for line in tickers_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ))
        return tickers, {t: "STOCK" for t in tickers}, 0, f"Custom file ({tickers_file.name})", True

    if tickers_arg and tickers_arg.strip():
        tickers = list(dict.fromkeys(t.strip().upper() for t in tickers_arg.split(",") if t.strip()))
        return tickers, {t: "STOCK" for t in tickers}, 0, "Custom --tickers list", True

    if universe == "us_all":
        tickers, cls_map, spac_cnt, src = fetch_us_market_tickers(include_etfs=include_etfs)
        label = f"Full US Market (Stocks{' + ETFs/ETNs' if include_etfs else ''}) [{src}]"
        return tickers, cls_map, spac_cnt, label, False
    if universe in ("sp500", "nasdaq100"):
        tickers, cls_map, src = fetch_wikipedia_index_tickers(universe)
        return tickers, cls_map, 0, f"{universe.upper()} [{src}]", False
    if universe == "default10":
        return list(DEFAULT_10_TICKERS), {t: "STOCK" for t in DEFAULT_10_TICKERS}, 0, "Default 10 Momentum Stocks", True

    raise ValueError(f"Unsupported universe: {universe}")


# ---------------------------------------------------------------------------
# Data Loaders: Fast Batch OHLCV + Two-Stage Live Pipeline & Demo Mode
# ---------------------------------------------------------------------------

def _extract_ticker_df(batch_df: pd.DataFrame, ticker: str, batch_size: int) -> Optional[pd.DataFrame]:
    """Safely extract a single ticker's OHLCV DataFrame from a yf.download batch result."""
    if batch_df is None or batch_df.empty:
        return None

    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = set(batch_df.columns.get_level_values(0))
        lvl1 = set(batch_df.columns.get_level_values(1))
        if ticker in lvl0:
            sub = batch_df[ticker].copy()
        elif ticker in lvl1:
            sub = batch_df.xs(ticker, axis=1, level=1).copy()
        else:
            return None
    else:
        if batch_size != 1:
            return None
        sub = batch_df.copy()

    if sub.empty or not {"Close", "High", "Volume"}.issubset(sub.columns):
        return None
    sub = sub.dropna(subset=["Close", "High", "Volume"])
    return sub if not sub.empty else None


def download_price_history_batch(
    tickers: List[str],
    benchmark: str = "SPY",
    batch_size: int = 200,
    pause_seconds: float = 0.35,
    period: str = "18mo",
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Batch-download 18 months of daily OHLCV (~375 trading days) so 12M Rank-of-Ranks RS
    has full multi-month rolling historical trajectories (60+ trading days).
    """
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Live mode requires `yfinance`. Install it locally with:\n"
            "  pip install -r requirements.txt\n"
            "Or run `python drive_screener-v2.py --demo` to test offline."
        ) from exc

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    bench_df = yf.download(benchmark, period=period, progress=False, auto_adjust=True)
    if bench_df is None or bench_df.empty:
        raise RuntimeError(f"Failed to download benchmark {benchmark}.")
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_df = bench_df.dropna(subset=["Close", "Volume"])

    stock_data: Dict[str, pd.DataFrame] = {}
    total = len(tickers)
    total_batches = (total + batch_size - 1) // batch_size

    for b_idx in range(total_batches):
        start = b_idx * batch_size
        batch = tickers[start : start + batch_size]
        if b_idx == 0 or (b_idx + 1) % 5 == 0 or (b_idx + 1) == total_batches:
            print(
                f"[Stage 1/2] Downloading {period} OHLCV batch {b_idx + 1}/{total_batches} "
                f"({min(start + len(batch), total)}/{total} tickers, valid >=221d so far: {len(stock_data)})...",
                file=sys.stderr,
                flush=True,
            )
        try:
            raw = yf.download(
                batch if len(batch) > 1 else batch[0],
                period=period,
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
        except Exception as exc:
            print(f"[WARN] Batch {b_idx + 1} download error: {exc}", file=sys.stderr)
            continue

        for t in batch:
            sub = _extract_ticker_df(raw, t, len(batch))
            if sub is not None and len(sub) >= 221:
                stock_data[t] = sub

        if b_idx + 1 < total_batches and pause_seconds > 0:
            time.sleep(pause_seconds)

    return bench_df, stock_data


def _fetch_fundamentals_for_ticker(
    ticker: str,
    provider: str = "auto",
    av_api_key: Optional[str] = None,
    finnhub_api_key: Optional[str] = None,
) -> StockFundamentals:
    """Fetch and merge fundamentals for a single ticker using the selected provider strategy."""
    base_fund = fetch_fundamentals_yfinance(ticker)

    if provider == "yfinance":
        return base_fund
    if provider == "yahooquery":
        return merge_fundamentals(base_fund, fetch_fundamentals_yahooquery(ticker))
    if provider == "alpha_vantage":
        if not av_api_key:
            raise RuntimeError("--fundamentals-provider alpha_vantage requires --av-key or ALPHAVANTAGE_API_KEY.")
        return merge_fundamentals(base_fund, fetch_fundamentals_alpha_vantage(ticker, av_api_key))
    if provider == "finnhub":
        if not finnhub_api_key:
            raise RuntimeError("--fundamentals-provider finnhub requires --finnhub-key or FINNHUB_API_KEY.")
        return merge_fundamentals(base_fund, fetch_fundamentals_finnhub(ticker, finnhub_api_key))

    chosen = base_fund
    if len(chosen.eps_yoy_quarters) < 3 or chosen.sector == "Unknown" or chosen.recent_eps_beats == 0:
        chosen = merge_fundamentals(chosen, fetch_fundamentals_yahooquery(ticker))
    if len(chosen.eps_yoy_quarters) < 3 and av_api_key:
        chosen = merge_fundamentals(chosen, fetch_fundamentals_alpha_vantage(ticker, av_api_key))
    if len(chosen.eps_yoy_quarters) < 3 and finnhub_api_key:
        chosen = merge_fundamentals(chosen, fetch_fundamentals_finnhub(ticker, finnhub_api_key))
    return chosen


def _compute_preliminary_tech_score(tech_row: Dict, rs_rating: int) -> float:
    """Compute the 80-point technical subtotal (D + R + Dist52wH + MVP + RS New High)."""
    score = 0.0
    score += 25.0 if tech_row["uptrend_template_pass"] else sum(tech_row["uptrend_checks"].values()) * 4.0
    score += (rs_rating / 99.0) * 25.0
    score += max(0.0, 15.0 - tech_row["dist_from_52w_high_pct"])
    score += 10.0 if tech_row["mvp_status"].startswith("Green") else (
        6.0 if tech_row["mvp_status"].startswith(("Yellow", "Blue")) else 0.0
    )
    score += 5.0 if tech_row["rs_line_new_high"] else 0.0
    return round(score, 2)


def run_two_stage_live_screener(
    tickers: List[str],
    asset_classes: Dict[str, str],
    excluded_spac_count: int,
    universe_label: str,
    benchmark: str = "SPY",
    provider: str = "auto",
    av_api_key: Optional[str] = None,
    finnhub_api_key: Optional[str] = None,
    batch_size: int = 200,
    min_price: float = 5.0,
    min_dollar_vol: float = 5_000_000.0,
    min_avg_vol: float = 0.0,
    max_fundamentals: int = 120,
    workers: int = 5,
) -> Tuple[
    MarketTimingResult,
    List[StockScreenResult],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, pd.DataFrame]],
    Dict[str, Any],
]:
    """
    Two-stage full-market DRIVE screening pipeline with 4-pillar Rank-of-Ranks RS Rating:
      Stage 1:
        - Batch-download 18 months of OHLCV across all US stocks & ETFs/ETNs.
        - Pillar 1: Partition into 3 mutually exclusive pools:
            1) INSTITUTIONAL_STOCK (common stocks meeting price & 50d avg dollar volume)
            2) ETF_ETN (ETFs/ETNs meeting price & 50d avg dollar volume)
            3) EXCLUDED (SPACs + low-price + low-dollar-volume micro-caps -> unrated)
        - Pillars 2, 3, 4: Compute independent vectorized Rank-of-Ranks rolling RS panels
          (12M, 6M, 3M) within each eligible peer pool and extract dynamic trajectories.
      Stage 2:
        - Concurrently enrich top INSTITUTIONAL_STOCK D+R finalists with multi-quarter
          fundamentals & sector leadership (I & E).
    """
    t0 = time.time()
    bench_df, stock_data = download_price_history_batch(
        tickers=tickers,
        benchmark=benchmark,
        batch_size=batch_size,
        period="18mo",
    )
    market = evaluate_market_timing(bench_df, benchmark=benchmark)

    stock_pool_rows: List[Dict[str, Any]] = []
    etf_pool_rows: List[Dict[str, Any]] = []
    excluded_liquidity_count = 0

    for ticker, df in stock_data.items():
        try:
            row = analyze_stock_technicals(ticker, df, bench_df)
        except ValueError:
            continue

        asset_cls = asset_classes.get(ticker, "STOCK")
        passes_price = (min_price <= 0) or (row["close"] >= min_price)
        passes_dvol = (min_dollar_vol <= 0) or (row["avg_dollar_vol_50"] >= min_dollar_vol)
        passes_vol = (min_avg_vol <= 0) or (row["avg_vol_50"] >= min_avg_vol)

        if not (passes_price and passes_dvol and passes_vol):
            excluded_liquidity_count += 1
            continue

        if asset_cls == "ETF":
            row["peer_pool"] = "ETF_ETN"
            etf_pool_rows.append(row)
        else:
            row["peer_pool"] = "INSTITUTIONAL_STOCK"
            stock_pool_rows.append(row)

    # Independent Rank-of-Ranks rolling RS calculation per homogeneous peer pool
    rs_panels_by_pool: Dict[str, Dict[str, pd.DataFrame]] = {}

    def _score_peer_pool(pool_name: str, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            rs_panels_by_pool[pool_name] = {h: pd.DataFrame() for h in RS_HORIZON_WEIGHTS}
            return
        pool_tickers = [r["ticker"] for r in rows]
        close_panel = build_close_panel(stock_data, pool_tickers)
        panels = compute_rank_of_ranks_panels(close_panel)
        rs_panels_by_pool[pool_name] = panels

        for r in rows:
            rs_info = extract_rs_snapshot_and_trajectory(r["ticker"], panels)
            r.update(rs_info)
            r["tech_score"] = _compute_preliminary_tech_score(r, rs_info["rs_rating"])

        rows.sort(
            key=lambda r: (
                1 if (r["uptrend_template_pass"] and r["rs_pass"]) else 0,
                1 if r["uptrend_template_pass"] else 0,
                r["tech_score"],
                r["rs_rating"],
            ),
            reverse=True,
        )

    _score_peer_pool("INSTITUTIONAL_STOCK", stock_pool_rows)
    _score_peer_pool("ETF_ETN", etf_pool_rows)

    uptrend_pass_count = sum(1 for r in stock_pool_rows if r["uptrend_template_pass"])
    uptrend_rs80_count = sum(1 for r in stock_pool_rows if r["uptrend_template_pass"] and r["rs_pass"])
    stepdown_count = sum(1 for r in stock_pool_rows if r.get("rs_trend") == "Step-Down Warning")
    etf_uptrend_rs80_count = sum(1 for r in etf_pool_rows if r["uptrend_template_pass"] and r["rs_pass"])

    stats: Dict[str, Any] = {
        "universe_label": universe_label,
        "universe_total": len(tickers) + excluded_spac_count,
        "downloaded_count": len(stock_data),
        "stock_pool_count": len(stock_pool_rows),
        "etf_pool_count": len(etf_pool_rows),
        "excluded_spac_count": excluded_spac_count,
        "excluded_liquidity_count": excluded_liquidity_count,
        "excluded_total_count": excluded_spac_count + excluded_liquidity_count,
        "min_price": min_price,
        "min_dollar_vol": min_dollar_vol,
        "min_avg_vol": min_avg_vol,
        "uptrend_pass_count": uptrend_pass_count,
        "uptrend_and_rs80_count": uptrend_rs80_count,
        "stepdown_warning_count": stepdown_count,
        "etf_uptrend_and_rs80_count": etf_uptrend_rs80_count,
        "fundamentals_count": 0,
        "elapsed_seconds": 0.0,
    }

    if not stock_pool_rows:
        stats["elapsed_seconds"] = round(time.time() - t0, 1)
        return market, [], stock_pool_rows, etf_pool_rows, rs_panels_by_pool, stats

    # Stage 2 finalist selection (Institutional Stocks)
    if max_fundamentals <= 0 or len(stock_pool_rows) <= max_fundamentals:
        finalists = stock_pool_rows
    else:
        finalists = stock_pool_rows[:max_fundamentals]

    stats["fundamentals_count"] = len(finalists)
    print(
        f"[Stage 2/2] Rank-of-Ranks pools ready: "
        f"Institutional Stocks={len(stock_pool_rows):,} ({uptrend_pass_count} Uptrend PASS, {uptrend_rs80_count} D+R), "
        f"ETFs/ETNs={len(etf_pool_rows):,} ({etf_uptrend_rs80_count} D+R), "
        f"Excluded={stats['excluded_total_count']:,} ({excluded_spac_count} SPACs + {excluded_liquidity_count} illiquid). "
        f"Fetching fundamentals for top {len(finalists)} stock finalists...",
        file=sys.stderr,
        flush=True,
    )

    fundamentals: Dict[str, StockFundamentals] = {}
    finalist_tickers = [r["ticker"] for r in finalists]
    max_w = max(1, min(workers, len(finalist_tickers)))

    with ThreadPoolExecutor(max_workers=max_w) as pool:
        future_map = {
            pool.submit(
                _fetch_fundamentals_for_ticker,
                t,
                provider,
                av_api_key,
                finnhub_api_key,
            ): t
            for t in finalist_tickers
        }
        done_count = 0
        for fut in as_completed(future_map):
            t = future_map[fut]
            try:
                fundamentals[t] = fut.result()
            except Exception as exc:
                print(f"[WARN] Fundamentals failed for {t}: {exc}", file=sys.stderr)
                fundamentals[t] = StockFundamentals(ticker=t, provider_used="error")
            done_count += 1
            if done_count % 25 == 0 or done_count == len(finalist_tickers):
                print(
                    f"[Stage 2/2] Fundamentals fetched: {done_count}/{len(finalist_tickers)}",
                    file=sys.stderr,
                    flush=True,
                )

    results: List[StockScreenResult] = []
    for r in finalists:
        t = r["ticker"]
        rs_rating = r["rs_rating"]
        rs_pass = r["rs_pass"]
        fund = fundamentals.get(t, StockFundamentals(ticker=t))

        latest_eps = fund.eps_yoy_quarters[-1] if fund.eps_yoy_quarters else None
        latest_sales = fund.sales_yoy_quarters[-1] if fund.sales_yoy_quarters else None
        eps_50_plus = latest_eps is not None and latest_eps >= 50.0
        code_33 = check_code_33(fund)

        score = r["tech_score"]
        score += 10.0 if eps_50_plus else 0.0
        score += 10.0 if code_33 else 0.0

        results.append(
            StockScreenResult(
                ticker=t,
                sector=fund.sector,
                close=r["close"],
                high_52w=r["high_52w"],
                dist_from_52w_high_pct=r["dist_from_52w_high_pct"],
                sma_50=r["sma_50"],
                sma_200=r["sma_200"],
                uptrend_template_pass=r["uptrend_template_pass"],
                uptrend_checks=r["uptrend_checks"],
                return_12m_pct=r["return_12m_pct"],
                rs_rating=rs_rating,
                rs_pass=rs_pass,
                rs_line_new_high=r["rs_line_new_high"],
                prior_gain_pct=r["prior_gain_pct"],
                mvp_status=r["mvp_status"],
                mvp_details=r["mvp_details"],
                up_vol_gt_down_vol=r["up_vol_gt_down_vol"],
                inst_accumulation_days_20d=r["inst_accumulation_days_20d"],
                breakout_volume_surge=r["breakout_volume_surge"],
                latest_eps_yoy_pct=latest_eps,
                latest_sales_yoy_pct=latest_sales,
                eps_yoy_history=fund.eps_yoy_quarters,
                sales_yoy_history=fund.sales_yoy_quarters,
                margin_history=fund.margin_quarters,
                eps_50_plus=eps_50_plus,
                code_33=code_33,
                recent_eps_beats=fund.recent_eps_beats,
                fundamentals_provider=fund.provider_used,
                drive_score=round(score, 1),
                peer_pool=r["peer_pool"],
                avg_dollar_vol_50=r["avg_dollar_vol_50"],
                rs_6m=r.get("rs_6m"),
                rs_3m=r.get("rs_3m"),
                rs_1w_ago=r.get("rs_1w_ago"),
                rs_2w_ago=r.get("rs_2w_ago"),
                rs_1m_ago=r.get("rs_1m_ago"),
                rs_3m_ago=r.get("rs_3m_ago"),
                rs_delta_1w=r.get("rs_delta_1w"),
                rs_delta_1m=r.get("rs_delta_1m"),
                rs_trend=r.get("rs_trend", "Neutral"),
                rs_trajectory=r.get("rs_trajectory", ""),
            )
        )

    # I: Sector grouping & true leader ranking among finalists
    sectors: Dict[str, List[StockScreenResult]] = {}
    for res in results:
        sectors.setdefault(res.sector, []).append(res)

    for _sec, group in sectors.items():
        group.sort(
            key=lambda x: (
                x.rs_rating,
                -x.dist_from_52w_high_pct,
                x.prior_gain_pct,
                x.latest_eps_yoy_pct if x.latest_eps_yoy_pct is not None else -999.0,
            ),
            reverse=True,
        )
        for idx, item in enumerate(group, start=1):
            item.sector_rank = idx
            item.is_sector_leader = idx == 1 and item.uptrend_template_pass and item.rs_pass

    results.sort(key=lambda x: x.drive_score, reverse=True)
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    return market, results, stock_pool_rows, etf_pool_rows, rs_panels_by_pool, stats


def generate_demo_data() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, StockFundamentals]]:
    """Generate realistic synthetic market & stock data to test all DRIVE rules offline."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-12-24", periods=340)

    bench_rets = rng.normal(0.0005, 0.008, size=len(dates))
    bench_rets[-5] = 0.019
    bench_close = 500.0 * np.cumprod(1.0 + bench_rets)
    bench_vol = rng.integers(55_000_000, 80_000_000, size=len(dates)).astype(float)
    bench_vol[-5] = bench_vol[-6] * 1.35
    bench_df = pd.DataFrame(
        {
            "Open": bench_close * 0.998,
            "High": bench_close * 1.005,
            "Low": bench_close * 0.995,
            "Close": bench_close,
            "Volume": bench_vol,
        },
        index=dates,
    )

    def make_stock(drift: float, vol_boost_last15: float, breakout_today: bool) -> pd.DataFrame:
        rets = rng.normal(drift, 0.015, size=len(dates))
        if vol_boost_last15 > 1.0:
            rets[-15:] = np.where(np.arange(15) % 4 == 0, -0.003, 0.018)
        close = 100.0 * np.cumprod(1.0 + rets)
        if breakout_today:
            close[-1] = close[-20:-1].max() * 1.03
        vol = rng.integers(2_000_000, 4_000_000, size=len(dates)).astype(float)
        if vol_boost_last15 > 1.0:
            vol[-15:] *= vol_boost_last15
        if breakout_today:
            vol[-1] = vol[-50:-1].mean() * 1.85
        return pd.DataFrame(
            {
                "Open": close * 0.995,
                "High": close * 1.012,
                "Low": close * 0.99,
                "Close": close,
                "Volume": vol,
            },
            index=dates,
        )

    stock_data = {
        "NVDA_DEMO": make_stock(0.0035, 1.45, True),
        "AVGO_DEMO": make_stock(0.0022, 1.10, False),
        "HIMS_DEMO": make_stock(0.0032, 1.40, True),
        "AMR_DEMO": make_stock(0.0026, 1.25, True),
        "HCC_DEMO": make_stock(0.0014, 1.00, False),
        "WEAK_DEMO": make_stock(-0.0015, 0.90, False),
    }

    fundamentals = {
        "NVDA_DEMO": StockFundamentals(
            ticker="NVDA_DEMO",
            sector="Semiconductors",
            eps_yoy_quarters=[95.0, 120.0, 145.0, 168.0],
            sales_yoy_quarters=[72.0, 85.0, 94.0, 112.0],
            margin_quarters=[45.0, 48.0, 52.0, 55.0],
            recent_eps_beats=4,
            provider_used="demo",
        ),
        "AVGO_DEMO": StockFundamentals(
            ticker="AVGO_DEMO",
            sector="Semiconductors",
            eps_yoy_quarters=[24.0, 28.0, 32.0, 35.0],
            sales_yoy_quarters=[18.0, 22.0, 25.0, 27.0],
            margin_quarters=[37.0, 38.0, 39.0, 39.5],
            recent_eps_beats=3,
            provider_used="demo",
        ),
        "HIMS_DEMO": StockFundamentals(
            ticker="HIMS_DEMO",
            sector="Healthcare",
            eps_yoy_quarters=[150.0, 200.0, 300.0, 900.0],
            sales_yoy_quarters=[40.0, 46.0, 52.0, 77.0],
            margin_quarters=[9.0, 12.0, 15.0, 18.0],
            recent_eps_beats=4,
            provider_used="demo",
        ),
        "AMR_DEMO": StockFundamentals(
            ticker="AMR_DEMO",
            sector="Basic Materials",
            eps_yoy_quarters=[32.0, 45.0, 58.0, 72.0],
            sales_yoy_quarters=[21.0, 30.0, 38.0, 44.0],
            margin_quarters=[19.0, 22.0, 24.0, 25.0],
            recent_eps_beats=3,
            provider_used="demo",
        ),
        "HCC_DEMO": StockFundamentals(
            ticker="HCC_DEMO",
            sector="Basic Materials",
            eps_yoy_quarters=[10.0, 12.0, 15.0, 14.0],
            sales_yoy_quarters=[6.0, 8.0, 10.0, 9.0],
            margin_quarters=[17.0, 18.0, 18.5, 18.0],
            recent_eps_beats=1,
            provider_used="demo",
        ),
        "WEAK_DEMO": StockFundamentals(
            ticker="WEAK_DEMO",
            sector="Consumer",
            eps_yoy_quarters=[-10.0, -15.0, -22.0, -30.0],
            sales_yoy_quarters=[-2.0, -5.0, -8.0, -10.0],
            margin_quarters=[12.0, 10.0, 8.0, 6.0],
            recent_eps_beats=0,
            provider_used="demo",
        ),
    }

    return bench_df, stock_data, fundamentals


# ---------------------------------------------------------------------------
# Reporting & Export
# ---------------------------------------------------------------------------

def _fmt_trend(vals: List[float]) -> str:
    if not vals:
        return "N/A"
    return " -> ".join(f"{v:+.1f}%" for v in vals)


def _fmt_dvol(dvol: float) -> str:
    if dvol >= 1_000_000_000:
        return f"${dvol / 1_000_000_000:.2f}B"
    if dvol >= 1_000_000:
        return f"${dvol / 1_000_000:.1f}M"
    if dvol >= 1_000:
        return f"${dvol / 1_000:.0f}K"
    return f"${dvol:.0f}"


def print_report(
    market: MarketTimingResult,
    results: List[StockScreenResult],
    universe_stats: Optional[Dict[str, Any]] = None,
    etf_rows: Optional[List[Dict[str, Any]]] = None,
    top_n: int = 50,
) -> None:
    print("=" * 78)
    print("DRIVE MOMENTUM STOCK SCREENER REPORT (v2 - Rank-of-Ranks RS Edition)")
    print("=" * 78)
    print(
        f"[D] Market Timing ({market.benchmark} as of {market.as_of_date}): "
        f"{market.status_label}"
    )
    print(
        f"    Close: {market.close} | 20-SMA: {market.sma_20} "
        f"({'Above' if market.above_sma_20 else 'Below'}) | "
        f"Dist Days (1M): {market.distribution_days_1m}/4"
    )
    print(
        f"    FTD Detected: {'Yes (' + str(market.ftd_date) + ')' if market.ftd_detected else 'No'} | "
        f"MACD Bullish: {'Yes' if market.macd_bullish else 'No'}"
    )
    print("-" * 78)

    if universe_stats:
        print(f"Universe: {universe_stats['universe_label']}")
        print(
            f"Pools   : Institutional Stocks={universe_stats['stock_pool_count']:,} | "
            f"ETFs/ETNs={universe_stats['etf_pool_count']:,} | "
            f"Excluded={universe_stats['excluded_total_count']:,} "
            f"(SPACs={universe_stats['excluded_spac_count']:,}, Illiquid/Low-Price={universe_stats['excluded_liquidity_count']:,})"
        )
        print(
            f"Filters : Close >= ${universe_stats['min_price']:g} | "
            f"50d Avg Dollar Vol >= {_fmt_dvol(universe_stats['min_dollar_vol'])} | "
            f"OHLCV >= 221d ({universe_stats['downloaded_count']:,}/{universe_stats['universe_total']:,} listed)"
        )
        print(
            f"Signals : {universe_stats['uptrend_pass_count']:,} Uptrend PASS (D) | "
            f"{universe_stats['uptrend_and_rs80_count']:,} Uptrend + RS>=80 (D+R) | "
            f"{universe_stats['stepdown_warning_count']:,} Step-Down Warnings | "
            f"{universe_stats['fundamentals_count']:,} Enriched (I+E) in {universe_stats['elapsed_seconds']}s"
        )
    else:
        qualified = [r for r in results if r.uptrend_template_pass]
        print(
            f"Screened {len(results)} stocks -> {len(qualified)} passed Uptrend Template (D)"
        )

    display_results = results[:top_n] if top_n > 0 else results
    if len(results) > len(display_results):
        print(f"Showing Top {len(display_results)} of {len(results)} enriched institutional stocks (full list in CSV):")
    print("-" * 78)

    for rank, r in enumerate(display_results, start=1):
        leader_tag = " [SECTOR #1 LEADER]" if r.is_sector_leader else ""
        breakout_tag = " [BREAKOUT +50% VOL!]" if r.breakout_volume_surge else ""
        code33_tag = " [CODE 33]" if r.code_33 else ""
        warn_tag = " [RS STEP-DOWN!]" if r.rs_trend == "Step-Down Warning" else ""
        print(
            f"#{rank:<3} {r.ticker:<8} | Score: {r.drive_score:>5.1f} | Sector: {r.sector} (#{r.sector_rank})"
            f"{leader_tag}{breakout_tag}{code33_tag}{warn_tag}"
        )
        print(
            f"   D: Uptrend={'PASS' if r.uptrend_template_pass else 'FAIL'} "
            f"(Close={r.close}, 50MA={r.sma_50}, 200MA={r.sma_200}, "
            f"Dist52wH={r.dist_from_52w_high_pct:.1f}%, 50d$Vol={_fmt_dvol(r.avg_dollar_vol_50)})"
        )
        rs6_s = str(r.rs_6m) if r.rs_6m is not None else "N/A"
        rs3_s = str(r.rs_3m) if r.rs_3m is not None else "N/A"
        print(
            f"   R: RS_12M={r.rs_rating} ({'PASS>=80' if r.rs_pass else 'LOW'}) | "
            f"RS_6M={rs6_s} | RS_3M={rs3_s} | 12M_Ret={r.return_12m_pct:+.1f}% | "
            f"RS_Line_NewHigh={r.rs_line_new_high}"
        )
        print(
            f"      RS_Trajectory=[{r.rs_trajectory}] | Trend={r.rs_trend}"
        )
        print(
            f"   V: MVP={r.mvp_status} | Inst_Acc_Days(20d)={r.inst_accumulation_days_20d}"
        )
        print(
            f"   E: EPS_YoY=[{_fmt_trend(r.eps_yoy_history)}] | "
            f"Sales_YoY=[{_fmt_trend(r.sales_yoy_history)}]"
        )
        margin_str = " -> ".join(f"{m:.1f}%" for m in r.margin_history) if r.margin_history else "N/A"
        print(
            f"      Margins=[{margin_str}] | Beats={r.recent_eps_beats} | "
            f"Code33={r.code_33} | Source={r.fundamentals_provider}"
        )
        print()

    if etf_rows:
        print("=" * 78)
        print(f"TOP 15 ETF / ETN PEER-GROUP LEADERS (Isolated Pool: {len(etf_rows):,} eligible ETFs/ETNs)")
        print("=" * 78)
        for idx, e in enumerate(etf_rows[:15], start=1):
            print(
                f"#{idx:<2} {e['ticker']:<7} | RS_12M={e['rs_rating']:>2} | "
                f"RS_6M={str(e.get('rs_6m', 'N/A')):>3} | RS_3M={str(e.get('rs_3m', 'N/A')):>3} | "
                f"Close={e['close']:>7.2f} | 50d$Vol={_fmt_dvol(e['avg_dollar_vol_50']):>7} | "
                f"Uptrend={'PASS' if e['uptrend_template_pass'] else 'FAIL':<4} | "
                f"Trend={e.get('rs_trend', 'Neutral'):<17} | [{e.get('rs_trajectory', '')}]"
            )
        print()


def export_csv(results: List[StockScreenResult], output_path: Path) -> None:
    rows = [
        {
            "ticker": r.ticker,
            "peer_pool": r.peer_pool,
            "drive_score": r.drive_score,
            "sector": r.sector,
            "sector_rank": r.sector_rank,
            "is_sector_leader": r.is_sector_leader,
            "close": r.close,
            "avg_dollar_vol_50": int(r.avg_dollar_vol_50),
            "high_52w": r.high_52w,
            "dist_from_52w_high_pct": r.dist_from_52w_high_pct,
            "uptrend_template_pass": r.uptrend_template_pass,
            "rs_rating": r.rs_rating,
            "rs_6m": r.rs_6m,
            "rs_3m": r.rs_3m,
            "rs_1w_ago": r.rs_1w_ago,
            "rs_2w_ago": r.rs_2w_ago,
            "rs_1m_ago": r.rs_1m_ago,
            "rs_3m_ago": r.rs_3m_ago,
            "rs_delta_1w": r.rs_delta_1w,
            "rs_delta_1m": r.rs_delta_1m,
            "rs_trend": r.rs_trend,
            "rs_trajectory": r.rs_trajectory,
            "rs_line_new_high": r.rs_line_new_high,
            "return_12m_pct": r.return_12m_pct,
            "prior_gain_pct": r.prior_gain_pct,
            "mvp_status": r.mvp_status,
            "inst_accumulation_days_20d": r.inst_accumulation_days_20d,
            "breakout_volume_surge": r.breakout_volume_surge,
            "latest_eps_yoy_pct": r.latest_eps_yoy_pct,
            "latest_sales_yoy_pct": r.latest_sales_yoy_pct,
            "eps_yoy_history": _fmt_trend(r.eps_yoy_history),
            "sales_yoy_history": _fmt_trend(r.sales_yoy_history),
            "margin_history": " -> ".join(f"{m:.1f}%" for m in r.margin_history),
            "code_33": r.code_33,
            "recent_eps_beats": r.recent_eps_beats,
            "fundamentals_provider": r.fundamentals_provider,
        }
        for r in results
    ]
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved screening results ({len(rows)} rows) to: {output_path}")


def export_all_technicals_csv(tech_rows: List[Dict[str, Any]], output_path: Path) -> None:
    rows = [
        {
            "ticker": r["ticker"],
            "peer_pool": r.get("peer_pool", "INSTITUTIONAL_STOCK"),
            "tech_score": r["tech_score"],
            "uptrend_template_pass": r["uptrend_template_pass"],
            "rs_rating": r["rs_rating"],
            "rs_6m": r.get("rs_6m"),
            "rs_3m": r.get("rs_3m"),
            "rs_pass": r["rs_pass"],
            "rs_1w_ago": r.get("rs_1w_ago"),
            "rs_2w_ago": r.get("rs_2w_ago"),
            "rs_1m_ago": r.get("rs_1m_ago"),
            "rs_3m_ago": r.get("rs_3m_ago"),
            "rs_delta_1w": r.get("rs_delta_1w"),
            "rs_delta_1m": r.get("rs_delta_1m"),
            "rs_trend": r.get("rs_trend", "Neutral"),
            "rs_trajectory": r.get("rs_trajectory", ""),
            "rs_line_new_high": r["rs_line_new_high"],
            "close": r["close"],
            "avg_vol_50": int(r["avg_vol_50"]),
            "avg_dollar_vol_50": int(r["avg_dollar_vol_50"]),
            "high_52w": r["high_52w"],
            "dist_from_52w_high_pct": r["dist_from_52w_high_pct"],
            "sma_50": r["sma_50"],
            "sma_200": r["sma_200"],
            "return_12m_pct": r["return_12m_pct"],
            "prior_gain_pct": r["prior_gain_pct"],
            "mvp_status": r["mvp_status"],
            "inst_accumulation_days_20d": r["inst_accumulation_days_20d"],
            "breakout_volume_surge": r["breakout_volume_surge"],
        }
        for r in tech_rows
    ]
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved technical/RS pool results ({len(rows)} rows) to: {output_path}")


def export_rs_history_csv(
    rs_panels_by_pool: Dict[str, Dict[str, pd.DataFrame]],
    tickers_by_pool: Dict[str, List[str]],
    output_path: Path,
    days: int = 60,
) -> None:
    """Export daily rolling Rank-of-Ranks RS curves (12M, 6M, 3M) for tracked stocks & ETFs."""
    records: List[Dict[str, Any]] = []
    for pool_name, tickers in tickers_by_pool.items():
        panels = rs_panels_by_pool.get(pool_name, {})
        p12 = panels.get("12m", pd.DataFrame())
        p6 = panels.get("6m", pd.DataFrame())
        p3 = panels.get("3m", pd.DataFrame())
        if p12.empty:
            continue

        tail_dates = p12.index[-days:] if days > 0 else p12.index
        for t in tickers:
            if t not in p12.columns:
                continue
            s12 = p12.loc[tail_dates, t]
            s6 = p6.loc[tail_dates, t] if (not p6.empty and t in p6.columns) else pd.Series(index=tail_dates, dtype=float)
            s3 = p3.loc[tail_dates, t] if (not p3.empty and t in p3.columns) else pd.Series(index=tail_dates, dtype=float)
            for dt in tail_dates:
                v12 = s12.loc[dt]
                if pd.isna(v12):
                    continue
                v6 = s6.loc[dt]
                v3 = s3.loc[dt]
                d_str = dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt)[:10]
                records.append({
                    "date": d_str,
                    "ticker": t,
                    "peer_pool": pool_name,
                    "rs_12m": int(round(float(v12))),
                    "rs_6m": int(round(float(v6))) if pd.notna(v6) else None,
                    "rs_3m": int(round(float(v3))) if pd.notna(v3) else None,
                })

    pd.DataFrame(records).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved rolling RS trajectory history ({len(records):,} daily points) to: {output_path}")


def export_markdown_summary(
    market: MarketTimingResult,
    results: List[StockScreenResult],
    output_path: Path,
    universe_stats: Optional[Dict[str, Any]] = None,
    stock_pool_rows: Optional[List[Dict[str, Any]]] = None,
    etf_rows: Optional[List[Dict[str, Any]]] = None,
    top_n: int = 50,
) -> None:
    lines: List[str] = [
        "## DRIVE Momentum Stock Screener Report (v2 — Rank-of-Ranks RS Edition)",
        "",
        f"### Market Timing (`{market.benchmark}` as of {market.as_of_date}): **{market.status_label}**",
        f"- **Close**: `{market.close}` | **20-SMA**: `{market.sma_20}` ({'Above' if market.above_sma_20 else 'Below'})",
        f"- **Distribution Days (1M)**: `{market.distribution_days_1m}/4` | **FTD**: `{'Yes (' + str(market.ftd_date) + ')' if market.ftd_detected else 'No'}` | **MACD Bullish**: `{'Yes' if market.macd_bullish else 'No'}`",
        "",
    ]

    if universe_stats:
        lines.extend([
            "### 4-Pillar Rank-of-Ranks Screening Funnel",
            f"- **Universe**: {universe_stats['universe_label']}",
            f"- **Pillar 1 — Independent Peer Pools** (Close >= `${universe_stats['min_price']:g}`, 50d Avg $Vol >= `{_fmt_dvol(universe_stats['min_dollar_vol'])}`):",
            f"  - **Pool 1 — Institutional Stocks**: `{universe_stats['stock_pool_count']:,}` (`{universe_stats['uptrend_pass_count']:,}` Uptrend PASS | `{universe_stats['uptrend_and_rs80_count']:,}` Uptrend + RS>=80 | `{universe_stats['stepdown_warning_count']:,}` Step-Down Warnings)",
            f"  - **Pool 2 — ETFs / ETNs**: `{universe_stats['etf_pool_count']:,}` (`{universe_stats['etf_uptrend_and_rs80_count']:,}` Uptrend + RS>=80)",
            f"  - **Pool 3 — Excluded (Unrated)**: `{universe_stats['excluded_total_count']:,}` (`{universe_stats['excluded_spac_count']:,}` SPACs + `{universe_stats['excluded_liquidity_count']:,}` Low-Price / Illiquid)",
            f"- **Pillars 2–4 — Rank-of-Ranks RS**: 12M (`1M/2M/3M=50%`, `6M/9M/12M=50%`), 6M (`1W/2W/1M=50%`, `2M/3M/6M=50%`), 3M (`1W/2W/1M=65%`, `2M/3M=35%`) | **Enriched Finalists**: `{universe_stats['fundamentals_count']:,}` | **Runtime**: `{universe_stats['elapsed_seconds']}s`",
            "",
        ])

    display_results = results[:top_n] if top_n > 0 else results
    lines.extend([
        f"### Top {len(display_results)} Institutional Stock DRIVE Candidates",
        "",
        "| # | Ticker | Score | Sector | Close | 50d $Vol | RS 12M/6M/3M | RS Trajectory (12M) | RS Trend | MVP | EPS YoY | Sales YoY | Tags |",
        "|---:|:---|---:|:---|---:|---:|:---:|:---|:---|:---|---:|---:|:---|",
    ])

    for rank, r in enumerate(display_results, start=1):
        tags = []
        if r.is_sector_leader:
            tags.append("Leader #1")
        if r.breakout_volume_surge:
            tags.append("Breakout Vol")
        if r.code_33:
            tags.append("Code 33")
        if r.rs_line_new_high:
            tags.append("RS New High")
        eps_s = f"{r.latest_eps_yoy_pct:+.1f}%" if r.latest_eps_yoy_pct is not None else "N/A"
        sales_s = f"{r.latest_sales_yoy_pct:+.1f}%" if r.latest_sales_yoy_pct is not None else "N/A"
        mvp_short = r.mvp_status.split(" ")[0]
        rs_triple = f"{r.rs_rating}/{r.rs_6m if r.rs_6m is not None else '-'}/{r.rs_3m if r.rs_3m is not None else '-'}"
        lines.append(
            f"| {rank} | **{r.ticker}** | {r.drive_score:.1f} | {r.sector} (#{r.sector_rank}) | "
            f"{r.close:.2f} | {_fmt_dvol(r.avg_dollar_vol_50)} | `{rs_triple}` | `{r.rs_trajectory}` | "
            f"{r.rs_trend} | {mvp_short} | {eps_s} | {sales_s} | {', '.join(tags)} |"
        )

    # Pillar 4 highlight: Top former leaders currently flashing Step-Down Warning
    if stock_pool_rows:
        stepdowns = [
            r for r in stock_pool_rows
            if r.get("rs_trend") == "Step-Down Warning" and (r.get("rs_1m_ago") or 0) >= 85
        ]
        stepdowns.sort(key=lambda r: (r.get("rs_1m_ago") or 0) - r["rs_rating"], reverse=True)
        if stepdowns:
            lines.extend([
                "",
                "### Pillar 4 Alert: Former Leaders Showing RS Step-Down (Top 15)",
                "",
                "| Ticker | Close | 50d $Vol | 12M Ret | RS 12M/6M/3M | Rolling RS Trajectory (12M) | 1M Delta |",
                "|:---|---:|---:|---:|:---:|:---|---:|",
            ])
            for r in stepdowns[:15]:
                rs_triple = f"{r['rs_rating']}/{r.get('rs_6m', '-')}/{r.get('rs_3m', '-')}"
                d1m = r.get("rs_delta_1m")
                d1m_s = f"{d1m:+d}" if d1m is not None else "N/A"
                lines.append(
                    f"| **{r['ticker']}** | {r['close']:.2f} | {_fmt_dvol(r['avg_dollar_vol_50'])} | "
                    f"{r['return_12m_pct']:+.1f}% | `{rs_triple}` | `{r.get('rs_trajectory', '')}` | {d1m_s} |"
                )

    # Pillar 1 highlight: Isolated ETF / ETN peer-group leaders
    if etf_rows:
        lines.extend([
            "",
            f"### Pool 2: Top 15 ETF / ETN Peer-Group Leaders (out of {len(etf_rows):,} eligible ETFs/ETNs)",
            "",
            "| # | Ticker | Close | 50d $Vol | Uptrend | RS 12M/6M/3M | Rolling RS Trajectory (12M) | RS Trend | 12M Ret |",
            "|---:|:---|---:|---:|:---:|:---:|:---|:---|---:|",
        ])
        for idx, e in enumerate(etf_rows[:15], start=1):
            rs_triple = f"{e['rs_rating']}/{e.get('rs_6m', '-')}/{e.get('rs_3m', '-')}"
            lines.append(
                f"| {idx} | **{e['ticker']}** | {e['close']:.2f} | {_fmt_dvol(e['avg_dollar_vol_50'])} | "
                f"{'PASS' if e['uptrend_template_pass'] else 'FAIL'} | `{rs_triple}` | "
                f"`{e.get('rs_trajectory', '')}` | {e.get('rs_trend', 'Neutral')} | {e['return_12m_pct']:+.1f}% |"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Markdown summary to: {output_path}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated DRIVE Momentum Stock Screening Framework (v2 - Full US Market + Rank-of-Ranks RS)"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run offline with built-in synthetic demo data.",
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Fetch live market data from free financial providers.",
    )
    parser.add_argument(
        "--universe",
        choices=["us_all", "sp500", "nasdaq100", "default10"],
        default="us_all",
        help="Built-in universe for --live mode (default: us_all = Full US Stocks + ETFs/ETNs).",
    )
    parser.add_argument(
        "--no-etfs",
        action="store_true",
        help="Skip downloading the separate ETF/ETN peer pool in us_all mode.",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default=None,
        help="Optional comma-separated ticker list (overrides --universe).",
    )
    parser.add_argument(
        "--tickers-file",
        type=Path,
        default=None,
        help="Optional text file with one ticker per line (overrides --universe).",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="SPY",
        help="Market benchmark ticker for Market Timing & RS Line (default: SPY).",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=None,
        help="Minimum closing price for institutional/ETF pools (default: 5.0 for market universes, 0 for custom lists).",
    )
    parser.add_argument(
        "--min-dollar-vol",
        type=float,
        default=None,
        help="Minimum 50-day average dollar volume in USD (default: 5000000 for market universes, 0 for custom lists).",
    )
    parser.add_argument(
        "--min-avg-vol",
        type=float,
        default=0.0,
        help="Optional minimum 50-day average share volume filter (default: 0, dollar volume is primary).",
    )
    parser.add_argument(
        "--max-fundamentals",
        type=int,
        default=120,
        help="Max top institutional stock finalists to enrich with multi-quarter fundamentals in Stage 2 (0 = all, default: 120).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Ticker batch size for yfinance OHLCV downloads (default: 200).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Concurrent worker threads for Stage 2 fundamental fetching (default: 5).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=50,
        help="Max stocks to display in console report and Markdown summary (0 = all, default: 50).",
    )
    parser.add_argument(
        "--fundamentals-provider",
        choices=["auto", "yfinance", "yahooquery", "alpha_vantage", "finnhub"],
        default="auto",
        help="Free provider for multi-quarter EPS/revenue history (default: auto).",
    )
    parser.add_argument(
        "--av-key",
        type=str,
        default=os.environ.get("ALPHAVANTAGE_API_KEY"),
        help="Optional free Alpha Vantage API key (or set ALPHAVANTAGE_API_KEY).",
    )
    parser.add_argument(
        "--finnhub-key",
        type=str,
        default=os.environ.get("FINNHUB_API_KEY"),
        help="Optional free Finnhub API key (or set FINNHUB_API_KEY).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("drive_screening_results.csv"),
        help="Output CSV file path for enriched institutional stock DRIVE results.",
    )
    parser.add_argument(
        "--all-technicals-output",
        type=Path,
        default=None,
        help="Optional CSV path to export Stage 1 Rank-of-Ranks RS & technicals for ALL eligible institutional stocks.",
    )
    parser.add_argument(
        "--etf-output",
        type=Path,
        default=None,
        help="Optional CSV path to export isolated ETF/ETN peer-group Rank-of-Ranks RS rankings.",
    )
    parser.add_argument(
        "--rs-history-output",
        type=Path,
        default=None,
        help="Optional CSV path to export daily rolling RS trajectories (12M, 6M, 3M) for top stocks & ETFs.",
    )
    parser.add_argument(
        "--rs-history-days",
        type=int,
        default=60,
        help="Number of recent trading days to include in --rs-history-output (default: 60).",
    )
    parser.add_argument(
        "--markdown-summary",
        type=Path,
        default=None,
        help="Optional Markdown summary file path (e.g. for GitHub Actions Job Summary).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.demo:
        bench_df, stock_data, fundamentals = generate_demo_data()
        market, results = run_drive_screener(
            stock_data=stock_data,
            benchmark_df=bench_df,
            fundamentals=fundamentals,
            benchmark_name="SPY_DEMO",
        )
        print_report(market, results, top_n=args.top)
        export_csv(results, args.output)
        if args.markdown_summary:
            export_markdown_summary(market, results, args.markdown_summary, top_n=args.top)
        return

    tickers, asset_classes, excluded_spac_count, universe_label, is_custom = resolve_universe(
        universe=args.universe,
        tickers_arg=args.tickers,
        tickers_file=args.tickers_file,
        include_etfs=(not args.no_etfs),
    )
    min_price = args.min_price if args.min_price is not None else (0.0 if is_custom else 5.0)
    min_dollar_vol = args.min_dollar_vol if args.min_dollar_vol is not None else (0.0 if is_custom else 5_000_000.0)

    print(
        f"[Init] Resolved universe: {universe_label} "
        f"({len(tickers):,} downloadable tickers; {excluded_spac_count:,} SPACs pre-excluded)",
        file=sys.stderr,
        flush=True,
    )

    market, results, stock_pool_rows, etf_pool_rows, rs_panels_by_pool, stats = run_two_stage_live_screener(
        tickers=tickers,
        asset_classes=asset_classes,
        excluded_spac_count=excluded_spac_count,
        universe_label=universe_label,
        benchmark=args.benchmark,
        provider=args.fundamentals_provider,
        av_api_key=args.av_key,
        finnhub_api_key=args.finnhub_key,
        batch_size=args.batch_size,
        min_price=min_price,
        min_dollar_vol=min_dollar_vol,
        min_avg_vol=args.min_avg_vol,
        max_fundamentals=args.max_fundamentals,
        workers=args.workers,
    )
    print_report(market, results, universe_stats=stats, etf_rows=etf_pool_rows, top_n=args.top)
    export_csv(results, args.output)

    if args.all_technicals_output and stock_pool_rows:
        export_all_technicals_csv(stock_pool_rows, args.all_technicals_output)

    if args.etf_output and etf_pool_rows:
        export_all_technicals_csv(etf_pool_rows, args.etf_output)

    if args.rs_history_output:
        # Track top enriched stock finalists + top 30 step-down alerts + top 50 ETF leaders
        tracked_stocks = list(dict.fromkeys(
            [r.ticker for r in results]
            + [
                r["ticker"]
                for r in stock_pool_rows
                if r.get("rs_trend") == "Step-Down Warning"
            ][:30]
        ))
        tracked_etfs = [e["ticker"] for e in etf_pool_rows[:50]]
        export_rs_history_csv(
            rs_panels_by_pool=rs_panels_by_pool,
            tickers_by_pool={
                "INSTITUTIONAL_STOCK": tracked_stocks,
                "ETF_ETN": tracked_etfs,
            },
            output_path=args.rs_history_output,
            days=args.rs_history_days,
        )

    if args.markdown_summary:
        export_markdown_summary(
            market,
            results,
            args.markdown_summary,
            universe_stats=stats,
            stock_pool_rows=stock_pool_rows,
            etf_rows=etf_pool_rows,
            top_n=args.top,
        )


if __name__ == "__main__":
    main()
