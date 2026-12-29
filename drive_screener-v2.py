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
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from gics_taxonomy import (
    GICS_INDUSTRY_GROUPS,
    GICS_SECTORS,
    GICS_SUB_INDUSTRIES,
    GicsClassification,
    from_gics_code,
    map_text_to_gics,
    resolve_gics_classification,
)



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
    expired_dist_days: int = 0
    power_trend: bool = False
    dist_window_days: int = 25


@dataclass
class StockFundamentals:
    ticker: str
    sector: str = "Unknown"
    industry: str = "Unknown"
    gics_industry_group: str = "Unknown"
    gics_code: str = ""
    eps_yoy_quarters: List[float] = field(default_factory=list)       # oldest -> newest (%)
    sales_yoy_quarters: List[float] = field(default_factory=list)     # oldest -> newest (%)
    margin_quarters: List[float] = field(default_factory=list)        # oldest -> newest (%)
    quarter_labels: List[str] = field(default_factory=list)           # e.g. ["2025-12-31", ...]
    annual_eps_growth_2_3y: Optional[float] = None                    # (%)
    forward_eps_growth_1_2y: Optional[float] = None                   # (%)
    recent_eps_beats: int = 0
    latest_eps_surprise_pct: Optional[float] = None
    eps_turnaround: bool = False
    eps_low_base_skipped: bool = False
    days_to_earnings: Optional[int] = None
    earnings_soon: bool = False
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
    industry: str = "Unknown"
    gics_industry_group: str = "Unknown"
    gics_code: str = ""
    industry_group_rank: int = 0
    industry_stock_rank: int = 0
    is_industry_leader: bool = False
    peer_pool: str = "INSTITUTIONAL_STOCK"
    avg_dollar_vol_50: float = 0.0
    sma_150: float = 0.0
    low_52w: float = 0.0
    above_52w_low_pct: float = 0.0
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
    rs_new_high_before_price: bool = False
    fip_id: Optional[float] = None
    fip_label: str = "N/A"
    atr_pct: float = 0.0
    range_10d_pct: float = 0.0
    vdu_ratio: float = 1.0
    vcp_tight: bool = False
    pocket_pivot: bool = False
    up_down_vol_ratio_50: float = 1.0
    ext_from_50ma_atr: float = 0.0
    ext_from_21ema_atr: float = 0.0
    is_extended: bool = False
    latest_eps_surprise_pct: Optional[float] = None
    eps_turnaround: bool = False
    days_to_earnings: Optional[int] = None
    earnings_soon: bool = False
    sma200_rising_days: int = 0
    sma200_slope_tier: str = "Weak (<1M)"
    sma200_slope_1m_pct: Optional[float] = None
    sma200_slope_3m_pct: Optional[float] = None


# ---------------------------------------------------------------------------
# D: Market Timing Gatekeeper (25d Dist Days w/ +5% Expiry, Day 4+ FTD, Power Trend)
# ---------------------------------------------------------------------------

def evaluate_market_timing(
    index_df: pd.DataFrame,
    benchmark: str = "SPY",
) -> MarketTimingResult:
    """
    Evaluate broader market direction using upgraded IBD / DRIVE rules:
      - Distribution Days (rolling 25 trading days):
          drop <= -0.20% on higher volume than prior session.
          Expires immediately if any subsequent close rallies >= +5.0% above that day's close.
      - Follow-Through Day (FTD — Day 4+ Rally Attempt):
          gain >= +1.25% on higher volume at least 4 trading days after the recent swing low,
          without undercutting that swing low.
      - Power Trend:
          Low > EMA(21) for >= 10 consecutive days, EMA(21) > SMA(50) for >= 5 consecutive days,
          SMA(50) rising, and current bar closing higher.
      - Sell Signal: >= 5 active (unexpired) Distribution Days in 25d OR close < 20-day SMA.
    """
    df = index_df.copy().sort_index()
    close = df["Close"].astype(float)
    vol = df["Volume"].astype(float)
    low = df["Low"].astype(float) if "Low" in df.columns else close
    open_ = df["Open"].astype(float) if "Open" in df.columns else close

    df["pct_chg"] = close.pct_change() * 100.0
    df["vol_up"] = vol > vol.shift(1)
    df["sma_20"] = close.rolling(20).mean()
    df["ema_21"] = close.ewm(span=21, adjust=False).mean()
    df["sma_50"] = close.rolling(50).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(macd.iloc[-1] > signal.iloc[-1])

    # Rolling 25-trading-day Distribution Days with +5% rally expiration
    recent_25 = df.tail(25)
    raw_dist_mask = (recent_25["pct_chg"] <= -0.20) & recent_25["vol_up"]
    active_dist_days = 0
    expired_dist_days = 0
    r25_closes = recent_25["Close"].astype(float).values
    for idx_pos in range(len(recent_25)):
        if not bool(raw_dist_mask.iloc[idx_pos]):
            continue
        dist_close = float(r25_closes[idx_pos])
        future_closes = r25_closes[idx_pos + 1 :]
        if len(future_closes) > 0 and float(np.max(future_closes)) >= dist_close * 1.05:
            expired_dist_days += 1
        else:
            active_dist_days += 1

    # Day 4+ Follow-Through Day detection after recent swing low (last 35 trading days)
    recent_35 = df.tail(35)
    ftd_detected = False
    ftd_date: Optional[str] = None
    if len(recent_35) >= 6:
        r35_lows = (
            recent_35["Low"].astype(float).values
            if "Low" in recent_35.columns
            else recent_35["Close"].astype(float).values
        )
        swing_low_pos = int(np.argmin(r35_lows[:-3]))  # low with >= 3 days after it
        swing_low_val = float(r35_lows[swing_low_pos])
        for pos in range(swing_low_pos + 4, len(recent_35)):
            # Check swing low wasn't undercut between swing_low_pos+1 and pos
            if float(np.min(r35_lows[swing_low_pos + 1 : pos + 1])) < swing_low_val:
                continue
            pct_i = float(recent_35["pct_chg"].iloc[pos])
            vol_up_i = bool(recent_35["vol_up"].iloc[pos])
            if pct_i >= 1.25 and vol_up_i:
                ftd_detected = True
                dt_idx = recent_35.index[pos]
                ftd_date = str(dt_idx.date()) if hasattr(dt_idx, "date") else str(dt_idx)

    # IBD Power Trend check
    power_trend = False
    if len(df) >= 52 and pd.notna(df["sma_50"].iloc[-1]) and pd.notna(df["sma_50"].iloc[-2]):
        low_gt_ema21_10d = bool((low.tail(10) > df["ema_21"].tail(10)).all())
        ema21_gt_sma50_5d = bool((df["ema_21"].tail(5) > df["sma_50"].tail(5)).all())
        sma50_rising = bool(float(df["sma_50"].iloc[-1]) > float(df["sma_50"].iloc[-2]))
        up_close = bool(float(close.iloc[-1]) >= float(open_.iloc[-1]) or float(df["pct_chg"].iloc[-1]) > 0)
        power_trend = low_gt_ema21_10d and ema21_gt_sma50_5d and sma50_rising and up_close

    latest_close = float(close.iloc[-1])
    latest_sma20 = float(df["sma_20"].iloc[-1])
    above_sma20 = latest_close >= latest_sma20

    sell_signal_on = (active_dist_days >= 5) or (not above_sma20)
    buy_window_open = (not sell_signal_on) and (ftd_detected or macd_bullish or power_trend)

    if power_trend and buy_window_open:
        status_label = "POWER TREND (BUY WINDOW OPEN)"
    elif buy_window_open:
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
        distribution_days_1m=active_dist_days,
        buy_window_open=buy_window_open,
        sell_signal_on=sell_signal_on,
        status_label=status_label,
        expired_dist_days=expired_dist_days,
        power_trend=power_trend,
        dist_window_days=25,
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
    """
    Compute upgraded D, R, and V quantitative signals:
      - D: Full Minervini Stage 2 Trend Template (50/150/200 MAs, >=30% above 52W low, <=25% off 52W high)
      - R: RS Line 52W new high, Blue Dot (RSNHBP), Frog-in-the-Pan smoothness (Information Discreteness)
      - V: MVP (Ants), VCP tightness & Volume Dry-Up, Pocket Pivot, 50d Up/Down Vol Ratio,
           and ATR extension risk guardrail from 50MA / 21EMA
    """
    required_cols = {"Close", "High", "Volume"}
    if not required_cols.issubset(stock_df.columns):
        raise ValueError(f"{ticker}: missing required OHLCV columns")

    cols_to_keep = ["Close", "High", "Volume"] + (["Low"] if "Low" in stock_df.columns else [])
    df = stock_df[cols_to_keep].dropna().sort_index()
    if len(df) < 221:
        raise ValueError(f"{ticker}: need at least 221 trading days, got {len(df)}")

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float) if "Low" in df.columns else close
    vol = df["Volume"].astype(float)

    sma_10 = close.rolling(10).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    sma_50 = close.rolling(50).mean()
    sma_150 = close.rolling(150).mean()
    sma_200 = close.rolling(200).mean()
    vol_50 = vol.rolling(50).mean()

    latest_close = float(close.iloc[-1])
    latest_low = float(low.iloc[-1])
    latest_sma10 = float(sma_10.iloc[-1])
    latest_ema21 = float(ema_21.iloc[-1])
    latest_sma50 = float(sma_50.iloc[-1])
    latest_sma150 = float(sma_150.iloc[-1])
    latest_sma200 = float(sma_200.iloc[-1])
    prev_sma50 = float(sma_50.iloc[-21])
    prev_sma200 = float(sma_200.iloc[-21])

    if (
        latest_close <= 0
        or pd.isna(latest_sma50)
        or pd.isna(latest_sma150)
        or pd.isna(latest_sma200)
        or pd.isna(prev_sma50)
        or pd.isna(prev_sma200)
    ):
        raise ValueError(f"{ticker}: invalid price or moving average values")

    window_52w = min(252, len(df))
    high_52w = float(high.tail(window_52w).max())
    low_52w = float(low.tail(window_52w).min())
    if high_52w <= 0 or pd.isna(high_52w) or low_52w <= 0 or pd.isna(low_52w):
        raise ValueError(f"{ticker}: invalid 52-week range")
    dist_52w_pct = ((high_52w - latest_close) / high_52w) * 100.0
    above_52w_low_pct = ((latest_close - low_52w) / low_52w) * 100.0

    # SMA200 slope duration: count consecutive trading days with strictly rising SMA200 (+ve slope)
    sma200_diff = sma_200.diff().dropna()
    sma200_rising_days = 0
    for val in reversed(sma200_diff.values):
        if float(val) > 0:
            sma200_rising_days += 1
        else:
            break

    sma200_slope_1m_pct: Optional[float] = (
        round(((latest_sma200 / prev_sma200) - 1.0) * 100.0, 2) if prev_sma200 > 0 else None
    )
    sma200_slope_3m_pct: Optional[float] = None
    if len(sma_200) >= 64 and not pd.isna(sma_200.iloc[-63]) and float(sma_200.iloc[-63]) > 0:
        sma200_slope_3m_pct = round(((latest_sma200 / float(sma_200.iloc[-63])) - 1.0) * 100.0, 2)

    if sma200_rising_days >= 84:
        sma200_slope_tier = "Ideal (4M+)"
    elif sma200_rising_days >= 63:
        sma200_slope_tier = "Ideal (3M+)"
    elif sma200_rising_days >= 21:
        sma200_slope_tier = "Pass (1M+)"
    else:
        sma200_slope_tier = "Weak (<1M)"

    # Minervini Full Stage 2 Trend Template (8 price/MA checks including >=1M +ve SMA200 slope)
    c1_above_150_200 = (latest_close > latest_sma150) and (latest_close > latest_sma200)
    c2_150_above_200 = latest_sma150 > latest_sma200
    c3_mas_rising = (latest_sma200 > prev_sma200) and (latest_sma50 > prev_sma50)
    c4_50_above_150_200 = (latest_sma50 > latest_sma150) and (latest_sma50 > latest_sma200)
    c5_above_50 = latest_close > latest_sma50
    c6_above_52w_low_30 = above_52w_low_pct >= 30.0
    c7_near_52w_high_25 = dist_52w_pct <= 25.0
    c8_sma200_slope_1m = (sma200_rising_days >= 21) and (latest_sma200 > prev_sma200)

    uptrend_checks = {
        "price_above_150_200ma": c1_above_150_200,
        "ma150_above_ma200": c2_150_above_200,
        "mas_trending_up": c3_mas_rising,
        "ma50_above_150_200ma": c4_50_above_150_200,
        "price_above_50ma": c5_above_50,
        "at_least_30pct_above_52w_low": c6_above_52w_low_30,
        "within_25pct_of_52w_high": c7_near_52w_high_25,
        "sma200_slope_up_1m": c8_sma200_slope_1m,
    }
    uptrend_pass = all(uptrend_checks.values())

    # Standard 50-day Total Up/Down Volume Ratio (Sum Up Vol / Sum Down Vol)
    last_50 = df.tail(51).copy()
    last_50["ret"] = last_50["Close"].pct_change()
    last_50 = last_50.iloc[1:]
    up_vol_sum = float(last_50.loc[last_50["ret"] > 0, "Volume"].sum())
    down_vol_sum = float(last_50.loc[last_50["ret"] < 0, "Volume"].sum())
    if down_vol_sum > 0:
        up_down_vol_ratio_50 = round(up_vol_sum / down_vol_sum, 2)
    else:
        up_down_vol_ratio_50 = 9.99 if up_vol_sum > 0 else 1.0
    up_vol_gt_down = up_down_vol_ratio_50 > 1.0

    # 12M return & prior gain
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

    # R: RS Line 52W New High & Blue Dot (RS Line New High Before Price New High)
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
    rs_new_high_before_price = bool(
        rs_line_new_high and (2.0 <= dist_52w_pct <= 25.0)
    )

    # R: Frog-in-the-Pan Information Discreteness (Da, Gurun & Warachka 2014) over t-12..t-2
    fip_id: Optional[float] = None
    fip_label = "N/A"
    if len(close) >= 180:
        fip_start = max(0, len(close) - 252)
        fip_end = len(close) - 21  # skip most recent month
        if fip_end - fip_start >= 150:
            fip_slice = close.iloc[fip_start:fip_end]
            pret = (float(fip_slice.iloc[-1]) / float(fip_slice.iloc[0])) - 1.0
            daily_fip_rets = fip_slice.pct_change().dropna()
            if len(daily_fip_rets) > 0:
                pct_pos = float((daily_fip_rets > 0).mean())
                pct_neg = float((daily_fip_rets < 0).mean())
                sign_pret = 1.0 if pret >= 0 else -1.0
                fip_id = round(sign_pret * (pct_neg - pct_pos), 3)
                if fip_id <= -0.05:
                    fip_label = "Smooth"
                elif fip_id <= 0.05:
                    fip_label = "Mixed"
                else:
                    fip_label = "Discrete"

    # V: ATR(14), ATR(10), ATR(50) for VCP tightness and Extension Guardrail
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_10 = float(tr.rolling(10).mean().iloc[-1])
    atr_14 = float(tr.rolling(14).mean().iloc[-1])
    atr_50 = float(tr.rolling(50).mean().iloc[-1])
    atr_pct = round((atr_14 / latest_close) * 100.0, 2) if (latest_close > 0 and pd.notna(atr_14)) else 0.0

    # VCP Tightness & Volume Dry-Up (VDU) proxy
    high_10d = float(high.tail(10).max())
    low_10d = float(low.tail(10).min())
    range_10d_pct = round(((high_10d - low_10d) / low_10d) * 100.0, 2) if low_10d > 0 else 99.0
    latest_vol = float(vol.iloc[-1])
    latest_vol10 = float(vol.tail(10).mean())
    latest_vol50 = float(vol_50.iloc[-1]) if pd.notna(vol_50.iloc[-1]) else 0.0
    vdu_ratio = round(latest_vol10 / latest_vol50, 2) if latest_vol50 > 0 else 1.0
    vcp_tight = bool(
        uptrend_pass
        and pd.notna(atr_10)
        and pd.notna(atr_50)
        and atr_10 < atr_50
        and atr_pct <= 4.5
        and range_10d_pct <= 10.0
        and vdu_ratio <= 0.80
    )

    # V: Pocket Pivot (Gil Morales & Chris Kacher exact rule)
    pocket_pivot = False
    if len(df) >= 12 and pd.notna(latest_sma10) and latest_sma10 > 0:
        is_up_day = latest_close > float(close.iloc[-2])
        if is_up_day and latest_close > latest_sma50 and latest_sma50 > latest_sma200:
            prior_10 = df.iloc[-12:-1].copy()
            prior_10["ret"] = prior_10["Close"].pct_change()
            prior_10 = prior_10.iloc[1:]  # exactly 10 prior trading sessions
            down_vols = prior_10.loc[prior_10["ret"] < 0, "Volume"]
            max_down_vol = float(down_vols.max()) if not down_vols.empty else 0.0
            not_extended_10ma = latest_close <= 1.05 * latest_sma10
            near_support = (latest_low <= 1.03 * latest_sma10) or (latest_low <= 1.03 * latest_sma50)
            pocket_pivot = bool(
                max_down_vol > 0
                and latest_vol > max_down_vol
                and not_extended_10ma
                and near_support
            )

    # V: Extension Risk Control (ATR multiples from 50-day SMA & 21-day EMA)
    if pd.notna(atr_14) and atr_14 > 0:
        ext_from_50ma_atr = round((latest_close - latest_sma50) / atr_14, 2)
        ext_from_21ema_atr = round((latest_close - latest_ema21) / atr_14, 2)
    else:
        ext_from_50ma_atr = 0.0
        ext_from_21ema_atr = 0.0
    is_extended = bool(ext_from_50ma_atr > 5.0 or ext_from_21ema_atr > 3.5)

    mvp_status, mvp_details = compute_mvp_indicator(df)

    last_20 = df.tail(20).copy()
    last_20["ret"] = last_20["Close"].pct_change()
    inst_acc_days = int(
        ((last_20["ret"] > 0) & (last_20["Volume"] >= 1.5 * vol_50.tail(20))).sum()
    )

    prior_20_high = float(high.iloc[-21:-1].max())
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
        "low_52w": round(low_52w, 2),
        "dist_from_52w_high_pct": round(dist_52w_pct, 2),
        "above_52w_low_pct": round(above_52w_low_pct, 2),
        "sma_50": round(latest_sma50, 2),
        "sma_150": round(latest_sma150, 2),
        "sma_200": round(latest_sma200, 2),
        "sma200_rising_days": sma200_rising_days,
        "sma200_slope_tier": sma200_slope_tier,
        "sma200_slope_1m_pct": sma200_slope_1m_pct,
        "sma200_slope_3m_pct": sma200_slope_3m_pct,
        "above_50ma": c5_above_50,
        "above_200ma": latest_close > latest_sma200,
        "is_52w_new_high": dist_52w_pct <= 1.0,
        "is_52w_new_low": above_52w_low_pct <= 1.0,
        "uptrend_template_pass": uptrend_pass,
        "uptrend_checks": uptrend_checks,
        "return_12m_pct": round(ret_12m_pct, 2),
        "rs_line_new_high": rs_line_new_high,
        "rs_new_high_before_price": rs_new_high_before_price,
        "fip_id": fip_id,
        "fip_label": fip_label,
        "prior_gain_pct": round(prior_gain_pct, 2),
        "mvp_status": mvp_status,
        "mvp_details": mvp_details,
        "up_vol_gt_down_vol": up_vol_gt_down,
        "up_down_vol_ratio_50": up_down_vol_ratio_50,
        "inst_accumulation_days_20d": inst_acc_days,
        "breakout_volume_surge": breakout_vol_surge,
        "atr_pct": atr_pct,
        "range_10d_pct": range_10d_pct,
        "vdu_ratio": vdu_ratio,
        "vcp_tight": vcp_tight,
        "pocket_pivot": pocket_pivot,
        "ext_from_50ma_atr": ext_from_50ma_atr,
        "ext_from_21ema_atr": ext_from_21ema_atr,
        "is_extended": is_extended,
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
    min_positive_base: float = 0.0,
) -> Tuple[List[str], List[float]]:
    """
    Given chronological (YYYY-MM-DD, value) quarterly observations (oldest -> newest),
    compute YoY % growth by matching each quarter to the prior year's same quarter
    (320 to 410 days earlier).

    Base-effect guardrail (`min_positive_base > 0`, e.g. 0.05 for EPS):
      - Skips pairs where prior-year base is <= 0 or < min_positive_base so near-zero
        or negative-to-positive turnarounds do not inject distorted +3000% YoY spikes.
    """
    labels, yoy_vals, _, _ = compute_yoy_growth_series_guarded(
        dated_values,
        max_quarters=max_quarters,
        min_positive_base=min_positive_base,
    )
    return labels, yoy_vals


def compute_yoy_growth_series_guarded(
    dated_values: List[Tuple[str, float]],
    max_quarters: int = 4,
    min_positive_base: float = 0.0,
) -> Tuple[List[str], List[float], bool, bool]:
    """
    Base-effect guarded YoY growth computation.
    Returns (labels, yoy_pct_list, latest_is_turnaround, low_base_skipped).
    """
    if len(dated_values) < 5:
        return [], [], False, False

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
    latest_turnaround = False
    low_base_skipped = False

    for i, (dt_curr, lbl_curr, val_curr) in enumerate(parsed):
        best_prev: Optional[float] = None
        best_diff = 999
        for j in range(i):
            days_diff = (dt_curr - parsed[j][0]).days
            if 320 <= days_diff <= 410 and abs(days_diff - 365) < best_diff:
                best_diff = abs(days_diff - 365)
                best_prev = parsed[j][2]
        if best_prev is None:
            continue

        is_latest_obs = i == len(parsed) - 1
        if min_positive_base > 0.0:
            if best_prev <= 0.0:
                if val_curr > 0.0 and is_latest_obs:
                    latest_turnaround = True
                low_base_skipped = True
                continue
            if best_prev < min_positive_base:
                low_base_skipped = True
                continue
            yoy = ((val_curr - best_prev) / best_prev) * 100.0
            # Cap extreme residual percentage outliers from small positive bases
            yoy = max(-200.0, min(500.0, yoy))
        else:
            if abs(best_prev) <= 1e-9:
                continue
            yoy = ((val_curr - best_prev) / abs(best_prev)) * 100.0

        labels.append(lbl_curr)
        yoy_vals.append(round(yoy, 1))

    return labels[-max_quarters:], yoy_vals[-max_quarters:], latest_turnaround, low_base_skipped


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


def _extract_latest_surprise_and_beats(eh: Any) -> Tuple[int, Optional[float]]:
    """Extract beat count (last 4 quarters) and latest EPS surprise % from earnings_history DataFrame."""
    if not isinstance(eh, pd.DataFrame) or eh.empty:
        return 0, None
    if not {"epsActual", "epsEstimate"}.issubset(eh.columns):
        return 0, None

    recent_eh = eh.dropna(subset=["epsActual", "epsEstimate"]).tail(4)
    if recent_eh.empty:
        return 0, None

    beats = int((recent_eh["epsActual"] > recent_eh["epsEstimate"]).sum())
    latest_surprise: Optional[float] = None
    last_row = recent_eh.iloc[-1]
    if "surprisePercent" in recent_eh.columns and pd.notna(last_row.get("surprisePercent")):
        try:
            sp = float(last_row["surprisePercent"])
            # Yahoo returns fractional (e.g. 0.142 for +14.2%)
            latest_surprise = round(sp * 100.0 if abs(sp) <= 5.0 else sp, 1)
        except (ValueError, TypeError):
            pass
    if latest_surprise is None:
        try:
            act = float(last_row["epsActual"])
            est = float(last_row["epsEstimate"])
            if abs(est) >= 0.05:
                latest_surprise = round(((act - est) / abs(est)) * 100.0, 1)
        except (ValueError, TypeError):
            pass
    return beats, latest_surprise


def _yf_call_with_retry(fn: Any, label: str = "yf", max_attempts: int = 3, base_delay: float = 1.2) -> Any:
    """Call a yfinance property/method with exponential backoff + jitter on transient/429 errors."""
    import random

    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_rate_limit = any(k in msg for k in ("429", "too many", "rate limit", "ratelimit", "crumb", "unauthorized"))
            if attempt >= max_attempts:
                break
            delay = base_delay * (2.2 ** (attempt - 1)) + random.uniform(0.15, 0.75)
            if is_rate_limit:
                delay = max(delay, 3.0 * attempt + random.uniform(0.3, 1.2))
            time.sleep(delay)
    if last_exc is not None:
        msg = str(last_exc).lower()
        if any(k in msg for k in ("429", "too many", "rate limit")):
            print(f"[WARN] yfinance rate-limited ({label}): {last_exc}", file=sys.stderr)
    return None


def fetch_fundamentals_yfinance(ticker: str, pace_sleep: bool = True) -> StockFundamentals:
    """
    Pull sector, granular industry, multi-quarter income statement metrics (with EPS base-effect
    guardrail), recent earnings surprise %, and upcoming earnings date risk from Yahoo Finance.
    Includes polite pacing and exponential backoff retries to reduce HTTP 429 throttling.
    """
    import random
    import yfinance as yf  # type: ignore

    if pace_sleep:
        time.sleep(random.uniform(0.35, 0.75))

    tk = yf.Ticker(ticker)
    info_raw = _yf_call_with_retry(lambda: tk.info or {}, label=f"{ticker}.info")
    info = info_raw if isinstance(info_raw, dict) else {}
    sector = info.get("sector") or "Unknown"
    industry = info.get("industry") or "Unknown"

    days_to_earnings: Optional[int] = None
    earnings_soon = False
    for ts_key in ("earningsTimestampStart", "earningsTimestamp"):
        raw_ts = info.get(ts_key)
        if raw_ts is not None:
            try:
                ts_val = float(raw_ts)
                if ts_val > 1e12:
                    ts_val /= 1000.0
                earn_dt = datetime.fromtimestamp(ts_val)
                delta_days = (earn_dt.date() - datetime.now().date()).days
                if 0 <= delta_days <= 90:
                    days_to_earnings = delta_days
                    earnings_soon = delta_days <= 7
                    break
            except (ValueError, TypeError, OSError):
                continue

    fund = StockFundamentals(
        ticker=ticker,
        sector=sector,
        industry=industry,
        days_to_earnings=days_to_earnings,
        earnings_soon=earnings_soon,
        provider_used="yfinance",
    )

    q_inc = _yf_call_with_retry(
        lambda: getattr(tk, "quarterly_income_stmt", None),
        label=f"{ticker}.q_inc",
    )
    if q_inc is None or getattr(q_inc, "empty", True):
        q_inc = _yf_call_with_retry(
            lambda: getattr(tk, "quarterly_financials", None),
            label=f"{ticker}.q_fin",
            max_attempts=2,
        )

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

        _, eps_yoy, eps_turn, eps_low_base = compute_yoy_growth_series_guarded(
            eps_series, max_quarters=4, min_positive_base=0.05
        )
        lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4, min_positive_base=0.0)
        fund.eps_yoy_quarters = eps_yoy
        fund.sales_yoy_quarters = rev_yoy
        fund.quarter_labels = lbls
        fund.eps_turnaround = eps_turn
        fund.eps_low_base_skipped = eps_low_base

    if not fund.eps_yoy_quarters and not fund.eps_turnaround:
        eps_g = info.get("earningsQuarterlyGrowth")
        if eps_g is not None:
            try:
                val = round(float(eps_g) * 100.0, 1)
                fund.eps_yoy_quarters = [max(-200.0, min(500.0, val))]
            except (ValueError, TypeError):
                pass
    if not fund.sales_yoy_quarters:
        rev_g = info.get("revenueGrowth")
        if rev_g is not None:
            try:
                fund.sales_yoy_quarters = [round(float(rev_g) * 100.0, 1)]
            except (ValueError, TypeError):
                pass

    eh = _yf_call_with_retry(
        lambda: getattr(tk, "earnings_history", None),
        label=f"{ticker}.earnings_history",
    )
    if eh is not None:
        try:
            beats, latest_surprise = _extract_latest_surprise_and_beats(eh)
            fund.recent_eps_beats = beats
            fund.latest_eps_surprise_pct = latest_surprise
        except Exception:
            pass

    return fund


def fetch_fundamentals_yahooquery(ticker: str) -> Optional[StockFundamentals]:
    """
    Pull sector, granular industry, multi-quarter income statements (base-effect guarded),
    and earnings surprise history using `yahooquery` (no API key required).
    """
    try:
        from yahooquery import Ticker as YQTicker  # type: ignore
    except ImportError:
        return None

    try:
        yq = YQTicker(ticker)
        sector = "Unknown"
        industry = "Unknown"
        try:
            prof = yq.asset_profile
            if isinstance(prof, dict):
                entry = prof.get(ticker) or prof.get(ticker.upper()) or {}
                if isinstance(entry, dict):
                    if entry.get("sector"):
                        sector = str(entry["sector"])
                    if entry.get("industry"):
                        industry = str(entry["industry"])
        except Exception:
            pass

        beats = 0
        latest_surprise: Optional[float] = None
        try:
            eh = yq.earning_history
            beats, latest_surprise = _extract_latest_surprise_and_beats(eh)
        except Exception:
            pass

        eps_yoy: List[float] = []
        rev_yoy: List[float] = []
        margins: List[float] = []
        lbls: List[str] = []
        eps_turn = False
        eps_low_base = False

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

                _, eps_yoy, eps_turn, eps_low_base = compute_yoy_growth_series_guarded(
                    eps_series, max_quarters=4, min_positive_base=0.05
                )
                lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4, min_positive_base=0.0)

        if sector != "Unknown" or industry != "Unknown" or eps_yoy or rev_yoy or margins or beats > 0 or eps_turn:
            return StockFundamentals(
                ticker=ticker,
                sector=sector,
                industry=industry,
                eps_yoy_quarters=eps_yoy,
                sales_yoy_quarters=rev_yoy,
                margin_quarters=margins[-4:],
                quarter_labels=lbls,
                recent_eps_beats=beats,
                latest_eps_surprise_pct=latest_surprise,
                eps_turnaround=eps_turn,
                eps_low_base_skipped=eps_low_base,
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


def _fmp_get_json(path: str, params: Dict[str, Any], api_key: str, timeout: float = 12.0) -> Any:
    """Perform a GET request against FinancialModelingPrep stable API."""
    import urllib.error
    import urllib.parse
    import urllib.request

    clean_key = (api_key or "").strip()
    q = {k: v for k, v in params.items() if v is not None}
    q["apikey"] = clean_key
    url = f"https://financialmodelingprep.com/stable/{path}?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "DRIVE-Momentum-Screener/2.3",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="ignore").strip()
            if clean_key:
                body = body.replace(clean_key, "***")
            body = body.replace("\n", " ")[:240]
        except Exception:
            body = ""
        detail = f"HTTP {exc.code}: {exc.reason}" + (f" | {body}" if body else "")
        raise RuntimeError(detail) from exc


def parse_fmp_fundamentals(
    ticker: str,
    income_rows: Optional[List[Dict[str, Any]]] = None,
    earnings_rows: Optional[List[Dict[str, Any]]] = None,
    profile_rows: Optional[List[Dict[str, Any]]] = None,
    today: Optional[date] = None,
) -> StockFundamentals:
    """Parse raw FinancialModelingPrep /stable/ JSON arrays into StockFundamentals."""
    ref_today = today or datetime.now(timezone.utc).date()

    # 1. Profile (sector / industry hint for MSCI GICS crosswalk)
    sector = "Unknown"
    industry = "Unknown"
    if isinstance(profile_rows, list) and profile_rows and isinstance(profile_rows[0], dict):
        p0 = profile_rows[0]
        if p0.get("sector"):
            sector = str(p0["sector"]).strip()
        if p0.get("industry"):
            industry = str(p0["industry"]).strip()

    # 2. Quarterly income statement -> EPS YoY, Sales YoY, Net Margin %, turnaround
    eps_series: List[Tuple[str, float]] = []
    rev_series: List[Tuple[str, float]] = []
    margins: List[Tuple[str, float]] = []
    if isinstance(income_rows, list):
        for row in income_rows:
            if not isinstance(row, dict):
                continue
            d = str(row.get("date", ""))[:10]
            if not d:
                continue
            eps_val = row.get("epsDiluted")
            if eps_val is None:
                eps_val = row.get("eps")
            if eps_val is not None:
                try:
                    eps_series.append((d, float(eps_val)))
                except (TypeError, ValueError):
                    pass
            rev_val = row.get("revenue")
            ni_val = row.get("netIncome")
            if rev_val is not None:
                try:
                    rev_f = float(rev_val)
                    rev_series.append((d, rev_f))
                    if ni_val is not None and rev_f > 0:
                        margins.append((d, round((float(ni_val) / rev_f) * 100.0, 1)))
                except (TypeError, ValueError):
                    pass

    margins.sort(key=lambda x: x[0])
    _, eps_yoy = compute_yoy_growth_series(eps_series, max_quarters=4)
    lbls, rev_yoy = compute_yoy_growth_series(rev_series, max_quarters=4)

    # Detect turnaround / low-base EPS distortion on latest comparable pair
    eps_turnaround = False
    eps_low_base_skipped = False
    eps_sorted = sorted(eps_series, key=lambda x: x[0])
    if len(eps_sorted) >= 5:
        latest_eps = eps_sorted[-1][1]
        yoy_eps = eps_sorted[-5][1]
        if yoy_eps <= 0 < latest_eps:
            eps_turnaround = True
        elif 0 < yoy_eps < 0.10 and latest_eps > yoy_eps:
            eps_low_base_skipped = True

    # 3. Earnings history -> Beats (last 4), latest surprise %, next earnings date
    beats = 0
    latest_surprise_pct: Optional[float] = None
    days_to_earnings: Optional[int] = None
    if isinstance(earnings_rows, list):
        past_reported: List[Tuple[str, float, Optional[float]]] = []
        future_dates: List[date] = []
        for row in earnings_rows:
            if not isinstance(row, dict):
                continue
            d_str = str(row.get("date", ""))[:10]
            if not d_str:
                continue
            try:
                d_obj = date.fromisoformat(d_str)
            except ValueError:
                continue
            act = row.get("epsActual")
            est = row.get("epsEstimated")
            if act is None:
                if d_obj >= ref_today:
                    future_dates.append(d_obj)
                continue
            try:
                act_f = float(act)
                est_f = float(est) if est is not None else None
                past_reported.append((d_str, act_f, est_f))
            except (TypeError, ValueError):
                continue

        if future_dates:
            days_to_earnings = (min(future_dates) - ref_today).days

        past_reported.sort(key=lambda x: x[0], reverse=True)
        for idx, (_, act_f, est_f) in enumerate(past_reported[:4]):
            if est_f is not None:
                if act_f > est_f:
                    beats += 1
                if idx == 0 and abs(est_f) > 1e-6:
                    latest_surprise_pct = round(((act_f - est_f) / abs(est_f)) * 100.0, 1)

    return StockFundamentals(
        ticker=ticker,
        sector=sector,
        industry=industry,
        eps_yoy_quarters=eps_yoy,
        sales_yoy_quarters=rev_yoy,
        margin_quarters=[m[1] for m in margins[-4:]],
        quarter_labels=lbls,
        recent_eps_beats=beats,
        latest_eps_surprise_pct=latest_surprise_pct,
        eps_turnaround=eps_turnaround,
        eps_low_base_skipped=eps_low_base_skipped,
        days_to_earnings=days_to_earnings,
        earnings_soon=(days_to_earnings is not None and 0 <= days_to_earnings <= 14),
        provider_used="fmp",
    )


def fetch_fundamentals_fmp(
    ticker: str,
    api_key: str,
) -> Optional[StockFundamentals]:
    """Pull multi-quarter EPS/sales YoY, margins, surprises, and next earnings date from FMP /stable/ API."""
    if not api_key:
        return None
    sym = ticker.strip().upper().replace(".", "-")
    try:
        income_rows = _fmp_get_json("income-statement", {"symbol": sym, "period": "quarter", "limit": 10}, api_key)
    except Exception as exc:
        print(f"[WARN] FMP income-statement failed for {ticker}: {exc}", file=sys.stderr)
        income_rows = None

    try:
        earnings_rows = _fmp_get_json("earnings", {"symbol": sym, "limit": 12}, api_key)
    except Exception as exc:
        print(f"[WARN] FMP earnings failed for {ticker}: {exc}", file=sys.stderr)
        earnings_rows = None

    try:
        profile_rows = _fmp_get_json("profile", {"symbol": sym}, api_key)
    except Exception as exc:
        print(f"[WARN] FMP profile failed for {ticker}: {exc}", file=sys.stderr)
        profile_rows = None

    if not income_rows and not earnings_rows and not profile_rows:
        return None
    return parse_fmp_fundamentals(
        ticker=ticker,
        income_rows=income_rows if isinstance(income_rows, list) else None,
        earnings_rows=earnings_rows if isinstance(earnings_rows, list) else None,
        profile_rows=profile_rows if isinstance(profile_rows, list) else None,
    )


def merge_fundamentals(
    base: StockFundamentals,
    richer: Optional[StockFundamentals],
) -> StockFundamentals:
    """Merge multi-quarter history from `richer` while preserving sector/industry/beats/earnings date."""
    if richer is None:
        return base
    return StockFundamentals(
        ticker=base.ticker,
        sector=richer.sector if richer.sector != "Unknown" else base.sector,
        industry=richer.industry if richer.industry != "Unknown" else base.industry,
        eps_yoy_quarters=richer.eps_yoy_quarters or base.eps_yoy_quarters,
        sales_yoy_quarters=richer.sales_yoy_quarters or base.sales_yoy_quarters,
        margin_quarters=richer.margin_quarters or base.margin_quarters,
        quarter_labels=richer.quarter_labels or base.quarter_labels,
        recent_eps_beats=richer.recent_eps_beats or base.recent_eps_beats,
        latest_eps_surprise_pct=(
            richer.latest_eps_surprise_pct
            if richer.latest_eps_surprise_pct is not None
            else base.latest_eps_surprise_pct
        ),
        eps_turnaround=richer.eps_turnaround or base.eps_turnaround,
        eps_low_base_skipped=richer.eps_low_base_skipped or base.eps_low_base_skipped,
        days_to_earnings=(
            base.days_to_earnings
            if base.days_to_earnings is not None
            else richer.days_to_earnings
        ),
        earnings_soon=base.earnings_soon or richer.earnings_soon,
        provider_used=(
            f"{richer.provider_used}+{base.provider_used}"
            if richer.provider_used != base.provider_used
            else richer.provider_used
        ),
    )


def _compute_preliminary_tech_score(tech_row: Dict, rs_rating: int) -> float:
    """
    Compute the upgraded technical subtotal (D + R + V) with actionable timing & extension risk control:
      - D: Full 7-check Stage 2 price/MA template (+25 if PASS, else 3 * checks passed)
      - R: Rank-of-Ranks RS_12M (up to +25), Proximity to 52W High (up to +12),
           Blue Dot RSNHBP (+5) / RS Line New High (+3), Smooth FIP momentum (+3 when RS>=80)
      - V: MVP Ants (+8 Green / +5 Yellow-Blue), VCP Tight (+4), Pocket Pivot (+4),
           50d Up/Down Vol Ratio >= 1.2 (+2), ATR Extension Guardrail (-8 if >5x ATR from 50MA or >3.5x from 21EMA)
    """
    score = 0.0
    score += 25.0 if tech_row["uptrend_template_pass"] else sum(tech_row["uptrend_checks"].values()) * 2.7
    rising_days = int(tech_row.get("sma200_rising_days", 0) or 0)
    if rising_days >= 84:
        score += 4.0
    elif rising_days >= 63:
        score += 2.5
    score += (rs_rating / 99.0) * 25.0
    score += max(0.0, 12.0 - tech_row["dist_from_52w_high_pct"] * 0.6)

    if tech_row.get("rs_new_high_before_price"):
        score += 5.0
    elif tech_row.get("rs_line_new_high"):
        score += 3.0

    fip_id = tech_row.get("fip_id")
    if rs_rating >= 80 and fip_id is not None and fip_id <= -0.05:
        score += 3.0

    mvp = tech_row.get("mvp_status", "None")
    if mvp.startswith("Green"):
        score += 8.0
    elif mvp.startswith(("Yellow", "Blue")):
        score += 5.0

    if tech_row.get("vcp_tight"):
        score += 4.0
    if tech_row.get("pocket_pivot"):
        score += 4.0
    if tech_row.get("up_down_vol_ratio_50", 1.0) >= 1.2:
        score += 2.0

    if tech_row.get("is_extended"):
        score -= 8.0

    return round(max(0.0, score), 2)


def _build_screen_result(
    tech_row: Dict[str, Any],
    fund: StockFundamentals,
    rs_info: Dict[str, Any],
) -> StockScreenResult:
    """Assemble final 5-pillar StockScreenResult with base-effect-protected E scoring."""
    t = tech_row["ticker"]
    rs_rating = rs_info["rs_rating"]
    rs_pass = rs_info["rs_pass"]

    latest_eps = fund.eps_yoy_quarters[-1] if fund.eps_yoy_quarters else None
    latest_sales = fund.sales_yoy_quarters[-1] if fund.sales_yoy_quarters else None
    # Require top-line revenue confirmation (>= 15%) alongside EPS >= 50% to guard against base-effect/buyback spikes
    sales_confirmed = (latest_sales is None) or (latest_sales >= 15.0)
    eps_50_plus = (latest_eps is not None) and (latest_eps >= 50.0) and sales_confirmed
    code_33 = check_code_33(fund)

    score = tech_row.get("tech_score")
    if score is None:
        score = _compute_preliminary_tech_score(tech_row, rs_rating)

    if eps_50_plus:
        score += 8.0
    elif fund.eps_turnaround and latest_sales is not None and latest_sales >= 20.0:
        score += 4.0

    if code_33:
        score += 8.0

    if fund.latest_eps_surprise_pct is not None and fund.latest_eps_surprise_pct >= 10.0:
        score += 3.0

    score = round(max(0.0, min(100.0, score)), 1)

    return StockScreenResult(
        ticker=t,
        sector=fund.sector,
        industry=fund.industry,
        gics_industry_group=fund.gics_industry_group,
        gics_code=fund.gics_code,
        close=tech_row["close"],
        high_52w=tech_row["high_52w"],
        low_52w=tech_row.get("low_52w", 0.0),
        dist_from_52w_high_pct=tech_row["dist_from_52w_high_pct"],
        above_52w_low_pct=tech_row.get("above_52w_low_pct", 0.0),
        sma_50=tech_row["sma_50"],
        sma_150=tech_row.get("sma_150", 0.0),
        sma_200=tech_row["sma_200"],
        sma200_rising_days=tech_row.get("sma200_rising_days", 0),
        sma200_slope_tier=tech_row.get("sma200_slope_tier", "Weak (<1M)"),
        sma200_slope_1m_pct=tech_row.get("sma200_slope_1m_pct"),
        sma200_slope_3m_pct=tech_row.get("sma200_slope_3m_pct"),
        uptrend_template_pass=tech_row["uptrend_template_pass"],
        uptrend_checks=tech_row["uptrend_checks"],
        return_12m_pct=tech_row["return_12m_pct"],
        rs_rating=rs_rating,
        rs_pass=rs_pass,
        rs_line_new_high=tech_row["rs_line_new_high"],
        rs_new_high_before_price=tech_row.get("rs_new_high_before_price", False),
        fip_id=tech_row.get("fip_id"),
        fip_label=tech_row.get("fip_label", "N/A"),
        prior_gain_pct=tech_row["prior_gain_pct"],
        mvp_status=tech_row["mvp_status"],
        mvp_details=tech_row["mvp_details"],
        up_vol_gt_down_vol=tech_row["up_vol_gt_down_vol"],
        up_down_vol_ratio_50=tech_row.get("up_down_vol_ratio_50", 1.0),
        inst_accumulation_days_20d=tech_row["inst_accumulation_days_20d"],
        breakout_volume_surge=tech_row["breakout_volume_surge"],
        atr_pct=tech_row.get("atr_pct", 0.0),
        range_10d_pct=tech_row.get("range_10d_pct", 0.0),
        vdu_ratio=tech_row.get("vdu_ratio", 1.0),
        vcp_tight=tech_row.get("vcp_tight", False),
        pocket_pivot=tech_row.get("pocket_pivot", False),
        ext_from_50ma_atr=tech_row.get("ext_from_50ma_atr", 0.0),
        ext_from_21ema_atr=tech_row.get("ext_from_21ema_atr", 0.0),
        is_extended=tech_row.get("is_extended", False),
        latest_eps_yoy_pct=latest_eps,
        latest_sales_yoy_pct=latest_sales,
        eps_yoy_history=fund.eps_yoy_quarters,
        sales_yoy_history=fund.sales_yoy_quarters,
        margin_history=fund.margin_quarters,
        eps_50_plus=eps_50_plus,
        code_33=code_33,
        recent_eps_beats=fund.recent_eps_beats,
        latest_eps_surprise_pct=fund.latest_eps_surprise_pct,
        eps_turnaround=fund.eps_turnaround,
        days_to_earnings=fund.days_to_earnings,
        earnings_soon=fund.earnings_soon,
        fundamentals_provider=fund.provider_used,
        drive_score=score,
        peer_pool=tech_row.get("peer_pool", "INSTITUTIONAL_STOCK"),
        avg_dollar_vol_50=tech_row.get("avg_dollar_vol_50", 0.0),
        rs_6m=rs_info.get("rs_6m"),
        rs_3m=rs_info.get("rs_3m"),
        rs_1w_ago=rs_info.get("rs_1w_ago"),
        rs_2w_ago=rs_info.get("rs_2w_ago"),
        rs_1m_ago=rs_info.get("rs_1m_ago"),
        rs_3m_ago=rs_info.get("rs_3m_ago"),
        rs_delta_1w=rs_info.get("rs_delta_1w"),
        rs_delta_1m=rs_info.get("rs_delta_1m"),
        rs_trend=rs_info.get("rs_trend", "Neutral"),
        rs_trajectory=rs_info.get("rs_trajectory", ""),
    )


def _rank_sectors_and_industries(
    results: List[StockScreenResult],
) -> List[Dict[str, Any]]:
    """
    Pillar I: Rank both broad Sectors and granular Industry Groups (~140+ sub-industries).
    Returns a sorted leaderboard of leading granular Industry Groups by cluster breadth & RS.
    """
    # 1. Broad Sector leadership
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

    # 2. Official MSCI GICS® Level-3 Industry (74 Industries, 6-digit code) strength ranking
    from gics_taxonomy import get_gics_industry_from_code

    industries: Dict[str, List[StockScreenResult]] = {}
    for res in results:
        c6, l3_name = get_gics_industry_from_code(res.gics_code)
        if l3_name:
            res.industry = l3_name
            res.gics_code = c6
            key = l3_name
        else:
            key = res.industry if res.industry != "Unknown" else res.sector
        industries.setdefault(key, []).append(res)

    industry_summary: List[Dict[str, Any]] = []
    for ind_name, group in industries.items():
        group.sort(
            key=lambda x: (
                x.rs_rating,
                -x.dist_from_52w_high_pct,
                x.drive_score,
            ),
            reverse=True,
        )
        avg_rs = round(float(np.mean([g.rs_rating for g in group])), 1)
        avg_score = round(float(np.mean([g.drive_score for g in group])), 1)
        # Strength blends group average RS with breadth clustering (log-damped count bonus)
        group_strength = round(avg_rs + min(8.0, 2.5 * np.log1p(len(group))), 2)
        industry_summary.append({
            "industry": ind_name,
            "gics_industry_group": group[0].gics_industry_group,
            "gics_code": group[0].gics_code,
            "sector": group[0].sector,
            "count": len(group),
            "avg_rs": avg_rs,
            "avg_score": avg_score,
            "leader": group[0].ticker,
            "group_strength": group_strength,
            "members": group,
        })

    # Rank non-Unknown industries first
    industry_summary.sort(
        key=lambda d: (0 if d["industry"] == "Unknown" else 1, d["count"] >= 2, d["group_strength"], d["avg_rs"]),
        reverse=True,
    )
    for g_rank, info in enumerate(industry_summary, start=1):
        info["industry_group_rank"] = g_rank
        for s_rank, item in enumerate(info["members"], start=1):
            item.industry_group_rank = g_rank
            item.industry_stock_rank = s_rank
            item.is_industry_leader = (
                s_rank == 1
                and item.uptrend_template_pass
                and item.rs_pass
                and info["industry"] != "Unknown"
            )

    return [
        {k: v for k, v in d.items() if k != "members"}
        for d in industry_summary
        if d["industry"] != "Unknown"
    ]


# ---------------------------------------------------------------------------
# Full DRIVE Screening & Sector/Industry Leader Ranking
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
        r.update(rs_info)
        r["tech_score"] = _compute_preliminary_tech_score(r, rs_info["rs_rating"])
        fund = fundamentals.get(t, StockFundamentals(ticker=t))
        results.append(_build_screen_result(r, fund, rs_info))

    _rank_sectors_and_industries(results)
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
    req_subset = ["Close", "High", "Low", "Volume"] if "Low" in sub.columns else ["Close", "High", "Volume"]
    sub = sub.dropna(subset=req_subset)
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


# ---------------------------------------------------------------------------
# Official MSCI GICS® Industry Classification (replaces legacy SEC EDGAR SIC)
# See gics_taxonomy.py (11 Sectors / 25 Industry Groups / 163 Sub-Industries)
# ---------------------------------------------------------------------------

def _fetch_fundamentals_for_ticker(
    ticker: str,
    provider: str = "auto",
    av_api_key: Optional[str] = None,
    finnhub_api_key: Optional[str] = None,
    fmp_api_key: Optional[str] = None,
) -> StockFundamentals:
    """Fetch and merge fundamentals for a single ticker, normalized to official MSCI GICS®."""
    eff_fmp_key = fmp_api_key or os.environ.get("FMP_API_KEY")

    if provider == "fmp":
        if not eff_fmp_key:
            raise RuntimeError("--fundamentals-provider fmp requires --fmp-key or FMP_API_KEY.")
        fmp_fund = fetch_fundamentals_fmp(ticker, eff_fmp_key)
        if fmp_fund is not None:
            chosen = fmp_fund
        else:
            chosen = fetch_fundamentals_yfinance(ticker)
    elif provider == "auto" and eff_fmp_key:
        # Prefer FinancialModelingPrep when key is configured to avoid Yahoo throttling
        fmp_fund = fetch_fundamentals_fmp(ticker, eff_fmp_key)
        if fmp_fund is not None:
            chosen = fmp_fund
            if len(chosen.eps_yoy_quarters) < 3 or chosen.sector == "Unknown" or chosen.industry == "Unknown":
                chosen = merge_fundamentals(fetch_fundamentals_yfinance(ticker), chosen)
        else:
            base_fund = fetch_fundamentals_yfinance(ticker)
            chosen = base_fund
            if (
                len(chosen.eps_yoy_quarters) < 3
                or chosen.sector == "Unknown"
                or chosen.industry == "Unknown"
                or chosen.recent_eps_beats == 0
            ):
                chosen = merge_fundamentals(chosen, fetch_fundamentals_yahooquery(ticker))
    else:
        base_fund = fetch_fundamentals_yfinance(ticker)
        if provider == "yfinance":
            chosen = base_fund
        elif provider == "yahooquery":
            chosen = merge_fundamentals(base_fund, fetch_fundamentals_yahooquery(ticker))
        elif provider == "alpha_vantage":
            if not av_api_key:
                raise RuntimeError("--fundamentals-provider alpha_vantage requires --av-key or ALPHAVANTAGE_API_KEY.")
            chosen = merge_fundamentals(base_fund, fetch_fundamentals_alpha_vantage(ticker, av_api_key))
        elif provider == "finnhub":
            if not finnhub_api_key:
                raise RuntimeError("--fundamentals-provider finnhub requires --finnhub-key or FINNHUB_API_KEY.")
            chosen = merge_fundamentals(base_fund, fetch_fundamentals_finnhub(ticker, finnhub_api_key))
        else:
            chosen = base_fund
            if (
                len(chosen.eps_yoy_quarters) < 3
                or chosen.sector == "Unknown"
                or chosen.industry == "Unknown"
                or chosen.recent_eps_beats == 0
            ):
                chosen = merge_fundamentals(chosen, fetch_fundamentals_yahooquery(ticker))
            if len(chosen.eps_yoy_quarters) < 3 and av_api_key:
                chosen = merge_fundamentals(chosen, fetch_fundamentals_alpha_vantage(ticker, av_api_key))
            if len(chosen.eps_yoy_quarters) < 3 and finnhub_api_key:
                chosen = merge_fundamentals(chosen, fetch_fundamentals_finnhub(ticker, finnhub_api_key))

    # Official MSCI GICS® 4-tier classification (11 Sectors / 25 Industry Groups / 163 Sub-Industries)
    # Priority: S&P Composite 1500 GICS -> Yahoo crosswalk -> NASDAQ official bulk screener crosswalk
    gics = resolve_gics_classification(
        ticker=ticker,
        raw_sector=chosen.sector,
        raw_industry=chosen.industry,
        allow_network=True,
    )
    if gics.is_known:
        chosen.sector = gics.sector
        chosen.gics_industry_group = gics.industry_group
        chosen.industry = gics.sub_industry
        chosen.gics_code = gics.sub_industry_code
        if "gics" not in chosen.provider_used.lower():
            chosen.provider_used = f"{chosen.provider_used}+{gics.source}"

    return chosen


def _compute_internal_breadth(stock_pool_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute zero-cost full-market internal breadth indicators from the institutional stock pool."""
    n = len(stock_pool_rows)
    if n == 0:
        return {}
    above_50 = sum(1 for r in stock_pool_rows if r.get("above_50ma"))
    above_200 = sum(1 for r in stock_pool_rows if r.get("above_200ma"))
    stage2 = sum(1 for r in stock_pool_rows if r.get("uptrend_template_pass"))
    nh = sum(1 for r in stock_pool_rows if r.get("is_52w_new_high"))
    nl = sum(1 for r in stock_pool_rows if r.get("is_52w_new_low"))

    pct_50 = round((above_50 / n) * 100.0, 1)
    pct_200 = round((above_200 / n) * 100.0, 1)
    pct_stage2 = round((stage2 / n) * 100.0, 1)
    hl_pct = round((nh / (nh + nl)) * 100.0, 1) if (nh + nl) > 0 else 50.0

    if pct_50 >= 52.5:
        tone = "Bullish (>=52.5%)"
    elif pct_50 <= 47.5:
        tone = "Bearish (<=47.5%)"
    else:
        tone = "Neutral (47.5-52.5%)"

    return {
        "pct_above_50ma": pct_50,
        "pct_above_200ma": pct_200,
        "pct_stage2_pass": pct_stage2,
        "breadth_tone": tone,
        "new_highs_52w": nh,
        "new_lows_52w": nl,
        "net_new_highs": nh - nl,
        "high_low_pct": hl_pct,
    }


def _compute_risk_on_ratio(stock_data: Dict[str, pd.DataFrame]) -> Optional[Dict[str, Any]]:
    """Compute XLY / XLP risk-on confirmation directly from already-downloaded ETFs (zero extra API calls)."""
    xly_df = stock_data.get("XLY")
    xlp_df = stock_data.get("XLP")
    if xly_df is None or xlp_df is None or xly_df.empty or xlp_df.empty:
        return None
    aligned = pd.concat(
        [xly_df["Close"].astype(float).rename("xly"), xlp_df["Close"].astype(float).rename("xlp")],
        axis=1,
        join="inner",
    ).dropna()
    aligned = aligned[aligned["xlp"] > 0]
    if len(aligned) < 55:
        return None
    ratio = aligned["xly"] / aligned["xlp"]
    sma50 = ratio.rolling(50).mean()
    latest = float(ratio.iloc[-1])
    latest_ma = float(sma50.iloc[-1])
    rising = latest_ma > float(sma50.iloc[-10])
    return {
        "ratio": round(latest, 3),
        "sma50": round(latest_ma, 3),
        "regime": "Risk-On" if (latest > latest_ma and rising) else ("Defensive" if latest < latest_ma else "Neutral"),
    }


def run_two_stage_live_screener(
    tickers: List[str],
    asset_classes: Dict[str, str],
    excluded_spac_count: int,
    universe_label: str,
    benchmark: str = "SPY",
    provider: str = "auto",
    av_api_key: Optional[str] = None,
    finnhub_api_key: Optional[str] = None,
    fmp_api_key: Optional[str] = None,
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
    Two-stage full-market DRIVE screening pipeline with 5-pillar refinements & Rank-of-Ranks RS:
      Stage 1:
        - Batch-download 18 months of OHLCV across all US stocks & ETFs/ETNs.
        - Partition into 3 independent pools (INSTITUTIONAL_STOCK, ETF_ETN, EXCLUDED).
        - Compute independent vectorized Rank-of-Ranks rolling RS panels (12M, 6M, 3M),
          Minervini 8-pt Stage 2 template, VCP/Pocket Pivot/ATR extension signals, Blue Dot,
          FIP smoothness, full-market internal breadth, and QQQ / XLY-XLP confirmation.
      Stage 2:
        - Concurrently enrich top INSTITUTIONAL_STOCK D+R finalists with granular industry,
          base-effect-guarded quarterly EPS/Sales growth, surprise %, and earnings date risk.
    """
    t0 = time.time()
    bench_df, stock_data = download_price_history_batch(
        tickers=tickers,
        benchmark=benchmark,
        batch_size=batch_size,
        period="18mo",
    )
    market = evaluate_market_timing(bench_df, benchmark=benchmark)

    # Zero-cost dual-index (QQQ) and risk-on (XLY/XLP) checks from already-downloaded ETFs
    qqq_timing: Optional[MarketTimingResult] = None
    if benchmark.upper() != "QQQ" and "QQQ" in stock_data and len(stock_data["QQQ"]) >= 60:
        try:
            qqq_timing = evaluate_market_timing(stock_data["QQQ"], benchmark="QQQ")
        except Exception:
            qqq_timing = None
    risk_on_info = _compute_risk_on_ratio(stock_data)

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
    vcp_count = sum(1 for r in stock_pool_rows if r.get("vcp_tight"))
    pp_count = sum(1 for r in stock_pool_rows if r.get("pocket_pivot"))
    bluedot_count = sum(1 for r in stock_pool_rows if r.get("rs_new_high_before_price"))
    etf_uptrend_rs80_count = sum(1 for r in etf_pool_rows if r["uptrend_template_pass"] and r["rs_pass"])
    breadth = _compute_internal_breadth(stock_pool_rows)
    try:
        from external_breadth import fetch_thetrading_tools_breadth
        ext_breadth = fetch_thetrading_tools_breadth()
        if ext_breadth:
            breadth["external"] = ext_breadth
    except Exception:
        pass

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
        "vcp_tight_count": vcp_count,
        "pocket_pivot_count": pp_count,
        "blue_dot_count": bluedot_count,
        "etf_uptrend_and_rs80_count": etf_uptrend_rs80_count,
        "breadth": breadth,
        "qqq_timing": qqq_timing,
        "risk_on_info": risk_on_info,
        "top_industries": [],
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
        f"Institutional Stocks={len(stock_pool_rows):,} ({uptrend_pass_count} Stage2 PASS, {uptrend_rs80_count} D+R, "
        f"{vcp_count} VCP, {pp_count} PocketPivots, {bluedot_count} BlueDots), "
        f"ETFs/ETNs={len(etf_pool_rows):,} ({etf_uptrend_rs80_count} D+R), "
        f"Excluded={stats['excluded_total_count']:,}. "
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
                fmp_api_key,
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
        fund = fundamentals.get(r["ticker"], StockFundamentals(ticker=r["ticker"]))
        results.append(_build_screen_result(r, fund, r))

    stats["top_industries"] = _rank_sectors_and_industries(results)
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
        f"Active Dist Days ({market.dist_window_days}d): {market.distribution_days_1m}/5 "
        f"(Expired +5%: {market.expired_dist_days})"
    )
    print(
        f"    FTD (Day 4+): {'Yes (' + str(market.ftd_date) + ')' if market.ftd_detected else 'No'} | "
        f"MACD Bullish: {'Yes' if market.macd_bullish else 'No'} | "
        f"Power Trend: {'ON' if market.power_trend else 'OFF'}"
    )
    if universe_stats:
        qqq_t = universe_stats.get("qqq_timing")
        if qqq_t is not None:
            print(
                f"    QQQ Confirm : {qqq_t.status_label} | Close={qqq_t.close} | "
                f"Active Dist={qqq_t.distribution_days_1m}/5 (Exp:{qqq_t.expired_dist_days}) | "
                f"PowerTrend={'ON' if qqq_t.power_trend else 'OFF'}"
            )
        ro = universe_stats.get("risk_on_info")
        if ro:
            print(f"    XLY/XLP     : {ro['ratio']} vs 50MA {ro['sma50']} -> {ro['regime']}")
        br = universe_stats.get("breadth") or {}
        if br:
            print(
                f"    Breadth     : >50MA={br['pct_above_50ma']}% [{br['breadth_tone']}] | "
                f">200MA={br['pct_above_200ma']}% | Stage2={br['pct_stage2_pass']}% | "
                f"52W NH/NL={br['new_highs_52w']}/{br['new_lows_52w']} (Net {br['net_new_highs']:+d}, H/L={br['high_low_pct']}%)"
            )
            try:
                from external_breadth import format_external_breadth_line
                ext_line = format_external_breadth_line(br.get("external"))
                if ext_line:
                    print(f"    Ref Breadth : {ext_line}")
            except Exception:
                pass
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
            f"Signals : {universe_stats['uptrend_pass_count']:,} Stage2 PASS (D) | "
            f"{universe_stats['uptrend_and_rs80_count']:,} D+R>=80 | "
            f"{universe_stats.get('vcp_tight_count', 0):,} VCP | "
            f"{universe_stats.get('pocket_pivot_count', 0):,} PocketPivot | "
            f"{universe_stats.get('blue_dot_count', 0):,} BlueDot | "
            f"{universe_stats['stepdown_warning_count']:,} Step-Down | "
            f"{universe_stats['fundamentals_count']:,} Enriched in {universe_stats['elapsed_seconds']}s"
        )
        top_inds = universe_stats.get("top_industries") or []
        if top_inds:
            top_ind_str = " | ".join(
                f"#{d['industry_group_rank']} {d['industry']} (n={d['count']}, avgRS={d['avg_rs']})"
                for d in top_inds[:5]
            )
            print(f"Top Ind : {top_ind_str}")
    else:
        qualified = [r for r in results if r.uptrend_template_pass]
        print(
            f"Screened {len(results)} stocks -> {len(qualified)} passed Stage 2 Trend Template (D)"
        )

    display_results = results[:top_n] if top_n > 0 else results
    if len(results) > len(display_results):
        print(f"Showing Top {len(display_results)} of {len(results)} enriched institutional stocks (full list in CSV):")
    print("-" * 78)

    for rank, r in enumerate(display_results, start=1):
        tags = []
        if r.is_industry_leader:
            tags.append("[INDUSTRY #1 LEADER]")
        elif r.is_sector_leader:
            tags.append("[SECTOR #1 LEADER]")
        if r.rs_new_high_before_price:
            tags.append("[BLUE DOT / RSNHBP]")
        if r.vcp_tight:
            tags.append("[VCP TIGHT]")
        if r.pocket_pivot:
            tags.append("[POCKET PIVOT]")
        if r.breakout_volume_surge:
            tags.append("[BREAKOUT +50% VOL]")
        if r.code_33:
            tags.append("[CODE 33]")
        if r.eps_turnaround:
            tags.append("[TURNAROUND]")
        if r.is_extended:
            tags.append("[EXTENDED!]")
        if r.earnings_soon and r.days_to_earnings is not None:
            tags.append(f"[EARNINGS {r.days_to_earnings}D!]")
        if r.rs_trend == "Step-Down Warning":
            tags.append("[RS STEP-DOWN!]")

        ind_label = f"{r.industry} (Grp#{r.industry_group_rank}, #{r.industry_stock_rank})" if r.industry != "Unknown" else f"{r.sector} (#{r.sector_rank})"
        print(
            f"#{rank:<3} {r.ticker:<8} | Score: {r.drive_score:>5.1f} | {ind_label}"
            f"{(' ' + ' '.join(tags)) if tags else ''}"
        )
        print(
            f"   D: Stage2={'PASS' if r.uptrend_template_pass else 'FAIL'} "
            f"(Close={r.close}, 50/150/200MA={r.sma_50}/{r.sma_150}/{r.sma_200}, "
            f"200MA↑={r.sma200_rising_days}d [{r.sma200_slope_tier}], "
            f"Off52wH={r.dist_from_52w_high_pct:.1f}%, +52wL={r.above_52w_low_pct:.0f}%, 50d$Vol={_fmt_dvol(r.avg_dollar_vol_50)})"
        )
        rs6_s = str(r.rs_6m) if r.rs_6m is not None else "N/A"
        rs3_s = str(r.rs_3m) if r.rs_3m is not None else "N/A"
        fip_s = f"{r.fip_label}({r.fip_id:+.2f})" if r.fip_id is not None else "N/A"
        print(
            f"   R: RS_12M={r.rs_rating} ({'PASS>=80' if r.rs_pass else 'LOW'}) | "
            f"RS_6M={rs6_s} | RS_3M={rs3_s} | FIP={fip_s} | "
            f"RS_NewHigh={r.rs_line_new_high} (BlueDot={r.rs_new_high_before_price})"
        )
        print(
            f"      RS_Trajectory=[{r.rs_trajectory}] | Trend={r.rs_trend}"
        )
        print(
            f"   V: MVP={r.mvp_status} | Up/DnVol(50d)={r.up_down_vol_ratio_50:.2f}x | "
            f"VCP={r.vcp_tight}(10dRng={r.range_10d_pct:.1f}%,VDU={r.vdu_ratio:.2f}) | "
            f"PP={r.pocket_pivot} | Ext50MA={r.ext_from_50ma_atr:+.1f}ATR"
        )
        print(
            f"   E: EPS_YoY=[{_fmt_trend(r.eps_yoy_history)}] | "
            f"Sales_YoY=[{_fmt_trend(r.sales_yoy_history)}]"
        )
        margin_str = " -> ".join(f"{m:.1f}%" for m in r.margin_history) if r.margin_history else "N/A"
        surp_s = f"{r.latest_eps_surprise_pct:+.1f}%" if r.latest_eps_surprise_pct is not None else "N/A"
        earn_s = f"{r.days_to_earnings}d" if r.days_to_earnings is not None else "N/A"
        print(
            f"      Margins=[{margin_str}] | Beats={r.recent_eps_beats} (LastSurp={surp_s}) | "
            f"Code33={r.code_33} | NextEarn={earn_s} | Source={r.fundamentals_provider}"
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
                f"Stage2={'PASS' if e['uptrend_template_pass'] else 'FAIL':<4} | "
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
            "gics_industry_group": r.gics_industry_group,
            "industry": r.industry,
            "gics_code": r.gics_code,
            "industry_group_rank": r.industry_group_rank,
            "industry_stock_rank": r.industry_stock_rank,
            "is_industry_leader": r.is_industry_leader,
            "close": r.close,
            "avg_dollar_vol_50": int(r.avg_dollar_vol_50),
            "high_52w": r.high_52w,
            "low_52w": r.low_52w,
            "dist_from_52w_high_pct": r.dist_from_52w_high_pct,
            "above_52w_low_pct": r.above_52w_low_pct,
            "sma_50": r.sma_50,
            "sma_150": r.sma_150,
            "sma_200": r.sma_200,
            "sma200_rising_days": r.sma200_rising_days,
            "sma200_slope_tier": r.sma200_slope_tier,
            "sma200_slope_1m_pct": r.sma200_slope_1m_pct,
            "sma200_slope_3m_pct": r.sma200_slope_3m_pct,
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
            "rs_new_high_before_price": r.rs_new_high_before_price,
            "fip_id": r.fip_id,
            "fip_label": r.fip_label,
            "return_12m_pct": r.return_12m_pct,
            "prior_gain_pct": r.prior_gain_pct,
            "mvp_status": r.mvp_status,
            "up_down_vol_ratio_50": r.up_down_vol_ratio_50,
            "inst_accumulation_days_20d": r.inst_accumulation_days_20d,
            "breakout_volume_surge": r.breakout_volume_surge,
            "atr_pct": r.atr_pct,
            "range_10d_pct": r.range_10d_pct,
            "vdu_ratio": r.vdu_ratio,
            "vcp_tight": r.vcp_tight,
            "pocket_pivot": r.pocket_pivot,
            "ext_from_50ma_atr": r.ext_from_50ma_atr,
            "ext_from_21ema_atr": r.ext_from_21ema_atr,
            "is_extended": r.is_extended,
            "latest_eps_yoy_pct": r.latest_eps_yoy_pct,
            "latest_sales_yoy_pct": r.latest_sales_yoy_pct,
            "eps_yoy_history": _fmt_trend(r.eps_yoy_history),
            "sales_yoy_history": _fmt_trend(r.sales_yoy_history),
            "margin_history": " -> ".join(f"{m:.1f}%" for m in r.margin_history),
            "code_33": r.code_33,
            "eps_turnaround": r.eps_turnaround,
            "recent_eps_beats": r.recent_eps_beats,
            "latest_eps_surprise_pct": r.latest_eps_surprise_pct,
            "days_to_earnings": r.days_to_earnings,
            "earnings_soon": r.earnings_soon,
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
            "rs_new_high_before_price": r.get("rs_new_high_before_price", False),
            "fip_id": r.get("fip_id"),
            "fip_label": r.get("fip_label", "N/A"),
            "close": r["close"],
            "avg_vol_50": int(r["avg_vol_50"]),
            "avg_dollar_vol_50": int(r["avg_dollar_vol_50"]),
            "high_52w": r["high_52w"],
            "low_52w": r.get("low_52w", 0.0),
            "dist_from_52w_high_pct": r["dist_from_52w_high_pct"],
            "above_52w_low_pct": r.get("above_52w_low_pct", 0.0),
            "sma_50": r["sma_50"],
            "sma_150": r.get("sma_150", 0.0),
            "sma_200": r["sma_200"],
            "return_12m_pct": r["return_12m_pct"],
            "prior_gain_pct": r["prior_gain_pct"],
            "mvp_status": r["mvp_status"],
            "up_down_vol_ratio_50": r.get("up_down_vol_ratio_50", 1.0),
            "inst_accumulation_days_20d": r["inst_accumulation_days_20d"],
            "breakout_volume_surge": r["breakout_volume_surge"],
            "atr_pct": r.get("atr_pct", 0.0),
            "range_10d_pct": r.get("range_10d_pct", 0.0),
            "vdu_ratio": r.get("vdu_ratio", 1.0),
            "vcp_tight": r.get("vcp_tight", False),
            "pocket_pivot": r.get("pocket_pivot", False),
            "ext_from_50ma_atr": r.get("ext_from_50ma_atr", 0.0),
            "ext_from_21ema_atr": r.get("ext_from_21ema_atr", 0.0),
            "is_extended": r.get("is_extended", False),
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
        "## DRIVE Momentum Stock Screener Report (v2 — Upgraded 5-Pillar + Rank-of-Ranks RS)",
        "",
        f"### D — Market Timing (`{market.benchmark}` as of {market.as_of_date}): **{market.status_label}**",
        f"- **Close**: `{market.close}` | **20-SMA**: `{market.sma_20}` ({'Above' if market.above_sma_20 else 'Below'}) | **Power Trend**: `{'ON' if market.power_trend else 'OFF'}`",
        f"- **Active Dist Days ({market.dist_window_days}d)**: `{market.distribution_days_1m}/5` (`{market.expired_dist_days}` expired via +5% rally) | **FTD (Day 4+)**: `{'Yes (' + str(market.ftd_date) + ')' if market.ftd_detected else 'No'}` | **MACD Bullish**: `{'Yes' if market.macd_bullish else 'No'}`",
    ]

    if universe_stats:
        qqq_t = universe_stats.get("qqq_timing")
        if qqq_t is not None:
            lines.append(
                f"- **QQQ Dual-Index**: **{qqq_t.status_label}** (Close `{qqq_t.close}`, Active Dist `{qqq_t.distribution_days_1m}/5`, Power Trend `{'ON' if qqq_t.power_trend else 'OFF'}`)"
            )
        ro = universe_stats.get("risk_on_info")
        if ro:
            lines.append(f"- **Risk-On Ratio (`XLY/XLP`)**: `{ro['ratio']}` vs 50MA `{ro['sma50']}` -> **{ro['regime']}**")
        br = universe_stats.get("breadth") or {}
        if br:
            lines.append(
                f"- **Full-Market Internal Breadth**: `>50MA`: `{br['pct_above_50ma']}%` ({br['breadth_tone']}) | `>200MA`: `{br['pct_above_200ma']}%` | `Stage 2 Pass`: `{br['pct_stage2_pass']}%` | `52W NH/NL`: `{br['new_highs_52w']}/{br['new_lows_52w']}` (Net `{br['net_new_highs']:+d}`, H/L `{br['high_low_pct']}%`)"
            )
            try:
                from external_breadth import format_external_breadth_line
                ext_line = format_external_breadth_line(br.get("external"))
                if ext_line:
                    lines.append(f"- **External Breadth Reference**: {ext_line}")
            except Exception:
                pass
        lines.extend([
            "",
            "### Screening Funnel & Signal Counts",
            f"- **Universe**: {universe_stats['universe_label']}",
            f"- **Independent Peer Pools** (Close >= `${universe_stats['min_price']:g}`, 50d Avg $Vol >= `{_fmt_dvol(universe_stats['min_dollar_vol'])}`):",
            f"  - **Pool 1 — Institutional Stocks**: `{universe_stats['stock_pool_count']:,}` (`{universe_stats['uptrend_pass_count']:,}` Stage 2 PASS | `{universe_stats['uptrend_and_rs80_count']:,}` D+R>=80 | `{universe_stats.get('vcp_tight_count', 0):,}` VCP Tight | `{universe_stats.get('pocket_pivot_count', 0):,}` Pocket Pivots | `{universe_stats.get('blue_dot_count', 0):,}` Blue Dots | `{universe_stats['stepdown_warning_count']:,}` Step-Down Warnings)",
            f"  - **Pool 2 — ETFs / ETNs**: `{universe_stats['etf_pool_count']:,}` (`{universe_stats['etf_uptrend_and_rs80_count']:,}` Stage 2 + RS>=80)",
            f"  - **Pool 3 — Excluded (Unrated)**: `{universe_stats['excluded_total_count']:,}` (`{universe_stats['excluded_spac_count']:,}` SPACs + `{universe_stats['excluded_liquidity_count']:,}` Low-Price / Illiquid)",
            f"- **Enriched Finalists**: `{universe_stats['fundamentals_count']:,}` | **Runtime**: `{universe_stats['elapsed_seconds']}s`",
            "",
        ])

        top_inds = universe_stats.get("top_industries") or []
        if top_inds:
            lines.extend([
                "### I — Top Leading MSCI GICS® Sub-Industries",
                "",
                "| Rank | GICS Sub-Industry | GICS Code | GICS Industry Group | GICS Sector | Stocks | Avg RS | Avg Score | Leader |",
                "|---:|:---|:---:|:---|:---|---:|---:|---:|:---|",
            ])
            for d in top_inds[:12]:
                lines.append(
                    f"| #{d['industry_group_rank']} | **{d['industry']}** | `{d.get('gics_code', '')}` | "
                    f"{d.get('gics_industry_group', 'Unknown')} | {d['sector']} | "
                    f"{d['count']} | {d['avg_rs']:.1f} | {d['avg_score']:.1f} | **{d['leader']}** |"
                )
            lines.append("")
    else:
        lines.append("")

    display_results = results[:top_n] if top_n > 0 else results
    lines.extend([
        f"### Top {len(display_results)} Institutional Stock DRIVE Candidates",
        "",
        "| # | Ticker | Score | Industry (Grp#) | Close | 50d $Vol | RS 12M/6M/3M | RS Trajectory (12M) | Ext 50MA | Up/Dn Vol | EPS YoY | Sales YoY | Signals / Risk Tags |",
        "|---:|:---|---:|:---|---:|---:|:---:|:---|---:|---:|---:|---:|:---|",
    ])

    for rank, r in enumerate(display_results, start=1):
        tags = []
        if r.is_industry_leader:
            tags.append("Ind #1")
        elif r.is_sector_leader:
            tags.append("Sec #1")
        if r.rs_new_high_before_price:
            tags.append("Blue Dot")
        elif r.rs_line_new_high:
            tags.append("RS High")
        if r.vcp_tight:
            tags.append("VCP")
        if r.pocket_pivot:
            tags.append("PocketPivot")
        if r.mvp_status.startswith("Green"):
            tags.append("Full MVP")
        if r.code_33:
            tags.append("Code 33")
        if r.eps_turnaround:
            tags.append("Turnaround")
        if r.is_extended:
            tags.append("EXTENDED")
        if r.earnings_soon and r.days_to_earnings is not None:
            tags.append(f"Earn {r.days_to_earnings}d")
        if r.rs_trend == "Step-Down Warning":
            tags.append("Step-Down")

        eps_s = f"{r.latest_eps_yoy_pct:+.1f}%" if r.latest_eps_yoy_pct is not None else ("Turnaround" if r.eps_turnaround else "N/A")
        sales_s = f"{r.latest_sales_yoy_pct:+.1f}%" if r.latest_sales_yoy_pct is not None else "N/A"
        rs_triple = f"{r.rs_rating}/{r.rs_6m if r.rs_6m is not None else '-'}/{r.rs_3m if r.rs_3m is not None else '-'}"
        ind_col = f"{r.industry} (#{r.industry_group_rank})" if r.industry != "Unknown" else f"{r.sector}"
        lines.append(
            f"| {rank} | **{r.ticker}** | {r.drive_score:.1f} | {ind_col} | "
            f"{r.close:.2f} | {_fmt_dvol(r.avg_dollar_vol_50)} | `{rs_triple}` | `{r.rs_trajectory}` | "
            f"{r.ext_from_50ma_atr:+.1f}x | {r.up_down_vol_ratio_50:.2f}x | {eps_s} | {sales_s} | {', '.join(tags)} |"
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
                "### R — Former Leaders Showing RS Step-Down (Top 15)",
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
        default=2,
        help="Concurrent worker threads for Stage 2 fundamental fetching (default: 2, Yahoo-friendly).",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=50,
        help="Max stocks to display in console report and Markdown summary (0 = all, default: 50).",
    )
    parser.add_argument(
        "--fundamentals-provider",
        choices=["auto", "fmp", "yfinance", "yahooquery", "alpha_vantage", "finnhub"],
        default="auto",
        help="Provider for multi-quarter EPS/revenue history (default: auto; prefers FMP if FMP_API_KEY is set).",
    )
    parser.add_argument(
        "--fmp-key",
        type=str,
        default=os.environ.get("FMP_API_KEY"),
        help="Optional FinancialModelingPrep API key (or set FMP_API_KEY).",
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
        fmp_api_key=args.fmp_key,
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
