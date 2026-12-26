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
    breakout_vol_surge = bool(
        latest_vol50 > 0
        and latest_close > prior_20_high
        and latest_vol >= 1.5 * latest_vol50
    )

    return {
        "ticker": ticker,
        "close": round(latest_close, 2),
        "avg_vol_50": round(latest_vol50, 0),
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
    Pull multi-quarter income statements & earnings history using `yahooquery`
    (no API key required; often provides deeper quarterly history).
    """
    try:
        from yahooquery import Ticker as YQTicker  # type: ignore
    except ImportError:
        return None

    try:
        yq = YQTicker(ticker)
        inc_df = yq.income_statement(frequency="q")
        if isinstance(inc_df, pd.DataFrame) and not inc_df.empty:
            inc_df = inc_df.reset_index()
            if "asOfDate" in inc_df.columns:
                inc_df["asOfDate"] = pd.to_datetime(inc_df["asOfDate"]).dt.strftime("%Y-%m-%d")
                inc_df = inc_df.sort_values("asOfDate")

                eps_series: List[Tuple[str, float]] = []
                rev_series: List[Tuple[str, float]] = []
                margins: List[float] = []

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

                return StockFundamentals(
                    ticker=ticker,
                    eps_yoy_quarters=eps_yoy,
                    sales_yoy_quarters=rev_yoy,
                    margin_quarters=margins[-4:],
                    quarter_labels=lbls,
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
    """Run the complete 5-pillar DRIVE pipeline across all candidate tickers."""
    market = evaluate_market_timing(benchmark_df, benchmark=benchmark_name)

    tech_rows = []
    for ticker, df in stock_data.items():
        try:
            tech_rows.append(analyze_stock_technicals(ticker, df, benchmark_df))
        except ValueError as exc:
            print(f"[WARN] Skipping {exc}", file=sys.stderr)

    if not tech_rows:
        return market, []

    returns = pd.Series({r["ticker"]: r["return_12m_pct"] for r in tech_rows})
    rs_ranks = returns.rank(pct=True) * 98.0 + 1.0

    results: List[StockScreenResult] = []
    for r in tech_rows:
        t = r["ticker"]
        rs_rating = int(round(float(rs_ranks[t])))
        rs_pass = rs_rating >= 80
        fund = fundamentals.get(t, StockFundamentals(ticker=t))

        latest_eps = fund.eps_yoy_quarters[-1] if fund.eps_yoy_quarters else None
        latest_sales = fund.sales_yoy_quarters[-1] if fund.sales_yoy_quarters else None
        eps_50_plus = latest_eps is not None and latest_eps >= 50.0
        code_33 = check_code_33(fund)

        score = 0.0
        score += 25.0 if r["uptrend_template_pass"] else sum(r["uptrend_checks"].values()) * 4.0
        score += (rs_rating / 99.0) * 25.0
        score += max(0.0, 15.0 - r["dist_from_52w_high_pct"])
        score += 10.0 if r["mvp_status"].startswith("Green") else (
            6.0 if r["mvp_status"].startswith(("Yellow", "Blue")) else 0.0
        )
        score += 5.0 if r["rs_line_new_high"] else 0.0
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
            )
        )

    sectors: Dict[str, List[StockScreenResult]] = {}
    for res in results:
        sectors.setdefault(res.sector, []).append(res)

    for sec, group in sectors.items():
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
# Built-in Stock Universes (Default: Full US Stock Market)
# ---------------------------------------------------------------------------

DEFAULT_10_TICKERS: List[str] = [
    "NVDA", "AVGO", "TSM", "TSLA", "MSTR", "AMR", "HCC", "HIMS", "PLTR", "SMCI",
]

_NON_COMMON_NAME_RE = re.compile(
    r"\b("
    r"warrants?|rights?|units?|preferred|pfd|depositary|debentures?|"
    r"notes|etf|etn|nextshares|contingent\s+value|when\s+issued|subordinated"
    r")\b",
    re.IGNORECASE,
)

_HTTP_HEADERS = {
    "User-Agent": "DRIVE-Momentum-Screener/2.0 (https://github.com/sakuragihina2502-byte/drive-screener)",
}


def _normalize_us_symbol(raw_symbol: str, security_name: str = "", is_nasdaq: bool = False) -> Optional[str]:
    """Normalize a US exchange ticker to Yahoo Finance format and filter non-common issues."""
    sym = raw_symbol.strip().upper()
    if not sym:
        return None

    # Exclude symbols with preferred/special delimiters
    if any(ch in sym for ch in ("$", "^", "/", "+", "~", " ")):
        return None

    # Exclude obvious warrants, rights, units, preferreds, notes, ETFs/ETNs by name
    if security_name:
        if "%" in security_name or _NON_COMMON_NAME_RE.search(security_name):
            return None

    # Convert valid share classes (e.g. BRK.B -> BRK-B) and drop .W/.U/.R/.WS etc.
    if "." in sym:
        parts = sym.split(".")
        if len(parts) == 2 and parts[0].isalpha() and parts[1] in {"A", "B", "C"}:
            sym = f"{parts[0]}-{parts[1]}"
        else:
            return None

    if "-" in sym:
        parts = sym.split("-")
        if not (len(parts) == 2 and parts[0].isalpha() and parts[1] in {"A", "B", "C"}):
            return None

    # NASDAQ 5-letter 5th-letter special issue codes: Warrant, Right, Unit, Preferred, Bankrupt, When-Issued, Misc
    if is_nasdaq and len(sym) == 5 and sym.isalpha() and sym[-1] in {"W", "R", "U", "P", "Q", "V", "Z"}:
        return None

    if not re.match(r"^[A-Z]{1,5}(-[A-C])?$", sym):
        return None

    return sym


def fetch_us_market_tickers(timeout: int = 30) -> Tuple[List[str], str]:
    """
    Fetch the full US stock market universe (NASDAQ + NYSE + NYSE American/AMEX + Arca/BATS/IEX
    common stocks & ADRs, excluding ETFs, warrants, rights, units, preferreds, and test issues).

    Primary source: Official NASDAQ Trader Symbol Directory (updated daily, free, no API key).
    Fallback source: Official SEC EDGAR company_tickers.json.
    """
    tickers: set[str] = set()
    sources_used: List[str] = []

    nasdaq_url = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
    other_url = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"

    try:
        resp = requests.get(nasdaq_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        lines = resp.text.splitlines()
        for line in lines[1:]:
            if not line or line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            raw_sym, sec_name, _cat, test_issue, _fin, _lot, etf, nextshares = parts[:8]
            if test_issue.strip().upper() == "Y" or etf.strip().upper() == "Y" or nextshares.strip().upper() == "Y":
                continue
            norm = _normalize_us_symbol(raw_sym, sec_name, is_nasdaq=True)
            if norm:
                tickers.add(norm)
        sources_used.append("NASDAQ Trader (nasdaqlisted)")
    except Exception as exc:
        print(f"[WARN] Failed fetching nasdaqlisted.txt: {exc}", file=sys.stderr)

    try:
        resp = requests.get(other_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        lines = resp.text.splitlines()
        for line in lines[1:]:
            if not line or line.startswith("File Creation Time"):
                continue
            parts = line.split("|")
            if len(parts) < 8:
                continue
            act_sym, sec_name, _exch, _cqs, etf, _lot, test_issue, _nasdaq_sym = parts[:8]
            if test_issue.strip().upper() == "Y" or etf.strip().upper() == "Y":
                continue
            norm = _normalize_us_symbol(act_sym, sec_name, is_nasdaq=False)
            if norm:
                tickers.add(norm)
        sources_used.append("NASDAQ Trader (otherlisted: NYSE/AMEX/Arca/BATS/IEX)")
    except Exception as exc:
        print(f"[WARN] Failed fetching otherlisted.txt: {exc}", file=sys.stderr)

    if len(tickers) >= 500:
        return sorted(tickers), " + ".join(sources_used)

    # Fallback: SEC EDGAR company_tickers.json
    try:
        sec_url = "https://www.sec.gov/files/company_tickers.json"
        resp = requests.get(sec_url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.values():
            raw_sym = str(item.get("ticker", ""))
            title = str(item.get("title", ""))
            norm = _normalize_us_symbol(raw_sym, title, is_nasdaq=False)
            if norm:
                tickers.add(norm)
        if tickers:
            return sorted(tickers), "SEC EDGAR (company_tickers.json)"
    except Exception as exc:
        print(f"[WARN] Failed fetching SEC EDGAR fallback: {exc}", file=sys.stderr)

    raise RuntimeError(
        "Unable to fetch US stock market ticker directory from NASDAQ Trader or SEC EDGAR."
    )


def fetch_wikipedia_index_tickers(index_name: str, timeout: int = 20) -> Tuple[List[str], str]:
    """Fetch S&P 500 or Nasdaq-100 constituent tickers from Wikipedia."""
    if index_name == "sp500":
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        syms = [str(s).strip().upper().replace(".", "-") for s in tables[0]["Symbol"].dropna()]
        return sorted(set(syms)), "Wikipedia S&P 500"
    if index_name == "nasdaq100":
        url = "https://en.wikipedia.org/wiki/Nasdaq-100"
        resp = requests.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        for tbl in tables:
            for col in ("Ticker", "Symbol"):
                if col in tbl.columns and len(tbl) >= 90:
                    syms = [str(s).strip().upper().replace(".", "-") for s in tbl[col].dropna()]
                    return sorted(set(syms)), "Wikipedia Nasdaq-100"
    raise RuntimeError(f"Could not parse constituent list for universe '{index_name}'.")


def resolve_universe(
    universe: str,
    tickers_arg: Optional[str] = None,
    tickers_file: Optional[Path] = None,
) -> Tuple[List[str], str, bool]:
    """
    Resolve the ticker universe.
    Returns (tickers, description, is_custom_list).
    """
    if tickers_file and tickers_file.exists():
        tickers = [
            line.strip().upper()
            for line in tickers_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        return list(dict.fromkeys(tickers)), f"Custom file ({tickers_file.name})", True

    if tickers_arg and tickers_arg.strip():
        tickers = [t.strip().upper() for t in tickers_arg.split(",") if t.strip()]
        return list(dict.fromkeys(tickers)), "Custom --tickers list", True

    if universe == "us_all":
        tickers, src = fetch_us_market_tickers()
        return tickers, f"Full US Stock Market [{src}]", False
    if universe in ("sp500", "nasdaq100"):
        tickers, src = fetch_wikipedia_index_tickers(universe)
        return tickers, f"{universe.upper()} [{src}]", False
    if universe == "default10":
        return list(DEFAULT_10_TICKERS), "Default 10 Momentum Stocks", True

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
    batch_size: int = 150,
    pause_seconds: float = 0.5,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Batch-download 15 months of daily OHLCV for benchmark and all candidate tickers."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Live mode requires `yfinance`. Install it locally with:\n"
            "  pip install -r requirements.txt\n"
            "Or run `python drive_screener-v2.py --demo` to test offline."
        ) from exc

    # Suppress noisy per-ticker yfinance error spam during full-market batch scans
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)

    bench_df = yf.download(benchmark, period="15mo", progress=False, auto_adjust=True)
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
                f"[Stage 1/2] Downloading OHLCV batch {b_idx + 1}/{total_batches} "
                f"({min(start + len(batch), total)}/{total} tickers, valid so far: {len(stock_data)})...",
                file=sys.stderr,
                flush=True,
            )
        try:
            raw = yf.download(
                batch if len(batch) > 1 else batch[0],
                period="15mo",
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

    # "auto": cascade through free providers until >= 3 quarters of YoY data
    chosen = base_fund
    if len(chosen.eps_yoy_quarters) < 3:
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
    universe_label: str,
    benchmark: str = "SPY",
    provider: str = "auto",
    av_api_key: Optional[str] = None,
    finnhub_api_key: Optional[str] = None,
    batch_size: int = 150,
    min_price: float = 5.0,
    min_avg_vol: float = 100_000.0,
    max_fundamentals: int = 120,
    workers: int = 5,
) -> Tuple[MarketTimingResult, List[StockScreenResult], List[Dict[str, Any]], Dict[str, Any]]:
    """
    Two-stage full-market DRIVE screening pipeline:
      Stage 1: Batch-download OHLCV and compute D/R/V technicals & true full-market RS Rating
               across the entire universe.
      Stage 2: Concurrently fetch multi-quarter fundamentals & sector data (I & E) for the top
               D + R finalists, then compute final DRIVE scores and sector leaders.
    """
    t0 = time.time()
    bench_df, stock_data = download_price_history_batch(
        tickers=tickers,
        benchmark=benchmark,
        batch_size=batch_size,
    )
    market = evaluate_market_timing(bench_df, benchmark=benchmark)

    tech_rows: List[Dict[str, Any]] = []
    for ticker, df in stock_data.items():
        try:
            row = analyze_stock_technicals(ticker, df, bench_df)
        except ValueError:
            continue
        if min_price > 0 and row["close"] < min_price:
            continue
        if min_avg_vol > 0 and row["avg_vol_50"] < min_avg_vol:
            continue
        tech_rows.append(row)

    stats: Dict[str, Any] = {
        "universe_label": universe_label,
        "universe_total": len(tickers),
        "downloaded_count": len(stock_data),
        "eligible_count": len(tech_rows),
        "min_price": min_price,
        "min_avg_vol": min_avg_vol,
        "uptrend_pass_count": 0,
        "uptrend_and_rs80_count": 0,
        "fundamentals_count": 0,
        "elapsed_seconds": 0.0,
    }

    if not tech_rows:
        stats["elapsed_seconds"] = round(time.time() - t0, 1)
        return market, [], [], stats

    # Compute TRUE market-wide RS Rating (1–99) across ALL eligible US stocks
    returns = pd.Series({r["ticker"]: r["return_12m_pct"] for r in tech_rows})
    rs_ranks = returns.rank(pct=True) * 98.0 + 1.0

    for r in tech_rows:
        rs_val = int(round(float(rs_ranks[r["ticker"]])))
        r["rs_rating"] = rs_val
        r["rs_pass"] = rs_val >= 80
        r["tech_score"] = _compute_preliminary_tech_score(r, rs_val)

    # Sort full-market technical table: Uptrend + RS>=80 first, then tech_score desc
    tech_rows.sort(
        key=lambda r: (
            1 if (r["uptrend_template_pass"] and r["rs_pass"]) else 0,
            1 if r["uptrend_template_pass"] else 0,
            r["tech_score"],
            r["rs_rating"],
        ),
        reverse=True,
    )

    uptrend_pass_count = sum(1 for r in tech_rows if r["uptrend_template_pass"])
    uptrend_rs80_count = sum(1 for r in tech_rows if r["uptrend_template_pass"] and r["rs_pass"])
    stats["uptrend_pass_count"] = uptrend_pass_count
    stats["uptrend_and_rs80_count"] = uptrend_rs80_count

    # Stage 2 finalist selection
    if max_fundamentals <= 0 or len(tech_rows) <= max_fundamentals:
        finalists = tech_rows
    else:
        finalists = tech_rows[:max_fundamentals]

    stats["fundamentals_count"] = len(finalists)
    print(
        f"[Stage 2/2] Full-market technical scan complete ({len(tech_rows)} eligible stocks; "
        f"{uptrend_pass_count} Uptrend PASS, {uptrend_rs80_count} Uptrend+RS>=80). "
        f"Fetching fundamentals for top {len(finalists)} finalists...",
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
    return market, results, tech_rows, stats



def generate_demo_data() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, StockFundamentals]]:
    """Generate realistic synthetic market & stock data to test all DRIVE rules offline."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-12-24", periods=280)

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


def print_report(
    market: MarketTimingResult,
    results: List[StockScreenResult],
    universe_stats: Optional[Dict[str, Any]] = None,
    top_n: int = 50,
) -> None:
    print("=" * 78)
    print("DRIVE MOMENTUM STOCK SCREENER REPORT (v2 - Full US Market)")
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
            f"Funnel  : {universe_stats['universe_total']:,} listed tickers"
            f" -> {universe_stats['downloaded_count']:,} with >=221d OHLCV"
            f" -> {universe_stats['eligible_count']:,} eligible "
            f"(Close>=${universe_stats['min_price']:g}, 50dAvgVol>={int(universe_stats['min_avg_vol']):,})"
        )
        print(
            f"Signals : {universe_stats['uptrend_pass_count']:,} passed Uptrend Template (D) | "
            f"{universe_stats['uptrend_and_rs80_count']:,} passed Uptrend + RS>=80 (D+R) | "
            f"{universe_stats['fundamentals_count']:,} enriched with Fundamentals (I+E) "
            f"in {universe_stats['elapsed_seconds']}s"
        )
    else:
        qualified = [r for r in results if r.uptrend_template_pass]
        print(
            f"Screened {len(results)} stocks -> {len(qualified)} passed Uptrend Template (D)"
        )

    display_results = results[:top_n] if top_n > 0 else results
    if len(results) > len(display_results):
        print(f"Showing Top {len(display_results)} of {len(results)} enriched stocks (full list in CSV):")
    print("-" * 78)

    for rank, r in enumerate(display_results, start=1):
        leader_tag = " [SECTOR #1 LEADER]" if r.is_sector_leader else ""
        breakout_tag = " [BREAKOUT +50% VOL!]" if r.breakout_volume_surge else ""
        code33_tag = " [CODE 33]" if r.code_33 else ""
        print(
            f"#{rank:<3} {r.ticker:<8} | Score: {r.drive_score:>5.1f} | Sector: {r.sector} (#{r.sector_rank})"
            f"{leader_tag}{breakout_tag}{code33_tag}"
        )
        print(
            f"   D: Uptrend={'PASS' if r.uptrend_template_pass else 'FAIL'} "
            f"(Close={r.close}, 50MA={r.sma_50}, 200MA={r.sma_200}, "
            f"Dist52wH={r.dist_from_52w_high_pct:.1f}%)"
        )
        print(
            f"   R: RS_Rating={r.rs_rating} ({'PASS>=80' if r.rs_pass else 'LOW'}) | "
            f"12M_Ret={r.return_12m_pct:+.1f}% | RS_Line_NewHigh={r.rs_line_new_high}"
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


def export_csv(results: List[StockScreenResult], output_path: Path) -> None:
    rows = [
        {
            "ticker": r.ticker,
            "drive_score": r.drive_score,
            "sector": r.sector,
            "sector_rank": r.sector_rank,
            "is_sector_leader": r.is_sector_leader,
            "close": r.close,
            "high_52w": r.high_52w,
            "dist_from_52w_high_pct": r.dist_from_52w_high_pct,
            "uptrend_template_pass": r.uptrend_template_pass,
            "rs_rating": r.rs_rating,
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
            "tech_score": r["tech_score"],
            "uptrend_template_pass": r["uptrend_template_pass"],
            "rs_rating": r["rs_rating"],
            "rs_pass": r["rs_pass"],
            "rs_line_new_high": r["rs_line_new_high"],
            "close": r["close"],
            "avg_vol_50": int(r["avg_vol_50"]),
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
    print(f"Saved full-market technical results ({len(rows)} rows) to: {output_path}")


def export_markdown_summary(
    market: MarketTimingResult,
    results: List[StockScreenResult],
    output_path: Path,
    universe_stats: Optional[Dict[str, Any]] = None,
    top_n: int = 50,
) -> None:
    lines: List[str] = [
        "## DRIVE Momentum Stock Screener Report (v2)",
        "",
        f"### Market Timing (`{market.benchmark}` as of {market.as_of_date}): **{market.status_label}**",
        f"- **Close**: `{market.close}` | **20-SMA**: `{market.sma_20}` ({'Above' if market.above_sma_20 else 'Below'})",
        f"- **Distribution Days (1M)**: `{market.distribution_days_1m}/4` | **FTD**: `{'Yes (' + str(market.ftd_date) + ')' if market.ftd_detected else 'No'}` | **MACD Bullish**: `{'Yes' if market.macd_bullish else 'No'}`",
        "",
    ]

    if universe_stats:
        lines.extend([
            "### Full-Market Screening Funnel",
            f"- **Universe**: {universe_stats['universe_label']}",
            f"- **Listed Tickers**: `{universe_stats['universe_total']:,}` -> **>=221d OHLCV**: `{universe_stats['downloaded_count']:,}` -> **Eligible**: `{universe_stats['eligible_count']:,}` (Close >= `${universe_stats['min_price']:g}`, 50d Avg Vol >= `{int(universe_stats['min_avg_vol']):,}`)",
            f"- **Uptrend PASS (D)**: `{universe_stats['uptrend_pass_count']:,}` | **Uptrend + RS >= 80 (D+R)**: `{universe_stats['uptrend_and_rs80_count']:,}` | **Fundamentals Enriched (I+E)**: `{universe_stats['fundamentals_count']:,}` | **Runtime**: `{universe_stats['elapsed_seconds']}s`",
            "",
        ])

    display_results = results[:top_n] if top_n > 0 else results
    lines.extend([
        f"### Top {len(display_results)} DRIVE Candidates",
        "",
        "| # | Ticker | Score | Sector | Close | Dist 52W H | Uptrend | RS | 12M Ret | MVP | EPS YoY | Sales YoY | Tags |",
        "|---:|:---|---:|:---|---:|---:|:---:|---:|---:|:---|---:|---:|:---|",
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
        lines.append(
            f"| {rank} | **{r.ticker}** | {r.drive_score:.1f} | {r.sector} (#{r.sector_rank}) | "
            f"{r.close:.2f} | {r.dist_from_52w_high_pct:.1f}% | {'PASS' if r.uptrend_template_pass else 'FAIL'} | "
            f"{r.rs_rating} | {r.return_12m_pct:+.1f}% | {mvp_short} | {eps_s} | {sales_s} | {', '.join(tags)} |"
        )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved Markdown summary to: {output_path}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated DRIVE Momentum Stock Screening Framework (v2 - Full US Market Default)"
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
        help="Built-in stock universe for --live mode (default: us_all = Full US Stock Market).",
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
        help="Minimum closing price filter (default: 5.0 for market universes, 0 for custom lists).",
    )
    parser.add_argument(
        "--min-avg-vol",
        type=float,
        default=None,
        help="Minimum 50-day average volume filter (default: 100000 for market universes, 0 for custom lists).",
    )
    parser.add_argument(
        "--max-fundamentals",
        type=int,
        default=120,
        help="Max top technical finalists to enrich with multi-quarter fundamentals in Stage 2 (0 = all, default: 120).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=150,
        help="Ticker batch size for yfinance OHLCV downloads (default: 150).",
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
        help="Output CSV file path for full 5-pillar DRIVE results.",
    )
    parser.add_argument(
        "--all-technicals-output",
        type=Path,
        default=None,
        help="Optional CSV path to export Stage 1 full-market technicals & RS Ratings for ALL eligible stocks.",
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

    tickers, universe_label, is_custom = resolve_universe(
        universe=args.universe,
        tickers_arg=args.tickers,
        tickers_file=args.tickers_file,
    )
    min_price = args.min_price if args.min_price is not None else (0.0 if is_custom else 5.0)
    min_avg_vol = args.min_avg_vol if args.min_avg_vol is not None else (0.0 if is_custom else 100_000.0)

    print(
        f"[Init] Resolved universe: {universe_label} ({len(tickers):,} tickers)",
        file=sys.stderr,
        flush=True,
    )

    market, results, tech_rows, stats = run_two_stage_live_screener(
        tickers=tickers,
        universe_label=universe_label,
        benchmark=args.benchmark,
        provider=args.fundamentals_provider,
        av_api_key=args.av_key,
        finnhub_api_key=args.finnhub_key,
        batch_size=args.batch_size,
        min_price=min_price,
        min_avg_vol=min_avg_vol,
        max_fundamentals=args.max_fundamentals,
        workers=args.workers,
    )
    print_report(market, results, universe_stats=stats, top_n=args.top)
    export_csv(results, args.output)
    if args.all_technicals_output and tech_rows:
        export_all_technicals_csv(tech_rows, args.all_technicals_output)
    if args.markdown_summary:
        export_markdown_summary(
            market,
            results,
            args.markdown_summary,
            universe_stats=stats,
            top_n=args.top,
        )


if __name__ == "__main__":
    main()
