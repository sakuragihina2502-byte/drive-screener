#!/usr/bin/env python3
"""
DRIVE Momentum Stock Screening Framework
========================================
Automated stock screener implementing the 5-pillar DRIVE methodology:
  D - Direction (Market Timing Gatekeeper + Stock Uptrend Template)
  R - Relative Strength (RS Rating >= 80, RS Line New Highs)
  I - Industry Group (Sector Strength & True Leader Ranking)
  V - Volume (Institutional Accumulation & MVP / Ants Indicator)
  E - Earnings (EPS/Sales Growth, Code 33, Earnings Surprises)

Usage:
  1. Demo mode (offline test with realistic sample data):
       python drive_screener.py --demo

  2. Live Yahoo Finance mode (requires `pip install yfinance`):
       python drive_screener.py --live --tickers NVDA,AVGO,TSLA,MSTR,AMR,HCC,HIMS,PLTR

  3. Live mode with a tickers file (one ticker per line):
       python drive_screener.py --live --tickers-file watchlist.txt --output results.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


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
    annual_eps_growth_2_3y: Optional[float] = None                    # (%)
    forward_eps_growth_1_2y: Optional[float] = None                   # (%)
    recent_eps_beats: int = 0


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
    eps_50_plus: bool
    code_33: bool
    recent_eps_beats: int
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
      - Follow Through Day (FTD): gain >= 1.5% on higher volume than prior day
        (ideally days 4-10 after a swing low).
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

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_bullish = bool(macd.iloc[-1] > signal.iloc[-1])

    # Distribution Days in the last 21 trading days (~1 month)
    recent = df.tail(21)
    dist_mask = (recent["pct_chg"] <= -0.2) & recent["vol_up"]
    dist_days = int(dist_mask.sum())

    # Follow Through Day in the last 21 trading days (gain >= 1.5% & higher volume)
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
    df = stock_df.copy().sort_index()
    if len(df) < 220:
        raise ValueError(f"{ticker}: need at least 220 trading days, got {len(df)}")

    close = df["Close"]
    high = df["High"]
    vol = df["Volume"]

    sma_50 = close.rolling(50).mean()
    sma_200 = close.rolling(200).mean()
    vol_50 = vol.rolling(50).mean()

    latest_close = float(close.iloc[-1])
    latest_sma50 = float(sma_50.iloc[-1])
    latest_sma200 = float(sma_200.iloc[-1])

    # 52-week high (252 trading days)
    window_52w = min(252, len(df))
    high_52w = float(high.tail(window_52w).max())
    dist_52w_pct = ((high_52w - latest_close) / high_52w) * 100.0

    # Uptrend Template (5 conditions)
    c1_above_50 = latest_close > latest_sma50
    c2_50_above_200 = latest_sma50 > latest_sma200
    c3_mas_rising = (
        latest_sma50 > float(sma_50.iloc[-21])
        and latest_sma200 > float(sma_200.iloc[-21])
    )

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

    # 12-month return for RS Rating ranking across universe
    lookback_12m = min(252, len(df) - 1)
    ret_12m_pct = (
        (latest_close - float(close.iloc[-lookback_12m - 1]))
        / float(close.iloc[-lookback_12m - 1])
    ) * 100.0

    # Prior gain before recent ~30-day consolidation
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

    # RS Line (stock / benchmark) hitting a 52-week high
    aligned = pd.concat(
        [close.rename("stock"), benchmark_df["Close"].rename("bench")],
        axis=1,
        join="inner",
    ).dropna()
    rs_line = aligned["stock"] / aligned["bench"]
    rs_window = min(252, len(rs_line))
    rs_line_new_high = bool(
        rs_line.iloc[-1] >= rs_line.tail(rs_window).max() * 0.995
    )

    # Volume footprints & Breakout Volume Surge (>= 50% above 50-day avg)
    mvp_status, mvp_details = compute_mvp_indicator(df)

    last_20 = df.tail(20).copy()
    last_20["ret"] = last_20["Close"].pct_change()
    inst_acc_days = int(
        ((last_20["ret"] > 0) & (last_20["Volume"] >= 1.5 * vol_50.tail(20))).sum()
    )

    # Breakout check: close > prior 20-day high AND volume >= 1.5x 50-day avg volume
    prior_20_high = float(high.iloc[-21:-1].max())
    latest_vol = float(vol.iloc[-1])
    latest_vol50 = float(vol_50.iloc[-1])
    breakout_vol_surge = bool(
        latest_close > prior_20_high and latest_vol >= 1.5 * latest_vol50
    )

    return {
        "ticker": ticker,
        "close": round(latest_close, 2),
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

    # Compute RS Rating (1-99 percentile) from 12-month returns
    returns = pd.Series({r["ticker"]: r["return_12m_pct"] for r in tech_rows})
    rs_ranks = returns.rank(pct=True) * 98.0 + 1.0  # maps [0..1] -> [1..99]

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

        # Composite DRIVE score (0-100) for ranking sector leaders & overall watchlist
        score = 0.0
        score += 25.0 if r["uptrend_template_pass"] else sum(r["uptrend_checks"].values()) * 4.0
        score += (rs_rating / 99.0) * 25.0
        score += max(0.0, 15.0 - r["dist_from_52w_high_pct"])  # closer to 52w high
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
                eps_50_plus=eps_50_plus,
                code_33=code_33,
                recent_eps_beats=fund.recent_eps_beats,
                drive_score=round(score, 1),
            )
        )

    # I: Rank stocks within each Industry Group using the 4 leader criteria:
    #    1) RS Rating, 2) Distance to 52w high, 3) Prior gain %, 4) Earnings/Sales growth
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
# Data Loaders: Live (yfinance) & Offline Demo Mode
# ---------------------------------------------------------------------------

def load_live_data(
    tickers: List[str],
    benchmark: str = "SPY",
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, StockFundamentals]]:
    """Fetch 15 months of daily OHLCV and basic fundamentals via yfinance."""
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Live mode requires `yfinance`. Install it locally with:\n"
            "  pip install yfinance pandas numpy\n"
            "Or run `python drive_screener.py --demo` to test offline."
        ) from exc

    bench_df = yf.download(benchmark, period="15mo", progress=False, auto_adjust=True)
    if bench_df.empty:
        raise RuntimeError(f"Failed to download benchmark {benchmark}.")
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)

    stock_data: Dict[str, pd.DataFrame] = {}
    fundamentals: Dict[str, StockFundamentals] = {}

    for t in tickers:
        df = yf.download(t, period="15mo", progress=False, auto_adjust=True)
        if df.empty:
            print(f"[WARN] No price data for {t}", file=sys.stderr)
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        stock_data[t] = df

        info = yf.Ticker(t).info or {}
        sector = info.get("sector", "Unknown")
        eps_g = info.get("earningsQuarterlyGrowth")
        rev_g = info.get("revenueGrowth")
        fundamentals[t] = StockFundamentals(
            ticker=t,
            sector=sector,
            eps_yoy_quarters=[round(eps_g * 100, 1)] if eps_g is not None else [],
            sales_yoy_quarters=[round(rev_g * 100, 1)] if rev_g is not None else [],
        )

    return bench_df, stock_data, fundamentals


def generate_demo_data() -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], Dict[str, StockFundamentals]]:
    """Generate realistic synthetic market & stock data to test all DRIVE rules offline."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end="2026-12-24", periods=280)

    # Benchmark (SPY) with a recent Follow Through Day & bullish trend
    bench_rets = rng.normal(0.0005, 0.008, size=len(dates))
    bench_rets[-5] = 0.019  # +1.9% Follow Through Day
    bench_close = 500.0 * np.cumprod(1.0 + bench_rets)
    bench_vol = rng.integers(55_000_000, 80_000_000, size=len(dates)).astype(float)
    bench_vol[-5] = bench_vol[-6] * 1.35  # Higher volume on FTD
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
        "NVDA_DEMO": make_stock(0.0035, 1.45, True),    # Strong Semis leader + MVP + Breakout
        "AVGO_DEMO": make_stock(0.0022, 1.10, False),   # Semis #2
        "HIMS_DEMO": make_stock(0.0032, 1.40, True),    # Healthcare leader + Code 33
        "AMR_DEMO": make_stock(0.0026, 1.25, True),     # Coal/Materials #1
        "HCC_DEMO": make_stock(0.0014, 1.00, False),    # Coal/Materials #2 laggard
        "WEAK_DEMO": make_stock(-0.0015, 0.90, False),  # Stage 4 downtrend (filtered out)
    }

    fundamentals = {
        "NVDA_DEMO": StockFundamentals(
            ticker="NVDA_DEMO",
            sector="Semiconductors",
            eps_yoy_quarters=[120.0, 145.0, 168.0],
            sales_yoy_quarters=[85.0, 94.0, 112.0],
            margin_quarters=[48.0, 52.0, 55.0],
            recent_eps_beats=4,
        ),
        "AVGO_DEMO": StockFundamentals(
            ticker="AVGO_DEMO",
            sector="Semiconductors",
            eps_yoy_quarters=[28.0, 32.0, 35.0],
            sales_yoy_quarters=[22.0, 25.0, 27.0],
            margin_quarters=[38.0, 39.0, 39.5],
            recent_eps_beats=3,
        ),
        "HIMS_DEMO": StockFundamentals(
            ticker="HIMS_DEMO",
            sector="Healthcare",
            eps_yoy_quarters=[200.0, 300.0, 900.0],
            sales_yoy_quarters=[46.0, 52.0, 77.0],
            margin_quarters=[12.0, 15.0, 18.0],
            recent_eps_beats=4,
        ),
        "AMR_DEMO": StockFundamentals(
            ticker="AMR_DEMO",
            sector="Basic Materials",
            eps_yoy_quarters=[45.0, 58.0, 72.0],
            sales_yoy_quarters=[30.0, 38.0, 44.0],
            margin_quarters=[22.0, 24.0, 25.0],
            recent_eps_beats=3,
        ),
        "HCC_DEMO": StockFundamentals(
            ticker="HCC_DEMO",
            sector="Basic Materials",
            eps_yoy_quarters=[12.0, 15.0, 14.0],
            sales_yoy_quarters=[8.0, 10.0, 9.0],
            margin_quarters=[18.0, 18.5, 18.0],
            recent_eps_beats=1,
        ),
        "WEAK_DEMO": StockFundamentals(
            ticker="WEAK_DEMO",
            sector="Consumer",
            eps_yoy_quarters=[-15.0, -22.0, -30.0],
            sales_yoy_quarters=[-5.0, -8.0, -10.0],
            margin_quarters=[10.0, 8.0, 6.0],
            recent_eps_beats=0,
        ),
    }

    return bench_df, stock_data, fundamentals


# ---------------------------------------------------------------------------
# Reporting & Export
# ---------------------------------------------------------------------------

def print_report(market: MarketTimingResult, results: List[StockScreenResult]) -> None:
    print("=" * 78)
    print("DRIVE MOMENTUM STOCK SCREENER REPORT")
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

    qualified = [r for r in results if r.uptrend_template_pass]
    print(
        f"Screened {len(results)} stocks -> {len(qualified)} passed Uptrend Template (D)"
    )
    print("-" * 78)

    for r in results:
        leader_tag = " [SECTOR #1 LEADER]" if r.is_sector_leader else ""
        breakout_tag = " [BREAKOUT +50% VOL!]" if r.breakout_volume_surge else ""
        code33_tag = " [CODE 33]" if r.code_33 else ""
        print(
            f"{r.ticker:<10} | Score: {r.drive_score:>5.1f} | Sector: {r.sector} (#{r.sector_rank})"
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
        eps_str = f"{r.latest_eps_yoy_pct:+.1f}%" if r.latest_eps_yoy_pct is not None else "N/A"
        sales_str = f"{r.latest_sales_yoy_pct:+.1f}%" if r.latest_sales_yoy_pct is not None else "N/A"
        print(
            f"   E: EPS_YoY={eps_str} | Sales_YoY={sales_str} | "
            f"Beats={r.recent_eps_beats} | Code33={r.code_33}"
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
            "prior_gain_pct": r.prior_gain_pct,
            "mvp_status": r.mvp_status,
            "inst_accumulation_days_20d": r.inst_accumulation_days_20d,
            "breakout_volume_surge": r.breakout_volume_surge,
            "latest_eps_yoy_pct": r.latest_eps_yoy_pct,
            "latest_sales_yoy_pct": r.latest_sales_yoy_pct,
            "code_33": r.code_33,
            "recent_eps_beats": r.recent_eps_beats,
        }
        for r in results
    ]
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Saved screening results to: {output_path}")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated DRIVE Momentum Stock Screening Framework"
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
        help="Fetch live market data via yfinance (requires internet & yfinance).",
    )
    parser.add_argument(
        "--tickers",
        type=str,
        default="NVDA,AVGO,TSM,TSLA,MSTR,AMR,HCC,HIMS,PLTR,SMCI",
        help="Comma-separated list of tickers for --live mode.",
    )
    parser.add_argument(
        "--tickers-file",
        type=Path,
        default=None,
        help="Optional text file with one ticker per line.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="SPY",
        help="Market benchmark ticker for Market Timing & RS Line (default: SPY).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("drive_screening_results.csv"),
        help="Output CSV file path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.demo:
        bench_df, stock_data, fundamentals = generate_demo_data()
        benchmark_name = "SPY_DEMO"
    else:
        if args.tickers_file and args.tickers_file.exists():
            tickers = [
                line.strip().upper()
                for line in args.tickers_file.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
        else:
            tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        bench_df, stock_data, fundamentals = load_live_data(
            tickers, benchmark=args.benchmark
        )
        benchmark_name = args.benchmark

    market, results = run_drive_screener(
        stock_data=stock_data,
        benchmark_df=bench_df,
        fundamentals=fundamentals,
        benchmark_name=benchmark_name,
    )
    print_report(market, results)
    export_csv(results, args.output)


if __name__ == "__main__":
    main()
