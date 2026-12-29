#!/usr/bin/env python3
"""
Build a compact, UI-ready JSON snapshot (`web/data/latest_full_us.json`) from
DRIVE Screener v2 CSV & Markdown outputs so the Cloud Run web interface loads
the latest Full US Market screening results instantaneously.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _to_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "n/a"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(val: Any) -> Optional[int]:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _to_bool(val: Any) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes"}


def _parse_float_list(val: Any) -> List[float]:
    if not val:
        return []
    out: List[float] = []
    for part in str(val).split("|"):
        f = _to_float(part)
        if f is not None:
            out.append(round(f, 1))
    return out


def _parse_summary_md(md_text: str) -> Dict[str, Any]:
    """Extract structured Market Timing (D) and Screening Funnel metadata from summary.md."""
    market: Dict[str, Any] = {
        "benchmark": "SPY",
        "as_of_date": "",
        "status_label": "UNKNOWN",
        "buy_window_open": False,
        "close": None,
        "sma_20": None,
        "above_sma_20": True,
        "power_trend": False,
        "distribution_days_1m": 0,
        "expired_dist_days": 0,
        "ftd_detected": False,
        "ftd_date": None,
        "macd_bullish": False,
        "qqq": None,
        "risk_on": None,
        "breadth": None,
    }
    funnel: Dict[str, Any] = {
        "universe_label": "Full US Market (Stocks + ETFs/ETNs)",
        "inst_stocks": 0,
        "stage2_pass": 0,
        "dr_80_plus": 0,
        "vcp_tight": 0,
        "pocket_pivots": 0,
        "blue_dots": 0,
        "step_downs": 0,
        "etfs_eligible": 0,
        "etfs_dr_80": 0,
        "excluded_total": 0,
        "excluded_spacs": 0,
        "excluded_illiquid": 0,
        "enriched_finalists": 0,
        "elapsed_seconds": None,
    }

    m = re.search(r"Market Timing \(`([^`]+)` as of ([^)]+)\):\s*\*\*([^*]+)\*\*", md_text)
    if m:
        market["benchmark"] = m.group(1)
        market["as_of_date"] = m.group(2).strip()
        market["status_label"] = m.group(3).strip()
        market["buy_window_open"] = "OPEN" in market["status_label"].upper()

    m = re.search(r"\*\*Close\*\*:\s*`([^`]+)`\s*\|\s*\*\*20-SMA\*\*:\s*`([^`]+)`\s*\(([^)]+)\)\s*\|\s*\*\*Power Trend\*\*:\s*`([^`]+)`", md_text)
    if m:
        market["close"] = _to_float(m.group(1))
        market["sma_20"] = _to_float(m.group(2))
        market["above_sma_20"] = "above" in m.group(3).lower()
        market["power_trend"] = m.group(4).strip().upper() == "ON"

    m = re.search(r"\*\*Active Dist Days \(25d\)\*\*:\s*`(\d+)/5`\s*\(`(\d+)` expired[^)]*\)\s*\|\s*\*\*FTD \(Day 4\+\)\*\*:\s*`([^`]+)`\s*\|\s*\*\*MACD Bullish\*\*:\s*`([^`]+)`", md_text)
    if m:
        market["distribution_days_1m"] = int(m.group(1))
        market["expired_dist_days"] = int(m.group(2))
        ftd_str = m.group(3).strip()
        market["ftd_detected"] = ftd_str.lower().startswith("yes")
        ftd_dt = re.search(r"\(([^)]+)\)", ftd_str)
        market["ftd_date"] = ftd_dt.group(1) if ftd_dt else None
        market["macd_bullish"] = m.group(4).strip().lower() == "yes"

    m = re.search(r"\*\*QQQ Dual-Index\*\*:\s*\*\*([^*]+)\*\*\s*\(Close `([^`]+)`, Active Dist `(\d+)/5`, Power Trend `([^`]+)`\)", md_text)
    if m:
        market["qqq"] = {
            "status_label": m.group(1).strip(),
            "buy_window_open": "OPEN" in m.group(1).upper(),
            "close": _to_float(m.group(2)),
            "distribution_days_1m": int(m.group(3)),
            "power_trend": m.group(4).strip().upper() == "ON",
        }

    m = re.search(r"\*\*Risk-On Ratio \(`XLY/XLP`\)\*\*:\s*`([^`]+)` vs 50MA `([^`]+)` -> \*\*([^*]+)\*\*", md_text)
    if m:
        market["risk_on"] = {
            "ratio": _to_float(m.group(1)),
            "sma50": _to_float(m.group(2)),
            "regime": m.group(3).strip(),
        }

    m = re.search(
        r"\*\*Full-Market Internal Breadth\*\*:\s*`>50MA`:\s*`([^`]+)%`\s*\(([^)]+)\)\s*\|\s*`>200MA`:\s*`([^`]+)%`\s*\|\s*`Stage 2 Pass`:\s*`([^`]+)%`\s*\|\s*`52W NH/NL`:\s*`(\d+)/(\d+)`\s*\(Net `([^`]+)`, H/L `([^`]+)%`\)",
        md_text,
    )
    if m:
        market["breadth"] = {
            "pct_above_50ma": _to_float(m.group(1)),
            "breadth_label": m.group(2).strip(),
            "pct_above_200ma": _to_float(m.group(3)),
            "pct_stage2_pass": _to_float(m.group(4)),
            "new_highs_52w": int(m.group(5)),
            "new_lows_52w": int(m.group(6)),
            "net_new_highs": int(m.group(7).replace("+", "")),
            "hl_ratio_pct": _to_float(m.group(8)),
        }

    m = re.search(r"\*\*Universe\*\*:\s*(.+)", md_text)
    if m:
        funnel["universe_label"] = m.group(1).strip()

    m = re.search(
        r"\*\*Pool 1 — Institutional Stocks\*\*:\s*`([\d,]+)`\s*\(`([\d,]+)` Stage 2 PASS \| `([\d,]+)` D\+R>=80 \| `([\d,]+)` VCP Tight \| `([\d,]+)` Pocket Pivots \| `([\d,]+)` Blue Dots \| `([\d,]+)` Step-Down Warnings\)",
        md_text,
    )
    if m:
        funnel["inst_stocks"] = int(m.group(1).replace(",", ""))
        funnel["stage2_pass"] = int(m.group(2).replace(",", ""))
        funnel["dr_80_plus"] = int(m.group(3).replace(",", ""))
        funnel["vcp_tight"] = int(m.group(4).replace(",", ""))
        funnel["pocket_pivots"] = int(m.group(5).replace(",", ""))
        funnel["blue_dots"] = int(m.group(6).replace(",", ""))
        funnel["step_downs"] = int(m.group(7).replace(",", ""))

    m = re.search(r"\*\*Pool 2 — ETFs / ETNs\*\*:\s*`([\d,]+)`\s*\(`([\d,]+)` Stage 2 \+ RS>=80\)", md_text)
    if m:
        funnel["etfs_eligible"] = int(m.group(1).replace(",", ""))
        funnel["etfs_dr_80"] = int(m.group(2).replace(",", ""))

    m = re.search(r"\*\*Pool 3 — Excluded \(Unrated\)\*\*:\s*`([\d,]+)`\s*\(`([\d,]+)` SPACs \+ `([\d,]+)` Low-Price / Illiquid\)", md_text)
    if m:
        funnel["excluded_total"] = int(m.group(1).replace(",", ""))
        funnel["excluded_spacs"] = int(m.group(2).replace(",", ""))
        funnel["excluded_illiquid"] = int(m.group(3).replace(",", ""))

    m = re.search(r"\*\*Enriched Finalists\*\*:\s*`([\d,]+)`\s*\|\s*\*\*Runtime\*\*:\s*`([^`]+)s`", md_text)
    if m:
        funnel["enriched_finalists"] = int(m.group(1).replace(",", ""))
        funnel["elapsed_seconds"] = _to_float(m.group(2))

    return {"market": market, "funnel": funnel}


def _build_industries(stocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    import math
    from gics_taxonomy import get_gics_industry_from_code

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in stocks:
        c6, l3_name = get_gics_industry_from_code(s.get("gics_code") or "")
        if l3_name:
            s["industry"] = l3_name
            s["gics_code"] = c6
        ind = s.get("industry") or "Unknown"
        if ind != "Unknown":
            groups[ind].append(s)

    ranked: List[Dict[str, Any]] = []
    for ind, items in groups.items():
        items_sorted = sorted(
            items,
            key=lambda x: (x.get("rs_rating") or 0, -(x.get("dist_from_52w_high_pct") or 0), x.get("drive_score") or 0),
            reverse=True,
        )
        avg_rs = round(sum((x.get("rs_rating") or 0) for x in items) / len(items), 1)
        avg_score = round(sum((x.get("drive_score") or 0) for x in items) / len(items), 1)
        strength = round(avg_rs + min(8.0, 2.5 * math.log1p(len(items))), 2)
        ranked.append(
            {
                "industry": ind,
                "gics_code": items_sorted[0].get("gics_code") or "",
                "gics_industry_group": items_sorted[0].get("gics_industry_group") or "Unknown",
                "sector": items_sorted[0].get("sector") or "Unknown",
                "count": len(items),
                "avg_rs": avg_rs,
                "avg_score": avg_score,
                "group_strength": strength,
                "leader": items_sorted[0]["ticker"],
                "top_tickers": [x["ticker"] for x in items_sorted[:5]],
                "_members": items_sorted,
            }
        )
    ranked.sort(key=lambda x: (x["count"] >= 2, x["group_strength"], x["avg_rs"]), reverse=True)
    for g_rank, info in enumerate(ranked, start=1):
        info["rank"] = g_rank
        for s_rank, st in enumerate(info["_members"], start=1):
            st["industry_group_rank"] = g_rank
            st["industry_stock_rank"] = s_rank
            st["is_industry_leader"] = (
                s_rank == 1 and bool(st.get("uptrend_template_pass")) and (st.get("rs_rating") or 0) >= 80
            )
        del info["_members"]
    return ranked


def build_snapshot(input_dir: Path, output_path: Path, run_label: str = "Full US Market (MSCI GICS®)") -> Dict[str, Any]:
    from gics_taxonomy import map_text_to_gics

    summary_md = (input_dir / "summary.md").read_text(encoding="utf-8") if (input_dir / "summary.md").exists() else ""
    parsed_meta = _parse_summary_md(summary_md)

    # 1. Enriched Finalists (120 stocks), normalized to official MSCI GICS®
    stocks: List[Dict[str, Any]] = []
    with (input_dir / "drive_screening_results.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw_sec = row.get("sector") or "Unknown"
            raw_ind = row.get("industry") or "Unknown"
            gics_code = row.get("gics_code") or ""
            gics_grp = row.get("gics_industry_group") or "Unknown"
            prov = row.get("fundamentals_provider") or "yfinance"
            if not gics_code or gics_grp == "Unknown":
                gics = map_text_to_gics(raw_sec, raw_ind, source="msci_gics")
                if gics.is_known:
                    raw_sec = gics.sector
                    gics_grp = gics.industry_group
                    raw_ind = gics.sub_industry
                    gics_code = gics.sub_industry_code
                    prov = prov.replace("+sec_edgar", "+msci_gics")
                    if "gics" not in prov.lower():
                        prov = f"{prov}+msci_gics"

            stocks.append(
                {
                    "ticker": row["ticker"],
                    "peer_pool": row.get("peer_pool", "INSTITUTIONAL_STOCK"),
                    "drive_score": _to_float(row.get("drive_score")) or 0.0,
                    "sector": raw_sec,
                    "sector_rank": _to_int(row.get("sector_rank")),
                    "is_sector_leader": _to_bool(row.get("is_sector_leader")),
                    "gics_industry_group": gics_grp,
                    "gics_code": gics_code,
                    "industry": raw_ind,
                    "industry_group_rank": _to_int(row.get("industry_group_rank")),
                    "industry_stock_rank": _to_int(row.get("industry_stock_rank")),
                    "is_industry_leader": _to_bool(row.get("is_industry_leader")),
                    "close": _to_float(row.get("close")) or 0.0,
                    "avg_dollar_vol_50": _to_float(row.get("avg_dollar_vol_50")) or 0.0,
                    "high_52w": _to_float(row.get("high_52w")) or 0.0,
                    "low_52w": _to_float(row.get("low_52w")) or 0.0,
                    "dist_from_52w_high_pct": _to_float(row.get("dist_from_52w_high_pct")) or 0.0,
                    "above_52w_low_pct": _to_float(row.get("above_52w_low_pct")) or 0.0,
                    "sma_50": _to_float(row.get("sma_50")) or 0.0,
                    "sma_150": _to_float(row.get("sma_150")) or 0.0,
                    "sma_200": _to_float(row.get("sma_200")) or 0.0,
                    "sma200_rising_days": _to_int(row.get("sma200_rising_days")) or 0,
                    "sma200_slope_tier": (row.get("sma200_slope_tier") or "Weak (<1M)").strip(),
                    "sma200_slope_1m_pct": _to_float(row.get("sma200_slope_1m_pct")),
                    "sma200_slope_3m_pct": _to_float(row.get("sma200_slope_3m_pct")),
                    "uptrend_template_pass": _to_bool(row.get("uptrend_template_pass")),
                    "rs_rating": _to_int(row.get("rs_rating")) or 0,
                    "rs_6m": _to_int(row.get("rs_6m")),
                    "rs_3m": _to_int(row.get("rs_3m")),
                    "rs_1w_ago": _to_int(row.get("rs_1w_ago")),
                    "rs_2w_ago": _to_int(row.get("rs_2w_ago")),
                    "rs_1m_ago": _to_int(row.get("rs_1m_ago")),
                    "rs_3m_ago": _to_int(row.get("rs_3m_ago")),
                    "rs_delta_1w": _to_int(row.get("rs_delta_1w")),
                    "rs_delta_1m": _to_int(row.get("rs_delta_1m")),
                    "rs_trend": row.get("rs_trend") or "Neutral",
                    "rs_trajectory": row.get("rs_trajectory") or "",
                    "rs_line_new_high": _to_bool(row.get("rs_line_new_high")),
                    "rs_new_high_before_price": _to_bool(row.get("rs_new_high_before_price")),
                    "fip_id": _to_float(row.get("fip_id")),
                    "fip_label": row.get("fip_label") or "N/A",
                    "return_12m_pct": _to_float(row.get("return_12m_pct")) or 0.0,
                    "prior_gain_pct": _to_float(row.get("prior_gain_pct")) or 0.0,
                    "mvp_status": row.get("mvp_status") or "None",
                    "up_down_vol_ratio_50": _to_float(row.get("up_down_vol_ratio_50")) or 1.0,
                    "inst_accumulation_days_20d": _to_int(row.get("inst_accumulation_days_20d")) or 0,
                    "breakout_volume_surge": _to_bool(row.get("breakout_volume_surge")),
                    "atr_pct": _to_float(row.get("atr_pct")) or 0.0,
                    "range_10d_pct": _to_float(row.get("range_10d_pct")) or 0.0,
                    "vdu_ratio": _to_float(row.get("vdu_ratio")) or 1.0,
                    "vcp_tight": _to_bool(row.get("vcp_tight")),
                    "vcp_classic_pass": _to_bool(row.get("vcp_classic_pass")),
                    "vcp_t_count": _to_int(row.get("vcp_t_count")) or 0,
                    "vcp_depths": (row.get("vcp_depths") or "").strip(),
                    "vcp_pivot": _to_float(row.get("vcp_pivot")),
                    "vcp_dist_pivot_pct": _to_float(row.get("vcp_dist_pivot_pct")),
                    "vcp_stop_ref": _to_float(row.get("vcp_stop_ref")),
                    "vcp_risk_pct": _to_float(row.get("vcp_risk_pct")),
                    "vcp_vol_contracting": _to_bool(row.get("vcp_vol_contracting")),
                    "vcp_base_days": _to_int(row.get("vcp_base_days")) or 0,
                    "pocket_pivot": _to_bool(row.get("pocket_pivot")),
                    "ext_from_50ma_atr": _to_float(row.get("ext_from_50ma_atr")) or 0.0,
                    "ext_from_21ema_atr": _to_float(row.get("ext_from_21ema_atr")) or 0.0,
                    "is_extended": _to_bool(row.get("is_extended")),
                    "latest_eps_yoy_pct": _to_float(row.get("latest_eps_yoy_pct")),
                    "latest_sales_yoy_pct": _to_float(row.get("latest_sales_yoy_pct")),
                    "eps_yoy_history": _parse_float_list(row.get("eps_yoy_history")),
                    "sales_yoy_history": _parse_float_list(row.get("sales_yoy_history")),
                    "margin_history": _parse_float_list(row.get("margin_history")),
                    "code_33": _to_bool(row.get("code_33")),
                    "eps_turnaround": _to_bool(row.get("eps_turnaround")),
                    "recent_eps_beats": _to_int(row.get("recent_eps_beats")) or 0,
                    "latest_eps_surprise_pct": _to_float(row.get("latest_eps_surprise_pct")),
                    "days_to_earnings": _to_int(row.get("days_to_earnings")),
                    "earnings_soon": _to_bool(row.get("earnings_soon")),
                    "fundamentals_provider": prov,
                }
            )

    industries = _build_industries(stocks)

    # 2. Pool 2 ETFs (keep Top 80 by Stage2 + RS + $Vol plus key benchmark/sector ETFs)
    etfs_all: List[Dict[str, Any]] = []
    etf_path = input_dir / "drive_etf_rs_rankings.csv"
    if etf_path.exists():
        with etf_path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                etfs_all.append(
                    {
                        "ticker": row["ticker"],
                        "uptrend_template_pass": _to_bool(row.get("uptrend_template_pass")),
                        "rs_rating": _to_int(row.get("rs_rating")) or 0,
                        "rs_6m": _to_int(row.get("rs_6m")),
                        "rs_3m": _to_int(row.get("rs_3m")),
                        "rs_trend": row.get("rs_trend") or "Neutral",
                        "rs_trajectory": row.get("rs_trajectory") or "",
                        "rs_delta_1m": _to_int(row.get("rs_delta_1m")),
                        "close": _to_float(row.get("close")) or 0.0,
                        "avg_dollar_vol_50": _to_float(row.get("avg_dollar_vol_50")) or 0.0,
                        "return_12m_pct": _to_float(row.get("return_12m_pct")) or 0.0,
                        "ext_from_50ma_atr": _to_float(row.get("ext_from_50ma_atr")) or 0.0,
                        "vcp_tight": _to_bool(row.get("vcp_tight")),
                        "is_extended": _to_bool(row.get("is_extended")),
                        "tech_score": _to_float(row.get("tech_score")) or 0.0,
                    }
                )
    etfs_all.sort(
        key=lambda x: (1 if x["uptrend_template_pass"] else 0, x["rs_rating"], x["rs_6m"] or 0, x["avg_dollar_vol_50"]),
        reverse=True,
    )
    etfs_by_ticker = {e["ticker"]: e for e in etfs_all}
    pinned_etfs = ["CIBR", "WCLD", "FBT", "RSPH", "BOAT", "BUG", "HACK", "IBB", "XBI", "IGV", "SKYY"]
    etfs_selected: List[Dict[str, Any]] = []
    seen_etfs = set()
    for e in etfs_all[:80]:
        etfs_selected.append(e)
        seen_etfs.add(e["ticker"])
    for pt in pinned_etfs:
        if pt in etfs_by_ticker and pt not in seen_etfs:
            etfs_selected.append(etfs_by_ticker[pt])
            seen_etfs.add(pt)

    # Curated Top 5 Industry-Correlated ETFs tied to Top MSCI GICS Sub-Industries
    correlated_defs = [
        ("CIBR", "GICS #1 Application Software (S, RBRK, NTSK, NET)", "流動性最佳資安 ETF，短中長 RS 全面 98–99 加速"),
        ("WCLD", "GICS #1 & #4 Software & Internet Infra (SHOP, NET, HNGE)", "VCP 緊湊收斂 + 僅 +0.58 ATR 低乖離，買點位置佳"),
        ("FBT", "GICS #3 & #6 Biotechnology & Pharma (KNSA, FENC, RLAY, REGN)", "生技製藥領漲核心，Stage 2 PASS + RS 98"),
        ("RSPH", "GICS #2 Health Care Equipment & Facilities (RCEL, GKOS, THC)", "等權醫療保健 ETF，VCP 收斂 + +1.28 ATR 低乖離"),
        ("BOAT", "GICS #9 Marine Transportation (CMBT, DHT, ECO)", "對應全場平均分最高族群 (72.9)，RS 97/93/92 加速"),
    ]
    correlated_etfs: List[Dict[str, Any]] = []
    for sym, theme, rationale in correlated_defs:
        if sym in etfs_by_ticker:
            entry = dict(etfs_by_ticker[sym])
            entry["linked_industry"] = theme
            entry["rationale"] = rationale
            correlated_etfs.append(entry)

    # 3. Step-Down Warnings from drive_all_us_technicals.csv
    step_downs: List[Dict[str, Any]] = []
    tech_path = input_dir / "drive_all_us_technicals.csv"
    if tech_path.exists():
        with tech_path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("rs_trend") == "Step-Down Warning":
                    step_downs.append(
                        {
                            "ticker": row["ticker"],
                            "close": _to_float(row.get("close")) or 0.0,
                            "avg_dollar_vol_50": _to_float(row.get("avg_dollar_vol_50")) or 0.0,
                            "return_12m_pct": _to_float(row.get("return_12m_pct")) or 0.0,
                            "rs_rating": _to_int(row.get("rs_rating")) or 0,
                            "rs_6m": _to_int(row.get("rs_6m")),
                            "rs_3m": _to_int(row.get("rs_3m")),
                            "rs_delta_1m": _to_int(row.get("rs_delta_1m")) or 0,
                            "rs_trajectory": row.get("rs_trajectory") or "",
                            "uptrend_template_pass": _to_bool(row.get("uptrend_template_pass")),
                        }
                    )
    step_downs.sort(key=lambda x: (x["rs_delta_1m"], -x["avg_dollar_vol_50"]))
    step_downs = step_downs[:40]

    # 4. Compact 60-day Rolling RS History for all displayed tickers
    keep_tickers = (
        {s["ticker"] for s in stocks}
        | {e["ticker"] for e in etfs_selected}
        | {d["ticker"] for d in step_downs}
    )
    dates_set: List[str] = []
    seen_dates = set()
    by_ticker_date: Dict[str, Dict[str, List[Optional[int]]]] = defaultdict(dict)
    hist_path = input_dir / "drive_rs_history.csv"
    if hist_path.exists():
        with hist_path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                t = row["ticker"]
                if t not in keep_tickers:
                    continue
                dt = row["date"]
                if dt not in seen_dates:
                    seen_dates.add(dt)
                    dates_set.append(dt)
                by_ticker_date[t][dt] = [
                    _to_int(row.get("rs_12m")),
                    _to_int(row.get("rs_6m")),
                    _to_int(row.get("rs_3m")),
                ]
    dates_sorted = sorted(dates_set)
    rs_series: Dict[str, List[Optional[List[Optional[int]]]]] = {}
    for t, dt_map in by_ticker_date.items():
        rs_series[t] = [dt_map.get(d) for d in dates_sorted]

    try:
        from external_breadth import fetch_thetrading_tools_breadth
        ext_breadth = fetch_thetrading_tools_breadth()
        if ext_breadth:
            if not isinstance(parsed_meta["market"].get("breadth"), dict):
                parsed_meta["market"]["breadth"] = {}
            parsed_meta["market"]["breadth"]["external"] = ext_breadth
    except Exception:
        pass

    vcp_charts: Dict[str, Any] = {}
    vcp_charts_path = input_dir / "vcp_charts.json"
    if vcp_charts_path.exists():
        try:
            loaded_vcp = json.loads(vcp_charts_path.read_text(encoding="utf-8"))
            if isinstance(loaded_vcp, dict):
                vcp_charts = loaded_vcp
        except Exception:
            vcp_charts = {}

    snapshot = {
        "meta": {
            "mode": "snapshot",
            "label": run_label,
            "as_of_date": parsed_meta["market"].get("as_of_date") or "",
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "elapsed_seconds": parsed_meta["funnel"].get("elapsed_seconds"),
            "is_full_us": True,
        },
        "market": parsed_meta["market"],
        "funnel": parsed_meta["funnel"],
        "industries": industries,
        "stocks": stocks,
        "etfs": etfs_selected,
        "correlated_etfs": correlated_etfs,
        "step_downs": step_downs,
        "rs_history": {
            "dates": dates_sorted,
            "series": rs_series,
        },
        "vcp_charts": vcp_charts,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSON web snapshot from DRIVE screener outputs.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("web/data/latest_full_us.json"))
    parser.add_argument("--label", type=str, default="Full US Market Snapshot (MSCI GICS®)")
    args = parser.parse_args()
    snap = build_snapshot(args.input_dir, args.output, run_label=args.label)
    size_kb = args.output.stat().st_size / 1024.0
    print(
        f"Built {args.output} ({size_kb:.1f} KB): "
        f"stocks={len(snap['stocks'])}, industries={len(snap['industries'])}, "
        f"etfs={len(snap['etfs'])}, step_downs={len(snap['step_downs'])}, "
        f"rs_history_tickers={len(snap['rs_history']['series'])} x {len(snap['rs_history']['dates'])}d"
    )


if __name__ == "__main__":
    main()
