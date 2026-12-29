#!/usr/bin/env python3
"""
Stage 2 Enrichment Runner (Fresh-IP GitHub Actions Job)

Runs in a separate GitHub Actions job AFTER Stage 1's 11,000+ ticker bulk OHLCV
download finishes. Because the new runner gets a fresh IP address and session,
Yahoo Finance's `quoteSummary` endpoint (`tk.info` and `tk.earnings_history`)
responds cleanly without Stage 1 rate-limiting.

Updates `drive_screening_results.csv` in place with:
  - recent_eps_beats
  - latest_eps_surprise_pct (+3.0 DRIVE score bonus when >= 10%, capped at 100)
  - days_to_earnings & earnings_soon (<= 7d)
  - sector / gics_industry_group / industry / gics_code (via MSCI GICS crosswalk)
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gics_taxonomy import resolve_gics_classification


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> Optional[int]:
    f = _to_float(val)
    return int(round(f)) if f is not None else None


def _extract_beats_and_surprise(eh: Any) -> Tuple[int, Optional[float]]:
    """Mirror drive_screener-v2.py earnings_history extraction."""
    if eh is None:
        return 0, None
    try:
        if getattr(eh, "empty", True):
            return 0, None
        df = eh.sort_index()
    except Exception:
        return 0, None

    beats = 0
    latest_surprise: Optional[float] = None
    col_map = {str(c).lower(): c for c in df.columns}
    diff_col = col_map.get("epsdifference")
    surp_col = col_map.get("surprisepercent")
    act_col = col_map.get("epsactual")
    est_col = col_map.get("epsestimate")

    rows = df.tail(4)
    for _, row in rows.iterrows():
        beat = False
        if diff_col is not None:
            d = _to_float(row.get(diff_col))
            if d is not None and d > 0:
                beat = True
        elif act_col is not None and est_col is not None:
            a = _to_float(row.get(act_col))
            e = _to_float(row.get(est_col))
            if a is not None and e is not None and a > e:
                beat = True
        if beat:
            beats += 1

    # Latest surprise % (from the most recent row)
    last_row = rows.iloc[-1]
    if surp_col is not None:
        s = _to_float(last_row.get(surp_col))
        if s is not None:
            # yfinance sometimes returns fraction (0.12) vs percent (12.0)
            latest_surprise = round(s * 100.0 if abs(s) <= 2.5 else s, 1)
    elif act_col is not None and est_col is not None:
        a = _to_float(last_row.get(act_col))
        e = _to_float(last_row.get(est_col))
        if a is not None and e is not None and abs(e) > 1e-6:
            latest_surprise = round(((a - e) / abs(e)) * 100.0, 1)

    return beats, latest_surprise


def _yf_retry(fn: Any, label: str, max_attempts: int = 3) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            delay = 1.4 * (2.2 ** (attempt - 1)) + random.uniform(0.2, 0.7)
            if any(k in str(exc).lower() for k in ("429", "too many", "rate limit")):
                delay = max(delay, 3.5 * attempt + random.uniform(0.3, 1.2))
            time.sleep(delay)
    if last_exc is not None and "429" in str(last_exc).lower():
        print(f"[WARN] Rate-limited on {label}: {last_exc}", file=sys.stderr)
    return None


def _fetch_one(ticker: str) -> Dict[str, Any]:
    import yfinance as yf  # type: ignore

    time.sleep(random.uniform(0.25, 0.55))
    tk = yf.Ticker(ticker)

    info_raw = _yf_retry(lambda: tk.info or {}, f"{ticker}.info")
    info = info_raw if isinstance(info_raw, dict) else {}

    days_to_earnings: Optional[int] = None
    earnings_soon = False
    for ts_key in ("earningsTimestampStart", "earningsTimestamp"):
        raw_ts = info.get(ts_key)
        if raw_ts is None:
            continue
        try:
            ts_val = float(raw_ts)
            if ts_val > 1e12:
                ts_val /= 1000.0
            earn_dt = datetime.fromtimestamp(ts_val)
            delta = (earn_dt.date() - datetime.now().date()).days
            if 0 <= delta <= 90:
                days_to_earnings = delta
                earnings_soon = delta <= 7
                break
        except (ValueError, TypeError, OSError):
            continue

    eh = _yf_retry(lambda: getattr(tk, "earnings_history", None), f"{ticker}.earnings_history")
    beats, latest_surprise = _extract_beats_and_surprise(eh)

    return {
        "ticker": ticker,
        "sector": str(info.get("sector") or "").strip(),
        "industry": str(info.get("industry") or "").strip(),
        "days_to_earnings": days_to_earnings,
        "earnings_soon": earnings_soon,
        "recent_eps_beats": beats,
        "latest_eps_surprise_pct": latest_surprise,
    }


def enrich_csv(csv_path: Path, workers: int = 2) -> None:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        print("[Stage 2 Fresh-IP] Empty CSV; nothing to enrich.")
        return

    tickers = [r["ticker"] for r in rows if r.get("ticker")]
    print(
        f"[Stage 2 Fresh-IP] Enriching {len(tickers)} finalists with Beats / Surprise / NextEarn / MSCI GICS (workers={workers})...",
        file=sys.stderr,
        flush=True,
    )

    fetched: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fmap = {pool.submit(_fetch_one, t): t for t in tickers}
        done = 0
        for fut in as_completed(fmap):
            t = fmap[fut]
            try:
                fetched[t] = fut.result()
            except Exception as exc:
                print(f"[WARN] Enrich failed for {t}: {exc}", file=sys.stderr)
            done += 1
            if done % 25 == 0 or done == len(tickers):
                print(f"[Stage 2 Fresh-IP] Progress: {done}/{len(tickers)}", file=sys.stderr, flush=True)

    beats_ok = 0
    surp_ok = 0
    earn_ok = 0
    gics_ok = 0
    score_bumped = 0

    for row in rows:
        t = row.get("ticker", "")
        data = fetched.get(t)
        if not data:
            continue

        prev_surp = _to_float(row.get("latest_eps_surprise_pct"))
        prev_had_bonus = prev_surp is not None and prev_surp >= 10.0

        # Beats & Surprise
        new_beats = data["recent_eps_beats"]
        new_surp = data["latest_eps_surprise_pct"]
        if new_beats > (_to_int(row.get("recent_eps_beats")) or 0):
            row["recent_eps_beats"] = str(new_beats)
        if new_surp is not None and prev_surp is None:
            row["latest_eps_surprise_pct"] = str(new_surp)

        # Next Earnings Date
        if data["days_to_earnings"] is not None and _to_int(row.get("days_to_earnings")) is None:
            row["days_to_earnings"] = str(data["days_to_earnings"])
            row["earnings_soon"] = str(bool(data["earnings_soon"]))

        # Score bonus delta (+3.0 if surprise >= 10% newly recovered)
        eff_surp = _to_float(row.get("latest_eps_surprise_pct"))
        if not prev_had_bonus and eff_surp is not None and eff_surp >= 10.0:
            cur_score = _to_float(row.get("drive_score")) or 0.0
            row["drive_score"] = str(round(min(100.0, cur_score + 3.0), 1))
            score_bumped += 1

        # Fill missing MSCI GICS classification using newly fetched sector/industry
        if (not row.get("industry") or row.get("industry") == "Unknown") and (
            data["sector"] or data["industry"]
        ):
            gics = resolve_gics_classification(
                ticker=t,
                raw_sector=data["sector"] or "Unknown",
                raw_industry=data["industry"] or "Unknown",
                allow_network=True,
            )
            if gics.is_known:
                row["sector"] = gics.sector
                row["gics_industry_group"] = gics.industry_group
                row["industry"] = gics.sub_industry
                row["gics_code"] = gics.sub_industry_code
                prov = row.get("fundamentals_provider") or "yfinance"
                if "gics" not in prov.lower():
                    row["fundamentals_provider"] = f"{prov}+{gics.source}"

        if (_to_int(row.get("recent_eps_beats")) or 0) > 0:
            beats_ok += 1
        if _to_float(row.get("latest_eps_surprise_pct")) is not None:
            surp_ok += 1
        if _to_int(row.get("days_to_earnings")) is not None:
            earn_ok += 1
        if row.get("industry") and row.get("industry") != "Unknown":
            gics_ok += 1

    # Re-sort descending by updated drive_score
    rows.sort(key=lambda r: _to_float(r.get("drive_score")) or 0.0, reverse=True)

    # Classic Mark Minervini VCP (T1/T2/T3 contractions + neckline/pivot + chart JSON)
    vcp_cols = [
        "vcp_classic_pass",
        "vcp_t_count",
        "vcp_depths",
        "vcp_pivot",
        "vcp_dist_pivot_pct",
        "vcp_stop_ref",
        "vcp_risk_pct",
        "vcp_vol_contracting",
        "vcp_base_days",
    ]
    for c in vcp_cols:
        if c not in fieldnames:
            fieldnames.append(c)

    vcp_charts: Dict[str, Any] = {}
    vcp_pass_count = 0
    try:
        import json
        import yfinance as yf  # type: ignore
        from vcp_pattern import detect_classic_vcp

        print(f"[Stage 2 Fresh-IP] Downloading 6mo OHLCV for {len(tickers)} finalists to compute classic VCP & neckline...", file=sys.stderr, flush=True)
        raw_dl = yf.download(
            tickers,
            period="6mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=True,
            progress=False,
        )
        for row in rows:
            t = row.get("ticker", "")
            if not t:
                continue
            df_t = None
            try:
                if len(tickers) == 1:
                    df_t = raw_dl
                elif hasattr(raw_dl, "columns") and getattr(raw_dl.columns, "nlevels", 1) == 2:
                    if t in raw_dl.columns.get_level_values(0):
                        df_t = raw_dl[t].dropna(subset=["Close"])
            except Exception:
                df_t = None

            if df_t is None or getattr(df_t, "empty", True):
                continue

            vcp = detect_classic_vcp(df_t)
            row["vcp_classic_pass"] = str(bool(vcp["vcp_classic_pass"]))
            row["vcp_t_count"] = str(vcp["vcp_t_count"])
            row["vcp_depths"] = vcp["vcp_depths"]
            row["vcp_pivot"] = "" if vcp["vcp_pivot"] is None else str(vcp["vcp_pivot"])
            row["vcp_dist_pivot_pct"] = "" if vcp["vcp_dist_pivot_pct"] is None else str(vcp["vcp_dist_pivot_pct"])
            row["vcp_stop_ref"] = "" if vcp["vcp_stop_ref"] is None else str(vcp["vcp_stop_ref"])
            row["vcp_risk_pct"] = "" if vcp["vcp_risk_pct"] is None else str(vcp["vcp_risk_pct"])
            row["vcp_vol_contracting"] = str(bool(vcp["vcp_vol_contracting"]))
            row["vcp_base_days"] = str(vcp["vcp_base_days"])
            if vcp["vcp_classic_pass"]:
                vcp_pass_count += 1
            if vcp["vcp_chart"] is not None:
                vcp_charts[t] = vcp["vcp_chart"]

        chart_out = csv_path.parent / "vcp_charts.json"
        chart_out.write_text(json.dumps(vcp_charts, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print(
            f"[Stage 2 Fresh-IP] Classic VCP done: {vcp_pass_count}/{len(rows)} PASS | saved {len(vcp_charts)} charts to {chart_out}",
            flush=True,
        )
    except Exception as exc:
        print(f"[WARN] Classic VCP chart generation skipped: {exc}", file=sys.stderr)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"[Stage 2 Fresh-IP] Done! Coverage (n={len(rows)}): "
        f"Beats>0={beats_ok}, Surprise={surp_ok}, NextEarn={earn_ok}, "
        f"GICS_Mapped={gics_ok}, Score+3_Bumped={score_bumped}, ClassicVCP={vcp_pass_count}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fresh-IP Stage 2 earnings & GICS enrichment.")
    parser.add_argument("--csv", type=Path, default=Path("drive_screening_results.csv"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    enrich_csv(args.csv, workers=args.workers)


if __name__ == "__main__":
    main()
