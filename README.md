# DRIVE Momentum Stock Screener (Upgraded 5-Pillar + Rank-of-Ranks RS Edition)

Automated Python CLI implementing the 5-pillar **DRIVE** momentum stock-selection framework across the **entire US stock & ETF/ETN market** by default—using 100% free data sources with zero extra API cost:

- **D — Direction (Market Timing, Stage 2 Trend Template & Internal Breadth)**:
  - **Upgraded IBD Market Timing**: Rolling **25-trading-day** Distribution Days with **+5% rally expiration**, **Day 4+** Follow-Through Day confirmation, **IBD Power Trend** regime, plus zero-cost **QQQ** dual-index & **XLY/XLP** risk-on confirmation.
  - **Full 8-Point Minervini Stage 2 Trend Template**: `Close > 50/150/200 MAs`, `50MA > 150MA > 200MA`, rising 50/200 MAs, `>= 30%` above 52-week low, within `25%` of 52-week high, and `RS >= 80`.
  - **Full-Market Internal Breadth**: `% > 50MA` (52.5%/47.5% bullish/bearish regime), `% > 200MA`, `% Stage 2 Pass`, and `52W New Highs / New Lows`.
- **R — Relative Strength (4-Pillar Rank-of-Ranks RS + Blue Dot + Smoothness)**:
  1. **Independent Peer Pools**: Separates **Institutional Stocks** (`Close >= $5` & `50d Avg $Vol >= $5M`), **ETFs/ETNs**, and **Excluded (Unrated)** (SPACs + low-price/illiquid stocks).
  2. **Dense-Near / Sparse-Far Multi-Horizon Sampling**: `RS_12M` (`1M/2M/3M = 50%`, `6M/9M/12M = 50%`), `RS_6M` (`1W/2W/1M = 50%`, `2M/3M/6M = 50%`), `RS_3M` (`1W/2W/1M = 65%`, `2M/3M = 35%`).
  3. **Two-Stage Rank-of-Ranks**: Per-horizon percentile ranks (`0–100`) -> weighted composite -> final peer rank (`1–99`), neutralizing extreme past-gain distortion.
  4. **Dynamic Rolling RS Trajectory**: Daily rolling curves (`drive_rs_history.csv`), `Step-Down Warning` rollover alerts, **Blue Dot (`RSNHBP`)** detection (RS Line 52W new high *before* price breakout), and **Frog-in-the-Pan (`FIP ID`)** momentum smoothness.
- **I — Industry Group (Granular 140+ Industry Leadership)**:
  - Extracts granular `industry` (not just 11 coarse sectors), ranks leading industry groups by cluster breadth & average RS, and identifies `#1` granular Industry Leaders alongside isolated Pool 2 ETF leaders.
- **V — Volume, Base Tightness & Extension Risk Control**:
  - **VCP Tightness Proxy** (`ATR(10) < ATR(50)`, `10d Range <= 10%`, Volume Dry-Up `VDU <= 0.80`), **Pocket Pivot** early institutional launch detection, standard **50-day Total Up/Down Volume Ratio**, David Ryan's **15-day MVP (Ants)**, and **ATR Extension Brake** (flags `[EXTENDED]` and penalizes stocks `> 5x ATR` above 50MA or `> 3.5x ATR` above 21EMA).
- **E — Earnings (Base-Effect Guardrail, Surprise % & Earnings Risk)**:
  - **EPS Base-Effect Protection**: Enforces minimum `>= $0.05` positive prior-year EPS base (flags negative-to-positive `[TURNAROUND]` cleanly instead of fake `+3000%` spikes) and requires `>= 15%` revenue growth confirmation alongside `>= 50%` EPS growth.
  - Tracks **Latest EPS Surprise %**, recent Beat count, **Code 33**, and upcoming **Earnings Date Risk** (`[EARNINGS <=7D]`).

## Included Files

- `drive_screener-v2.py` — Full US market two-stage screener with all upgraded 5-pillar rules & Rank-of-Ranks RS engine.
- `drive_screener.py` — Original v1 script.
- `tests/test_rank_of_ranks.py` — Unit tests covering all 5 DRIVE pillars & Rank-of-Ranks RS math.
- `requirements.txt` — Python dependencies for live mode.
- `.github/workflows/drive-screener.yml` — Automated GitHub Actions workflow (unit tests + manual dispatch + weekday post-market schedule + Job Summary & CSV Artifacts).

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v

# Full US Stock + ETF/ETN Market scan (built-in default, no API keys required)
python drive_screener-v2.py --live \
  --output drive_screening_results.csv \
  --all-technicals-output drive_all_us_technicals.csv \
  --etf-output drive_etf_rs_rankings.csv \
  --rs-history-output drive_rs_history.csv \
  --markdown-summary summary.md
```
