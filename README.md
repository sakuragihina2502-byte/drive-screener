# DRIVE Momentum Stock Screener (Rank-of-Ranks RS Edition)

Automated Python CLI implementing the 5-pillar **DRIVE** momentum stock-selection framework across the **entire US stock & ETF/ETN market** by default, upgraded with the **4-pillar Rank-of-Ranks RS Rating** methodology:

- **D — Direction**: Market timing gatekeeper (Follow Through Days, Distribution Days, 20-day SMA, MACD) + 5-condition Uptrend Template (50/200-day SMAs, up/down volume, within 25% of 52-week high).
- **R — Relative Strength (Rank-of-Ranks Edition)**:
  1. **Independent Peer Pools**: Partitions the US market by asset class and institutional liquidity (`Close >= $5` & `50d Avg Dollar Volume >= $5M/day`) into **Institutional Stocks** (stocks vs. stocks only), **ETFs / ETNs** (funds vs. funds only), and **Excluded (Unrated)** (SPACs, low-price, and illiquid micro-caps).
  2. **Dense-Near / Sparse-Far Multi-Horizon Sampling**: Computes three complementary horizons with high-frequency near-term nodes to eliminate blind spots and quarterly cliff drops:
     - `RS_12M`: `1M (20%) + 2M (15%) + 3M (15%)` [= 50%] + `6M (20%) + 9M (15%) + 12M (15%)` [= 50%]
     - `RS_6M`: `1W (15%) + 2W (15%) + 1M (20%)` [= 50%] + `2M (20%) + 3M (15%) + 6M (15%)` [= 50%]
     - `RS_3M`: `1W (20%) + 2W (20%) + 1M (25%)` [= 65%] + `2M (20%) + 3M (15%)` [= 35%]
  3. **Two-Stage Rank-of-Ranks**: Ranks returns cross-sectionally (`0–100`) at each horizon node first, computes the near-weighted composite, then re-ranks to `1–99`—preventing extreme past gains (e.g. `+500%`) from masking sharp recent drawdowns (e.g. `-40%`).
  4. **Vectorized Daily Rolling RS Trajectory**: Reconstructs daily `RS_12M / RS_6M / RS_3M` history over the past 60+ trading days (`3M -> 1M -> 2W -> 1W -> Now`), detects **Step-Down Warning** leader roll-overs, and exports full daily curves to `drive_rs_history.csv`.
- **I — Industry Group**: Sector grouping and 4-factor sector leader ranking (RS Rating, distance from 52-week high, prior gain %, and EPS/sales growth).
- **V — Volume**: 15-day MVP (Ants) Indicator, institutional accumulation day count, and breakout volume surge (`>= 1.5x` 50-day average volume).
- **E — Earnings**: Multi-quarter YoY EPS & revenue growth, profit margin trends, recent EPS beats, and Mark Minervini's **Code 33** detection.

## Included Files

- `drive_screener-v2.py` — Full US market two-stage screener with 4-pillar Rank-of-Ranks RS Rating, isolated Stock & ETF/ETN peer pools, rolling RS trajectory export, and multi-provider quarterly fundamentals.
- `drive_screener.py` — Initial version with single-quarter fundamental support.
- `tests/test_rank_of_ranks.py` — Unit tests verifying peer-pool classification, outlier resistance, and rolling step-down detection.
- `requirements.txt` — Python dependencies for live mode.
- `.github/workflows/drive-screener.yml` — GitHub Actions automation (unit tests + manual trigger + weekday post-market schedule + Job Summary & CSV Artifacts).

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Full US Market live scan (built-in default, no API key required)
```bash
python drive_screener-v2.py --live \
  --output drive_screening_results.csv \
  --all-technicals-output drive_all_us_technicals.csv \
  --etf-output drive_etf_rs_rankings.csv \
  --rs-history-output drive_rs_history.csv \
  --markdown-summary summary.md
```

### 3. Run unit tests & offline demo mode
```bash
python -m unittest discover -s tests -v
python drive_screener-v2.py --demo
```

### 4. Customize liquidity filters or stock universe
```bash
# Institutional threshold: Close >= $10 and 50d Avg Dollar Volume >= $10M/day
python drive_screener-v2.py --live --min-price 10 --min-dollar-vol 10000000

# Built-in index universes (us_all, sp500, nasdaq100, default10) or custom list
python drive_screener-v2.py --live --universe sp500
python drive_screener-v2.py --live --tickers NVDA,AVGO,TSM,TSLA,PLTR
```
