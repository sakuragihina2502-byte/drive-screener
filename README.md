# DRIVE Momentum Stock Screener

Automated Python CLI implementing the 5-pillar **DRIVE** momentum stock-selection framework across the **entire US stock market** by default:

- **D — Direction**: Market timing gatekeeper (Follow Through Days, Distribution Days, 20-day SMA, MACD) + 5-condition Uptrend Template (50/200-day SMAs, up/down volume, within 25% of 52-week high).
- **R — Relative Strength**: True full-US-market 1–99 RS Rating across all eligible NYSE / NASDAQ / AMEX stocks (filter `>= 80`) and RS Line 52-week new-high detection.
- **I — Industry Group**: Sector grouping and 4-factor sector leader ranking (RS Rating, distance from 52-week high, prior gain %, and EPS/sales growth).
- **V — Volume**: 15-day MVP (Ants) Indicator, institutional accumulation day count, and breakout volume surge (`>= 1.5x` 50-day average volume).
- **E — Earnings**: Multi-quarter YoY EPS & revenue growth, profit margin trends, recent EPS beats, and Mark Minervini's **Code 33** detection.

## Built-in Default Stock Universe: Full US Stock Market (`us_all`)

Running `python drive_screener-v2.py --live` with no ticker arguments automatically scans the **entire US equity market**:

1. **Dynamic Official Directory**: Pulls all active common stocks & ADRs across **NASDAQ, NYSE, NYSE American (AMEX), NYSE Arca, Cboe BATS, and IEX** from the official NASDAQ Trader Symbol Directory (with SEC EDGAR fallback), automatically filtering out ETFs, test issues, warrants, rights, units, preferreds, and debt notes.
2. **Stage 1 — Full-Market Technical & RS Scan (D, R, V)**: Batch-downloads 15 months of daily OHLCV via `yfinance`, applies configurable liquidity filters (default `Close >= $5`, `50d Avg Volume >= 100,000`), and computes a **true full-US-market RS Rating (1–99)** across every eligible US stock.
3. **Stage 2 — Targeted Fundamental & Sector Enrichment (I, E)**: Concurrently pulls multi-quarter EPS/revenue growth, margins, earnings beats, and sector data for the top `D + R` finalists (default top `120`, prioritizing stocks passing Uptrend Template + `RS >= 80`).

## Included Files

- `drive_screener-v2.py` — Latest version with built-in Full US Stock Market universe (`us_all`), two-stage batch screening pipeline, multi-provider quarterly fundamentals (`yfinance`, `yahooquery`, `alpha_vantage`, `finnhub`), and Code 33 / Beat tracking.
- `drive_screener.py` — Initial version with single-quarter fundamental support.
- `requirements.txt` — Python dependencies for live mode.
- `.github/workflows/drive-screener.yml` — GitHub Actions automation (manual trigger + weekday post-market schedule).

## Quick Start

### 1. Install dependencies (for live market mode)
```bash
pip install -r requirements.txt
```

### 2. Run Full US Stock Market live scan (built-in default, no API key required)
```bash
python drive_screener-v2.py --live \
  --output drive_screening_results.csv \
  --all-technicals-output drive_all_us_technicals.csv
```

### 3. Run alternative built-in universes (`us_all`, `sp500`, `nasdaq100`, `default10`)
```bash
python drive_screener-v2.py --live --universe sp500
```

### 4. Override with custom tickers or a watchlist file
```bash
python drive_screener-v2.py --live --tickers NVDA,AVGO,TSM,TSLA,MSTR,AMR,HCC,HIMS
python drive_screener-v2.py --live --tickers-file watchlist.txt --output results.csv
```

### 5. Run offline demo mode (no internet or API keys required)
```bash
python drive_screener-v2.py --demo
```

### 6. Optional: Use Alpha Vantage or Finnhub for deeper quarterly history
```bash
python drive_screener-v2.py --live --fundamentals-provider alpha_vantage --av-key YOUR_KEY
```
Or set `ALPHAVANTAGE_API_KEY` / `FINNHUB_API_KEY` in your environment.
