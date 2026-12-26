# DRIVE Momentum Stock Screener

Automated Python CLI implementing the 5-pillar **DRIVE** momentum stock-selection framework:

- **D — Direction**: Market timing gatekeeper (Follow Through Days, Distribution Days, 20-day SMA, MACD) + 5-condition Uptrend Template (50/200-day SMAs, up/down volume, within 25% of 52-week high).
- **R — Relative Strength**: 1–99 RS Rating across your candidate universe (filter `>= 80`) and RS Line 52-week new-high detection.
- **I — Industry Group**: Sector grouping and 4-factor sector leader ranking (RS Rating, distance from 52-week high, prior gain %, and EPS/sales growth).
- **V — Volume**: 15-day MVP (Ants) Indicator, institutional accumulation day count, and breakout volume surge (`>= 1.5x` 50-day average volume).
- **E — Earnings**: Multi-quarter YoY EPS & revenue growth, profit margin trends, recent EPS beats, and Mark Minervini's **Code 33** detection.

## Included Files

- `drive_screener-v2.py` — Latest version with multi-provider quarterly fundamental fetching (`yfinance`, `yahooquery`, `alpha_vantage`, `finnhub`) and Code 33 / Beat tracking.
- `drive_screener.py` — Initial version with single-quarter fundamental support.
- `requirements.txt` — Python dependencies for live mode.
- `README.md` — This guide.

## Quick Start

### 1. Install dependencies (for live market mode)
```bash
pip install -r requirements.txt
```

### 2. Run offline demo mode (no internet or API keys required)
```bash
python drive_screener-v2.py --demo
```

### 3. Run live market mode (no API key required via Yahoo Finance)
```bash
python drive_screener-v2.py --live --tickers NVDA,AVGO,TSM,TSLA,MSTR,AMR,HCC,HIMS
```

### 4. Run live mode with a watchlist file and custom output
```bash
python drive_screener-v2.py --live --tickers-file watchlist.txt --output results.csv
```

### 5. Optional: Use Alpha Vantage or Finnhub for deeper quarterly history
```bash
python drive_screener-v2.py --live --fundamentals-provider alpha_vantage --av-key YOUR_KEY --tickers NVDA,AVGO,TSLA
```
Or set `ALPHAVANTAGE_API_KEY` / `FINNHUB_API_KEY` in your environment.
