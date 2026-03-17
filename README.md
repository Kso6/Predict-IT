# PredEdge — Prediction Market Decision Support Terminal

A Python terminal application that identifies high-edge trades on **Kalshi** and **Polymarket** by combining market prices with econometric fair-value models, news sentiment analysis, and cross-platform arbitrage detection.

**This is a decision support tool, not an execution engine.** No wallet management, no order signing, no automated trading. You place trades manually on each platform's UI — PredEdge tells you WHERE the edge is and HOW BIG it is.

## What It Does

Type an event query (e.g. "Fed rate cut June" or "BTC 150K July"), and PredEdge displays:

- **Market prices** from both Kalshi and Polymarket
- **Econometric fair value** probability from specialized models
- **Sentiment score** from recent news headlines
- **Edge calculation** (model fair value minus market price) for each platform
- **Arbitrage detection** (cross-platform YES + NO < $1.00)

```
┌─ PredEdge ──────────────────────────────────────────────┐
│ Event: Will the Fed cut rates before June 2026?         │
│ Category: Fed Rates │ Expires: 2026-06-01               │
├──────────────────┬──────────────────┬────────────────────┤
│ KALSHI            │ POLYMARKET       │ YOUR MODEL         │
│ Yes: $0.61        │ Yes: $0.57       │ Fair Value: 0.68   │
│ No:  $0.39        │ No:  $0.43       │ Confidence: ±0.07  │
│ Volume: $4.2M     │ Volume: $3.1M    │                    │
├──────────────────┴──────────────────┴────────────────────┤
│ EDGE                                                     │
│ Kalshi:  +7¢ edge (buy YES)  ███████░░░                  │
│ Poly:    +11¢ edge (buy YES) ██████████░                 │
│ Arb:     Buy YES Poly ($0.57) + Buy NO Kalshi ($0.39)    │
│          = $0.96 → guaranteed $0.04 profit               │
├──────────────────────────────────────────────────────────┤
│ SENTIMENT (last 24h, 14 headlines)                       │
│ Score: +0.34 (mildly bullish for cut)                    │
│ "Markets pricing in dovish pivot after weak jobs data"   │
├──────────────────────────────────────────────────────────┤
│ MODEL INPUTS                                             │
│ Fed Funds: 5.25% │ 2Y Yield: 4.41% │ CPI YoY: 2.8%     │
│ UNRATE: 4.1%     │ 10Y-2Y: +0.32%  │ Taylor: 4.9%      │
└──────────────────────────────────────────────────────────┘
```

## Setup

### 1. Install Python 3.11+

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Get a FRED API key (required)

1. Go to https://fred.stlouisfed.org/docs/api/api_key.html
2. Create a free account and request an API key
3. Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# Edit .env and set FRED_API_KEY=your_key_here
```

### 4. (Optional) Configure sentiment analysis

For Claude-powered sentiment scoring, add your Anthropic API key to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

Or for local LLM via Ollama:

```
OLLAMA_MODEL=llama3
OLLAMA_URL=http://localhost:11434
```

If neither is configured, sentiment analysis is skipped and shows "N/A".

## Usage

### Interactive TUI

```bash
# Launch with a query
python -m prededge "Fed rate cut June"

# Launch empty (type queries interactively)
python -m prededge
```

### CLI mode (no TUI)

```bash
python -m prededge --no-tui "CPI above 3%"
```

### Watch mode (auto-refresh every 60s)

```bash
python -m prededge --watch "S&P 6000 December"
python -m prededge --watch --interval 30 "Fed rate cut"
```

### Arbitrage scanner

```bash
# Scan all active markets for cross-platform arbitrage
python -m prededge --scan

# CLI mode scan
python -m prededge --scan --no-tui
```

### Keyboard shortcuts (TUI)

| Key | Action |
|-----|--------|
| `Ctrl+Q` | Quit |
| `Ctrl+R` | Refresh current query |
| `Escape` | Clear results |

## Econometric Models

PredEdge ships with 6 specialized model templates:

| Template | Events | Method | Key Inputs |
|----------|--------|--------|------------|
| `fed_rates` | Fed cut/hike/hold | Logistic regression | 2Y-FF spread, Taylor Rule gap, CPI, unemployment |
| `inflation` | CPI above/below X% | Probit regression | CPI momentum, oil prices, wage growth |
| `gdp` | GDP growth targets | OLS → normal CDF | Industrial production, retail sales, jobless claims |
| `labor` | Unemployment thresholds | Probit regression | UNRATE, JOLTS, claims trend, payrolls |
| `equities` | S&P/BTC above X by date | GBM N(d2) | Current level, VIX, returns, earnings yield |
| `generic` | Everything else | Bayesian update | User base rate + sentiment likelihood ratio |

Models use literature-based default coefficients. Use `--retrain` to re-estimate from historical data (requires labeled outcomes).

## Architecture

```
prededge/
├── main.py                     # Entry point — CLI args + TUI launch
├── config.py                   # API keys, FRED series mappings, model params
├── market/
│   ├── fetcher.py              # Unified price fetch via pmxt
│   ├── arbitrage.py            # Cross-platform arb detection
│   └── matcher.py              # Fuzzy-match events across platforms
├── econometrics/
│   ├── data.py                 # FRED API data pipeline with caching
│   ├── models.py               # Probit/logit/OLS/GBM probability models
│   ├── volatility.py           # GARCH time-decay via arch package
│   └── templates/
│       ├── fed_rates.py        # Fed rate decision model
│       ├── inflation.py        # CPI threshold model
│       ├── gdp.py              # GDP growth model
│       ├── labor.py            # Unemployment model
│       ├── equities.py         # Index level model (Black-Scholes style)
│       └── generic.py          # Fallback Bayesian model
├── sentiment/
│   ├── scraper.py              # News headline scraping (Google/Bing RSS)
│   └── scorer.py               # LLM-based sentiment scoring
└── display/
    ├── dashboard.py            # Main Textual TUI app
    └── widgets.py              # Price cards, edge meters, arb alerts
```

## Dependencies

All open source, all free:

- **pmxt** — Unified API for Kalshi + Polymarket (no API keys needed)
- **fredapi** — FRED macroeconomic data (free API key required)
- **statsmodels** — Econometric modeling engine
- **arch** — GARCH volatility modeling
- **textual** — Modern terminal UI framework
- **httpx + beautifulsoup4** — News headline scraping
- **anthropic** — Claude API for sentiment (optional)
- **rapidfuzz** — Fuzzy string matching across platforms
- **scipy** — Statistical distributions for probability models

## Disclaimer

This tool provides analytical estimates for informational purposes only. It is not financial advice. Prediction market trading involves risk of loss. Model outputs are estimates with uncertainty — always consider the confidence interval. Past model performance does not guarantee future accuracy.
