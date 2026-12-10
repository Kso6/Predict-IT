# PredEdge

PredEdge is a terminal app for Kalshi and Polymarket. You type an event, and it shows each platform's price next to a probability from its own model. The difference between the two is the edge. PredEdge also checks whether buying YES on one platform and NO on the other locks in a profit after fees.

PredEdge does not trade. It has no wallet and signs no orders. You place trades yourself on each platform's site.

## What it shows

For a query such as "Fed rate cut June" or "bitcoin 150k July", PredEdge shows:

- YES and NO prices and volume on Kalshi and Polymarket
- A fair-value probability from the model for the event's category, with a confidence interval
- The edge on each platform in cents, which is the model probability minus the YES price
- A cross-platform arbitrage check that includes fees
- A sentiment score from -1 to +1, based on up to 15 recent news headlines
- The input values the model used

Example screen. The numbers are made up.

```
 ▶ Will the Fed cut rates before June 2026?
   Category: FED RATES  │  Expires: 2026-06-01

 ┌──── KALSHI ─────────┐ ┌──── POLYMARKET ─────┐ ┌──── YOUR MODEL ───────────┐
 │ YES  $0.61  (61¢)   │ │ YES  $0.57  (57¢)   │ │ Fair Value: 68.0% ($0.68) │
 │ NO   $0.39  (39¢)   │ │ NO   $0.43  (43¢)   │ │ CI: ±9.8%                 │
 │ Vol: $4.2M          │ │ Vol: $3.1M          │ │ Model: logit              │
 └─────────────────────┘ └─────────────────────┘ └───────────────────────────┘

 EDGE ANALYSIS
   Kalshi         +7.0¢  BUY YES ▲   ███████░░░░░░░░░░░░░
   Polymarket    +11.0¢  BUY YES ▲   ███████████░░░░░░░░░
   No cross-platform arbitrage detected

 SENTIMENT  │  14 headlines  │  via openai
   +0.34  MILDLY BULLISH  [-──────────│──◆───────+]
   "Weak jobs data and dovish Fed comments raise the odds of a cut."

 MODEL INPUTS
   Spread 2Y Ff: -0.4100  │  Taylor Gap: 0.5200  │  Cpi Yoy: 2.80%
   Unemployment: 4.10%  │  Spread 10Y2Y: 0.3200  │  Nfci: -0.5100
   Core Pce Yoy: 2.70%  │  Fed Funds Rate: 4.33%  │  Treasury 2Y: 3.92%
   Treasury 10Y: 4.35%
```

The arbitrage line reads "none" here even though the YES prices differ by 4¢. Buying YES on Polymarket at $0.57 and NO on Kalshi at $0.39 costs $0.9685 with fees, and the worst-case payout is $0.9573.

## Setup

1. Install Python 3.11 or later.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Get a free FRED API key at https://fred.stlouisfed.org/docs/api/api_key.html. The econometric models read their inputs from FRED.
4. Copy `.env.example` to `.env` and set `FRED_API_KEY`:

   ```bash
   cp .env.example .env
   ```

### Optional: language model

Sentiment scoring and the generic model's forecast use a language model. Set one of these in `.env`.

For OpenAI:

```
OPENAI_API_KEY=sk-...
```

For a local model through Ollama:

```
OLLAMA_MODEL=llama3
OLLAMA_URL=http://localhost:11434
```

With `OPENAI_API_KEY` set, PredEdge calls `gpt-4o-mini`. Ollama only scores sentiment. The generic model's LLM forecast needs an OpenAI key. With neither set, the sentiment panel shows "N/A" and the generic model uses the market price plus the macro regime signal.

## Usage

Open the TUI with a query:

```bash
python -m prededge "Fed rate cut June"
```

Open it empty and type queries at the prompt:

```bash
python -m prededge
```

More examples:

```bash
python -m prededge --no-tui "CPI above 3%"
python -m prededge --watch --interval 30 "Fed rate cut"
python -m prededge --scan --no-tui
```

| Flag | What it does |
|------|--------------|
| `--no-tui` | Prints results to stdout instead of opening the TUI |
| `--watch` | Re-runs the query every `--interval` seconds. TUI only |
| `--interval N` | Sets the `--watch` interval. Default 60 |
| `--scan` | Searches 8 preset topics for arbitrage: federal reserve, inflation CPI, unemployment, GDP growth, S&P 500, bitcoin, election, recession |
| `--retrain` | Fits model coefficients on FRED history and saves them |
| `--debug` | Logs at debug level |

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Ctrl+Q` | Quit |
| `Ctrl+R` | Run the last query again |
| `Escape` | Clear results |

## Models

PredEdge picks a model from keywords in the query. For example, "fed", "fomc" or "rate cut" selects the Fed model, and "cpi" or "inflation" selects the inflation model. The keyword lists are in `prededge/config.py`.

| Model | Events | Method | Main inputs |
|-------|--------|--------|-------------|
| `fed_rates` | Fed cut, hike or hold | Logistic regression | 2-year Treasury yield minus the Fed funds rate, Taylor rule gap, CPI, unemployment, 10-year minus 2-year spread, NFCI, core PCE |
| `inflation` | CPI above or below X% | Probit | CPI level and momentum, oil, wage growth, shelter CPI, core CPI, 5-year breakeven, trimmed-mean CPI |
| `gdp` | GDP growth above or below X%, recession | OLS estimate turned into a probability with the normal CDF | Industrial production, retail sales, jobless claims, payrolls, yield curve slope, consumer sentiment, building permits |
| `labor` | Unemployment above or below X% | Probit | Unemployment rate, claims, payrolls, JOLTS openings and quits, participation rate, Sahm rule |
| `equities` | S&P 500, bitcoin or ether above X by a date | Geometric Brownian motion, N(d2) | S&P 500: FRED price history, EGARCH volatility blended with VIX. Crypto: CoinGecko price and 365 days of returns |
| `generic` | Everything else, including elections, geopolitics and layoffs | See below | Market price, macro regime, LLM forecast, sentiment |

Each template ships with default coefficients taken from published studies, cited in the template file. `--retrain` replaces them. It labels FRED history with what happened next, for example whether the Fed funds rate fell the following month. It then fits Logit, Probit and OLS models with statsmodels, runs a 5-fold walk-forward backtest and writes the coefficients to `prededge/econometrics/trained_coefficients/`. Later runs load those files.

### Generic model

For events outside the five templates, PredEdge starts from the market and adjusts:

1. Market prior. The Kalshi YES price, or the Polymarket price if Kalshi has no match.
2. Macro regime. 15 FRED series classify the economy as expansion, stable, contraction or crisis. Each regime shifts the estimate by a fixed amount, from +0.07 for expansion to -0.10 for crisis. An inverted yield curve and a weak labor market subtract more.
3. LLM forecast. `gpt-4o-mini` answers the same prompt at temperatures 0.3, 0.5 and 0.7. The prompt asks for a reference class, its base rate and the factors that move the probability. PredEdge drops the highest and lowest answers in log-odds, extremizes the result with d = 1.8 and clamps it between 0.02 and 0.98.
4. Synthesis. In log-odds, the estimate is 30% market prior and 70% LLM forecast, plus the macro signal and a small sentiment term.

If the LLM forecast fails, the estimate is the market prior shifted by the macro signal and sentiment.

### Arbitrage

PredEdge matches events across platforms by title similarity, using a rapidfuzz token sort ratio of 70 or more. It rejects a pair when the titles contain numbers more than 20% apart, such as "above 3%" and "above 5%".

For each matched pair, PredEdge prices two trades: YES on Kalshi with NO on Polymarket, and YES on Polymarket with NO on Kalshi. The fee model charges Kalshi 7% of profit and Polymarket 1.5% of the price paid. PredEdge reports a trade only when the worst-case payout is above the total cost.

### Data sources

- Kalshi public API at `api.elections.kalshi.com`. No key needed. PredEdge scores all Kalshi series against the query and fetches markets for the top 25.
- Polymarket Gamma API at `gamma-api.polymarket.com`. No key needed. PredEdge fetches the top 100 active markets by 24-hour volume and the top 100 by liquidity, then keeps the ones that match the query.
- FRED for macro data. Free key required. Responses are cached for 15 minutes.
- CoinGecko for bitcoin and ether prices. No key needed.
- Google News RSS for headlines, with Bing News RSS when Google returns nothing.

## Project layout

```
prededge/
├── main.py                  # Argument parsing, CLI mode, --retrain
├── config.py                # API keys from .env, category keywords, FRED series IDs
├── market/
│   ├── fetcher.py           # Kalshi and Polymarket API clients
│   ├── matcher.py           # Matches the same event across platforms
│   └── arbitrage.py         # Arbitrage check with fees
├── econometrics/
│   ├── data.py              # FRED and CoinGecko fetchers
│   ├── models.py            # Logit, probit, OLS to probability, GBM, Bayesian update
│   ├── volatility.py        # GARCH and EGARCH volatility with the arch package
│   ├── macro_regime.py      # Macro regime classifier for the generic model
│   ├── llm_forecaster.py    # LLM forecast for the generic model
│   ├── training.py          # Outcome labels, model fitting and backtests for --retrain
│   └── templates/
│       ├── fed_rates.py
│       ├── inflation.py
│       ├── gdp.py
│       ├── labor.py
│       ├── equities.py
│       └── generic.py
├── sentiment/
│   ├── scraper.py           # Google News and Bing News RSS
│   └── scorer.py            # Sentiment scoring with OpenAI or Ollama
└── display/
    ├── dashboard.py         # Textual app
    └── widgets.py           # Price cards, edge meters, sentiment and input panels
```

## Dependencies

The full list is in `requirements.txt`. The main packages:

- `httpx` for the market, news and CoinGecko requests
- `fredapi` for FRED
- `statsmodels`, `scipy` and `arch` for the models
- `openai` for sentiment and the LLM forecast
- `textual` for the TUI
- `rapidfuzz` for title matching
- `beautifulsoup4` for parsing RSS

## Disclaimer

PredEdge's probabilities are model estimates, not financial advice. Prediction market trading can lose money. Each estimate has a confidence interval, and the real outcome can fall outside it.
