"""PredEdge — Entry point for the Textual TUI application."""

from __future__ import annotations

import argparse
import logging
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="prededge",
        description="PredEdge — Prediction Market Decision Support Terminal",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Event query to analyze (e.g. 'Fed rate cut June')",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Auto-refresh prices every 60 seconds",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan all active markets for arbitrage opportunities",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=60,
        help="Refresh interval in seconds for --watch mode (default: 60)",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Re-estimate model coefficients from historical data",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Run in CLI mode without the TUI (prints results to stdout)",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.debug else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Update config with CLI args
    from prededge.config import config
    config.watch_interval = args.interval

    query = " ".join(args.query) if args.query else None

    if args.retrain:
        print("Re-training models from historical data...")
        _retrain()
        print("Done. Coefficients updated.")
        if not query and not args.scan:
            return

    if args.no_tui:
        import asyncio
        asyncio.run(_cli_mode(query, args.scan))
        return

    # Launch TUI
    from prededge.display.dashboard import PredEdgeApp

    app = PredEdgeApp(
        initial_query=query,
        watch_mode=args.watch,
        scan_mode=args.scan,
    )
    app.run()


async def _cli_mode(query: str | None, scan: bool) -> None:
    """Run analysis in CLI mode (no TUI)."""
    from prededge.config import config
    from prededge.market.arbitrage import detect_arbitrage, scan_all_for_arbs
    from prededge.market.fetcher import search_markets
    from prededge.market.matcher import match_markets

    if scan:
        print("=" * 60)
        print("PredEdge Arbitrage Scanner")
        print("=" * 60)

        scan_queries = [
            "federal reserve", "inflation CPI", "unemployment",
            "GDP growth", "S&P 500", "bitcoin", "election", "recession",
        ]

        all_arbs = []
        for q in scan_queries:
            print(f"  Scanning: {q}...")
            try:
                contracts = await search_markets(q)
                matched = match_markets(contracts)
                arbs = scan_all_for_arbs(matched, threshold=config.arb_threshold)
                all_arbs.extend(arbs)
            except Exception as e:
                print(f"  Error: {e}")

        all_arbs.sort(key=lambda a: a.guaranteed_profit, reverse=True)
        print(f"\nFound {len(all_arbs)} arbitrage opportunities:")
        for arb in all_arbs:
            print(f"\n  {arb.event_title}")
            print(f"    {arb.description}")

        if not all_arbs:
            print("  No arbitrage opportunities found.")
        return

    if not query:
        print("Usage: python -m prededge 'your event query'")
        print("       python -m prededge --scan")
        return

    print("=" * 60)
    print(f"PredEdge Analysis: {query}")
    print("=" * 60)

    # Search markets
    print("\nSearching markets...")
    contracts = await search_markets(query)
    if not contracts:
        print("No markets found.")
        return

    matched = match_markets(contracts)
    if not matched:
        print("No matchable events found.")
        return

    event = matched[0]
    print(f"\nEvent: {event.title}")
    print(f"Platforms: {event.platforms_str}")

    if event.kalshi:
        print(f"\n  KALSHI:      Yes ${event.kalshi.yes_price:.2f}  |  No ${event.kalshi.no_price:.2f}")
    if event.polymarket:
        print(f"  POLYMARKET:  Yes ${event.polymarket.yes_price:.2f}  |  No ${event.polymarket.no_price:.2f}")

    # Run model
    category = config.detect_category(query)
    print(f"\nCategory: {category}")
    print("Running model...")

    model_result = await _run_model_cli(category, query)
    print(f"\n  MODEL:")
    print(f"    Fair Value: {model_result.probability:.2f}")
    print(f"    Confidence: \u00b1{model_result.confidence_interval:.2f}")
    print(f"    Type: {model_result.model_type}")

    # Edge
    print(f"\n  EDGE:")
    if event.kalshi:
        edge = model_result.probability - event.kalshi.yes_price
        sign = "+" if edge > 0 else ""
        direction = "buy YES" if edge > 0 else "buy NO"
        print(f"    Kalshi:     {sign}{edge * 100:.0f}\u00a2 ({direction})")
    if event.polymarket:
        edge = model_result.probability - event.polymarket.yes_price
        sign = "+" if edge > 0 else ""
        direction = "buy YES" if edge > 0 else "buy NO"
        print(f"    Polymarket: {sign}{edge * 100:.0f}\u00a2 ({direction})")

    # Arb check
    arb = detect_arbitrage(event)
    if arb:
        print(f"\n  ARBITRAGE FOUND:")
        print(f"    {arb.description}")
    else:
        print(f"\n  No cross-platform arbitrage detected.")

    # Sentiment
    try:
        from prededge.sentiment.scraper import scrape_headlines
        from prededge.sentiment.scorer import score_sentiment

        print("\nAnalyzing sentiment...")
        headlines = await scrape_headlines(query)
        sentiment = await score_sentiment(headlines, event.title)
        print(f"\n  SENTIMENT ({sentiment.headline_count} headlines, via {sentiment.source}):")
        print(f"    Score: {sentiment.score:+.2f}")
        print(f"    {sentiment.rationale}")
    except Exception as e:
        print(f"\n  Sentiment analysis error: {e}")

    # Model inputs
    print(f"\n  MODEL INPUTS:")
    for name, value in model_result.features_used.items():
        display_name = name.replace("_", " ").title()
        if isinstance(value, float):
            print(f"    {display_name}: {value:.4f}")
        else:
            print(f"    {display_name}: {value}")

    print()


async def _run_model_cli(category: str, query: str):
    """Run model for CLI mode."""
    from prededge.econometrics.models import ModelResult

    try:
        if category == "fed_rates":
            from prededge.econometrics.templates.fed_rates import estimate_fed_probability
            return estimate_fed_probability(query=query)
        elif category == "inflation":
            from prededge.econometrics.templates.inflation import estimate_inflation_probability
            return estimate_inflation_probability(query=query)
        elif category == "gdp":
            from prededge.econometrics.templates.gdp import estimate_gdp_probability
            return estimate_gdp_probability(query=query)
        elif category == "labor":
            from prededge.econometrics.templates.labor import estimate_labor_probability
            return estimate_labor_probability(query=query)
        elif category == "equities":
            from prededge.econometrics.templates.equities import estimate_equities_probability
            return await estimate_equities_probability(query=query)
        else:
            from prededge.econometrics.templates.generic import estimate_generic_probability
            return estimate_generic_probability(query=query)
    except Exception as e:
        return ModelResult(
            probability=0.5, confidence_interval=0.25, model_type="error",
            features_used={}, diagnostics={"error": str(e)},
        )


def _retrain() -> None:
    """Re-estimate model coefficients from FRED historical data.

    Pulls 10+ years of FRED data, constructs binary outcome labels from
    actual historical outcomes (did the Fed cut? did CPI exceed threshold?),
    fits statsmodels Probit/Logit/OLS models via MLE, runs walk-forward
    backtests, and saves the fitted coefficients to disk.
    """
    from prededge.econometrics.training import train_all_models

    print("  Pulling FRED historical data and fitting models...")
    print("  This requires a valid FRED_API_KEY in your .env file.\n")

    results = train_all_models()

    for category, info in results.items():
        print(f"  [{category}]")
        if isinstance(info, dict) and "error" in info:
            print(f"    Error: {info['error']}")
        elif isinstance(info, dict):
            for key, val in info.items():
                if isinstance(val, dict):
                    for k2, v2 in val.items():
                        if isinstance(v2, float):
                            print(f"    {k2}: {v2:.4f}")
                        else:
                            print(f"    {k2}: {v2}")
                elif isinstance(val, float):
                    print(f"    {key}: {val:.4f}")
                else:
                    print(f"    {key}: {val}")
        print()

    print("  Coefficients saved to prededge/econometrics/trained_coefficients/")
    print("  Models will automatically use trained coefficients on next run.")


if __name__ == "__main__":
    main()
