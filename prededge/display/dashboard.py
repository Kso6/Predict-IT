"""Main TUI dashboard layout using Textual."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
from textual.events import Key
from textual.widgets import Footer, Header, Input, Label, Static

from prededge.config import config
from prededge.display.widgets import (
    ArbAlert,
    EdgeMeter,
    EventHeader,
    ModelCard,
    ModelInputsPanel,
    PriceCard,
    SentimentPanel,
)
from prededge.market.arbitrage import ArbOpportunity, detect_arbitrage
from prededge.market.fetcher import MarketContract, search_markets
from prededge.market.matcher import MatchedEvent, match_markets

logger = logging.getLogger(__name__)


class _ResultsContainer(ScrollableContainer):
    """Scroll container that never steals focus from the query input.

    Without this, ScrollableContainer captures the space key for page-down,
    making it impossible to type spaces in the query input.
    """

    can_focus = False


class PredEdgeApp(App):
    """PredEdge — Prediction Market Decision Support Terminal."""

    TITLE = "PredEdge"
    SUB_TITLE = "Prediction Market Decision Support"

    CSS = """
    Screen {
        background: #0a0a14;
    }

    Header {
        background: #0d1b2a;
        color: #00d4ff;
        text-style: bold;
    }

    #main-container {
        width: 100%;
        height: 1fr;
        overflow-y: auto;
        padding: 1 2;
        background: #0a0a14;
    }

    #query-input {
        dock: bottom;
        width: 100%;
        margin: 0 2 1 2;
        background: #1a1a2e;
        color: #ffffff;
        border: heavy #00d4ff;
    }

    #query-input:focus {
        border: heavy #00ff88;
    }

    #status-bar {
        dock: bottom;
        width: 100%;
        height: 1;
        padding: 0 2;
        background: #1a1a2e;
        color: #ffaa00;
        text-style: bold;
    }

    .prices-row {
        width: 100%;
        height: auto;
        margin: 1 0;
    }

    .edge-section {
        width: 100%;
        height: auto;
        border: heavy #00ff88;
        padding: 1 1;
        margin: 1 0;
        background: #0d1b2a;
    }

    .edge-title {
        text-style: bold;
        color: #00ff88;
        margin-bottom: 1;
    }

    #welcome-message {
        width: 100%;
        height: auto;
        padding: 3 6;
        margin: 2 0;
        background: #0d1b2a;
        border: heavy #00d4ff;
    }

    #welcome-title {
        text-style: bold;
        text-align: center;
        color: #00d4ff;
    }

    .scan-result {
        width: 100%;
        padding: 1 2;
        margin: 0 0 1 0;
        background: #1a1a2e;
        border-left: heavy #00ff88;
    }

    .scan-result-no-arb {
        width: 100%;
        padding: 1 2;
        margin: 0 0 1 0;
        background: #1a1a2e;
        border-left: heavy #555555;
    }

    Footer {
        background: #0d1b2a;
        color: #ffaa00;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+r", "refresh", "Refresh"),
        Binding("escape", "clear", "Clear"),
    ]

    def on_key(self, event: Key) -> None:
        """Force space into the Input — Textual's Screen captures it for scrolling."""
        if event.key == "space":
            input_widget = self.query_one("#query-input", Input)
            input_widget.insert_text_at_cursor(" ")
            event.stop()
            event.prevent_default()

    def __init__(
        self,
        initial_query: str | None = None,
        watch_mode: bool = False,
        scan_mode: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.initial_query = initial_query
        self.watch_mode = watch_mode
        self.scan_mode = scan_mode
        self._watch_task: asyncio.Task | None = None
        self._last_query: str = ""

    def compose(self) -> ComposeResult:
        yield Header()
        yield _ResultsContainer(
            Static(
                "\n"
                "  [bold #00d4ff]\u2588\u2588\u2588 PredEdge[/bold #00d4ff] [#888888]\u2014 Prediction Market Decision Support Terminal[/#888888]\n"
                "\n"
                "  [#cccccc]Enter an event query below to analyze edge opportunities.[/#cccccc]\n"
                "\n"
                "  [#ffaa00]Examples:[/#ffaa00]\n"
                '  [#888888]\u2502[/#888888] [#ffffff]Fed rate cut June[/#ffffff]         [#555555]\u2500 macro/rates analysis[/#555555]\n'
                '  [#888888]\u2502[/#888888] [#ffffff]CPI above 3%[/#ffffff]              [#555555]\u2500 inflation model[/#555555]\n'
                '  [#888888]\u2502[/#888888] [#ffffff]unemployment above 4.5[/#ffffff]    [#555555]\u2500 labor model[/#555555]\n'
                '  [#888888]\u2502[/#888888] [#ffffff]bitcoin 100k[/#ffffff]              [#555555]\u2500 equities/crypto[/#555555]\n'
                '  [#888888]\u2502[/#888888] [#ffffff]S&P 6000 December[/#ffffff]         [#555555]\u2500 index level[/#555555]\n'
                "\n"
                "  [#555555]Ctrl+R: Refresh  \u2502  Ctrl+Q: Quit  \u2502  Esc: Clear[/#555555]\n",
                id="welcome-message",
            ),
            id="main-container",
        )
        yield Static("\u25cf Ready \u2014 enter a query to begin", id="status-bar")
        yield Input(placeholder="Enter event query (e.g. 'Fed rate cut June')...", id="query-input")
        yield Footer()

    async def on_mount(self) -> None:
        # Focus the input on start
        self.query_one("#query-input", Input).focus()

        if self.scan_mode:
            self._set_status("\u25b6 Running arbitrage scan...")
            asyncio.create_task(self._run_scan())
        elif self.initial_query:
            self._set_status(f"\u25b6 Searching: {self.initial_query}")
            asyncio.create_task(self._run_query(self.initial_query))

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        query = event.value.strip()
        if not query:
            return

        # Clear input
        input_widget = self.query_one("#query-input", Input)
        input_widget.value = ""
        self._last_query = query

        self._set_status(f"\u25b6 Searching: {query}")
        await self._run_query(query)

    async def _run_query(self, query: str) -> None:
        """Full analysis pipeline for a query."""
        self._last_query = query
        container = self.query_one("#main-container", _ResultsContainer)

        # Clear previous results
        for child in list(container.children):
            child.remove()

        # Step 1: Search markets
        self._set_status("\u25b6 Searching markets on Kalshi & Polymarket...")
        try:
            contracts = await search_markets(query)
        except Exception as e:
            await container.mount(Label(f"[bold #ff4444]\u2716 Market search error: {e}[/bold #ff4444]"))
            self._set_status("\u2716 Error searching markets")
            return

        if not contracts:
            await container.mount(
                Label("[bold #ffaa00]\u26a0 No markets found for this query. Try different keywords.[/bold #ffaa00]")
            )
            self._set_status("\u26a0 No markets found")
            return

        # Step 2: Match across platforms
        matched = match_markets(contracts, query=query)
        if not matched:
            await container.mount(
                Label("[bold #ffaa00]\u26a0 No relevant markets found. Try different keywords.[/bold #ffaa00]")
            )
            self._set_status("\u26a0 No events matched")
            return

        # Use the best match (first result)
        event = matched[0]
        self._set_status(f"\u25b6 Analyzing: {event.title}")

        # Step 3: Detect category and run model
        category = config.detect_category(query)

        # Step 4: Run analysis
        await self._display_analysis(container, event, category, query)

        # Start watch mode if enabled
        if self.watch_mode and self._watch_task is None:
            self._watch_task = asyncio.create_task(self._watch_loop(query))

    async def _display_analysis(
        self,
        container: ScrollableContainer,
        event: MatchedEvent,
        category: str,
        query: str,
    ) -> None:
        """Run full analysis and display results."""
        # Event header
        expiry = ""
        if event.kalshi and event.kalshi.expiry:
            expiry = event.kalshi.expiry
        elif event.polymarket and event.polymarket.expiry:
            expiry = event.polymarket.expiry

        header = EventHeader(title=event.title, category=category, expiry=expiry)
        await container.mount(header)

        # Price cards row
        prices_row = Horizontal(classes="prices-row")
        await container.mount(prices_row)

        if event.kalshi:
            kalshi_card = PriceCard(
                "Kalshi",
                yes_price=event.kalshi.yes_price,
                no_price=event.kalshi.no_price,
                volume=event.kalshi.volume,
            )
            await prices_row.mount(kalshi_card)

        if event.polymarket:
            poly_card = PriceCard(
                "Polymarket",
                yes_price=event.polymarket.yes_price,
                no_price=event.polymarket.no_price,
                volume=event.polymarket.volume,
            )
            await prices_row.mount(poly_card)

        # For generic category, run sentiment FIRST so we can feed it into the model
        # For specialized categories, the econometric model runs independently
        self._set_status("\u25b6 Analyzing sentiment via LLM...")
        sentiment, headlines = await self._run_sentiment(query, event.title)

        # Run econometric model
        self._set_status("\u25b6 Running econometric model...")
        if category in ("generic", "tech_layoffs", "geopolitics", "elections"):
            # Use market price as prior (not a meaningless 50%)
            # and sentiment to adjust — this avoids false "BUY NO" signals
            market_price = 0.5
            if event.kalshi:
                market_price = event.kalshi.yes_price
            elif event.polymarket:
                market_price = event.polymarket.yes_price
            market_prices = {
                "kalshi": event.kalshi.yes_price if event.kalshi else None,
                "polymarket": event.polymarket.yes_price if event.polymarket else None,
            }
            model_result = await self._run_model(
                category, query,
                market_price=market_price,
                sentiment_score=sentiment.score,
                event_title=event.title,
                market_prices=market_prices,
                headlines=headlines,
            )
        else:
            model_result = await self._run_model(category, query)

        model_card = ModelCard(
            probability=model_result.probability,
            confidence=model_result.confidence_interval,
            model_type=model_result.model_type,
        )
        await prices_row.mount(model_card)

        # Edge section
        edge_section = Vertical(classes="edge-section")
        await container.mount(edge_section)
        await edge_section.mount(Label("\u2588 EDGE ANALYSIS", classes="edge-title"))

        if event.kalshi:
            kalshi_edge = model_result.probability - event.kalshi.yes_price
            await edge_section.mount(EdgeMeter("Kalshi", edge=kalshi_edge))

        if event.polymarket:
            poly_edge = model_result.probability - event.polymarket.yes_price
            await edge_section.mount(EdgeMeter("Polymarket", edge=poly_edge))

        # Arbitrage check
        arb = detect_arbitrage(event)
        if arb:
            await edge_section.mount(ArbAlert(arb_text=arb.description, has_arb=True))
        else:
            await edge_section.mount(ArbAlert(has_arb=False))

        sentiment_panel = SentimentPanel(
            score=sentiment.score,
            rationale=sentiment.rationale,
            headline_count=sentiment.headline_count,
            source=sentiment.source,
        )
        await container.mount(sentiment_panel)

        # Model inputs
        inputs_panel = ModelInputsPanel(features=model_result.features_used)
        await container.mount(inputs_panel)

        self._set_status(f"\u2714 Analysis complete: {event.title}")

    async def _run_model(
        self,
        category: str,
        query: str,
        market_price: float = 0.5,
        sentiment_score: float = 0.0,
        event_title: str = "",
        market_prices: dict[str, float | None] | None = None,
        headlines: list | None = None,
    ) -> Any:
        """Run the appropriate econometric model."""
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
                # Generic model (also handles tech_layoffs, geopolitics, elections)
                from prededge.econometrics.templates.generic import estimate_generic_probability
                return await estimate_generic_probability(
                    base_rate=market_price,
                    sentiment_score=sentiment_score,
                    query=query,
                    event_title=event_title,
                    market_prices=market_prices,
                    headlines=headlines,
                )

        except Exception as e:
            logger.error("Model error for category %s: %s", category, e)
            return ModelResult(
                probability=0.5,
                confidence_interval=0.25,
                model_type="error",
                features_used={},
                diagnostics={"error": str(e)},
            )

    async def _run_sentiment(self, query: str, event_title: str) -> tuple[Any, list]:
        """Run sentiment analysis and return (result, raw_headlines)."""
        from prededge.sentiment.scorer import SentimentResult

        try:
            from prededge.sentiment.scraper import scrape_headlines
            from prededge.sentiment.scorer import score_sentiment

            # Scrape headlines using event title (not user query) so
            # sentiment matches the actual market, not the search terms
            headlines = await scrape_headlines(event_title)
            result = await score_sentiment(headlines, event_title)
            return result, headlines

        except Exception as e:
            logger.error("Sentiment error: %s", e)
            return SentimentResult(
                score=0.0,
                rationale=f"Error: {e}",
                headline_count=0,
                source="error",
            ), []

    async def _watch_loop(self, query: str) -> None:
        """Refresh prices periodically in watch mode."""
        while True:
            await asyncio.sleep(config.watch_interval)
            self._set_status(f"\u25b6 Refreshing: {query}")
            try:
                await self._run_query(query)
            except Exception as e:
                logger.error("Watch refresh error: %s", e)
                self._set_status(f"\u2716 Refresh error: {e}")

    async def _run_scan(self) -> None:
        """Scan all active markets for arbitrage opportunities."""
        container = self.query_one("#main-container", _ResultsContainer)

        # Clear
        for child in list(container.children):
            child.remove()

        await container.mount(
            Label("[bold #00d4ff]\u2588\u2588\u2588 ARBITRAGE SCANNER[/bold #00d4ff]\n")
        )
        self._set_status("\u25b6 Scanning markets for cross-platform arbitrage...")

        scan_queries = [
            "federal reserve",
            "inflation CPI",
            "unemployment",
            "GDP growth",
            "S&P 500",
            "bitcoin",
            "election",
            "recession",
        ]

        all_arbs: list[ArbOpportunity] = []

        for i, q in enumerate(scan_queries):
            self._set_status(f"\u25b6 Scanning ({i + 1}/{len(scan_queries)}): {q}")
            try:
                contracts = await search_markets(q)
                matched = match_markets(contracts, query=q)

                from prededge.market.arbitrage import scan_all_for_arbs
                arbs = scan_all_for_arbs(matched)
                all_arbs.extend(arbs)
            except Exception as e:
                logger.warning("Scan error for '%s': %s", q, e)

        # Sort by profit
        all_arbs.sort(key=lambda a: a.guaranteed_profit, reverse=True)

        if all_arbs:
            await container.mount(
                Label(f"[bold #00ff88]\u2714 Found {len(all_arbs)} arbitrage opportunities:[/bold #00ff88]\n")
            )
            for arb in all_arbs:
                panel = Vertical(classes="scan-result")
                await container.mount(panel)
                await panel.mount(Label(f"[bold #ffffff]{arb.event_title}[/bold #ffffff]"))
                await panel.mount(Label(f"[#00ff88]{arb.description}[/#00ff88]"))
        else:
            await container.mount(
                Label("[bold #ffaa00]\u26a0 No arbitrage opportunities found above threshold.[/bold #ffaa00]")
            )

        self._set_status(f"\u2714 Scan complete \u2014 {len(all_arbs)} opportunities found")

    def _set_status(self, text: str) -> None:
        try:
            status = self.query_one("#status-bar", Static)
            status.update(text)
        except Exception:
            pass

    def action_refresh(self) -> None:
        """Refresh the last query."""
        if self._last_query:
            asyncio.create_task(self._run_query(self._last_query))

    async def action_clear(self) -> None:
        """Clear results and show welcome screen."""
        container = self.query_one("#main-container", _ResultsContainer)
        for child in list(container.children):
            child.remove()
        await container.mount(
            Static(
                "\n"
                "  [bold #00d4ff]\u2588\u2588\u2588 PredEdge[/bold #00d4ff] [#888888]\u2014 Prediction Market Decision Support Terminal[/#888888]\n"
                "\n"
                "  [#cccccc]Enter an event query below to analyze edge opportunities.[/#cccccc]\n",
                id="welcome-message",
            )
        )
        self._set_status("\u25cf Ready \u2014 enter a query to begin")
        self.query_one("#query-input", Input).focus()
