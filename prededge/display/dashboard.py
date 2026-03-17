"""Main TUI dashboard layout using Textual."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, ScrollableContainer, Vertical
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


class ResultsPanel(Static):
    """Container for analysis results."""

    DEFAULT_CSS = """
    ResultsPanel {
        width: 100%;
        height: auto;
        padding: 0;
    }
    """


class PredEdgeApp(App):
    """PredEdge — Prediction Market Decision Support Terminal."""

    TITLE = "PredEdge"
    SUB_TITLE = "Prediction Market Decision Support"

    CSS = """
    Screen {
        layout: vertical;
    }
    #main-container {
        width: 100%;
        height: 1fr;
        overflow-y: auto;
        padding: 1 2;
    }
    #query-input {
        dock: bottom;
        width: 100%;
        margin: 1 2;
    }
    #status-bar {
        dock: bottom;
        width: 100%;
        height: 1;
        padding: 0 2;
        background: $boost;
        color: $text-muted;
    }
    .prices-row {
        width: 100%;
        height: auto;
        margin: 1 0;
    }
    .edge-section {
        width: 100%;
        height: auto;
        border: solid $success;
        padding: 1 2;
        margin: 1 0;
    }
    .edge-title {
        text-style: bold;
        color: $success;
    }
    #welcome-message {
        width: 100%;
        height: auto;
        padding: 2 4;
        text-align: center;
    }
    #welcome-title {
        text-style: bold;
        text-align: center;
        color: $accent;
    }
    .market-select {
        width: 100%;
        padding: 1 2;
        margin: 0 0 1 0;
    }
    .market-option {
        width: 100%;
        padding: 0 2;
        height: 3;
    }
    .market-option:hover {
        background: $boost;
    }
    """

    BINDINGS = [
        Binding("ctrl+q", "quit", "Quit"),
        Binding("ctrl+r", "refresh", "Refresh"),
        Binding("escape", "clear", "Clear"),
    ]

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

    def compose(self) -> ComposeResult:
        yield Header()
        yield ScrollableContainer(
            Static(
                "[bold]PredEdge[/bold] \u2014 Prediction Market Decision Support Terminal\n\n"
                "Enter an event query below to find edge opportunities.\n"
                "Examples: \"Fed rate cut June\", \"CPI above 3%\", \"S&P 6000 December\"\n",
                id="welcome-message",
            ),
            id="main-container",
        )
        yield Static("Ready. Enter a query to begin.", id="status-bar")
        yield Input(placeholder="Enter event query (e.g. 'Fed rate cut June')...", id="query-input")
        yield Footer()

    async def on_mount(self) -> None:
        if self.scan_mode:
            self._set_status("Running arbitrage scan...")
            asyncio.create_task(self._run_scan())
        elif self.initial_query:
            self._set_status(f"Searching: {self.initial_query}")
            asyncio.create_task(self._run_query(self.initial_query))

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        query = event.value.strip()
        if not query:
            return

        # Clear input
        input_widget = self.query_one("#query-input", Input)
        input_widget.value = ""

        self._set_status(f"Searching: {query}")
        await self._run_query(query)

    async def _run_query(self, query: str) -> None:
        """Full analysis pipeline for a query."""
        container = self.query_one("#main-container", ScrollableContainer)

        # Clear previous results
        for child in list(container.children):
            if child.id != "welcome-message":
                child.remove()
        # Remove welcome message
        try:
            welcome = self.query_one("#welcome-message")
            welcome.remove()
        except Exception:
            pass

        # Step 1: Search markets
        self._set_status("Searching markets...")
        try:
            contracts = await search_markets(query)
        except Exception as e:
            await container.mount(Label(f"[red]Market search error: {e}[/red]"))
            self._set_status("Error searching markets.")
            return

        if not contracts:
            await container.mount(Label("[yellow]No markets found for this query.[/yellow]"))
            self._set_status("No markets found.")
            return

        # Step 2: Match across platforms
        matched = match_markets(contracts)
        if not matched:
            await container.mount(Label("[yellow]No matchable events found.[/yellow]"))
            self._set_status("No events matched.")
            return

        # Use the best match (first result)
        event = matched[0]
        self._set_status(f"Analyzing: {event.title}")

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

        # Run econometric model
        self._set_status("Running econometric model...")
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
        await edge_section.mount(Label("EDGE", classes="edge-title"))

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

        # Sentiment
        self._set_status("Analyzing sentiment...")
        sentiment = await self._run_sentiment(query, event.title)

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

        self._set_status(f"Analysis complete: {event.title}")

    async def _run_model(self, category: str, query: str) -> Any:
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
                return estimate_equities_probability(query=query)

            else:
                from prededge.econometrics.templates.generic import estimate_generic_probability
                return estimate_generic_probability(query=query)

        except Exception as e:
            logger.error("Model error for category %s: %s", category, e)
            return ModelResult(
                probability=0.5,
                confidence_interval=0.25,
                model_type="error",
                features_used={},
                diagnostics={"error": str(e)},
            )

    async def _run_sentiment(self, query: str, event_title: str) -> Any:
        """Run sentiment analysis."""
        from prededge.sentiment.scorer import SentimentResult

        try:
            from prededge.sentiment.scraper import scrape_headlines
            from prededge.sentiment.scorer import score_sentiment

            headlines = await scrape_headlines(query)
            return await score_sentiment(headlines, event_title)

        except Exception as e:
            logger.error("Sentiment error: %s", e)
            return SentimentResult(
                score=0.0,
                rationale=f"Error: {e}",
                headline_count=0,
                source="error",
            )

    async def _watch_loop(self, query: str) -> None:
        """Refresh prices periodically in watch mode."""
        while True:
            await asyncio.sleep(config.watch_interval)
            self._set_status(f"Refreshing: {query}")
            try:
                await self._run_query(query)
            except Exception as e:
                logger.error("Watch refresh error: %s", e)
                self._set_status(f"Refresh error: {e}")

    async def _run_scan(self) -> None:
        """Scan all active markets for arbitrage opportunities."""
        container = self.query_one("#main-container", ScrollableContainer)

        # Remove welcome
        try:
            welcome = self.query_one("#welcome-message")
            welcome.remove()
        except Exception:
            pass

        await container.mount(Label("[bold]Arbitrage Scanner[/bold]\n"))
        self._set_status("Scanning markets for arbitrage...")

        # Search broad terms to get market coverage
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
            self._set_status(f"Scanning ({i + 1}/{len(scan_queries)}): {q}")
            try:
                contracts = await search_markets(q)
                matched = match_markets(contracts)

                from prededge.market.arbitrage import scan_all_for_arbs
                arbs = scan_all_for_arbs(matched, threshold=config.arb_threshold)
                all_arbs.extend(arbs)
            except Exception as e:
                logger.warning("Scan error for '%s': %s", q, e)

        # Sort by profit
        all_arbs.sort(key=lambda a: a.guaranteed_profit, reverse=True)

        if all_arbs:
            await container.mount(Label(f"[green]Found {len(all_arbs)} arbitrage opportunities:[/green]\n"))
            for arb in all_arbs:
                await container.mount(Label(f"  {arb.event_title}"))
                await container.mount(Label(f"    {arb.description}\n"))
        else:
            await container.mount(Label("[yellow]No arbitrage opportunities found above threshold.[/yellow]"))

        self._set_status(f"Scan complete. {len(all_arbs)} opportunities found.")

    def _set_status(self, text: str) -> None:
        try:
            status = self.query_one("#status-bar", Static)
            status.update(text)
        except Exception:
            pass

    def action_refresh(self) -> None:
        """Refresh the current query."""
        input_widget = self.query_one("#query-input", Input)
        if input_widget.value:
            asyncio.create_task(self._run_query(input_widget.value))

    def action_clear(self) -> None:
        """Clear results."""
        container = self.query_one("#main-container", ScrollableContainer)
        for child in list(container.children):
            child.remove()
        container.mount(
            Static(
                "[bold]PredEdge[/bold] \u2014 Prediction Market Decision Support Terminal\n\n"
                "Enter an event query below to find edge opportunities.\n",
                id="welcome-message",
            )
        )
        self._set_status("Ready.")
