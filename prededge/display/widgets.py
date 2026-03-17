"""Custom Textual widgets — price cards, edge meters, arb alerts."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Label, Static


class PriceCard(Static):
    """Displays price information for a single platform."""

    DEFAULT_CSS = """
    PriceCard {
        width: 1fr;
        height: auto;
        border: solid $accent;
        padding: 1 2;
        margin: 0 1;
    }
    PriceCard .card-title {
        text-style: bold;
        color: $text;
        text-align: center;
        width: 100%;
    }
    PriceCard .price-yes {
        color: $success;
    }
    PriceCard .price-no {
        color: $error;
    }
    PriceCard .volume {
        color: $text-muted;
    }
    """

    def __init__(
        self,
        platform: str,
        yes_price: float = 0.0,
        no_price: float = 0.0,
        volume: float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.platform = platform
        self.yes_price = yes_price
        self.no_price = no_price
        self.volume = volume

    def compose(self) -> ComposeResult:
        yield Label(self.platform.upper(), classes="card-title")
        yield Label(f"Yes: ${self.yes_price:.2f}", classes="price-yes")
        yield Label(f"No:  ${self.no_price:.2f}", classes="price-no")
        vol_str = self._format_volume(self.volume) if self.volume else "N/A"
        yield Label(f"Volume: {vol_str}", classes="volume")

    def update_prices(self, yes: float, no: float, volume: float | None = None) -> None:
        self.yes_price = yes
        self.no_price = no
        self.volume = volume
        # Re-render by refreshing
        self.refresh()

    @staticmethod
    def _format_volume(v: float) -> str:
        if v >= 1_000_000:
            return f"${v / 1_000_000:.1f}M"
        if v >= 1_000:
            return f"${v / 1_000:.1f}K"
        return f"${v:.0f}"


class ModelCard(Static):
    """Displays the econometric model output."""

    DEFAULT_CSS = """
    ModelCard {
        width: 1fr;
        height: auto;
        border: solid $warning;
        padding: 1 2;
        margin: 0 1;
    }
    ModelCard .card-title {
        text-style: bold;
        color: $warning;
        text-align: center;
        width: 100%;
    }
    ModelCard .fair-value {
        color: $warning;
        text-style: bold;
    }
    """

    def __init__(
        self,
        probability: float = 0.5,
        confidence: float = 0.07,
        model_type: str = "",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.probability = probability
        self.confidence = confidence
        self.model_type = model_type

    def compose(self) -> ComposeResult:
        yield Label("YOUR MODEL", classes="card-title")
        yield Label(f"Fair Value: {self.probability:.2f}", classes="fair-value")
        yield Label(f"Confidence: \u00b1{self.confidence:.2f}")
        if self.model_type:
            yield Label(f"Type: {self.model_type}")


class EdgeMeter(Static):
    """Visual edge indicator with bar chart."""

    DEFAULT_CSS = """
    EdgeMeter {
        width: 100%;
        height: auto;
        padding: 0 2;
        margin: 0 0;
    }
    EdgeMeter .edge-positive {
        color: $success;
    }
    EdgeMeter .edge-negative {
        color: $error;
    }
    EdgeMeter .edge-neutral {
        color: $text-muted;
    }
    """

    def __init__(
        self,
        platform: str,
        edge: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.platform = platform
        self.edge = edge

    def compose(self) -> ComposeResult:
        edge_cents = self.edge * 100
        direction = "buy YES" if self.edge > 0 else "buy NO" if self.edge < 0 else "neutral"
        bar = self._make_bar(abs(self.edge))

        if self.edge > 0.02:
            css_class = "edge-positive"
        elif self.edge < -0.02:
            css_class = "edge-negative"
        else:
            css_class = "edge-neutral"

        sign = "+" if self.edge > 0 else ""
        text = f"{self.platform:12s} {sign}{edge_cents:.0f}\u00a2 edge ({direction})  {bar}"
        yield Label(text, classes=css_class)

    @staticmethod
    def _make_bar(magnitude: float) -> str:
        filled = min(10, int(magnitude * 50))
        empty = 10 - filled
        return "\u2588" * filled + "\u2591" * empty


class ArbAlert(Static):
    """Arbitrage opportunity alert widget."""

    DEFAULT_CSS = """
    ArbAlert {
        width: 100%;
        height: auto;
        padding: 1 2;
        background: $boost;
    }
    ArbAlert .arb-yes {
        color: $success;
        text-style: bold;
    }
    ArbAlert .arb-no {
        color: $text-muted;
    }
    """

    def __init__(self, arb_text: str = "", has_arb: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.arb_text = arb_text
        self.has_arb = has_arb

    def compose(self) -> ComposeResult:
        if self.has_arb:
            yield Label(f"Arb:     {self.arb_text}", classes="arb-yes")
        else:
            yield Label("Arb:     No cross-platform arbitrage detected", classes="arb-no")


class SentimentPanel(Static):
    """Displays sentiment analysis results."""

    DEFAULT_CSS = """
    SentimentPanel {
        width: 100%;
        height: auto;
        padding: 1 2;
        border: solid $primary;
    }
    SentimentPanel .section-title {
        text-style: bold;
        color: $primary;
    }
    SentimentPanel .score-positive {
        color: $success;
    }
    SentimentPanel .score-negative {
        color: $error;
    }
    SentimentPanel .score-neutral {
        color: $text-muted;
    }
    """

    def __init__(
        self,
        score: float = 0.0,
        rationale: str = "",
        headline_count: int = 0,
        source: str = "n/a",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.score = score
        self.rationale = rationale
        self.headline_count = headline_count
        self.source = source

    def compose(self) -> ComposeResult:
        yield Label(
            f"SENTIMENT (last 24h, {self.headline_count} headlines)",
            classes="section-title",
        )

        if self.source == "n/a":
            yield Label("Score: N/A (no LLM configured)", classes="score-neutral")
        else:
            if self.score > 0.1:
                label = "bullish"
                css_class = "score-positive"
            elif self.score < -0.1:
                label = "bearish"
                css_class = "score-negative"
            else:
                label = "neutral"
                css_class = "score-neutral"

            intensity = "strongly" if abs(self.score) > 0.5 else "mildly" if abs(self.score) > 0.15 else "slightly"
            yield Label(
                f"Score: {self.score:+.2f} ({intensity} {label})",
                classes=css_class,
            )

        if self.rationale:
            yield Label(f'"{self.rationale}"')


class ModelInputsPanel(Static):
    """Displays the model's input features."""

    DEFAULT_CSS = """
    ModelInputsPanel {
        width: 100%;
        height: auto;
        padding: 1 2;
        border: solid $accent;
    }
    ModelInputsPanel .section-title {
        text-style: bold;
    }
    ModelInputsPanel .inputs-row {
        width: 100%;
    }
    """

    def __init__(self, features: dict[str, float] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.features = features or {}

    def compose(self) -> ComposeResult:
        yield Label("MODEL INPUTS", classes="section-title")
        if not self.features:
            yield Label("No model inputs available.")
            return

        # Format features into rows of 3
        items = list(self.features.items())
        row_items = []
        for name, value in items:
            display_name = name.replace("_", " ").title()
            if isinstance(value, float):
                if abs(value) >= 100:
                    formatted = f"{value:,.0f}"
                elif abs(value) >= 1:
                    formatted = f"{value:.2f}%"
                else:
                    formatted = f"{value:.4f}"
            else:
                formatted = str(value)
            row_items.append(f"{display_name}: {formatted}")

        # Display in rows of 3
        for i in range(0, len(row_items), 3):
            chunk = row_items[i : i + 3]
            yield Label(" \u2502 ".join(chunk), classes="inputs-row")


class EventHeader(Static):
    """Header showing event title and metadata."""

    DEFAULT_CSS = """
    EventHeader {
        width: 100%;
        height: auto;
        padding: 1 2;
        background: $boost;
        text-style: bold;
    }
    """

    def __init__(self, title: str = "", category: str = "", expiry: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.title = title
        self.category = category
        self.expiry = expiry

    def compose(self) -> ComposeResult:
        yield Label(f"Event: {self.title}")
        meta_parts = []
        if self.category:
            meta_parts.append(f"Category: {self.category.replace('_', ' ').title()}")
        if self.expiry:
            meta_parts.append(f"Expires: {self.expiry}")
        if meta_parts:
            yield Label(" \u2502 ".join(meta_parts))
