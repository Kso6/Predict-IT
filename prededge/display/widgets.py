"""Custom Textual widgets — price cards, edge meters, arb alerts."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget
from textual.widgets import Label, Static


class PriceCard(Static):
    """Displays price information for a single platform."""

    DEFAULT_CSS = """
    PriceCard {
        width: 1fr;
        height: auto;
        min-height: 7;
        border: heavy $accent;
        padding: 1 2;
        margin: 0 1;
        background: #1a1a2e;
    }
    PriceCard .card-title {
        text-style: bold;
        color: #00d4ff;
        text-align: center;
        width: 100%;
        margin-bottom: 1;
    }
    PriceCard .price-yes {
        color: #00ff88;
        text-style: bold;
    }
    PriceCard .price-no {
        color: #ff4444;
        text-style: bold;
    }
    PriceCard .volume {
        color: #888888;
        margin-top: 1;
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
        yield Label(f"\u2588\u2588 {self.platform.upper()} \u2588\u2588", classes="card-title")
        yield Label(f"  YES  ${self.yes_price:.2f}  ({self.yes_price * 100:.0f}\u00a2)", classes="price-yes")
        yield Label(f"  NO   ${self.no_price:.2f}  ({self.no_price * 100:.0f}\u00a2)", classes="price-no")
        vol_str = self._format_volume(self.volume) if self.volume else "---"
        yield Label(f"  Vol: {vol_str}", classes="volume")

    def update_prices(self, yes: float, no: float, volume: float | None = None) -> None:
        self.yes_price = yes
        self.no_price = no
        self.volume = volume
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
        min-height: 7;
        border: heavy #ffaa00;
        padding: 1 2;
        margin: 0 1;
        background: #1a1a2e;
    }
    ModelCard .card-title {
        text-style: bold;
        color: #ffaa00;
        text-align: center;
        width: 100%;
        margin-bottom: 1;
    }
    ModelCard .fair-value {
        color: #ffffff;
        text-style: bold;
    }
    ModelCard .confidence {
        color: #bbbbbb;
    }
    ModelCard .model-type {
        color: #888888;
        margin-top: 1;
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
        yield Label("\u2588\u2588 YOUR MODEL \u2588\u2588", classes="card-title")
        pct = self.probability * 100
        yield Label(f"  Fair Value: {pct:.1f}%  (${self.probability:.2f})", classes="fair-value")
        yield Label(f"  CI: \u00b1{self.confidence * 100:.1f}%", classes="confidence")
        if self.model_type:
            yield Label(f"  Model: {self.model_type}", classes="model-type")


class EdgeMeter(Static):
    """Visual edge indicator with bar chart."""

    DEFAULT_CSS = """
    EdgeMeter {
        width: 100%;
        height: 3;
        padding: 0 1;
        margin: 0;
    }
    EdgeMeter .edge-positive {
        color: #00ff88;
        text-style: bold;
    }
    EdgeMeter .edge-negative {
        color: #ff4444;
        text-style: bold;
    }
    EdgeMeter .edge-neutral {
        color: #666666;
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
        if self.edge > 0:
            direction = "BUY YES \u25b2"
        elif self.edge < 0:
            direction = "BUY NO \u25bc"
        else:
            direction = "NEUTRAL \u25cf"
        bar = self._make_bar(abs(self.edge))

        if self.edge > 0.02:
            css_class = "edge-positive"
        elif self.edge < -0.02:
            css_class = "edge-negative"
        else:
            css_class = "edge-neutral"

        sign = "+" if self.edge > 0 else ""
        text = f"  {self.platform:12s}  {sign}{edge_cents:5.1f}\u00a2  {direction:14s}  {bar}"
        yield Label(text, classes=css_class)

    @staticmethod
    def _make_bar(magnitude: float) -> str:
        filled = min(20, int(magnitude * 100))
        empty = 20 - filled
        return "\u2588" * filled + "\u2591" * empty


class ArbAlert(Static):
    """Arbitrage opportunity alert widget."""

    DEFAULT_CSS = """
    ArbAlert {
        width: 100%;
        height: auto;
        padding: 1 2;
        margin-top: 1;
    }
    ArbAlert .arb-yes {
        color: #00ff88;
        text-style: bold;
        background: #003322;
        padding: 0 2;
    }
    ArbAlert .arb-no {
        color: #555555;
    }
    """

    def __init__(self, arb_text: str = "", has_arb: bool = False, **kwargs) -> None:
        super().__init__(**kwargs)
        self.arb_text = arb_text
        self.has_arb = has_arb

    def compose(self) -> ComposeResult:
        if self.has_arb:
            yield Label(f"  \u26a0 ARB DETECTED: {self.arb_text}", classes="arb-yes")
        else:
            yield Label("  \u2500 No cross-platform arbitrage detected", classes="arb-no")


class SentimentPanel(Static):
    """Displays sentiment analysis results."""

    DEFAULT_CSS = """
    SentimentPanel {
        width: 100%;
        height: auto;
        padding: 1 2;
        margin: 1 0;
        border: heavy #bb66ff;
        background: #1a1a2e;
    }
    SentimentPanel .section-title {
        text-style: bold;
        color: #bb66ff;
        margin-bottom: 1;
    }
    SentimentPanel .score-positive {
        color: #00ff88;
        text-style: bold;
    }
    SentimentPanel .score-negative {
        color: #ff4444;
        text-style: bold;
    }
    SentimentPanel .score-neutral {
        color: #888888;
    }
    SentimentPanel .rationale {
        color: #cccccc;
        margin-top: 1;
    }
    SentimentPanel .source-label {
        color: #666666;
        margin-top: 1;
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
            f"\u2588 SENTIMENT  \u2502  {self.headline_count} headlines  \u2502  via {self.source}",
            classes="section-title",
        )

        if self.source == "n/a":
            yield Label("  Score: N/A (no LLM configured)", classes="score-neutral")
        else:
            if self.score > 0.1:
                label = "BULLISH"
                css_class = "score-positive"
            elif self.score < -0.1:
                label = "BEARISH"
                css_class = "score-negative"
            else:
                label = "NEUTRAL"
                css_class = "score-neutral"

            intensity = "STRONGLY" if abs(self.score) > 0.5 else "MILDLY" if abs(self.score) > 0.15 else "SLIGHTLY"
            bar = self._score_bar(self.score)
            yield Label(
                f"  {self.score:+.2f}  {intensity} {label}  {bar}",
                classes=css_class,
            )

        if self.rationale:
            yield Label(f'  \u201c{self.rationale}\u201d', classes="rationale")

    @staticmethod
    def _score_bar(score: float) -> str:
        """Visual bar from -1 to +1."""
        # 21 chars wide, center at position 10
        pos = int((score + 1) / 2 * 20)
        pos = max(0, min(20, pos))
        bar = list("\u2500" * 21)
        bar[10] = "\u2502"  # center mark
        bar[pos] = "\u25c6"  # diamond at score position
        return "[-" + "".join(bar) + "+]"


class ModelInputsPanel(Static):
    """Displays the model's input features."""

    DEFAULT_CSS = """
    ModelInputsPanel {
        width: 100%;
        height: auto;
        padding: 1 2;
        margin: 1 0;
        border: heavy #4488ff;
        background: #1a1a2e;
    }
    ModelInputsPanel .section-title {
        text-style: bold;
        color: #4488ff;
        margin-bottom: 1;
    }
    ModelInputsPanel .inputs-row {
        width: 100%;
        color: #cccccc;
    }
    """

    def __init__(self, features: dict[str, float] | None = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.features = features or {}

    def compose(self) -> ComposeResult:
        yield Label("\u2588 MODEL INPUTS", classes="section-title")
        if not self.features:
            yield Label("  No model inputs available.", classes="inputs-row")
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
            yield Label("  " + "  \u2502  ".join(chunk), classes="inputs-row")


class EventHeader(Static):
    """Header showing event title and metadata."""

    DEFAULT_CSS = """
    EventHeader {
        width: 100%;
        height: auto;
        padding: 1 2;
        margin: 0 0 1 0;
        background: #0d1b2a;
        border-bottom: heavy #00d4ff;
    }
    EventHeader .event-title {
        color: #ffffff;
        text-style: bold;
    }
    EventHeader .event-meta {
        color: #00d4ff;
    }
    """

    def __init__(self, title: str = "", category: str = "", expiry: str = "", **kwargs) -> None:
        super().__init__(**kwargs)
        self.title = title
        self.category = category
        self.expiry = expiry

    def compose(self) -> ComposeResult:
        yield Label(f"  \u25b6 {self.title}", classes="event-title")
        meta_parts = []
        if self.category:
            meta_parts.append(f"Category: {self.category.replace('_', ' ').upper()}")
        if self.expiry:
            meta_parts.append(f"Expires: {self.expiry}")
        if meta_parts:
            yield Label("    " + "  \u2502  ".join(meta_parts), classes="event-meta")
