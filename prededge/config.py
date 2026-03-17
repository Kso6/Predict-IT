"""Configuration — API keys, FRED series mappings, model parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_env_path)


@dataclass
class Config:
    """Application configuration loaded from environment."""

    fred_api_key: str = ""
    openai_api_key: str = ""
    ollama_model: str = ""
    ollama_url: str = "http://localhost:11434"
    watch_interval: int = 60  # seconds
    arb_threshold: float = 0.97  # YES + NO < this = arb opportunity

    # FRED series IDs used across templates
    fred_series: dict[str, str] = field(default_factory=lambda: {
        "fed_funds": "FEDFUNDS",
        "cpi": "CPIAUCSL",
        "cpi_yoy": "CPIAUCSL",
        "unemployment": "UNRATE",
        "gdp": "GDP",
        "treasury_10y": "GS10",
        "spread_10y2y": "T10Y2Y",
        "nonfarm_payrolls": "PAYEMS",
        "initial_claims": "ICSA",
        "oil_wti": "DCOILWTICO",
        "dollar_index": "DTWEXBGS",
        "sp500": "SP500",
        "treasury_2y": "GS2",
        "vix": "VIXCLS",
        "industrial_production": "INDPRO",
        "retail_sales": "RSXFS",
        "avg_hourly_earnings": "CES0500000003",
        "labor_force_participation": "CIVPART",
        "jolts_openings": "JTSJOL",
        "continuing_claims": "CCSA",
    })

    # Category keyword mappings for template selection
    category_keywords: dict[str, list[str]] = field(default_factory=lambda: {
        "fed_rates": [
            "fed", "fomc", "rate cut", "rate hike", "interest rate",
            "federal reserve", "fed funds", "monetary policy", "basis points",
            "rate hold", "dovish", "hawkish",
        ],
        "inflation": [
            "cpi", "inflation", "consumer price", "pce", "deflation",
            "price index", "core inflation",
        ],
        "gdp": [
            "gdp", "gross domestic", "economic growth", "recession",
            "economic contraction", "gdpnow",
        ],
        "labor": [
            "unemployment", "jobs", "nonfarm", "payroll", "labor",
            "jobless", "employment", "hiring",
        ],
        "equities": [
            "s&p", "sp500", "sp 500", "nasdaq", "dow jones", "djia",
            "stock market", "equity", "btc", "bitcoin", "eth", "ethereum",
            "index level",
        ],
        "tech_layoffs": [
            "layoff", "layoffs", "tech layoff", "job cuts", "restructuring",
            "workforce reduction", "headcount", "downsizing",
            "fired", "firing",
        ],
        "geopolitics": [
            "war", "invasion", "sanctions", "nato", "china", "russia", "ukraine",
            "taiwan", "iran", "nuclear", "missile", "ceasefire", "peace",
            "tariff", "tariffs", "trade war", "embargo",
        ],
        "elections": [
            "election", "vote", "poll", "ballot", "candidate", "primary",
            "democrat", "republican", "senate", "congress", "governor",
            "president", "prime minister",
        ],
    })

    def __post_init__(self) -> None:
        self.fred_api_key = os.getenv("FRED_API_KEY", self.fred_api_key)
        self.openai_api_key = os.getenv("OPENAI_API_KEY", self.openai_api_key)
        self.ollama_model = os.getenv("OLLAMA_MODEL", self.ollama_model)
        self.ollama_url = os.getenv("OLLAMA_URL", self.ollama_url)

    @property
    def has_llm(self) -> bool:
        return bool(self.openai_api_key or self.ollama_model)

    @property
    def has_fred(self) -> bool:
        return bool(self.fred_api_key) and self.fred_api_key != "your_fred_api_key_here"

    def detect_category(self, query: str) -> str:
        """Detect which econometric template to use based on query keywords."""
        import re
        query_lower = query.lower()
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        for category, keywords in self.category_keywords.items():
            for kw in keywords:
                # Multi-word keywords: check substring match
                if " " in kw:
                    if kw in query_lower:
                        return category
                else:
                    # Single-word keywords: exact word match (not substring)
                    if kw in query_words:
                        return category
        return "generic"


# Singleton
config = Config()
