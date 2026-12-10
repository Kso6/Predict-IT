"""News headline scraping for sentiment analysis."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html import unescape

import httpx
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


@dataclass
class Headline:
    """A scraped news headline."""

    title: str
    source: str
    url: str
    published: str | None = None


async def scrape_headlines(query: str, max_results: int = 20) -> list[Headline]:
    """Fetch recent news headlines for a query.

    Reads the Google News RSS feed, and the Bing News RSS feed if Google
    returns nothing.
    """
    headlines: list[Headline] = []

    # Try Google News RSS
    try:
        rss_headlines = await _scrape_google_news_rss(query, max_results)
        headlines.extend(rss_headlines)
    except Exception as e:
        logger.warning("Google News RSS scrape failed: %s", e)

    # If Google returned nothing, try Bing News
    if not headlines:
        try:
            bing_headlines = await _scrape_bing_news(query, max_results)
            headlines.extend(bing_headlines)
        except Exception as e:
            logger.warning("Bing News scrape failed: %s", e)

    return headlines[:max_results]


async def _scrape_google_news_rss(query: str, max_results: int) -> list[Headline]:
    """Scrape Google News RSS feed."""
    encoded_query = query.replace(" ", "+")
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"

    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "PredEdge/0.1"})
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    items = soup.find_all("item")
    headlines = []

    for item in items[:max_results]:
        title_tag = item.find("title")
        link_tag = item.find("link")
        source_tag = item.find("source")
        pub_tag = item.find("pubdate")

        if title_tag:
            title = _clean_text(title_tag.get_text())
            headlines.append(Headline(
                title=title,
                source=source_tag.get_text() if source_tag else "Unknown",
                url=link_tag.get_text() if link_tag else "",
                published=pub_tag.get_text() if pub_tag else None,
            ))

    return headlines


async def _scrape_bing_news(query: str, max_results: int) -> list[Headline]:
    """Fetch the Bing News RSS feed. Used when Google News returns nothing."""
    encoded_query = query.replace(" ", "+")
    url = f"https://www.bing.com/news/search?q={encoded_query}&format=rss"

    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "PredEdge/0.1"})
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    items = soup.find_all("item")
    headlines = []

    for item in items[:max_results]:
        title_tag = item.find("title")
        link_tag = item.find("link")
        pub_tag = item.find("pubdate")

        if title_tag:
            title = _clean_text(title_tag.get_text())
            headlines.append(Headline(
                title=title,
                source="Bing News",
                url=link_tag.get_text() if link_tag else "",
                published=pub_tag.get_text() if pub_tag else None,
            ))

    return headlines


def _clean_text(text: str) -> str:
    """Clean HTML entities and extra whitespace from text."""
    text = unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
