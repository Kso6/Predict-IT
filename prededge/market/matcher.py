"""Fuzzy-match same events across Kalshi and Polymarket."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from prededge.market.fetcher import MarketContract


@dataclass
class MatchedEvent:
    """A prediction market event matched across platforms."""

    kalshi: MarketContract | None
    polymarket: MarketContract | None
    match_score: float  # 0-100 similarity score
    title: str  # best available title

    @property
    def has_both(self) -> bool:
        return self.kalshi is not None and self.polymarket is not None

    @property
    def confidence_tier(self) -> str:
        """Return confidence tier based on match score."""
        if self.match_score >= 85:
            return "high"
        if self.match_score >= 70:
            return "medium"
        return "low"

    @property
    def platforms_str(self) -> str:
        parts = []
        if self.kalshi:
            parts.append("Kalshi")
        if self.polymarket:
            parts.append("Polymarket")
        return " + ".join(parts)


def match_markets(
    contracts: list[MarketContract],
    threshold: float = 70.0,
    query: str = "",
    relevance_threshold: float = 30.0,
) -> list[MatchedEvent]:
    """Match contracts across platforms by fuzzy title similarity.

    Groups contracts by platform, then matches Kalshi and Polymarket
    contracts with similar titles. Unmatched contracts are returned as
    single-platform events.

    Args:
        contracts: List of contracts from all platforms.
        threshold: Minimum fuzzy score for cross-platform matching.
        query: Original user query — used to filter irrelevant results.
        relevance_threshold: Minimum relevance score vs. query to keep.
    """
    # Filter out contracts that are irrelevant to the user's query
    if query:
        contracts = _filter_relevant(contracts, query, relevance_threshold)

    kalshi = [c for c in contracts if c.platform == "kalshi"]
    poly = [c for c in contracts if c.platform == "polymarket"]

    if not kalshi and not poly:
        return []

    # If only one platform has results, return each as a standalone event
    if not kalshi:
        return [
            MatchedEvent(kalshi=None, polymarket=p, match_score=0, title=p.title)
            for p in poly
        ]
    if not poly:
        return [
            MatchedEvent(kalshi=k, polymarket=None, match_score=0, title=k.title)
            for k in kalshi
        ]

    matched_events: list[MatchedEvent] = []
    used_poly: set[int] = set()

    for k in kalshi:
        best_score = 0.0
        best_idx = -1

        for i, p in enumerate(poly):
            if i in used_poly:
                continue
            score = _similarity(k.title, p.title)
            if score > best_score and not _numbers_conflict(k.title, p.title):
                best_score = score
                best_idx = i

        if best_score >= threshold and best_idx >= 0:
            used_poly.add(best_idx)
            matched_events.append(MatchedEvent(
                kalshi=k,
                polymarket=poly[best_idx],
                match_score=best_score,
                title=k.title,
            ))
        else:
            matched_events.append(MatchedEvent(
                kalshi=k, polymarket=None, match_score=0, title=k.title,
            ))

    # Add unmatched Polymarket contracts
    for i, p in enumerate(poly):
        if i not in used_poly:
            matched_events.append(MatchedEvent(
                kalshi=None, polymarket=p, match_score=0, title=p.title,
            ))

    # Sort: matched (both platforms) first, then by match score
    matched_events.sort(key=lambda e: (not e.has_both, -e.match_score))
    return matched_events


def _filter_relevant(
    contracts: list[MarketContract],
    query: str,
    threshold: float = 30.0,
) -> list[MarketContract]:
    """Filter contracts to only those relevant to the user's query.

    Uses fuzzy matching between the query and each contract title.
    This prevents returning completely unrelated markets (e.g., Kim Kardashian
    when the user searched for "RBA cut rates").
    """
    query_lower = query.lower()
    query_words = set(query_lower.split())

    relevant = []
    for c in contracts:
        title_lower = c.title.lower()

        # Check fuzzy similarity
        fuzzy_score = fuzz.token_set_ratio(query_lower, title_lower)

        # Also check if any meaningful query word appears in the title
        word_overlap = any(
            w in title_lower for w in query_words if len(w) >= 3
        )

        if fuzzy_score >= threshold or word_overlap:
            relevant.append(c)

    return relevant


def _similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity between two event titles."""
    # Use token_sort_ratio for order-independent matching
    return fuzz.token_sort_ratio(a.lower(), b.lower())


def _extract_numbers(text: str) -> list[float]:
    """Extract all numbers (int or float, possibly with % sign) from text."""
    # Match patterns like 3, 3.5, 3%, 3.5%, -2, etc.
    matches = re.findall(r'-?\d+\.?\d*', text)
    return [float(m) for m in matches]


def _numbers_conflict(title_a: str, title_b: str) -> bool:
    """Return True if both titles contain numbers that differ significantly.

    This catches false matches like 'above 3%' vs 'above 5%' where the
    fuzzy text similarity is high but the actual event is different.
    """
    nums_a = _extract_numbers(title_a)
    nums_b = _extract_numbers(title_b)

    if not nums_a or not nums_b:
        # At least one title has no numbers — no conflict detectable
        return False

    # Check if the sorted number lists are significantly different.
    # Compare pairwise: if any pair differs by more than 20% relative
    # (or by more than 1.0 absolute for small numbers), it's a conflict.
    for na in nums_a:
        found_close = False
        for nb in nums_b:
            if na == nb == 0:
                found_close = True
                break
            abs_diff = abs(na - nb)
            max_val = max(abs(na), abs(nb), 1.0)
            if abs_diff / max_val <= 0.2:
                found_close = True
                break
        if not found_close:
            return True

    return False
