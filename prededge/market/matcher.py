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
    relevance_threshold: float = 50.0,
) -> list[MatchedEvent]:
    """Match contracts across platforms by fuzzy title similarity.

    Groups contracts by platform, then matches Kalshi and Polymarket
    contracts with similar titles. Unmatched contracts are returned as
    single-platform events.

    Args:
        contracts: List of contracts from all platforms.
        threshold: Minimum fuzzy score for cross-platform matching.
        query: The user's query. Contracts that don't match it are dropped.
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

    # Sort by relevance to the original query, then by cross-platform match
    if query:
        q_lower = query.lower()
        q_words = set(q_lower.split())

        def _relevance(e: MatchedEvent) -> float:
            t_lower = e.title.lower()
            t_words = set(re.findall(r'[a-z0-9]+', t_lower))
            # Use token_sort_ratio (stricter than token_set_ratio)
            fuzzy = fuzz.token_sort_ratio(q_lower, t_lower)
            # Count distinctive word matches (exact word boundary)
            distinctive = sum(
                1 for w in q_words
                if len(w) >= 3 and w not in _COMMON_WORDS and w in t_words
            )
            # +25 per distinctive word, so a title with 2 distinctive words
            # outranks a title that shares only 1.
            return fuzzy + distinctive * 25

        matched_events.sort(
            key=lambda e: (-_relevance(e), not e.has_both, -e.match_score)
        )
    else:
        matched_events.sort(key=lambda e: (not e.has_both, -e.match_score))

    return matched_events


_COMMON_WORDS = frozenset({
    "will", "the", "before", "after", "above", "below", "more", "than",
    "what", "when", "how", "this", "that", "from", "with", "have", "been",
    "does", "rate", "rates", "price", "increase", "decrease", "cut",
    "change", "market", "next", "year", "month", "day", "week",
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    "for", "and", "not", "are", "was", "but", "all", "can", "had", "her",
    "one", "our", "out", "new", "now", "way", "may", "any", "its",
})


def _filter_relevant(
    contracts: list[MarketContract],
    query: str,
    threshold: float = 50.0,
) -> list[MarketContract]:
    """Keep only the contracts that match the user's query.

    A contract is kept if any of these holds:
      1. fuzzy_score >= threshold and at least 1 distinctive query word
         appears in the title.
      2. At least 2 non-common query words appear in the title.
      3. At least 1 distinctive query word appears in the title. A
         distinctive word has 3 or more characters and is not in
         _COMMON_WORDS.

    Words match whole words only. "fed" matches "fed" but not "fallen" or
    "federal".

    Without this filter, "RBA increase rates in march" returned a Spotify
    price increase market, and "fed rate cut june" returned CS:GO esports
    markets.
    """
    query_lower = query.lower()
    query_words = set(query_lower.split())

    relevant = []
    for c in contracts:
        title_lower = c.title.lower()
        # Split title into individual words for exact word boundary matching
        title_words = set(re.findall(r'[a-z0-9]+', title_lower))

        # Compute distinctive word matches (exact word boundary)
        distinctive_matches = sum(
            1 for w in query_words
            if len(w) >= 3 and w not in _COMMON_WORDS and w in title_words
        )

        # Condition 1: fuzzy similarity, but only with at least 1 distinctive
        # word in the title. A high fuzzy score alone let unrelated markets
        # through.
        fuzzy_score = fuzz.token_set_ratio(query_lower, title_lower)
        if fuzzy_score >= threshold and distinctive_matches >= 1:
            relevant.append(c)
            continue

        # Condition 2: at least 2 non-common query words appear in the title.
        # Common words like "will" appear in almost every market title.
        word_overlap = sum(
            1 for w in query_words
            if len(w) >= 2 and w not in _COMMON_WORDS and w in title_words
        )
        if word_overlap >= 2:
            relevant.append(c)
            continue

        # Condition 3: a distinctive query word appears as a whole word in
        # the title. "fed" matches "fed" but not "fallen".
        if distinctive_matches >= 1:
            relevant.append(c)
            continue

    return relevant


def _similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity between two event titles."""
    # Use token_sort_ratio for order-independent matching
    return fuzz.token_sort_ratio(a.lower(), b.lower())


def _extract_numbers(text: str) -> list[float]:
    """Extract all integers and decimals from text."""
    # Matches 3, 3.5 and -2. In "3%" it matches the 3.
    matches = re.findall(r'-?\d+\.?\d*', text)
    return [float(m) for m in matches]


def _numbers_conflict(title_a: str, title_b: str) -> bool:
    """Return True if a number in title_a has no close match in title_b.

    This rejects pairs like 'above 3%' and 'above 5%', which score high on
    fuzzy similarity but are different events.
    """
    nums_a = _extract_numbers(title_a)
    nums_b = _extract_numbers(title_b)

    if not nums_a or not nums_b:
        # Can't compare when one title has no numbers.
        return False

    # Each number in title_a needs a number in title_b within 20% of it.
    # For numbers below 1, the tolerance is 0.2 in absolute terms.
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
