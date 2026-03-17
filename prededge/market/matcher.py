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
            # Boost score for each distinctive word match; markets with
            # 2+ distinctive hits rank much higher than single-token flukes.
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
    """Filter contracts to only those relevant to the user's query.

    A contract is kept when ANY of these conditions is met:
      1. fuzzy_score >= 50 AND at least 1 distinctive word matches as an
         exact word in the title (prevents fuzzy-only false positives)
      2. word_overlap >= 2 (at least 2 query words appear as exact words
         in the title)
      3. A distinctive word match — a query word that is 3+ chars AND is
         NOT a common English word appears as an exact word in the title.

    Word matching uses exact word boundaries — "fed" matches "fed" but NOT
    "fallen" or "federal" (use the full word for those).

    This prevents returning completely unrelated markets (e.g., Spotify price
    increase when the user searched for "RBA increase rates in march", or
    CS:GO esports markets when searching for "fed rate cut june").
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

        # Condition 1: fuzzy similarity — but ONLY if at least 1 distinctive
        # word actually appears as a whole word in the title.  This prevents
        # high fuzzy scores from letting through completely unrelated markets.
        fuzzy_score = fuzz.token_set_ratio(query_lower, title_lower)
        if fuzzy_score >= threshold and distinctive_matches >= 1:
            relevant.append(c)
            continue

        # Condition 2: at least 2 NON-COMMON query words appear as exact words
        # Excludes "will", "in", "be" etc. which appear in almost every market title
        word_overlap = sum(
            1 for w in query_words
            if len(w) >= 2 and w not in _COMMON_WORDS and w in title_words
        )
        if word_overlap >= 2:
            relevant.append(c)
            continue

        # Condition 3: a distinctive (non-common, 3+ char) query word in the
        # title — must be an exact word, not a substring.
        # "fed" matches "fed" but NOT "fallen" or "FalleN".
        if distinctive_matches >= 1:
            relevant.append(c)
            continue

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
