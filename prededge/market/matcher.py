"""Fuzzy-match same events across Kalshi and Polymarket."""

from __future__ import annotations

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
    def platforms_str(self) -> str:
        parts = []
        if self.kalshi:
            parts.append("Kalshi")
        if self.polymarket:
            parts.append("Polymarket")
        return " + ".join(parts)


def match_markets(contracts: list[MarketContract], threshold: float = 50.0) -> list[MatchedEvent]:
    """Match contracts across platforms by fuzzy title similarity.

    Groups contracts by platform, then matches Kalshi and Polymarket
    contracts with similar titles. Unmatched contracts are returned as
    single-platform events.
    """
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
            if score > best_score:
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


def _similarity(a: str, b: str) -> float:
    """Compute fuzzy similarity between two event titles."""
    # Use token_sort_ratio for order-independent matching
    return fuzz.token_sort_ratio(a.lower(), b.lower())
