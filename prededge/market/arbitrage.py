"""Cross-platform arbitrage detection."""

from __future__ import annotations

from dataclasses import dataclass

from prededge.market.matcher import MatchedEvent


@dataclass
class ArbOpportunity:
    """Describes a cross-platform arbitrage opportunity."""

    event_title: str
    buy_yes_platform: str
    buy_yes_price: float
    buy_no_platform: str
    buy_no_price: float
    total_cost: float
    guaranteed_profit: float
    profit_pct: float

    @property
    def description(self) -> str:
        return (
            f"Buy YES on {self.buy_yes_platform} (${self.buy_yes_price:.2f}) + "
            f"Buy NO on {self.buy_no_platform} (${self.buy_no_price:.2f}) "
            f"= ${self.total_cost:.2f} → ${self.guaranteed_profit:.2f} profit "
            f"({self.profit_pct:.1f}%)"
        )


def detect_arbitrage(event: MatchedEvent, threshold: float = 0.97) -> ArbOpportunity | None:
    """Check if a cross-platform arbitrage exists for a matched event.

    Arb exists when: YES on one platform + NO on the other < $1.00
    (or more precisely, below the threshold which accounts for fees).
    """
    if not event.has_both:
        return None

    k = event.kalshi
    p = event.polymarket
    assert k is not None and p is not None

    best_arb: ArbOpportunity | None = None
    best_profit = 0.0

    # Strategy 1: Buy YES Kalshi + Buy NO Poly
    cost_1 = k.yes_price + p.no_price
    if cost_1 < 1.0:
        profit_1 = 1.0 - cost_1
        if profit_1 > best_profit:
            best_profit = profit_1
            best_arb = ArbOpportunity(
                event_title=event.title,
                buy_yes_platform="Kalshi",
                buy_yes_price=k.yes_price,
                buy_no_platform="Polymarket",
                buy_no_price=p.no_price,
                total_cost=cost_1,
                guaranteed_profit=profit_1,
                profit_pct=(profit_1 / cost_1) * 100 if cost_1 > 0 else 0,
            )

    # Strategy 2: Buy YES Poly + Buy NO Kalshi
    cost_2 = p.yes_price + k.no_price
    if cost_2 < 1.0:
        profit_2 = 1.0 - cost_2
        if profit_2 > best_profit:
            best_arb = ArbOpportunity(
                event_title=event.title,
                buy_yes_platform="Polymarket",
                buy_yes_price=p.yes_price,
                buy_no_platform="Kalshi",
                buy_no_price=k.no_price,
                total_cost=cost_2,
                guaranteed_profit=profit_2,
                profit_pct=(profit_2 / cost_2) * 100 if cost_2 > 0 else 0,
            )

    # Only return if profit exceeds the threshold gap
    if best_arb and best_arb.total_cost < threshold:
        return best_arb
    return None


def scan_all_for_arbs(
    events: list[MatchedEvent],
    threshold: float = 0.97,
) -> list[ArbOpportunity]:
    """Scan a list of matched events for arbitrage opportunities."""
    arbs = []
    for event in events:
        arb = detect_arbitrage(event, threshold=threshold)
        if arb is not None:
            arbs.append(arb)
    arbs.sort(key=lambda a: a.guaranteed_profit, reverse=True)
    return arbs
