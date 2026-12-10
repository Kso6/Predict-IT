"""Cross-platform arbitrage detection, net of fees.

Fee model:
- Kalshi charges 7% of profit, not of cost. A YES contract bought at Y
  pays $1.00 if it wins, so profit is 1.0 - Y, the fee is
  0.07 * (1.0 - Y) and the net payout is 1.0 - 0.07 * (1.0 - Y). NO works
  the same way. A losing contract costs nothing beyond its price.
- Polymarket charges a 1.5% taker fee on the price paid. Buying at P
  costs P * 1.015.
"""

from __future__ import annotations

from dataclasses import dataclass

from prededge.market.matcher import MatchedEvent

# Fee constants
KALSHI_PROFIT_FEE = 0.07  # 7% on profit
POLY_TAKER_FEE = 0.015  # 1.5% on notional


@dataclass
class ArbOpportunity:
    """Describes a cross-platform arbitrage opportunity."""

    event_title: str
    buy_yes_platform: str
    buy_yes_price: float
    buy_no_platform: str
    buy_no_price: float
    total_cost: float
    kalshi_fee: float
    poly_fee: float
    net_payout: float
    guaranteed_profit: float
    profit_pct: float

    @property
    def description(self) -> str:
        return (
            f"Buy YES on {self.buy_yes_platform} at ${self.buy_yes_price:.4f} and "
            f"NO on {self.buy_no_platform} at ${self.buy_no_price:.4f}. "
            f"Fees: Kalshi ${self.kalshi_fee:.4f}, Polymarket ${self.poly_fee:.4f}. "
            f"Cost ${self.total_cost:.4f}, net payout ${self.net_payout:.4f}, "
            f"profit ${self.guaranteed_profit:.4f} ({self.profit_pct:.2f}%)"
        )


def _kalshi_net_payout(buy_price: float) -> float:
    """Net payout if a Kalshi position wins, after 7% profit fee."""
    profit = 1.0 - buy_price
    fee = KALSHI_PROFIT_FEE * profit
    return 1.0 - fee


def _kalshi_fee(buy_price: float) -> float:
    """Kalshi fee amount on a winning position."""
    return KALSHI_PROFIT_FEE * (1.0 - buy_price)


def _poly_cost(buy_price: float) -> float:
    """Total cost to buy on Polymarket including taker fee."""
    return buy_price * (1.0 + POLY_TAKER_FEE)


def _poly_fee(buy_price: float) -> float:
    """Polymarket taker fee amount."""
    return buy_price * POLY_TAKER_FEE


def detect_arbitrage(event: MatchedEvent) -> ArbOpportunity | None:
    """Return the better of the two cross-platform trades, or None.

    Prices YES on Kalshi with NO on Polymarket, and YES on Polymarket with
    NO on Kalshi, after Kalshi's 7% profit fee and Polymarket's 1.5% taker
    fee. Returns None unless guaranteed_profit is above 0 after fees.
    """
    if not event.has_both:
        return None

    k = event.kalshi
    p = event.polymarket
    assert k is not None and p is not None

    best_arb: ArbOpportunity | None = None
    best_profit = 0.0

    # Strategy 1: buy YES on Kalshi and NO on Polymarket.
    # Exactly one leg wins. If YES wins, Kalshi pays 1.0 minus its profit
    # fee. If NO wins, Polymarket pays $1.00, because its fee was charged at
    # entry. The guaranteed payout is the smaller of the two.
    kalshi_yes_cost = k.yes_price  # Kalshi charges no entry fee
    poly_no_cost = _poly_cost(p.no_price)
    total_cost_1 = kalshi_yes_cost + poly_no_cost
    kalshi_win_payout_1 = _kalshi_net_payout(k.yes_price)  # if YES wins
    poly_win_payout_1 = 1.0  # if NO wins. Polymarket's fee was paid at entry.
    net_payout_1 = min(kalshi_win_payout_1, poly_win_payout_1)
    profit_1 = net_payout_1 - total_cost_1
    k_fee_1 = _kalshi_fee(k.yes_price)
    p_fee_1 = _poly_fee(p.no_price)

    if profit_1 > best_profit:
        best_profit = profit_1
        best_arb = ArbOpportunity(
            event_title=event.title,
            buy_yes_platform="Kalshi",
            buy_yes_price=k.yes_price,
            buy_no_platform="Polymarket",
            buy_no_price=p.no_price,
            total_cost=total_cost_1,
            kalshi_fee=k_fee_1,
            poly_fee=p_fee_1,
            net_payout=net_payout_1,
            guaranteed_profit=profit_1,
            profit_pct=(profit_1 / total_cost_1) * 100 if total_cost_1 > 0 else 0,
        )

    # Strategy 2: buy YES on Polymarket and NO on Kalshi.
    poly_yes_cost = _poly_cost(p.yes_price)
    kalshi_no_cost = k.no_price
    total_cost_2 = poly_yes_cost + kalshi_no_cost
    poly_win_payout_2 = 1.0  # if YES wins
    kalshi_win_payout_2 = _kalshi_net_payout(k.no_price)  # if NO wins
    net_payout_2 = min(poly_win_payout_2, kalshi_win_payout_2)
    profit_2 = net_payout_2 - total_cost_2
    k_fee_2 = _kalshi_fee(k.no_price)
    p_fee_2 = _poly_fee(p.yes_price)

    if profit_2 > best_profit:
        best_profit = profit_2
        best_arb = ArbOpportunity(
            event_title=event.title,
            buy_yes_platform="Polymarket",
            buy_yes_price=p.yes_price,
            buy_no_platform="Kalshi",
            buy_no_price=k.no_price,
            total_cost=total_cost_2,
            kalshi_fee=k_fee_2,
            poly_fee=p_fee_2,
            net_payout=net_payout_2,
            guaranteed_profit=profit_2,
            profit_pct=(profit_2 / total_cost_2) * 100 if total_cost_2 > 0 else 0,
        )

    # Only return if guaranteed profit is positive after all fees
    if best_arb and best_arb.guaranteed_profit > 0:
        return best_arb
    return None


def scan_all_for_arbs(
    events: list[MatchedEvent],
) -> list[ArbOpportunity]:
    """Scan a list of matched events for arbitrage opportunities."""
    arbs = []
    for event in events:
        arb = detect_arbitrage(event)
        if arb is not None:
            arbs.append(arb)
    arbs.sort(key=lambda a: a.guaranteed_profit, reverse=True)
    return arbs
