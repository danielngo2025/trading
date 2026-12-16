"""Pure order planning: same sizing as the simulation, plus risk caps."""

import math
from dataclasses import dataclass

from tradingagents.simulation.ledger import Rating


@dataclass(frozen=True)
class Order:
    ticker: str
    side: str  # BUY or SELL
    quantity: int
    limit_price: float
    rating: str

    @property
    def value(self) -> float:
        return self.quantity * self.limit_price


def latest_ratings(ratings: list[Rating]) -> dict[str, Rating]:
    return {r.ticker: r for r in sorted(ratings, key=lambda r: r.date)}


def plan_orders(
    ratings: dict[str, Rating],
    positions: dict[str, int],
    prices: dict[str, float],
    net_liquidation: float,
    rating_weights: dict[str, float],
    limits: dict,
    universe_size: int | None = None,
) -> tuple[list[Order], list[str]]:
    """Orders that move each rated ticker to its target, and notes on anything held back."""
    slots = universe_size or len(ratings)
    cap = net_liquidation * limits["max_position_pct"]
    slip = limits["limit_slippage_bps"] / 10_000
    orders, notes = [], []
    for ticker, r in sorted(ratings.items()):
        price = prices.get(ticker)
        if not price or r.rating not in rating_weights:
            notes.append(f"{ticker}: no price or unknown rating {r.rating}, skipped")
            continue
        target_value = min(net_liquidation / slots * rating_weights[r.rating], cap)
        delta = math.floor(target_value / price) - positions.get(ticker, 0)
        if delta == 0:
            continue
        side = "BUY" if delta > 0 else "SELL"
        qty = abs(delta)
        limit = round(price * (1 + slip if side == "BUY" else 1 - slip), 2)
        if qty * limit > limits["max_order_value"]:
            qty = math.floor(limits["max_order_value"] / limit)
            notes.append(f"{ticker}: order trimmed to {qty} shares by max_order_value")
        if qty:
            orders.append(Order(ticker, side, qty, limit, r.rating))
    # Sells first so their cash funds the buys.
    return sorted(orders, key=lambda o: o.side != "SELL"), notes


def halt_reason(start_of_day_value: float, net_liquidation: float, limits: dict, kill_switch: bool) -> str | None:
    if kill_switch:
        return "kill switch is on"
    if start_of_day_value > 0:
        loss = 1 - net_liquidation / start_of_day_value
        if loss >= limits["daily_loss_limit_pct"]:
            return f"account is down {loss:.1%} today (limit {limits['daily_loss_limit_pct']:.1%})"
    return None
