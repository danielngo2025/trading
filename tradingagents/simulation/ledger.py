"""Long-only paper ledger that turns ratings into trades, fills and a daily equity curve."""

import math
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class Rating:
    ticker: str
    date: str  # YYYY-MM-DD the analysis was for
    rating: str
    known_on: str = ""  # last day whose open had passed when the rating was saved; empty = `date`

    @property
    def fill_after(self) -> str:
        return self.known_on or self.date


@dataclass
class SimResult:
    equity: pd.Series  # daily close equity, indexed by date
    returns: pd.Series  # daily returns, first one measured from starting cash
    invested: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # share of equity in stocks each day
    slots: int = 0
    trades: list[dict] = field(default_factory=list)
    positions: dict[str, int] = field(default_factory=dict)
    cash: float = 0.0
    dividends: float = 0.0
    costs: float = 0.0
    pending: list[Rating] = field(default_factory=list)  # no trading day after the rating yet
    skipped: list[dict] = field(default_factory=list)  # rating plus why it did not trade


def _fill_date(prices: pd.DataFrame, after: str):
    # Fill at the next session's open so the rating never trades on a price it may have seen.
    later = prices.index[prices.index > pd.Timestamp(after)]
    return later[0] if len(later) else None


def _price(prices: pd.DataFrame, day, column: str) -> float | None:
    if day in prices.index:
        value = prices.at[day, column]
        if not pd.isna(value):
            return float(value)
    before = prices.loc[: day, "Close"].dropna()
    return float(before.iloc[-1]) if len(before) else None


def simulate(
    ratings: list[Rating],
    prices: dict[str, pd.DataFrame],
    starting_cash: float,
    rating_weights: dict[str, float],
    cost_bps: float = 0.0,
    universe_size: int | None = None,
) -> SimResult:
    """Replay ratings against daily Open/Close/Dividends frames (one per ticker, date-indexed)."""
    orders: dict[pd.Timestamp, dict[str, Rating]] = {}
    pending, skipped = [], []
    for r in sorted(ratings, key=lambda r: (r.fill_after, r.date)):
        frame = prices.get(r.ticker)
        if frame is None or frame.empty or r.rating not in rating_weights:
            reason = "no prices" if frame is None or frame.empty else "unknown rating"
            skipped.append({**r.__dict__, "reason": reason})
            continue
        day = _fill_date(frame, r.fill_after)
        if day is None:
            pending.append(r)
            continue
        orders.setdefault(day, {})[r.ticker] = r  # a later rating filling the same day wins

    if not orders:
        empty = pd.Series(dtype=float)
        return SimResult(empty, empty, cash=starting_cash, pending=pending, skipped=skipped)

    start = min(orders)
    calendar = sorted({d for f in prices.values() for d in f.index if d >= start})
    cash, shares = float(starting_cash), {}
    current: dict[str, Rating] = {}
    slots = universe_size or 0
    trades, equity, invested = [], {}, {}
    dividends = costs = 0.0
    rate = cost_bps / 10_000

    for day in calendar:
        for ticker, held in shares.items():
            frame = prices[ticker]
            if held and day in frame.index and frame.at[day, "Dividends"] > 0:
                paid = held * float(frame.at[day, "Dividends"])
                cash += paid
                dividends += paid

        todays = orders.get(day, {})
        invested[day] = 1 - cash / equity[max(equity)] if equity else 0.0
        if todays:
            known = len(current)
            current.update(todays)
            due = todays
            if not universe_size and len(current) > known:
                # New stocks shrink every slot, so resize the rest too instead of starving the newcomers.
                slots = len(current)
                due = {t: r for t, r in current.items() if t in todays or day in prices[t].index}
            opens = {t: _price(prices[t], day, "Open") for t in set(shares) | set(due)}
            value = cash + sum(n * (opens[t] or 0.0) for t, n in shares.items())
            slot = value / slots
            plan = []
            for ticker, r in due.items():
                price = opens[ticker]
                if not price:
                    skipped.append({**r.__dict__, "reason": "no price on fill day"})
                    continue
                target = math.floor(slot * rating_weights[r.rating] / price)
                plan.append((target - shares.get(ticker, 0), ticker, price, r))
            for delta, ticker, price, r in sorted(plan, key=lambda p: p[0]):  # sells free cash first
                if delta > 0:
                    delta = min(delta, math.floor(cash / (price * (1 + rate))))
                if delta == 0:
                    if ticker in todays and rating_weights[r.rating] > 0 and not shares.get(ticker):
                        skipped.append({**r.__dict__, "reason": f"slot too small for one share at {price:,.2f}"})
                    continue
                cost = abs(delta) * price * rate
                cash -= delta * price + cost
                costs += cost
                shares[ticker] = shares.get(ticker, 0) + delta
                trades.append({
                    "date": day.strftime("%Y-%m-%d"), "ticker": ticker, "rating": r.rating,
                    "rating_date": r.date, "side": "BUY" if delta > 0 else "SELL",
                    "shares": abs(delta), "price": round(price, 4), "cost": round(cost, 2),
                })
            held_value = sum(n * (opens[t] or 0.0) for t, n in shares.items())
            invested[day] = held_value / (held_value + cash)

        equity[day] = cash + sum(n * (_price(prices[t], day, "Close") or 0.0) for t, n in shares.items())

    curve = pd.Series(equity).sort_index()
    returns = pd.concat([pd.Series([starting_cash]), curve.reset_index(drop=True)]).pct_change().dropna()
    returns.index = curve.index
    return SimResult(
        equity=curve, returns=returns, invested=pd.Series(invested), slots=slots, trades=trades,
        positions={t: n for t, n in shares.items() if n}, cash=cash,
        dividends=dividends, costs=costs, pending=pending, skipped=skipped,
    )
