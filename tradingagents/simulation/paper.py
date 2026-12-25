"""Paper account for hand-picked trades: replays the user's orders on real prices."""

import math
from dataclasses import dataclass

import pandas as pd

from tradingagents.simulation.ledger import _fill_date, _price

REVIEW_MONTHS = 1


@dataclass(frozen=True)
class PaperOrder:
    id: str
    ticker: str
    side: str  # BUY spends `amount` CAD; SELL sells `shares`
    fill_after: str  # the last day whose open had passed when the order was placed
    amount: float | None = None
    shares: float | None = None
    price: float | None = None  # CAD price when filled at a live quote; None = next open
    index_price: float | None = None
    filled_on: str | None = None


@dataclass
class _Position:
    shares: float = 0.0
    cost: float = 0.0
    dividends: float = 0.0
    index_shares: float = 0.0


def _split_factor(frame: pd.DataFrame, after) -> float:
    # Yahoo restates old prices after a split, so shares counted before it must be restated too.
    if "Stock Splits" not in frame:
        return 1.0
    splits = frame.loc[frame.index > pd.Timestamp(after), "Stock Splits"]
    return float(splits[splits > 0].prod())


def buy_shares(amount: float, price: float, cost_bps: float) -> int:
    return math.floor(amount / (price * (1 + cost_bps / 10_000)) + 1e-9)


def replay(orders: list[PaperOrder], prices: dict[str, pd.DataFrame], index_of, starting_cash: float,
           cost_bps: float = 0.0) -> dict:
    """`prices` holds CAD frames for every ordered ticker and its index; `index_of` maps ticker to index."""
    rate = cost_bps / 10_000
    fills: dict[pd.Timestamp, list[PaperOrder]] = {}
    pending = []
    for o in orders:
        day = pd.Timestamp(o.filled_on) if o.filled_on else _fill_date(prices[o.ticker], o.fill_after)
        if day is None:
            pending.append(o)
        else:
            fills.setdefault(day, []).append(o)

    cash = index_cash = float(starting_cash)
    held: dict[str, _Position] = {}
    trades, skipped, curve = [], [], []
    dividends = costs = realized = 0.0
    start = min(fills, default=None)
    calendar = sorted(set(fills) | {d for f in prices.values() for d in f.index if d >= start}) if fills else []

    for day in calendar:
        for ticker, pos in held.items():
            for symbol, shares in ((ticker, pos.shares), (index_of(ticker), pos.index_shares)):
                frame = prices[symbol]
                paid = shares * float(frame.at[day, "Dividends"]) if day in frame.index else 0.0
                if symbol == ticker:
                    cash, dividends, pos.dividends = cash + paid, dividends + paid, pos.dividends + paid
                else:
                    index_cash += paid

        # Orders waiting for the open fill before the day's live ones.
        for o in sorted(fills.get(day, []), key=lambda o: o.filled_on is not None):
            frame, index = prices[o.ticker], prices[index_of(o.ticker)]
            later = _split_factor(frame, day)
            price = o.price / later if o.price else _price(frame, day, "Open")
            index_price = (o.index_price / _split_factor(index, day) if o.index_price
                           else _price(index, day, "Open"))
            pos = held.setdefault(o.ticker, _Position())
            gain = None
            if o.side == "BUY":
                # Whole shares at the price quoted that day, before any later split.
                shares = buy_shares(o.amount, price * later, cost_bps) * later
                if not shares:
                    skipped.append({"id": o.id, "ticker": o.ticker, "side": o.side, "date": day.strftime("%Y-%m-%d"),
                                    "reason": f"${o.amount:,.2f} no longer bought one share at ${price * later:,.2f}"})
                    continue
                spent = shares * price * (1 + rate)
                cash -= spent
                pos.shares += shares
                pos.cost += spent
                index_cash -= spent
                pos.index_shares += spent / (index_price * (1 + rate))
            else:
                shares = min(o.shares * _split_factor(frame, o.filled_on or o.fill_after), pos.shares)
                if shares <= 0:
                    skipped.append({"id": o.id, "ticker": o.ticker, "side": o.side, "date": day.strftime("%Y-%m-%d"),
                                    "reason": "no shares left to sell"})
                    continue
                part = shares / pos.shares
                proceeds = shares * price * (1 - rate)
                gain = proceeds - pos.cost * part
                realized += gain
                cash += proceeds
                index_cash += pos.index_shares * part * index_price * (1 - rate)
                pos.shares -= shares
                pos.cost -= pos.cost * part
                pos.index_shares -= pos.index_shares * part
            fee = shares * price * rate
            costs += fee
            trades.append({"id": o.id, "date": day.strftime("%Y-%m-%d"), "ticker": o.ticker, "side": o.side,
                           "shares": shares, "price": price, "cost": fee, "gain": gain})

        curve.append({
            "date": day.strftime("%Y-%m-%d"),
            "account": round(cash + sum(p.shares * _price(prices[t], day, "Close")
                                        for t, p in held.items() if p.shares), 2),
            "index": round(index_cash + sum(p.index_shares * _price(prices[index_of(t)], day, "Close")
                                            for t, p in held.items() if p.shares), 2),
        })

    positions = []
    for ticker, pos in sorted(held.items()):
        if not pos.shares:
            continue
        price = _price(prices[ticker], calendar[-1], "Close")
        value = pos.shares * price
        positions.append({"ticker": ticker, "shares": pos.shares, "avg_cost": pos.cost / pos.shares, "price": price,
                          "value": value, "pnl": value - pos.cost, "pnl_pct": (value / pos.cost - 1) * 100,
                          "dividends": pos.dividends})
    last = curve[-1] if curve else {"date": None, "account": starting_cash, "index": starting_cash}
    return {
        "cash": cash, "equity": last["account"], "pnl": last["account"] - starting_cash,
        "index_pnl": last["index"] - starting_cash, "dividends": dividends, "costs": costs, "realized": realized,
        "positions": positions, "trades": trades, "skipped": skipped, "pending": [o.id for o in pending],
        "curve": curve, "as_of": last["date"], "review": _review(curve, starting_cash),
    }


def _review(curve: list[dict], starting_cash: float) -> dict | None:
    """Result one month after the first fill; the profit fields stay empty until then."""
    if not curve:
        return None
    due = (pd.Timestamp(curve[0]["date"]) + pd.DateOffset(months=REVIEW_MONTHS)).strftime("%Y-%m-%d")
    out = {"started": curve[0]["date"], "due": due, "pnl": None, "index_pnl": None}
    if curve[-1]["date"] >= due:
        at = [p for p in curve if p["date"] <= due][-1]
        out |= {"pnl": at["account"] - starting_cash, "index_pnl": at["index"] - starting_cash}
    return out
