"""The user's paper accounts, one per market: stores hand-placed orders and values them on Yahoo prices."""

import threading
import time
import uuid
from dataclasses import fields
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from tradingagents.agents.utils.forecast import benchmark_for, forecast_score
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.simulation.fx import USD_CAD, currency_for, to_cad
from tradingagents.simulation.paper import PaperOrder, buy_shares, replay
from tradingagents.simulation.runner import MARKET_OPEN, MARKET_TZ, fetch_prices
from web.api import store
from web.api.watch import market_open

STATE = store.ROOT / "paper.json"  # Canada; the US account sits next to it
MARKETS = {"CAD": "CA", "USD": "US"}
MARKET_NAME = {"CA": "Canadian", "US": "US"}
ARCHIVE = store.ROOT / "paper_archive"
PRICE_TTL = 5 * 60
LIVE_MAX_AGE_MIN = 30  # Yahoo's TSX quotes run about 15 minutes late; older means the market is shut

_lock = threading.RLock()
_price_cache: dict[tuple, tuple[float, dict]] = {}


def _path(market: str) -> Path:
    return STATE if market == "CA" else STATE.with_name("paper_us.json")


def _load(market: str) -> dict:
    return store._read(_path(market)) or {
        "starting_cash": float(DEFAULT_CONFIG["simulation"]["starting_cash"]), "created_at": time.time(), "orders": []}


def _prices(tickers: set[str], start: str, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """CAD frames for the tickers and their indexes, from a week before `start`."""
    symbols = sorted(tickers | {benchmark_for(t) for t in tickers})
    key = (*symbols, start)
    hit = _price_cache.get(key)
    if hit and not refresh and time.time() - hit[0] < PRICE_TTL:
        return hit[1]
    since = (pd.Timestamp(start) - timedelta(days=7)).strftime("%Y-%m-%d")
    frames = fetch_prices(symbols, since)
    missing = [s for s in symbols if s not in frames or frames[s]["Close"].dropna().empty]
    if missing:
        raise RuntimeError(f"no prices for {', '.join(missing)}")
    rate = fetch_prices([USD_CAD], since).get(USD_CAD) if any(currency_for(s) == "USD" for s in symbols) else None
    out = to_cad(frames, rate)
    for old in [k for k, (at, _) in _price_cache.items() if time.time() - at >= PRICE_TTL]:
        del _price_cache[old]
    _price_cache[key] = (time.time(), out)
    return out


def _last_minute(symbol: str) -> tuple[float, datetime] | None:
    bars = yf.Ticker(symbol).history(period="1d", interval="1m")["Close"].dropna()
    return (float(bars.iloc[-1]), bars.index[-1].to_pydatetime()) if len(bars) else None


def _live_price(symbol: str, now: datetime) -> float | None:
    """CAD price now, or None when the market is shut (holidays included) or the quote is old."""
    if not market_open(now):
        return None
    try:
        quote = _last_minute(symbol)
        if not quote or now - quote[1] > timedelta(minutes=LIVE_MAX_AGE_MIN):
            return None
        if currency_for(symbol) == "CAD":
            return quote[0]
        rate = _last_minute(USD_CAD)
        return quote[0] * rate[0] if rate else None
    except Exception:
        return None  # the order waits for the next open instead


def _fill_after(now: datetime) -> str:
    day = now.date() if now.time() >= MARKET_OPEN else now.date() - timedelta(days=1)
    return day.isoformat()


def _order(raw: dict) -> PaperOrder:
    return PaperOrder(**{f.name: raw.get(f.name) for f in fields(PaperOrder)})


def _report(state: dict, market: str, refresh: bool = False) -> dict:
    orders, cost_bps = state["orders"], DEFAULT_CONFIG["simulation"]["cost_bps"]
    prices = _prices({o["ticker"] for o in orders}, min(o["fill_after"] for o in orders), refresh) if orders else {}
    report = replay([_order(o) for o in orders], prices, benchmark_for, state["starting_cash"], cost_bps)

    by_id = {o["id"]: o for o in orders}
    extra = ("company", "rating", "score", "rating_date")
    report["pending"] = [by_id[i] for i in report["pending"]]
    report["trades"] = [{**t, **{k: by_id[t["id"]].get(k) for k in extra}} for t in report["trades"]]
    reserved = sum(o["amount"] for o in report["pending"] if o["side"] == "BUY")
    for p in report["positions"]:
        selling = sum(o["shares"] for o in report["pending"] if o["side"] == "SELL" and o["ticker"] == p["ticker"])
        p["available"] = max(p["shares"] - selling, 0)
        bought = [t for t in report["trades"] if t["ticker"] == p["ticker"] and t["side"] == "BUY"][-1]
        p |= {"company": bought["company"], "bought_rating": bought["rating"], "bought_on": bought["date"]}
    return {**report, "market": market, "starting_cash": state["starting_cash"], "cost_bps": cost_bps, "reserved": reserved,
            "available_cash": report["cash"] - reserved}


def get_account(market: str = "CA", refresh: bool = False) -> dict:
    with _lock:
        return _report(_load(market), market, refresh)


def _new_order(raw: dict, now: datetime) -> dict:
    ticker = raw["ticker"]
    order = {"id": uuid.uuid4().hex[:12], "ticker": ticker, "side": raw["side"], "placed_at": now.timestamp(),
             "fill_after": _fill_after(now), "amount": raw.get("amount"), "shares": raw.get("shares")}
    dates = store.analysis_dates(ticker)
    analysis = store.get_analysis(ticker, dates[0]) if dates else None
    if analysis:
        order |= {"company": analysis.get("company"), "rating": analysis["rating"],
                  "score": forecast_score(analysis.get("forecast")), "rating_date": analysis["trade_date"]}
    elif raw["side"] == "BUY":
        raise ValueError(f"{ticker} has no rating yet")
    price, index_price = _live_price(ticker, now), _live_price(benchmark_for(ticker), now)
    if price and index_price:
        order |= {"price": price, "index_price": index_price, "filled_on": now.date().isoformat()}
    return order


def place_orders(raws: list[dict], market: str = "CA", now: datetime | None = None) -> dict:
    """Places all the orders or, when any is invalid, none of them (ValueError)."""
    now = now or datetime.now(MARKET_TZ)
    with _lock:
        state = _load(market)
        before = _report(state, market)
        cash = before["available_cash"]
        shares = {p["ticker"]: p["available"] for p in before["positions"]}
        added = []
        for raw in raws:
            if raw["side"] == "BUY":
                if MARKETS[currency_for(raw["ticker"])] != market:
                    raise ValueError(f"{raw['ticker']} can't be bought in the {MARKET_NAME[market]} account")
                if not raw.get("amount"):
                    raise ValueError(f"Enter an amount for {raw['ticker']}")
                cash -= raw["amount"]
                if cash < -0.005:
                    raise ValueError(f"Not enough cash: ${before['available_cash']:,.2f} is available")
            else:
                if not raw.get("shares"):
                    raise ValueError(f"Enter how many {raw['ticker']} shares to sell")
                left = shares.get(raw["ticker"], 0) - raw["shares"]
                if left < -1e-9:
                    raise ValueError(f"You can sell at most {shares.get(raw['ticker'], 0):g} {raw['ticker']} shares")
                shares[raw["ticker"]] = left
            added.append(_new_order(raw, now))

        state["orders"] += added
        start = min(o["fill_after"] for o in state["orders"])
        prices = _prices({o["ticker"] for o in state["orders"]}, start)
        for o in added:
            price = o.get("price") or float(prices[o["ticker"]]["Close"].dropna().iloc[-1])
            if o["side"] == "BUY" and not buy_shares(o["amount"], price, before["cost_bps"]):
                raise ValueError(f"${o['amount']:,.2f} is less than one {o['ticker']} share (${price:,.2f} CAD)")
        report = _report(state, market)
        store._write(_path(market), state)
        return report


def cancel_order(order_id: str, market: str = "CA") -> dict:
    """LookupError when unknown, ValueError when it has already traded."""
    with _lock:
        state = _load(market)
        if all(o["id"] != order_id for o in state["orders"]):
            raise LookupError("Order not found")
        # Fresh prices, so an order that just filled can't be taken back.
        if all(o["id"] != order_id for o in _report(state, market, refresh=True)["pending"]):
            raise ValueError("That order has already traded")
        state["orders"] = [o for o in state["orders"] if o["id"] != order_id]
        store._write(_path(market), state)
        return _report(state, market)


def reset(starting_cash: float, market: str = "CA") -> dict:
    with _lock:
        old = _load(market)
        if old["orders"]:
            store._write(ARCHIVE / f"{market.lower()}-{int(time.time() * 1000)}.json", old)
        state = {"starting_cash": starting_cash, "created_at": time.time(), "orders": []}
        store._write(_path(market), state)
        return _report(state, market)
