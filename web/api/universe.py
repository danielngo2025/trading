"""S&P/TSX 60 constituents plus tickers the user added, enriched with market cap and last price."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yfinance as yf

from cli.stock_lists import fetch_stock_list
from web.api import store
from web.api.store import ROOT

CACHE = ROOT / "universe_tsx60.json"
CUSTOM = ROOT / "custom_tickers.json"
CACHE_TTL = 12 * 3600

# Suffixes to try, in order. US symbols have none on Yahoo.
MARKET_SUFFIXES = {"CA": (".TO", ".V"), "US": ("",)}
_SYMBOL = re.compile(r"[A-Z0-9]{1,6}(-[A-Z]{1,3}){0,2}")
# Yahoo's sector names, mapped to the ones the TSX 60 list uses so the sector filter has no near-duplicates.
_SECTORS = {
    "Technology": "Information Technology",
    "Consumer Defensive": "Consumer Staples",
}
_custom_lock = threading.Lock()


def _quote(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).fast_info
        last, prev = info.last_price, info.previous_close
        change = (last / prev - 1) * 100 if last and prev else None
        return {"market_cap": info.market_cap, "price": last, "change_pct": change, "currency": info.currency}
    except Exception:
        return {"market_cap": None, "price": None, "change_pct": None, "currency": None}


def _tsx60(refresh: bool) -> dict:
    if not refresh and CACHE.exists() and time.time() - CACHE.stat().st_mtime < CACHE_TTL:
        return json.loads(CACHE.read_text(encoding="utf-8"))

    stocks = fetch_stock_list("S&P/TSX 60")
    with ThreadPoolExecutor(max_workers=8) as pool:
        quotes = list(pool.map(lambda s: _quote(s["ticker"]), stocks))
    rows = [{**s, **q} for s, q in zip(stocks, quotes)]
    rows.sort(key=lambda r: r["market_cap"] or 0, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    data = {"name": "S&P/TSX 60", "fetched_at": time.time(), "stocks": rows}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _candidates(symbol: str, market: str) -> list[str]:
    symbol, suffixes = symbol.strip().upper(), MARKET_SUFFIXES[market]
    for suffix in MARKET_SUFFIXES["CA"]:
        if symbol.endswith(suffix):  # a typed suffix beats the chosen market
            symbol, suffixes = symbol.removesuffix(suffix), (suffix,)
            break
    symbol = symbol.replace(".", "-")  # Yahoo writes share classes with a hyphen
    if not _SYMBOL.fullmatch(symbol):
        raise ValueError(f"{symbol or 'That'} is not a valid ticker")
    return [symbol + suffix for suffix in suffixes]


def _lookup(ticker: str) -> dict | None:
    info = yf.Ticker(ticker).info or {}
    name = info.get("longName") or info.get("shortName")
    if not name:
        return None
    if info.get("quoteType") != "EQUITY":
        raise ValueError(f"{ticker} is not a stock ({name})")
    sector = info.get("sector") or ""
    return {"ticker": ticker, "company": name, "sector": _SECTORS.get(sector, sector)}


def _custom(refresh: bool) -> list[dict]:
    with _custom_lock:
        data = store._read(CUSTOM) or {"fetched_at": 0, "stocks": []}
        if data["stocks"] and (refresh or time.time() - data["fetched_at"] >= CACHE_TTL):
            with ThreadPoolExecutor(max_workers=8) as pool:
                quotes = list(pool.map(lambda s: _quote(s["ticker"]), data["stocks"]))
            data = {"fetched_at": time.time(), "stocks": [{**s, **q} for s, q in zip(data["stocks"], quotes)]}
            store._write(CUSTOM, data)
        return data["stocks"]


def get_universe(refresh: bool = False) -> dict:
    data = _tsx60(refresh)
    listed = {s["ticker"] for s in data["stocks"]}
    added = [s for s in _custom(refresh) if s["ticker"] not in listed]
    # Added stocks go last: their market caps may be in another currency.
    rows = [{**s, "rank": len(listed) + i, "custom": True} for i, s in enumerate(added, start=1)]
    return {**data, "stocks": data["stocks"] + rows}


def add_ticker(symbol: str, market: str) -> dict:
    """Raises ValueError for a symbol that isn't a stock and LookupError for one Yahoo doesn't know."""
    candidates = _candidates(symbol, market)
    known = {s["ticker"] for s in get_universe()["stocks"]}
    for ticker in candidates:
        if ticker in known:
            return {"ticker": ticker, "added": False, "universe": get_universe()}
        found = _lookup(ticker)
        if not found:
            continue
        row = {**found, **_quote(ticker)}
        with _custom_lock:
            data = store._read(CUSTOM) or {"fetched_at": time.time(), "stocks": []}
            if all(s["ticker"] != ticker for s in data["stocks"]):
                data["stocks"].append(row)
                store._write(CUSTOM, data)
        return {"ticker": ticker, "added": True, "universe": get_universe()}
    raise LookupError(f"No stock found for {' or '.join(candidates)}")


def remove_ticker(ticker: str) -> dict:
    with _custom_lock:
        data = store._read(CUSTOM)
        if data:
            data["stocks"] = [s for s in data["stocks"] if s["ticker"] != ticker]
            store._write(CUSTOM, data)
    return get_universe()
