"""Index constituents (TSX 60, NASDAQ-100, S&P 100) plus tickers the user added, enriched with market cap and last price."""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yfinance as yf

from cli.stock_lists import fetch_stock_list
from web.api import store
from web.api.store import ROOT

# Key used by the API and cache files -> name in STOCK_LISTS
INDEXES = {"tsx60": "S&P/TSX 60", "nasdaq100": "NASDAQ-100", "sp100": "S&P 100"}
DEFAULT_INDEX = "tsx60"
CUSTOM = ROOT / "custom_tickers.json"
CACHE_TTL = 12 * 3600

# Suffixes to try, in order. US symbols have none on Yahoo.
MARKET_SUFFIXES = {"CA": (".TO", ".V"), "US": ("",)}
_SYMBOL = re.compile(r"[A-Z0-9]{1,6}(-[A-Z]{1,3}){0,2}")
# Yahoo, GICS and ICB sector names, mapped to the ones the TSX 60 list uses so filters have no near-duplicates.
_SECTORS = {
    "Technology": "Information Technology",
    "Consumer Defensive": "Consumer Staples",
    "Consumer Discretionary": "Consumer Cyclical",
    "Financials": "Financial Services",
    "Healthcare": "Health Care",
    "Materials": "Basic Materials",
    "Telecommunications": "Communication Services",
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


def _cache(index: str) -> Path:
    return ROOT / f"universe_{index}.json"


def _index(index: str, refresh: bool) -> dict:
    cache = _cache(index)
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None
    if cached and cached["stocks"] and not refresh and time.time() - cache.stat().st_mtime < CACHE_TTL:
        return cached

    stocks = fetch_stock_list(INDEXES[index])
    if not stocks:  # Wikipedia down or its page changed: an old list beats an empty one
        if cached and cached["stocks"]:
            return cached
        raise RuntimeError(f"No stocks found for {INDEXES[index]}")
    stocks = [{**s, "sector": _SECTORS.get(s["sector"], s["sector"])} for s in stocks]
    with ThreadPoolExecutor(max_workers=8) as pool:
        quotes = list(pool.map(lambda s: _quote(s["ticker"]), stocks))
    rows = [{**s, **q} for s, q in zip(stocks, quotes)]
    rows.sort(key=lambda r: r["market_cap"] or 0, reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    data = {"name": INDEXES[index], "fetched_at": time.time(), "stocks": rows}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2), encoding="utf-8")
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


def get_universe(index: str = DEFAULT_INDEX, refresh: bool = False) -> dict:
    data = _index(index, refresh)
    listed = {s["ticker"] for s in data["stocks"]}
    added = [s for s in _custom(refresh) if s["ticker"] not in listed]
    # Added stocks go last: their market caps may be in another currency.
    rows = [{**s, "rank": len(listed) + i, "custom": True} for i, s in enumerate(added, start=1)]
    return {**data, "stocks": data["stocks"] + rows}


def get_sectors() -> dict[str, str]:
    """Sector per ticker across every list loaded so far, without fetching anything."""
    lists = [(store._read(_cache(index)) or {}).get("stocks", []) for index in INDEXES]
    custom = (store._read(CUSTOM) or {}).get("stocks", [])
    return {s["ticker"]: s["sector"] for stocks in (custom, *lists) for s in stocks if s.get("sector")}


def add_ticker(symbol: str, market: str, index: str = DEFAULT_INDEX) -> dict:
    """Raises ValueError for a symbol that isn't a stock and LookupError for one Yahoo doesn't know."""
    candidates = _candidates(symbol, market)
    known = {s["ticker"] for s in get_universe(index)["stocks"]}
    for ticker in candidates:
        if ticker in known:
            return {"ticker": ticker, "added": False, "universe": get_universe(index)}
        found = _lookup(ticker)
        if not found:
            continue
        row = {**found, **_quote(ticker)}
        with _custom_lock:
            data = store._read(CUSTOM) or {"fetched_at": time.time(), "stocks": []}
            if all(s["ticker"] != ticker for s in data["stocks"]):
                data["stocks"].append(row)
                store._write(CUSTOM, data)
        return {"ticker": ticker, "added": True, "universe": get_universe(index)}
    raise LookupError(f"No stock found for {' or '.join(candidates)}")


def remove_ticker(ticker: str, index: str = DEFAULT_INDEX) -> dict:
    with _custom_lock:
        data = store._read(CUSTOM)
        if data:
            data["stocks"] = [s for s in data["stocks"] if s["ticker"] != ticker]
            store._write(CUSTOM, data)
    return get_universe(index)
