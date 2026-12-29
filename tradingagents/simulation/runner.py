"""Load saved ratings, fetch prices and run the strategy against an equal-weight benchmark."""

import json
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from tradingagents.agents.utils.forecast import benchmark_for
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.simulation.baselines import compare_rules
from tradingagents.simulation.fx import USD_CAD, currency_for, to_cad
from tradingagents.simulation.ledger import Rating, SimResult, simulate
from tradingagents.simulation.scorecard import build_scorecard
from tradingagents.simulation.shuffle import challenge
from tradingagents.simulation.stats import evaluate

MARKET_TZ = ZoneInfo("America/Toronto")  # TSX and New York open together
MARKET_OPEN = time(9, 30)
RULE_HISTORY_DAYS = 400  # calendar days before the first rating; the simple rules look back a year


def results_root(config: dict) -> Path:
    return Path(config["results_dir"]).resolve()


SOURCES = {"forward": ("web", "analyses"), "backtest": ("web", "backtest", "analyses")}


def _known_on(data: dict) -> str:
    """Last day whose open had passed when the rating was saved, never before its trade date."""
    if not _saved_at(data):
        return data["trade_date"]
    saved = datetime.fromtimestamp(_saved_at(data), MARKET_TZ)
    day = saved.date() if saved.time() >= MARKET_OPEN else saved.date() - timedelta(days=1)
    return max(data["trade_date"], day.isoformat())


def _saved_at(data: dict) -> float:
    if data.get("backtest"):
        return 0.0  # saved long after the date it stands for, and in any order
    return data.get("rated_at") or data.get("created_at") or 0.0


def _tradeable(analyses: list[dict]) -> list[dict]:
    """The rating in force at each open: re-runs before the same open collapse into the last one."""
    out, newest = {}, {}
    for a in analyses:
        if a["trade_date"] < newest.get(a["ticker"], ""):
            continue  # re-rating an old date must not replace a newer view
        newest[a["ticker"]] = a["trade_date"]
        out[a["ticker"], a["known_on"]] = a
    return list(out.values())


def load_analyses(config: dict, start: str | None = None, end: str | None = None,
                  source: str = "forward", include_contaminated: bool = False) -> list[dict]:
    """Ratings the web app saved, replaced ones included: forward ones, or past-date backtest ones."""
    folder = results_root(config).joinpath(*SOURCES[source])
    saved = [json.loads(p.read_text(encoding="utf-8"))
             for root in (folder, folder.with_name("superseded")) for p in sorted(root.glob("*/*.json"))]
    out = []
    for data in sorted(saved, key=lambda d: (_saved_at(d), d.get("trade_date") or "")):
        day, rating = data.get("trade_date"), (data.get("rating") or "").upper()
        if not day or (start and day < start) or (end and day > end):
            continue
        if data.get("contaminated") and not include_contaminated:
            continue
        out.append({"ticker": data["ticker"], "trade_date": day, "rating": rating, "forecast": data.get("forecast"),
                    "known_on": _known_on(data)})
    return _tradeable(out)


def _rating(a: dict) -> Rating:
    return Rating(a["ticker"], a["trade_date"], a["rating"], a["known_on"])


def load_ratings(*args, **kwargs) -> list[Rating]:
    return [_rating(a) for a in load_analyses(*args, **kwargs)]


def fetch_prices(tickers: list[str], start: str, end: str | None = None) -> dict[str, pd.DataFrame]:
    # Raw prices plus dividends paid to cash, so the P&L matches a real account.
    stop = (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d") if end else None
    out = {}
    for ticker in tickers:
        hist = yf.Ticker(ticker).history(start=start, end=stop, auto_adjust=False, actions=True)
        if hist.empty:
            continue
        hist.index = pd.DatetimeIndex(hist.index.tz_localize(None).normalize())
        out[ticker] = hist[["Open", "Close", "Dividends", "Stock Splits"]].sort_index()
    return out


def _summary(result: SimResult, starting_cash: float, n_trials: int) -> dict:
    final = float(result.equity.iloc[-1]) if len(result.equity) else starting_cash
    return {
        "final_equity": final,
        "pnl": final - starting_cash,
        "dividends": result.dividends,
        "costs": result.costs,
        "stats": evaluate(result.returns, n_trials),
    }


def _holdings(result: SimResult, prices: dict[str, pd.DataFrame], ratings: list[Rating]) -> list[dict]:
    latest = {r.ticker: r for r in sorted(ratings, key=lambda r: r.date)}
    rows = []
    for ticker, rating in sorted(latest.items()):
        shares = result.positions.get(ticker, 0)
        frame = prices.get(ticker)
        close = float(frame["Close"].dropna().iloc[-1]) if frame is not None and len(frame) else None
        rows.append({"ticker": ticker, "rating": rating.rating, "rating_date": rating.date, "shares": shares,
                     "price": close, "value": round(shares * close, 2) if close else 0.0})
    return rows


def run_simulation(config: dict | None = None, start: str | None = None, end: str | None = None,
                   n_trials: int = 1, prices: dict[str, pd.DataFrame] | None = None,
                   source: str = "forward", include_contaminated: bool = False,
                   index_prices: dict[str, pd.DataFrame] | None = None,
                   usd_cad: pd.DataFrame | None = None) -> dict:
    config = config or DEFAULT_CONFIG
    sim = {**DEFAULT_CONFIG["simulation"], **config.get("simulation", {})}
    cash = float(sim["starting_cash"])
    analyses = load_analyses(config, start, end, source, include_contaminated)
    ratings = [_rating(a) for a in analyses]
    if not ratings:
        hint = ("Run `python -m web.api.backtest` first, or add --include-contaminated."
                if source == "backtest" else "Run some analyses in the web app first.")
        return {"error": f"No saved {source} ratings found. {hint}"}

    tickers = sorted({r.ticker for r in ratings})
    first = min(r.date for r in ratings)
    history = prices
    if prices is None:
        history = fetch_prices(tickers, (date.fromisoformat(first) - timedelta(days=RULE_HISTORY_DAYS)).isoformat(), end)
        prices = {t: f.loc[first:] for t, f in history.items() if len(f.loc[first:])}
        index_prices = fetch_prices(sorted({benchmark_for(t) for t in tickers}), first, end)
        if any(currency_for(t) == "USD" for t in prices):
            week_before = (date.fromisoformat(first) - timedelta(days=7)).isoformat()
            usd_cad = fetch_prices([USD_CAD], week_before, end).get(USD_CAD)
    # The scorecard compares each stock with its own index, so it keeps the listed currency.
    listed_prices, prices = prices, to_cad(prices, usd_cad)

    def trade(rs: list[Rating]) -> SimResult:
        return simulate(rs, prices, cash, sim["rating_weights"], sim["cost_bps"], sim["universe_size"])

    strategy = trade(ratings)

    benchmark = matched = picking = None
    if len(strategy.equity):
        # Hold every stock equally from its first rating, so neither side knows which stocks come later.
        first_rated = {}
        for r in sorted(ratings, key=lambda r: r.fill_after):
            if r.rating in sim["rating_weights"]:
                first_rated.setdefault(r.ticker, replace(r, rating="BUY"))
        benchmark = simulate(list(first_rated.values()), prices, cash, {"BUY": 1.0}, sim["cost_bps"],
                             sim["universe_size"])
        # Same stocks and same share invested, spread evenly: what is left is stock picking, not holding cash.
        matched = benchmark.returns * strategy.invested

        def picked(result: SimResult) -> pd.Series:
            return result.returns - benchmark.returns * result.invested

        picking = challenge(evaluate(picked(strategy), n_trials), ratings,
                            lambda rs: float((1 + picked(trade(rs))).prod() - 1))

    scorecard = build_scorecard(analyses, listed_prices, index_prices or {}, benchmark_for)
    curve = pd.DataFrame({"strategy": strategy.equity})
    if benchmark is not None:
        curve["benchmark"] = benchmark.equity
    report = {
        "generated": date.today().isoformat(),
        "settings": {**sim, "universe_size": strategy.slots, "n_trials": n_trials, "start": start, "end": end,
                     "source": source, "include_contaminated": include_contaminated},
        "tickers": tickers,
        "strategy": _summary(strategy, cash, n_trials),
        "benchmark": _summary(benchmark, cash, 1) if benchmark else None,
        "excess": evaluate(strategy.returns - benchmark.returns, n_trials) if benchmark else None,
        "matched": {"pnl": cash * float((1 + matched).prod() - 1), "stats": evaluate(matched)} if benchmark else None,
        "picking": picking,
        "positions": strategy.positions,
        "holdings": _holdings(strategy, prices, ratings),
        "scorecard": scorecard,
        "rules": compare_rules(scorecard["rows"], history),
        "cash": strategy.cash,
        "trades": strategy.trades,
        "pending": [r.__dict__ for r in strategy.pending],
        "skipped": strategy.skipped,
        "equity_curve": [
            {"date": d.strftime("%Y-%m-%d"), **{k: round(float(v), 2) for k, v in row.items() if pd.notna(v)}}
            for d, row in curve.iterrows()
        ],
    }
    out = results_root(config) / "simulation" / ("latest.json" if source == "forward" else "backtest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["saved_to"] = str(out)
    return report
