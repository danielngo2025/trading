"""Rank the same stocks on the same dates with price-only rules, so the AI's forecasts have something to beat."""

import pandas as pd

from tradingagents.simulation.scorecard import HORIZONS, MIN_RANKED

QUARTER, MONTH, YEAR = 63, 21, 252  # trading days


def _calm(returns: pd.Series) -> float | None:
    return -float(returns.iloc[-QUARTER:].std()) if len(returns) >= QUARTER else None


def _momentum_3m(returns: pd.Series) -> float | None:
    return float((1 + returns.iloc[-QUARTER:]).prod() - 1) if len(returns) >= QUARTER else None


def _momentum_12m(returns: pd.Series) -> float | None:
    # The latest month is left out because it tends to reverse.
    return float((1 + returns.iloc[-YEAR:-MONTH]).prod() - 1) if len(returns) >= YEAR else None


RULES = {"calm": _calm, "momentum_3m": _momentum_3m, "momentum_12m": _momentum_12m}


def _daily_returns(frame: pd.DataFrame) -> pd.Series:
    frame = frame.dropna(subset=["Close"])
    return ((frame["Close"] + frame["Dividends"]) / frame["Close"].shift() - 1).dropna()


def _rank_score(rows: pd.DataFrame, signal: str, horizon: str) -> float | None:
    """Rank correlation within each date, so a good or bad market on one date doesn't count as skill."""
    ranks = rows.groupby("date")[[signal, horizon]].rank(pct=True)
    ranks -= ranks.groupby(rows["date"]).transform("mean")
    value = ranks[signal].corr(ranks[horizon])
    return None if pd.isna(value) else round(float(value), 2)


def compare_rules(scored: list[dict], history: dict[str, pd.DataFrame]) -> dict:
    """`scored` is the scorecard's rows; every method is judged on the same ones."""
    returns = {ticker: _daily_returns(frame) for ticker, frame in history.items()}
    rows = []
    for r in scored:
        if r["expected_pct"] is None or r["ticker"] not in returns:
            continue
        # Prices up to the rated date only: what the AI could see.
        seen = returns[r["ticker"]].loc[: r["date"]]
        signals = {name: rule(seen) for name, rule in RULES.items()}
        if None not in signals.values():
            rows.append({"date": r["date"], "forecast": r["expected_pct"], **signals, **{h: r[h] for h in HORIZONS}})

    out = {}
    for horizon in HORIZONS:
        ready = pd.DataFrame([r for r in rows if r[horizon] is not None])
        if len(ready):
            ready = ready[ready.groupby("date")["date"].transform("size") > 1]
        enough = len(ready) >= MIN_RANKED
        out[horizon] = {
            "ratings": len(ready),
            "dates": int(ready["date"].nunique()) if len(ready) else 0,
            "scores": {m: _rank_score(ready, m, horizon) if enough else None for m in ("forecast", *RULES)},
        }
    return out
