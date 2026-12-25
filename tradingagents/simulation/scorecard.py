"""Score each saved rating against what the stock then did versus its index."""

import pandas as pd

HORIZONS = {"1m": 21, "3m": 63}  # trading days
MIN_RANKED = 10


def _total_return(frame: pd.DataFrame | None, after: str, days: int) -> float | None:
    """% return from the next open to the close `days` sessions in, dividends included; None until then."""
    if frame is None:
        return None
    later = frame[frame.index > pd.Timestamp(after)].dropna(subset=["Open", "Close"])
    if len(later) < days:
        return None
    held = later.iloc[:days]
    # Bought at the first open, so that day's dividend belongs to the seller.
    paid = float(held["Dividends"].iloc[1:].sum())
    return ((float(held["Close"].iloc[-1]) + paid) / float(held["Open"].iloc[0]) - 1) * 100


def _summary(rows: list[dict], horizon: str) -> dict:
    scored = [r for r in rows if r[horizon] is not None]
    by_rating = {}
    for r in scored:
        by_rating.setdefault(r["rating"], []).append(r[horizon])
    forecasts = [(r["expected_pct"], r[horizon]) for r in scored if r["expected_pct"] is not None]
    rank = None
    if len(forecasts) >= MIN_RANKED:
        # Pearson on ranks is Spearman, without needing scipy.
        value = pd.DataFrame(forecasts).rank().corr().iloc[0, 1]
        rank = None if pd.isna(value) else round(float(value), 2)
    return {"scored": len(scored), "waiting": len(rows) - len(scored), "forecasts_scored": len(forecasts),
            "rank_correlation": rank,
            "by_rating": {k: {"count": len(v), "avg_excess_pct": round(sum(v) / len(v), 2)}
                          for k, v in by_rating.items()}}


def build_scorecard(analyses: list[dict], prices: dict[str, pd.DataFrame],
                    index_prices: dict[str, pd.DataFrame], benchmark_for) -> dict:
    rows = []
    for a in analyses:
        forecast = a.get("forecast") or {}
        index = index_prices.get(forecast.get("benchmark") or benchmark_for(a["ticker"]))
        row = {"ticker": a["ticker"], "date": a["trade_date"], "rating": a["rating"],
               "expected_pct": forecast.get("expected_pct")}
        after = a.get("known_on") or a["trade_date"]
        for name, days in HORIZONS.items():
            stock = _total_return(prices.get(a["ticker"]), after, days)
            market = _total_return(index, after, days)
            row[name] = None if stock is None or market is None else round(stock - market, 2)
        rows.append(row)
    # Ratings from before forecasts used another method, so they never share an average.
    groups = {"forecast": [r for r in rows if r["expected_pct"] is not None],
              "earlier": [r for r in rows if r["expected_pct"] is None]}
    return {"rows": rows, "summary": {g: {h: _summary(rs, h) for h in HORIZONS} for g, rs in groups.items()}}
