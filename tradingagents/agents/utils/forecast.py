"""Turn a three-scenario return forecast into a rating, with cutoffs scaled to the stock's volatility."""

import json
import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import pandas as pd

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.stockstats_utils import load_ohlcv

log = logging.getLogger(__name__)

SCENARIOS = ("bull", "base", "bear")
TRADING_DAYS = 252
MIN_HISTORY = 60

FORECAST_PROMPT = """Do not state a rating: fixed rules turn your forecast into one. Forecast the stock's return minus the {benchmark} return over the next {months} months.
- News already in the price is not an edge. Most stocks have an expected excess return near zero; move away from zero only as far as the evidence supports, and equally readily in both directions.
- Give bull, base and bear scenarios with probabilities that sum to 100.
- The LAST line of your answer must be exactly one JSON object, outside any code block:
{{"bull": {{"p": <int>, "excess_pct": <number>}}, "base": {{"p": <int>, "excess_pct": <number>}}, "bear": {{"p": <int>, "excess_pct": <number>}}}}"""


# Matches the line _header writes, so later steps read the computed rating instead of judging it again.
_COMPUTED = re.compile(r"\*\*Rating: (BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL|UNKNOWN)\*\*")


def computed_rating(report: str) -> str | None:
    match = _COMPUTED.match(report)
    return match.group(1) if match else None


def benchmark_for(ticker: str) -> str:
    return "XIU.TO" if ticker.upper().endswith((".TO", ".V")) else "SPY"


def forecast_prompt(ticker: str) -> str:
    return FORECAST_PROMPT.format(benchmark=benchmark_for(ticker), months=round(get_config()["rating"]["horizon_days"] / 21))


def _excess_volatility(ticker: str, benchmark: str, trade_date: str, days: int) -> float | None:
    """One standard deviation of stock-minus-benchmark return over `days`, in %."""
    closes = [load_ohlcv(s, trade_date).set_index("Date")["Close"] for s in (ticker, benchmark)]
    daily = pd.concat(closes, axis=1, join="inner").tail(TRADING_DAYS + 1).pct_change().dropna()
    if len(daily) < MIN_HISTORY:
        return None
    sigma = float((daily.iloc[:, 0] - daily.iloc[:, 1]).std()) * math.sqrt(days) * 100
    return sigma if math.isfinite(sigma) and sigma > 0 else None


def rating_cutoffs(ticker: str, trade_date: str) -> dict:
    cfg = get_config()["rating"]
    benchmark = benchmark_for(ticker)
    try:
        sigma = _excess_volatility(ticker, benchmark, trade_date, cfg["horizon_days"])
    except Exception as exc:
        log.warning("No volatility for %s: %s", ticker, exc)
        sigma = None
    used = sigma or cfg["fallback_volatility_pct"]
    return {"benchmark": benchmark, "horizon_days": cfg["horizon_days"], "volatility_pct": round(used, 2),
            "volatility_estimated": sigma is None,
            "hold_pct": round(used * cfg["hold_band"], 2), "strong_pct": round(used * cfg["strong_band"], 2)}


def rate(expected_pct: float, cutoffs: dict) -> str:
    if abs(expected_pct) < cutoffs["hold_pct"]:
        return "HOLD"
    strong = abs(expected_pct) >= cutoffs["strong_pct"]
    if expected_pct > 0:
        return "BUY" if strong else "OVERWEIGHT"
    return "SELL" if strong else "UNDERWEIGHT"


def forecast_score(forecast: dict | None) -> float | None:
    """0-100, 50 = level with the index; same volatility scaling as the rating, so the two can't disagree."""
    expected, sigma = ((forecast or {}).get(k) for k in ("expected_pct", "volatility_pct"))
    return round(100 * NormalDist().cdf(expected / sigma), 1) if expected is not None and sigma else None


def _valid(data) -> bool:
    try:
        rows = [(float(data[s]["p"]), float(data[s]["excess_pct"])) for s in SCENARIOS]
    except (KeyError, TypeError, ValueError):
        return False
    return (all(math.isfinite(p) and p >= 0 and math.isfinite(x) and abs(x) <= 200 for p, x in rows)
            and abs(sum(p for p, _ in rows) - 100) <= 2 and rows[0][1] >= rows[1][1] >= rows[2][1])


def parse_forecast(text: str) -> tuple[dict | None, str]:
    """Return the last valid scenario object and the text without it."""
    decoder = json.JSONDecoder()
    for start in reversed([i for i, c in enumerate(text) if c == "{"]):
        try:
            data, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        if _valid(data):
            body = text[:start].rstrip().removesuffix("```json").removesuffix("```").rstrip()
            return {s: {k: float(data[s][k]) for k in ("p", "excess_pct")} for s in SCENARIOS}, body
    return None, text


def _header(forecast: dict) -> str:
    months = round(forecast["horizon_days"] / 21)
    cases = ", ".join(f"{s} {v['excess_pct']:+.0f}% at {v['p']:.0f}%" for s, v in forecast["scenarios"].items())
    return (f"**Rating: {forecast['rating']}** — expected {forecast['expected_pct']:+.1f}% vs {forecast['benchmark']} "
            f"over {months} months ({cases}).\n\nFor this stock, Hold is within ±{forecast['hold_pct']:.1f}% "
            f"and Buy/Sell start at ±{forecast['strong_pct']:.1f}%.")


def _ask(llm, prompt: str) -> tuple[dict | None, str]:
    for _ in range(2):
        text = llm.invoke(prompt).content
        scenarios, body = parse_forecast(text)
        if scenarios:
            return scenarios, body
    return None, text


def _expected(scenarios: dict) -> float:
    return sum(v["p"] * v["excess_pct"] for v in scenarios.values()) / sum(v["p"] for v in scenarios.values())


def _average(forecasts: list[dict]) -> dict:
    """Merge forecasts so the result's expected return is the mean of theirs."""
    out = {}
    for s in SCENARIOS:
        # Shares of 1, so a forecast summing to 99 or 101 weighs the same as the rest.
        cases = [(f[s]["p"] / sum(v["p"] for v in f.values()), f[s]["excess_pct"]) for f in forecasts]
        p = sum(w for w, _ in cases)
        move = sum(w * x for w, x in cases) / p if p else sum(x for _, x in cases) / len(cases)
        out[s] = {"p": round(p / len(cases) * 100, 2), "excess_pct": round(move, 2)}
    return out


def forecast_and_rate(llm, prompts: dict[str, str], ticker: str, trade_date: str) -> tuple[str, dict | None]:
    """Forecast from each labelled prompt, rate the average in code, and return the report led by that rating."""
    with ThreadPoolExecutor(len(prompts)) as pool:
        answers = dict(zip(prompts, pool.map(lambda p: _ask(llm, p), prompts.values())))
    readable = {label: a for label, a in answers.items() if a[0]}
    if len(readable) < len(answers):
        log.warning("%d of %d forecasts unreadable for %s on %s", len(answers) - len(readable), len(answers),
                    ticker, trade_date)
    if not readable:
        text = "\n\n".join(body for _, body in answers.values())
        return f"**Rating: UNKNOWN** — the forecast could not be read.\n\n{text}", None
    scenarios = _average([f for f, _ in readable.values()])
    expected = round(sum(_expected(f) for f, _ in readable.values()) / len(readable), 2)
    cutoffs = rating_cutoffs(ticker, trade_date)
    forecast = {"rating": rate(expected, cutoffs), "expected_pct": expected, "scenarios": scenarios, **cutoffs}
    bodies = [body if len(prompts) == 1 else f"### {label} ({_expected(f):+.1f}%)\n\n{body}"
              for label, (f, body) in readable.items()]
    return "\n\n".join([_header(forecast), *bodies]), forecast
