import unittest

import numpy as np
import pandas as pd

from tradingagents.simulation.baselines import compare_rules

DAY = "2026-03-02"
TICKERS = [f"T{i}.TO" for i in range(10)]


def frame(drift=0.0, swing=0.0, after=1.0, days=300):
    """Prices ending on DAY, then 30 more sessions at `after` times the last close."""
    idx = pd.bdate_range(end=DAY, periods=days)
    steps = 1 + drift + swing * np.where(np.arange(days) % 2, 1, -1)
    past = pd.Series(100 * np.cumprod(steps), index=idx)
    later = pd.Series(past.iloc[-1] * after, index=pd.bdate_range(DAY, periods=31)[1:])
    return pd.DataFrame({"Close": pd.concat([past, later]), "Dividends": 0.0})


def row(ticker, expected, result, day=DAY):
    return {"ticker": ticker, "date": day, "rating": "HOLD", "expected_pct": expected, "1m": result, "3m": None}


class CompareRulesTests(unittest.TestCase):
    def test_scores_each_method_on_the_same_ratings(self):
        # Higher tickers rise faster and swing more; results favour them, the forecasts do not.
        history = {t: frame(drift=i / 10_000, swing=i / 1_000) for i, t in enumerate(TICKERS)}
        got = compare_rules([row(t, -i, i) for i, t in enumerate(TICKERS)], history)["1m"]
        self.assertEqual((got["ratings"], got["dates"]), (10, 1))
        self.assertEqual(got["scores"], {"forecast": -1.0, "calm": -1.0, "momentum_3m": 1.0, "momentum_12m": 1.0})

    def test_rules_never_see_prices_after_the_rating(self):
        rows = [row(t, i, i) for i, t in enumerate(TICKERS)]
        calm = {t: frame(drift=i / 10_000, swing=i / 1_000) for i, t in enumerate(TICKERS)}
        crash = {t: frame(drift=i / 10_000, swing=i / 1_000, after=1 / (i + 1)) for i, t in enumerate(TICKERS)}
        self.assertEqual(compare_rules(rows, calm), compare_rules(rows, crash))

    def test_a_strong_date_is_not_skill(self):
        # Forecasts and results are both higher on the second date but backwards within each one.
        history = {t: frame(drift=i / 10_000, swing=i / 1_000) for i, t in enumerate(TICKERS)}
        rows = [row(t, 50 * n - i, 50 * n + i, day) for n, day in enumerate(("2026-02-27", DAY))
                for i, t in enumerate(TICKERS)]
        got = compare_rules(rows, history)["1m"]
        self.assertEqual((got["dates"], got["scores"]["forecast"]), (2, -1.0))

    def test_short_history_and_missing_forecasts_are_left_out(self):
        history = {t: frame(drift=i / 10_000, swing=i / 1_000) for i, t in enumerate(TICKERS)}
        history["NEW.TO"] = frame(days=100)
        rows = [row(t, i, i) for i, t in enumerate(TICKERS)] + [row("NEW.TO", 1, 1), row("T1.TO", None, 1)]
        self.assertEqual(compare_rules(rows, history)["1m"]["ratings"], 10)

    def test_too_few_ratings_are_not_scored(self):
        history = {t: frame(swing=i / 1_000) for i, t in enumerate(TICKERS)}
        got = compare_rules([row(t, i, i) for i, t in enumerate(TICKERS[:9])], history)
        self.assertIsNone(got["1m"]["scores"]["forecast"])
        self.assertEqual(got["3m"]["ratings"], 0)


if __name__ == "__main__":
    unittest.main()
