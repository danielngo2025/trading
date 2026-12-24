import unittest

import pandas as pd

from tradingagents.simulation.scorecard import build_scorecard


def frame(end, days=30, dividend_day=None):
    idx = pd.bdate_range("2026-01-05", periods=days)
    closes = [100.0] * 20 + [end] * (days - 20)
    return pd.DataFrame({"Open": 100.0, "Close": closes,
                         "Dividends": [2.0 if i == dividend_day else 0.0 for i in range(days)]}, index=idx)


def rated(ticker, rating, expected=None):
    forecast = {"expected_pct": expected, "benchmark": "XIU.TO"} if expected is not None else None
    return {"ticker": ticker, "trade_date": "2026-01-04", "rating": rating, "forecast": forecast}


def score(analyses, prices, index=None):
    return build_scorecard(analyses, prices, index or {"XIU.TO": frame(105)}, lambda t: "XIU.TO")


class ScorecardTests(unittest.TestCase):
    def test_scores_total_return_against_the_index(self):
        card = score([rated("A.TO", "BUY", 5)], {"A.TO": frame(110, dividend_day=3)})
        self.assertEqual(card["rows"][0]["1m"], 7.0)  # 10% + 2% dividend - 5% index

    def test_buyer_at_the_open_misses_that_days_dividend(self):
        card = score([rated("A.TO", "BUY", 5)], {"A.TO": frame(110, dividend_day=0)})
        self.assertEqual(card["rows"][0]["1m"], 5.0)

    def test_unfinished_horizons_wait(self):
        summary = score([rated("A.TO", "BUY", 5)], {"A.TO": frame(110)})["summary"]["forecast"]
        self.assertEqual((summary["1m"]["scored"], summary["3m"]["scored"], summary["3m"]["waiting"]), (1, 0, 1))

    def test_missing_index_is_not_scored_as_zero(self):
        card = score([rated("A.TO", "BUY", 5)], {"A.TO": frame(110)}, {"SPY": frame(100)})
        self.assertIsNone(card["rows"][0]["1m"])

    def test_earlier_ratings_are_averaged_apart(self):
        card = score([rated("A.TO", "HOLD", 0), rated("B.TO", "HOLD")], {"A.TO": frame(110), "B.TO": frame(90)})
        avg = {g: card["summary"][g]["1m"]["by_rating"]["HOLD"]["avg_excess_pct"] for g in ("forecast", "earlier")}
        self.assertEqual(avg, {"forecast": 5.0, "earlier": -15.0})

    def test_rank_correlation_needs_enough_forecasts(self):
        prices = {f"T{i}.TO": frame(100 + i) for i in range(10)}
        ratings = [rated(t, "HOLD", i) for i, t in enumerate(prices)]
        self.assertEqual(score(ratings, prices)["summary"]["forecast"]["1m"]["rank_correlation"], 1.0)
        self.assertIsNone(score(ratings[:9], prices)["summary"]["forecast"]["1m"]["rank_correlation"])


if __name__ == "__main__":
    unittest.main()
