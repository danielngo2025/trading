import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.simulation.ledger import Rating, simulate
from tradingagents.simulation.runner import run_simulation
from tradingagents.simulation.stats import evaluate, expected_max_sharpe, min_track_record, probabilistic_sharpe

WEIGHTS = {"BUY": 1.0, "OVERWEIGHT": 0.5, "HOLD": 0.25, "UNDERWEIGHT": 0.0, "SELL": 0.0}


def frame(opens, closes, start="2026-01-05", dividends=None):
    idx = pd.bdate_range(start, periods=len(opens))
    return pd.DataFrame({"Open": opens, "Close": closes, "Dividends": dividends or [0.0] * len(opens)}, index=idx)


class LedgerTests(unittest.TestCase):
    def test_fills_at_next_open_never_the_rating_day(self):
        prices = {"AAA": frame([10, 20, 20], [10, 20, 30])}
        res = simulate([Rating("AAA", "2026-01-05", "BUY")], prices, 1000, WEIGHTS)
        self.assertEqual(res.trades[0]["date"], "2026-01-06")
        self.assertEqual(res.trades[0]["price"], 20)
        self.assertEqual(res.positions, {"AAA": 50})
        self.assertEqual(list(res.equity), [1000, 1500])

    def test_weights_size_each_ticker_slot(self):
        prices = {"AAA": frame([10, 10], [10, 10]), "BBB": frame([10, 10], [10, 10])}
        ratings = [Rating("AAA", "2026-01-04", "OVERWEIGHT"), Rating("BBB", "2026-01-04", "HOLD")]
        res = simulate(ratings, prices, 1000, WEIGHTS)
        self.assertEqual(res.positions, {"AAA": 25, "BBB": 12})

    def test_sell_rating_exits_and_charges_costs(self):
        prices = {"AAA": frame([10, 10, 10], [10, 10, 10])}
        ratings = [Rating("AAA", "2026-01-04", "BUY"), Rating("AAA", "2026-01-05", "SELL")]
        res = simulate(ratings, prices, 1000, WEIGHTS, cost_bps=10)
        self.assertEqual([t["side"] for t in res.trades], ["BUY", "SELL"])
        self.assertEqual(res.positions, {})
        self.assertAlmostEqual(res.cash, 1000 - res.costs)

    def test_dividends_go_to_cash(self):
        prices = {"AAA": frame([10, 10, 10], [10, 10, 10], dividends=[0, 0, 1.0])}
        res = simulate([Rating("AAA", "2026-01-04", "BUY")], prices, 1000, WEIGHTS)
        self.assertEqual(res.dividends, 100)
        self.assertEqual(res.equity.iloc[-1], 1100)

    def test_latest_rating_has_no_fill_yet(self):
        prices = {"AAA": frame([10], [10])}
        res = simulate([Rating("AAA", "2026-01-05", "BUY")], prices, 1000, WEIGHTS)
        self.assertEqual(len(res.pending), 1)
        self.assertEqual(res.cash, 1000)


    def test_unaffordable_share_is_reported(self):
        prices = {"AAA": frame([2000, 2000], [2000, 2000]), "BBB": frame([10, 10], [10, 10])}
        ratings = [Rating("AAA", "2026-01-04", "HOLD"), Rating("BBB", "2026-01-04", "SELL")]
        res = simulate(ratings, prices, 1000, WEIGHTS)
        self.assertEqual(res.trades, [])
        self.assertIn("too small", res.skipped[0]["reason"])


class StatsTests(unittest.TestCase):
    # Expected values are the docstring examples in quant-trading-math.
    def test_matches_reference_formulas(self):
        self.assertAlmostEqual(probabilistic_sharpe(0.1, 0.0, 100), 0.84, places=2)
        self.assertAlmostEqual(expected_max_sharpe(50, 0.5), 1.14, places=2)
        self.assertEqual(round(min_track_record(0.1, 0.0)), 273)

    def test_short_history_is_not_judged(self):
        self.assertEqual(evaluate(pd.Series([0.01, -0.01, 0.02]))["verdict"], "too little data")

    def test_noise_is_not_an_edge_and_trials_deflate(self):
        returns = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 500))
        one, many = evaluate(returns), evaluate(returns, n_trials=50)
        self.assertNotEqual(many["verdict"], "edge looks real")
        self.assertLess(many["dsr"], one["psr"])


class RunnerTests(unittest.TestCase):
    def test_reads_saved_ratings_and_writes_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ticker, rating in [("AAA.TO", "BUY"), ("BBB.TO", "SELL")]:
                folder = Path(tmp) / "web" / "analyses" / ticker
                folder.mkdir(parents=True)
                (folder / "2026-01-04.json").write_text(json.dumps(
                    {"ticker": ticker, "trade_date": "2026-01-04", "rating": rating}))
            prices = {"AAA.TO": frame([10, 10, 12], [10, 11, 12]), "BBB.TO": frame([10, 10, 8], [10, 9, 8])}
            report = run_simulation({"results_dir": tmp, "simulation": {"starting_cash": 1000}}, prices=prices)
            self.assertGreater(report["strategy"]["pnl"], report["benchmark"]["pnl"])
            self.assertEqual(report["positions"], {"AAA.TO": 50})
            self.assertTrue((Path(tmp) / "simulation" / "latest.json").exists())


if __name__ == "__main__":
    unittest.main()
