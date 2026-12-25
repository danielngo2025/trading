import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradingagents.simulation.ledger import Rating, simulate
from tradingagents.simulation.runner import load_analyses, load_ratings, run_simulation
from tradingagents.simulation.scorecard import build_scorecard
from tradingagents.simulation.stats import evaluate, expected_max_sharpe, min_track_record, probabilistic_sharpe
from web.api import store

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


    def test_slots_count_only_stocks_rated_so_far(self):
        prices = {"AAA": frame([10, 10, 10], [10, 10, 10]), "BBB": frame([10, 10, 10], [10, 10, 10])}
        ratings = [Rating("AAA", "2026-01-04", "BUY"), Rating("BBB", "2026-01-06", "BUY")]
        res = simulate(ratings, prices, 1000, WEIGHTS)
        self.assertEqual([(t["ticker"], t["side"], t["shares"]) for t in res.trades],
                         [("AAA", "BUY", 100), ("AAA", "SELL", 50), ("BBB", "BUY", 50)])
        self.assertEqual(res.slots, 2)

    def test_fixed_universe_size_never_resizes(self):
        prices = {"AAA": frame([10, 10, 10], [10, 10, 10]), "BBB": frame([10, 10, 10], [10, 10, 10])}
        ratings = [Rating("AAA", "2026-01-04", "BUY"), Rating("BBB", "2026-01-06", "BUY")]
        res = simulate(ratings, prices, 1000, WEIGHTS, universe_size=4)
        self.assertEqual(res.positions, {"AAA": 25, "BBB": 25})
        self.assertEqual(len(res.trades), 2)

    def test_invested_share_follows_fills_then_prices(self):
        res = simulate([Rating("AAA", "2026-01-04", "OVERWEIGHT")], {"AAA": frame([10, 20, 20], [20, 20, 20])},
                       1000, WEIGHTS)
        self.assertEqual([round(v, 3) for v in res.invested], [0.5, 0.667, 0.667])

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

    def report(self, saved, prices):
        with tempfile.TemporaryDirectory() as tmp:
            for ticker, day, rating in saved:
                folder = Path(tmp) / "web" / "analyses" / ticker
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{day}.json").write_text(json.dumps({"ticker": ticker, "trade_date": day, "rating": rating}))
            return run_simulation({"results_dir": tmp, "simulation": {"starting_cash": 10000, "cost_bps": 0}}, prices=prices)

    def test_holding_cash_in_a_falling_market_is_not_picking(self):
        fall = [100, 90, 80]
        report = self.report([(t, "2026-01-04", "HOLD") for t in ("AAA.TO", "BBB.TO")],
                             {t: frame(fall, fall) for t in ("AAA.TO", "BBB.TO")})
        self.assertGreater(report["strategy"]["pnl"], report["benchmark"]["pnl"])
        self.assertAlmostEqual(report["strategy"]["pnl"], report["matched"]["pnl"])

    def test_picking_the_better_stock_beats_the_same_cash(self):
        report = self.report([("AAA.TO", "2026-01-04", "BUY"), ("BBB.TO", "2026-01-04", "SELL")],
                             {"AAA.TO": frame([10, 11], [10, 12]), "BBB.TO": frame([10, 9], [10, 8])})
        self.assertGreater(report["strategy"]["pnl"], report["matched"]["pnl"])

    def test_buy_and_hold_waits_for_each_first_rating(self):
        report = self.report([("AAA.TO", "2026-01-04", "HOLD"), ("BBB.TO", "2026-01-06", "HOLD")],
                             {"AAA.TO": frame([10] * 4, [10] * 4), "BBB.TO": frame([10, 20, 40, 40], [10, 20, 40, 40])})
        self.assertEqual(report["benchmark"]["pnl"], 0)
        self.assertEqual(report["settings"]["universe_size"], 2)


def at(text):
    return datetime.fromisoformat(text).replace(tzinfo=ZoneInfo("America/Toronto")).timestamp()


class RatingTimingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = {"results_dir": tmp.name}
        web = Path(tmp.name).resolve() / "web"
        for name, path in (("ANALYSES", web / "analyses"), ("BACKTEST_ANALYSES", web / "backtest" / "analyses")):
            patch = mock.patch.object(store, name, path)
            patch.start()
            self.addCleanup(patch.stop)

    def save(self, rating, created, day="2026-01-05", **extra):
        store.save_analysis({"ticker": "AAA.TO", "trade_date": day, "rating": rating, "created_at": at(created), **extra})

    def known(self, **kwargs):
        return [(r.rating, r.fill_after) for r in load_ratings(self.config, **kwargs)]

    def test_rating_made_after_the_open_waits_for_the_next_one(self):
        self.save("BUY", "2026-01-06T09:30")
        res = simulate(load_ratings(self.config), {"AAA.TO": frame([10, 20, 30], [10, 20, 30])}, 1000, WEIGHTS)
        self.assertEqual([t["date"] for t in res.trades], ["2026-01-07"])

    def test_rating_made_before_the_open_fills_that_day(self):
        self.save("BUY", "2026-01-06T09:29")
        self.assertEqual(self.known(), [("BUY", "2026-01-05")])

    def test_rerun_keeps_the_rating_it_replaced(self):
        self.save("BUY", "2026-01-05T18:00")
        self.save("SELL", "2026-01-06T15:00")
        self.assertEqual(self.known(), [("BUY", "2026-01-05"), ("SELL", "2026-01-06")])
        self.assertEqual(store.get_analysis("AAA.TO", "2026-01-05")["rating"], "SELL")

    def test_reruns_before_the_same_open_count_once(self):
        self.save("BUY", "2026-01-05T18:00")
        self.save("SELL", "2026-01-05T20:00")
        self.assertEqual(self.known(), [("SELL", "2026-01-05")])

    def test_rerating_an_old_date_does_not_replace_a_newer_view(self):
        self.save("BUY", "2026-01-12T18:00", day="2026-01-12")
        self.save("SELL", "2026-01-13T18:00", day="2026-01-05")
        self.assertEqual(self.known(), [("BUY", "2026-01-12")])

    def test_shared_average_change_dates_the_new_rating(self):
        forecast = {"expected_pct": 5.0, "volatility_pct": 10.0}
        self.save("HOLD", "2026-01-05T18:00", forecast=forecast)
        with mock.patch.object(store.time, "time", return_value=at("2026-01-06T12:00")):
            store.rerate("2026-01-05")
        with mock.patch.object(store.time, "time", return_value=at("2026-01-09T12:00")):
            store.rerate("2026-01-05")  # unchanged, so its date stays
        self.assertEqual(self.known(), [("HOLD", "2026-01-05"), ("BUY", "2026-01-06")])

    def test_backtest_ratings_keep_their_past_date(self):
        self.save("BUY", "2026-06-01T12:00", backtest=True)
        self.assertEqual(self.known(source="backtest"), [("BUY", "2026-01-05")])

    def test_backtest_dates_can_be_rated_in_any_order(self):
        self.save("SELL", "2026-06-01T12:00", day="2026-01-12", backtest=True)
        self.save("BUY", "2026-06-02T12:00", day="2026-01-05", backtest=True)
        self.assertEqual(self.known(source="backtest"), [("BUY", "2026-01-05"), ("SELL", "2026-01-12")])

    def test_scorecard_measures_from_the_same_open(self):
        idx = pd.bdate_range("2026-01-05", periods=30)
        jump = pd.DataFrame({"Open": [100.0, 100.0] + [200.0] * 28, "Close": 200.0, "Dividends": 0.0}, index=idx)
        flat = pd.DataFrame({"Open": 100.0, "Close": 100.0, "Dividends": 0.0}, index=idx)
        self.save("BUY", "2026-01-06T15:00")
        card = build_scorecard(load_analyses(self.config), {"AAA.TO": jump}, {"XIU.TO": flat}, lambda t: "XIU.TO")
        self.assertEqual(card["rows"][0]["1m"], 0.0)


if __name__ == "__main__":
    unittest.main()
