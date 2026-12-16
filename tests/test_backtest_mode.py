import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tradingagents.agents.utils import fundamental_data_tools
from tradingagents.simulation.runner import load_ratings
from web.api import runner, store
from web.api.backtest import backtest_dates


class BacktestModeTests(unittest.TestCase):
    def test_contamination_follows_cutoff(self):
        self.assertTrue(runner.is_contaminated("2026-01-05", None))
        self.assertTrue(runner.is_contaminated("2026-01-05", "2026-01-05"))
        self.assertFalse(runner.is_contaminated("2026-01-06", "2026-01-05"))

    def test_dates_step_through_range(self):
        self.assertEqual(backtest_dates("2026-01-01", "2026-01-20", 7), ["2026-01-01", "2026-01-08", "2026-01-15"])

    def test_live_fundamentals_blocked_in_backtest_mode(self):
        with mock.patch.object(fundamental_data_tools, "get_config", return_value={"backtest_mode": True}), \
                mock.patch.object(fundamental_data_tools, "route_to_vendor") as vendor:
            text = fundamental_data_tools.get_fundamentals.invoke({"ticker": "RY.TO", "curr_date": "2026-01-05"})
        vendor.assert_not_called()
        self.assertIn("backtest mode", text)

    def test_backtest_analyses_stay_out_of_forward_store(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(store, "ANALYSES", Path(tmp) / "analyses"), \
                mock.patch.object(store, "BACKTEST_ANALYSES", Path(tmp) / "backtest" / "analyses"):
            store.save_analysis({"ticker": "RY.TO", "trade_date": "2026-01-05", "rating": "BUY", "backtest": True})
            self.assertIsNone(store.get_analysis("RY.TO", "2026-01-05"))
            self.assertEqual(store.get_analysis("RY.TO", "2026-01-05", backtest=True)["rating"], "BUY")
            self.assertEqual(store.latest_analyses(), [])

    def test_simulation_drops_contaminated_unless_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "web" / "backtest" / "analyses" / "RY.TO"
            folder.mkdir(parents=True)
            for day, dirty in [("2026-01-05", True), ("2026-01-12", False)]:
                (folder / f"{day}.json").write_text(json.dumps(
                    {"ticker": "RY.TO", "trade_date": day, "rating": "BUY", "backtest": True, "contaminated": dirty}))
            config = {"results_dir": tmp}
            self.assertEqual([r.date for r in load_ratings(config, source="backtest")], ["2026-01-12"])
            self.assertEqual(len(load_ratings(config, source="backtest", include_contaminated=True)), 2)
            self.assertEqual(load_ratings(config), [])


if __name__ == "__main__":
    unittest.main()
