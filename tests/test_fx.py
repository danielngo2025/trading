import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tradingagents.simulation.fx import currency_for, to_cad
from tradingagents.simulation.runner import run_simulation


def frame(opens, closes, days, dividends=0.0):
    return pd.DataFrame({"Open": opens, "Close": closes, "Dividends": dividends}, index=pd.DatetimeIndex(days), dtype=float)


DAYS = ["2026-01-05", "2026-01-06", "2026-01-07"]


class FxTests(unittest.TestCase):
    def test_currency_follows_the_suffix(self):
        self.assertEqual([currency_for(t) for t in ("RY.TO", "PNG.V", "AAPL", "BRK-B")], ["CAD", "CAD", "USD", "USD"])

    def test_missing_rate_day_uses_the_last_known_rate(self):
        rates = frame([1.4, 1.5], [1.4, 1.5], [DAYS[0], DAYS[2]])
        out = to_cad({"AAPL": frame([10] * 3, [10] * 3, DAYS, 1), "RY.TO": frame([10] * 3, [10] * 3, DAYS)}, rates)
        self.assertEqual(out["AAPL"]["Close"].tolist(), [14.0, 14.0, 15.0])
        self.assertEqual(out["AAPL"]["Dividends"].tolist(), [1.4, 1.4, 1.5])
        self.assertEqual(out["RY.TO"]["Close"].tolist(), [10.0] * 3)

    def test_refuses_to_value_us_stocks_without_a_rate(self):
        with self.assertRaises(RuntimeError):
            to_cad({"AAPL": frame([10], [10], DAYS[:1])}, None)

    def test_simulation_buys_and_values_us_stocks_in_cad(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "web" / "analyses" / "AAPL"
            folder.mkdir(parents=True)
            (folder / "a.json").write_text(json.dumps({"ticker": "AAPL", "trade_date": DAYS[0], "rating": "BUY"}))
            config = {"results_dir": tmp, "simulation": {"starting_cash": 1000, "cost_bps": 0}}
            report = run_simulation(config, prices={"AAPL": frame([10] * 3, [10] * 3, DAYS)},
                                    usd_cad=frame([1.25, 1.25, 1.5], [1.25, 1.25, 1.5], DAYS))
        self.assertEqual(report["positions"], {"AAPL": 80})
        self.assertAlmostEqual(report["strategy"]["final_equity"], 1200.0)


if __name__ == "__main__":
    unittest.main()
