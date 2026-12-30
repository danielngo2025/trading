import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from cli.stock_lists import _extract_tickers
from web.api import universe

STOCKS = [
    {"ticker": "SMALL", "company": "Small", "sector": "Financials"},
    {"ticker": "BIG", "company": "Big", "sector": "Consumer Discretionary"},
]


def quote(ticker):
    return {"market_cap": 9 if ticker == "BIG" else 1, "price": 1.0, "change_pct": 0.0, "currency": "USD"}


class StockIndexTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.fetch = mock.Mock(return_value=STOCKS)
        for p in (
            mock.patch.object(universe, "ROOT", root),
            mock.patch.object(universe, "CUSTOM", root / "custom.json"),
            mock.patch.object(universe, "fetch_stock_list", self.fetch),
            mock.patch.object(universe, "_quote", side_effect=quote),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_each_index_is_ranked_and_cached_separately(self):
        data = universe.get_universe("sp100")
        universe.get_universe("sp100")
        self.assertEqual((data["name"], [s["ticker"] for s in data["stocks"]]), ("S&P 100", ["BIG", "SMALL"]))
        self.fetch.assert_called_once_with("S&P 100")
        universe.get_universe("nasdaq100")
        self.fetch.assert_called_with("NASDAQ-100")

    def test_sectors_share_one_set_of_names(self):
        self.assertEqual(universe.get_sectors(), {})
        universe.get_universe("sp100")
        self.assertEqual(universe.get_sectors(), {"BIG": "Consumer Cyclical", "SMALL": "Financial Services"})

    def test_failed_fetch_keeps_the_old_list(self):
        self.fetch.return_value = []
        with self.assertRaises(RuntimeError):
            universe.get_universe("sp100")
        self.fetch.return_value = STOCKS
        universe.get_universe("sp100")
        self.fetch.return_value = []
        self.assertEqual(len(universe.get_universe("sp100", refresh=True)["stocks"]), 2)

    def test_footnoted_sector_header_is_read(self):
        df = pd.DataFrame({"Ticker": ["ADBE"], "Company": ["Adobe Inc."], "ICB Industry[2]": ["Technology"]})
        self.assertEqual(_extract_tickers(df, ""), [{"ticker": "ADBE", "company": "Adobe Inc.", "sector": "Technology"}])


if __name__ == "__main__":
    unittest.main()
