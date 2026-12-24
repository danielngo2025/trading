import tempfile
import unittest
from pathlib import Path
from unittest import mock

from web.api import universe

QUOTE = {"market_cap": 1, "price": 10.0, "change_pct": 0.0, "currency": "USD"}
YAHOO = {
    "AAPL": {"longName": "Apple Inc.", "quoteType": "EQUITY", "sector": "Technology"},
    "BRK-B": {"longName": "Berkshire Hathaway Inc.", "quoteType": "EQUITY"},
    "PNG.V": {"longName": "Kraken Robotics Inc.", "quoteType": "EQUITY"},
    "SPY": {"longName": "SPDR S&P 500 ETF", "quoteType": "ETF"},
}


class CustomTickerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        tsx = {"name": "S&P/TSX 60", "fetched_at": 0, "stocks": [{"ticker": "RY.TO", "rank": 1}]}
        for p in (
            mock.patch.object(universe, "CUSTOM", Path(folder.name) / "custom.json"),
            mock.patch.object(universe, "_tsx60", return_value=tsx),
            mock.patch.object(universe, "_quote", return_value=QUOTE),
            mock.patch.object(universe.yf, "Ticker", side_effect=lambda t: mock.Mock(info=YAHOO.get(t, {}))),
        ):
            p.start()
            self.addCleanup(p.stop)

    def tickers(self):
        return [s["ticker"] for s in universe.get_universe()["stocks"]]

    def test_us_stock_is_added_after_the_index(self):
        result = universe.add_ticker(" aapl ", "US")
        self.assertTrue(result["added"])
        row = result["universe"]["stocks"][-1]
        self.assertEqual((row["ticker"], row["rank"], row["custom"]), ("AAPL", 2, True))
        self.assertEqual(row["sector"], "Information Technology")

    def test_share_class_dot_becomes_a_hyphen(self):
        self.assertEqual(universe.add_ticker("BRK.B", "US")["ticker"], "BRK-B")

    def test_canadian_symbol_falls_back_to_the_venture_exchange(self):
        self.assertEqual(universe.add_ticker("PNG", "CA")["ticker"], "PNG.V")

    def test_typed_suffix_beats_the_chosen_market(self):
        self.assertEqual(universe.add_ticker("PNG.V", "US")["ticker"], "PNG.V")

    def test_known_tickers_are_not_added_twice(self):
        self.assertFalse(universe.add_ticker("RY", "CA")["added"])
        universe.add_ticker("AAPL", "US")
        self.assertFalse(universe.add_ticker("AAPL", "US")["added"])
        self.assertEqual(self.tickers(), ["RY.TO", "AAPL"])

    def test_bad_symbols_are_refused(self):
        with self.assertRaises(LookupError):
            universe.add_ticker("NOPE", "CA")
        for symbol in ("SPY", "../x", ".TO"):
            with self.assertRaises(ValueError):
                universe.add_ticker(symbol, "US")
        self.assertEqual(self.tickers(), ["RY.TO"])

    def test_remove_only_drops_added_tickers(self):
        universe.add_ticker("AAPL", "US")
        universe.remove_ticker("RY.TO")
        universe.remove_ticker("AAPL")
        self.assertEqual(self.tickers(), ["RY.TO"])


if __name__ == "__main__":
    unittest.main()
