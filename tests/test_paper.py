import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

from tradingagents.simulation.paper import PaperOrder, replay
from tradingagents.simulation.runner import MARKET_TZ
from web.api import paper, store


def frame(opens, closes, start="2026-01-05", dividends=None, splits=None):
    zeros = [0.0] * len(opens)
    return pd.DataFrame({"Open": opens, "Close": closes, "Dividends": dividends or zeros,
                         "Stock Splits": splits or zeros}, index=pd.bdate_range(start, periods=len(opens)))


def run(orders, aaa, index=None, cost_bps=0.0):
    index = index if index is not None else frame([10.0] * len(aaa), [10.0] * len(aaa))
    return replay(orders, {"AAA": aaa, "IDX": index}, lambda t: "IDX", 1000, cost_bps)


def buy(amount=500, after="2026-01-05", **kw):
    return PaperOrder("b", "AAA", "BUY", after, amount=amount, **kw)


def sell(shares, after, **kw):
    return PaperOrder("s", "AAA", "SELL", after, shares=shares, **kw)


class ReplayTests(unittest.TestCase):
    def test_waits_for_the_next_open_and_tracks_profit(self):
        res = run([buy()], frame([10, 20, 20], [10, 20, 30]))
        self.assertEqual((res["trades"][0]["date"], res["trades"][0]["shares"]), ("2026-01-06", 25))
        self.assertEqual([p["account"] for p in res["curve"]], [1000, 1250])
        self.assertEqual((res["pnl"], res["positions"][0]["pnl_pct"]), (250, 50))

    def test_pending_until_an_open_exists(self):
        res = run([buy()], frame([10], [10]))
        self.assertEqual((res["pending"], res["cash"], res["review"]), (["b"], 1000, None))

    def test_live_fill_uses_the_quoted_price(self):
        res = run([buy(price=25, index_price=10, filled_on="2026-01-05")], frame([10, 20], [30, 30]))
        self.assertEqual((res["trades"][0]["shares"], res["curve"][0]["account"]), (20, 1100))

    def test_partial_sell_books_gain_after_costs(self):
        res = run([buy(), sell(10, "2026-01-06")], frame([10, 10, 20], [10, 10, 20]), cost_bps=100)
        self.assertEqual(res["positions"][0]["shares"], 39)  # 49 bought: 50 would exceed the amount with costs
        self.assertAlmostEqual(res["realized"], 10 * 20 * 0.99 - 10 * 10 * 1.01)
        self.assertAlmostEqual(res["pnl"], res["realized"] + res["positions"][0]["pnl"], places=2)

    def test_index_comparison_puts_the_same_money_in_and_out(self):
        idx = frame([10, 10, 20, 20], [10, 10, 20, 40])
        res = run([buy(), sell(50, "2026-01-06")], frame([10] * 4, [10] * 4), idx)
        self.assertEqual((res["pnl"], res["index_pnl"]), (0, 500))

    def test_dividends_need_shares_held_before_the_day(self):
        res = run([buy()], frame([10] * 3, [10] * 3, dividends=[0, 5.0, 1.0]))
        self.assertEqual(res["dividends"], 50)

    def test_split_changes_no_value(self):
        # 2:1 on the 7th; Yahoo restates the earlier 20s as 10s.
        prices = frame([10] * 4, [10] * 4, splits=[0, 0, 2.0, 0])
        live = run([buy(price=20, index_price=10, filled_on="2026-01-06")], prices)
        queued = run([buy(), sell(5, "2026-01-06")], prices)
        self.assertEqual((live["positions"][0]["shares"], live["pnl"]), (50, 0))
        self.assertEqual((queued["positions"][0]["shares"], queued["pnl"]), (40, 0))

    def test_gap_above_the_amount_is_skipped_without_spending(self):
        res = run([buy(amount=15)], frame([10, 20], [10, 20]))
        self.assertEqual((len(res["skipped"]), res["cash"], res["trades"]), (1, 1000, []))

    def test_review_is_fixed_one_month_after_the_first_fill(self):
        flat = [10.0] * 40
        closes = [10.0] * 24 + [20.0] * 16
        res = run([buy()], frame(flat, closes))
        self.assertEqual((res["review"]["due"], res["review"]["pnl"]), ("2026-02-06", 500))
        early = run([buy()], frame(flat[:10], closes[:10]))
        self.assertIsNone(early["review"]["pnl"])


class AccountTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bars = 1
        self.quote = None
        rated = {"rating": "BUY", "trade_date": "2026-01-02", "company": "A Co"}
        for target, name, value in (
            (paper, "STATE", self.root / "paper.json"), (paper, "ARCHIVE", self.root / "archive"),
            (paper, "_last_minute", lambda symbol: self.quote),
            (paper, "fetch_prices", lambda symbols, start: {
                s: frame([10.0] * self.bars, [10.0] * self.bars) for s in symbols}),
            (store, "analysis_dates", lambda t: [] if t == "NEW.TO" else ["2026-01-02"]),
            (store, "get_analysis", lambda t, d: rated),
        ):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        paper._price_cache.clear()
        self.evening = datetime(2026, 1, 5, 18, 0, tzinfo=MARKET_TZ)
        self.midday = datetime(2026, 1, 5, 12, 0, tzinfo=MARKET_TZ)

    def place(self, *orders, now=None, market="CA"):
        return paper.place_orders([dict(ticker=t, side=s, **{"amount" if s == "BUY" else "shares": n})
                                   for t, s, n in orders], market, now or self.evening)

    def test_pending_buys_reserve_cash_and_can_be_cancelled(self):
        report = self.place(("A.TO", "BUY", 60_000))
        self.assertEqual((report["available_cash"], report["pending"][0]["rating"]), (40_000, "BUY"))
        with self.assertRaisesRegex(ValueError, "Not enough cash"):
            self.place(("B.TO", "BUY", 50_000))
        self.assertEqual(paper.cancel_order(report["pending"][0]["id"])["available_cash"], 100_000)

    def test_one_bad_order_places_none(self):
        for bad in (("A.TO", "BUY", 5), ("NEW.TO", "BUY", 100), ("A.TO", "SELL", 1)):
            with self.assertRaises(ValueError):
                self.place(("A.TO", "BUY", 100), bad)
        self.assertFalse(paper.STATE.exists())

    def test_fresh_quote_fills_now_and_an_old_one_waits(self):
        self.quote = (20.0, self.midday - timedelta(minutes=15))
        self.assertEqual(self.place(("A.TO", "BUY", 1000), now=self.midday)["trades"][0]["price"], 20)
        self.quote = (20.0, self.midday - timedelta(days=1))  # holiday: weekday hours, no trading
        self.assertEqual(len(self.place(("B.TO", "BUY", 1000), now=self.midday)["pending"]), 1)

    def test_us_quote_is_converted_to_cad(self):
        self.quote = (2.0, self.midday)
        self.assertEqual(self.place(("AAPL", "BUY", 100), now=self.midday, market="US")["trades"][0]["price"], 4)

    def test_cannot_cancel_after_the_fill_even_with_cached_prices(self):
        order = self.place(("A.TO", "BUY", 1000))["pending"][0]
        self.bars = 2
        with self.assertRaisesRegex(ValueError, "already traded"):
            paper.cancel_order(order["id"])

    def test_pending_sell_cannot_be_sold_twice(self):
        self.quote = (10.0, self.midday)
        shares = self.place(("A.TO", "BUY", 1001), now=self.midday)["positions"][0]["available"]
        self.place(("A.TO", "SELL", shares))
        with self.assertRaisesRegex(ValueError, "at most 0"):
            self.place(("A.TO", "SELL", 1))

    def test_markets_keep_separate_cash_and_trades(self):
        self.place(("A.TO", "BUY", 60_000))
        order = self.place(("AAPL", "BUY", 70_000), market="US")["pending"][0]
        self.assertEqual([paper.get_account(m)["available_cash"] for m in ("CA", "US")], [40_000, 30_000])
        with self.assertRaises(LookupError):
            paper.cancel_order(order["id"], "CA")
        paper.reset(5000, "US")
        self.assertEqual([paper.get_account(m)["available_cash"] for m in ("CA", "US")], [40_000, 5000])

    def test_a_stock_only_trades_in_its_own_market(self):
        for ticker, market in (("AAPL", "CA"), ("A.TO", "US")):
            with self.assertRaisesRegex(ValueError, "can't be bought"):
                self.place((ticker, "BUY", 100), market=market)

    def test_reset_archives_the_old_account(self):
        self.place(("A.TO", "BUY", 1000))
        self.assertEqual((paper.reset(5000)["equity"], len(list(paper.ARCHIVE.glob("*.json")))), (5000, 1))


if __name__ == "__main__":
    unittest.main()
