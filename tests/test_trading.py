import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.simulation.ledger import Rating
from tradingagents.trading.broker import IBKRBroker, ib_symbol
from tradingagents.trading.execute import check_live_allowed, kill_switch_path, trade_pass
from tradingagents.trading.orders import halt_reason, plan_orders

WEIGHTS = DEFAULT_CONFIG["simulation"]["rating_weights"]
LIMITS = {"max_position_pct": 1.0, "max_order_value": 1e9, "daily_loss_limit_pct": 0.02, "limit_slippage_bps": 0.0}


class FakeBroker:
    account = "DU123"

    def __init__(self, value=10_000.0, start=10_000.0, positions=None, prices=None, rate=None):
        self.value, self.start = value, start
        self.held = positions or {}
        self.quotes = prices or {}
        self.placed = []
        self.rate = rate

    def net_liquidation(self):
        return self.value

    def start_of_day_value(self):
        return self.start

    def positions(self, tickers):
        return dict(self.held)

    def prices(self, tickers):
        return {t: self.quotes[t] for t in tickers if t in self.quotes}

    def usd_cad(self):
        return self.rate

    def place(self, order):
        self.placed.append(order)
        return "1:Submitted"


def ratings(**by_ticker):
    return {t: Rating(t, "2026-12-11", r) for t, r in by_ticker.items()}


class PlanTests(unittest.TestCase):
    def test_sizes_like_the_simulation_and_sells_first(self):
        orders, _ = plan_orders(ratings(**{"A.TO": "BUY", "B.TO": "SELL"}), {"B.TO": 10},
                                {"A.TO": 10.0, "B.TO": 20.0}, 1000, WEIGHTS, LIMITS)
        self.assertEqual([(o.side, o.ticker, o.quantity) for o in orders], [("SELL", "B.TO", 10), ("BUY", "A.TO", 50)])

    def test_caps_position_and_order_value(self):
        limits = LIMITS | {"max_position_pct": 0.1, "max_order_value": 50.0}
        orders, notes = plan_orders(ratings(**{"A.TO": "BUY"}), {}, {"A.TO": 10.0}, 1000, WEIGHTS, limits)
        self.assertEqual(orders[0].quantity, 5)
        self.assertTrue(notes)

    def test_limit_price_gives_room_on_each_side(self):
        limits = LIMITS | {"limit_slippage_bps": 100}
        orders, _ = plan_orders(ratings(**{"A.TO": "BUY", "B.TO": "SELL"}), {"B.TO": 1},
                                {"A.TO": 10.0, "B.TO": 10.0}, 1000, WEIGHTS, limits)
        self.assertEqual({o.side: o.limit_price for o in orders}, {"SELL": 9.9, "BUY": 10.1})

    def test_us_stock_is_sized_and_capped_in_cad_with_a_usd_limit(self):
        rated, prices = ratings(AAPL="BUY"), {"AAPL": 100.0}
        order = plan_orders(rated, {}, prices, 1000, WEIGHTS, LIMITS, fx_rates={"USD": 1.4})[0][0]
        self.assertEqual((order.quantity, order.limit_price, order.currency), (7, 100.0, "USD"))
        self.assertAlmostEqual(order.value, 980.0)
        capped = plan_orders(rated, {}, prices, 1000, WEIGHTS, LIMITS | {"max_order_value": 500.0}, fx_rates={"USD": 1.4})
        self.assertEqual(capped[0][0].quantity, 3)

    def test_us_stock_without_a_rate_is_skipped(self):
        orders, notes = plan_orders(ratings(AAPL="BUY"), {}, {"AAPL": 100.0}, 1000, WEIGHTS, LIMITS)
        self.assertEqual(orders, [])
        self.assertIn("USD/CAD", notes[0])

    def test_halts_without_an_account_value(self):
        self.assertIn("no CAD account value", halt_reason(0, 0, LIMITS, False))

    def test_halts_on_kill_switch_or_daily_loss(self):
        self.assertIsNone(halt_reason(10_000, 9_900, LIMITS, False))
        self.assertIn("down", halt_reason(10_000, 9_800, LIMITS, False))
        self.assertIn("kill", halt_reason(10_000, 10_000, LIMITS, True))

    def test_symbols_use_the_brokers_spelling(self):
        self.assertEqual(ib_symbol("RY.TO"), ("RY", "TSE", "CAD"))
        self.assertEqual(ib_symbol("BIP-UN.TO"), ("BIP.UN", "TSE", "CAD"))
        self.assertEqual(ib_symbol("PNG.V"), ("PNG", "VENTURE", "CAD"))
        self.assertEqual(ib_symbol("BRK-B"), ("BRK B", "SMART", "USD"))


class FakeIB:
    """Knows two stocks; the account also holds an option on one of them."""
    ids = {"BRK B": 1, "CTC.A": 2}

    def __init__(self):
        self.priced = []

    def qualifyContracts(self, contract):
        contract.conId = self.ids.get(contract.symbol, 0)

    def positions(self, account):
        rows = [(1, "BRK B", 5), (99, "BRK B", 1), (2, "CTC.A", 7)]
        return [SimpleNamespace(contract=SimpleNamespace(conId=i, symbol=s), position=n) for i, s, n in rows]

    def reqMktData(self, contract, snapshot):
        self.priced.append(contract.symbol)
        return SimpleNamespace(marketPrice=lambda: 10.0, close=10.0)

    def sleep(self, seconds):
        pass


class IBKRBrokerTests(unittest.TestCase):
    def setUp(self):
        stock = lambda symbol, exchange, currency: SimpleNamespace(symbol=symbol, conId=0)
        patch = mock.patch.dict("sys.modules", ib_async=SimpleNamespace(Stock=stock))
        patch.start()
        self.addCleanup(patch.stop)
        self.broker = IBKRBroker.__new__(IBKRBroker)
        self.broker.ib, self.broker.account, self.broker._contracts = FakeIB(), "DU123", {}

    def test_share_classes_already_held_are_found(self):
        self.assertEqual(self.broker.positions(["BRK-B", "CTC-A.TO", "NOPE"]), {"BRK-B": 5, "CTC-A.TO": 7})

    def test_unrecognised_ticker_is_never_priced(self):
        self.assertEqual(self.broker.prices(["BRK-B", "NOPE"]), {"BRK-B": 10.0})
        self.assertEqual(self.broker.ib.priced, ["BRK B"])


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        folder = Path(self.tmp.name) / "web" / "analyses" / "A.TO"
        folder.mkdir(parents=True)
        (folder / "2026-12-11.json").write_text(json.dumps({"ticker": "A.TO", "trade_date": "2026-12-11", "rating": "BUY"}))
        self.config = DEFAULT_CONFIG | {"results_dir": self.tmp.name}

    def test_dry_run_places_nothing(self):
        broker = FakeBroker(prices={"A.TO": 10.0})
        result = trade_pass(broker, self.config, "paper", submit=False, approve=lambda o: True)
        self.assertEqual(result["orders"][0]["status"], "planned")
        self.assertEqual(broker.placed, [])

    def test_us_ratings_use_the_brokers_rate(self):
        folder = Path(self.tmp.name) / "web" / "analyses" / "AAPL"
        folder.mkdir()
        (folder / "2026-12-11.json").write_text(json.dumps({"ticker": "AAPL", "trade_date": "2026-12-11", "rating": "BUY"}))
        broker = FakeBroker(prices={"AAPL": 100.0}, rate=1.25)
        order = trade_pass(broker, self.config, "paper", submit=False, approve=lambda o: True)["orders"][0]
        self.assertEqual(order["quantity"], 8)  # 10% cap = 1,000 CAD = 800 USD
        self.assertAlmostEqual(order["value"], 1002.0)  # at the 100.20 limit

    def test_submit_asks_and_journals_each_order(self):
        broker = FakeBroker(prices={"A.TO": 10.0})
        result = trade_pass(broker, self.config, "paper", submit=True, approve=lambda o: False)
        self.assertEqual(result["orders"][0]["status"], "declined")
        self.assertEqual(broker.placed, [])
        trade_pass(broker, self.config, "paper", submit=True, approve=lambda o: True)
        self.assertEqual(len(broker.placed), 1)
        journal = (Path(self.tmp.name) / "live" / "orders.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["status"] for line in journal], ["declined", "1:Submitted"])

    def test_kill_switch_stops_everything(self):
        kill_switch_path(self.config).parent.mkdir(parents=True)
        kill_switch_path(self.config).touch()
        broker = FakeBroker(prices={"A.TO": 10.0})
        result = trade_pass(broker, self.config, "paper", submit=True, approve=lambda o: True)
        self.assertIn("kill", result["halted"])
        self.assertEqual(broker.placed, [])

    def test_live_needs_config_and_gate(self):
        off = DEFAULT_CONFIG | {"live": DEFAULT_CONFIG["live"] | {"enabled": False}}
        on = DEFAULT_CONFIG | {"live": DEFAULT_CONFIG["live"] | {"enabled": True}}
        self.assertIsNone(check_live_allowed(off, False, None, False))
        self.assertIn("disabled", check_live_allowed(off, True, "edge looks real", False))
        self.assertIn("ignore-gate", check_live_allowed(on, True, "promising but unproven", False))
        self.assertIsNone(check_live_allowed(on, True, "promising but unproven", True))
        self.assertIsNone(check_live_allowed(on, True, "edge looks real", False))


if __name__ == "__main__":
    unittest.main()
