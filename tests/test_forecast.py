import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.trader.trader import create_trader
from tradingagents.agents.utils import forecast as fc
from tradingagents.graph.signal_processing import SignalProcessor

CUTOFFS = {"hold_pct": 3.0, "strong_pct": 9.0}
LOAD = "tradingagents.agents.utils.forecast.load_ohlcv"


def line(bull=10, base=0, bear=-10, p=(25, 50, 25)):
    return json.dumps({s: {"p": q, "excess_pct": x} for s, q, x in zip(fc.SCENARIOS, p, (bull, base, bear))})


def ohlcv(returns):
    dates = pd.bdate_range("2026-01-05", periods=len(returns))
    return pd.DataFrame({"Date": dates, "Close": 100 * np.cumprod(1 + np.asarray(returns))})


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("Reply", (), {"content": self.replies.pop(0)})()


class NoMemory:
    def get_memories(self, *args, **kwargs):
        return []


class RateTests(unittest.TestCase):
    def test_every_rating_is_reachable_and_symmetric(self):
        got = [fc.rate(x, CUTOFFS) for x in (9, 8.9, 3, 2.9, 0, -2.9, -3, -8.9, -9)]
        self.assertEqual(got, ["BUY", "OVERWEIGHT", "OVERWEIGHT", "HOLD", "HOLD", "HOLD",
                               "UNDERWEIGHT", "UNDERWEIGHT", "SELL"])

    def test_cutoffs_scale_with_volatility_against_the_index(self):
        noise = np.random.default_rng(1).normal(0, 0.01, 200)
        frames = {"CALM.TO": ohlcv(noise), "WILD.TO": ohlcv(noise * 3), "XIU.TO": ohlcv(np.zeros(200))}
        with patch(LOAD, side_effect=lambda s, d: frames[s]):
            calm, wild = (fc.rating_cutoffs(t, "2026-12-17") for t in ("CALM.TO", "WILD.TO"))
        self.assertAlmostEqual(wild["hold_pct"] / calm["hold_pct"], 3, places=1)
        self.assertFalse(calm["volatility_estimated"])

    def test_missing_history_uses_the_flagged_fallback(self):
        with patch(LOAD, side_effect=RuntimeError("offline")):
            cut = fc.rating_cutoffs("NEW.TO", "2026-12-17")
        self.assertTrue(cut["volatility_estimated"])
        self.assertEqual((cut["hold_pct"], cut["strong_pct"]), (1.8, 3.6))


class ParseTests(unittest.TestCase):
    def test_reads_the_last_line_and_drops_it_from_the_report(self):
        for text in (f"View {{x}}\n\n{line()}", f"View {{x}}\n```json\n{line()}\n```"):
            data, body = fc.parse_forecast(text)
            self.assertEqual(data["bull"], {"p": 25.0, "excess_pct": 10.0})
            self.assertEqual(body, "View {x}")

    def test_rejects_forecasts_that_do_not_add_up(self):
        for bad in ("no json", line(p=(50, 50, 50)), line(bull=-20), '{"bull": 1}', line(bull=float("nan"))):
            self.assertIsNone(fc.parse_forecast(bad)[0])


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.center = patch.object(fc, "recent_center", return_value=0.0)
        for patcher in (patch(LOAD, side_effect=RuntimeError("offline")), self.center):
            patcher.start()
            self.addCleanup(patcher.stop)
        risk = dict.fromkeys(("history", "aggressive_history", "conservative_history", "neutral_history",
                              "current_aggressive_response", "current_conservative_response",
                              "current_neutral_response"), "") | {"count": 3}
        self.state = dict.fromkeys(("market_report", "news_report", "fundamentals_report", "sentiment_report",
                                    "investment_plan", "trader_investment_plan"), "") | {
            "company_of_interest": "A.TO", "trade_date": "2026-12-17", "risk_debate_state": risk,
            "investment_debate_state": {"history": "", "count": 2}}

    def test_saved_rating_is_the_computed_one(self):
        llm = FakeLLM(f"I would Sell this.\n{line(bull=20, base=12, bear=0)}")
        out = create_portfolio_manager(llm, NoMemory())(self.state)
        self.assertEqual(out["forecast"]["rating"], "BUY")
        self.assertEqual(out["forecast"]["expected_pct"], 11.0)
        # No LLM: a computed rating must never go back through extraction.
        self.assertEqual(SignalProcessor(None).process_signal(out["final_trade_decision"]), "BUY")

    def test_rating_and_report_use_the_gap_to_the_average(self):
        with patch.object(fc, "recent_center", return_value=-2.5):
            out = create_portfolio_manager(FakeLLM(f"View\n{line()}"), NoMemory())(self.state)
        self.assertEqual((out["forecast"]["rating"], out["forecast"]["expected_pct"]), ("OVERWEIGHT", 0.0))
        self.assertIn("recent average forecast (-2.5%)", out["final_trade_decision"])

    def test_retries_once_then_reports_unknown(self):
        out = create_portfolio_manager(FakeLLM("oops", f"View\n{line()}"), NoMemory())(self.state)
        self.assertEqual(out["forecast"]["rating"], "HOLD")
        out = create_portfolio_manager(FakeLLM("Buy", "Buy"), NoMemory())(self.state)
        self.assertEqual(out["forecast"], {})
        self.assertEqual(SignalProcessor(None).process_signal(out["final_trade_decision"]), "UNKNOWN")

    def test_research_manager_passes_on_the_computed_rating(self):
        out = create_research_manager(FakeLLM(*[f"View\n{line()}"] * 2), NoMemory())(self.state)
        self.assertTrue(out["investment_plan"].startswith("**Rating: HOLD**"))

    def test_research_manager_averages_both_reading_orders(self):
        class LastWordWins:
            def invoke(self, prompt):
                up = prompt.rindex("BULLCASE") > prompt.rindex("BEARCASE")
                move = 6 if up else -2
                return type("Reply", (), {"content": f"View\n{line(move, move, move)}"})()

        self.state["investment_debate_state"] |= {"bull_history": "BULLCASE", "bear_history": "BEARCASE"}
        plan = create_research_manager(LastWordWins(), NoMemory())(self.state)["investment_plan"]
        self.assertIn("expected +2.0%", plan)
        self.assertIn("Bull case read first (-2.0%)", plan)
        self.assertIn("Bear case read first (+6.0%)", plan)

    def test_averaged_scenarios_keep_the_expected_return(self):
        merged = fc._average([fc.parse_forecast(line(p=(20, 50, 30)))[0], fc.parse_forecast(line(20, 5, -5, (41, 40, 20)))[0]])
        self.assertAlmostEqual(sum(v["p"] for v in merged.values()), 100, places=1)
        self.assertAlmostEqual(fc._expected(merged), (-1 + (820 + 200 - 100) / 101) / 2, places=1)

    def test_trader_cannot_change_the_rating(self):
        self.state["investment_plan"] = "**Rating: HOLD** — expected -3.5%"
        out = create_trader(FakeLLM("I would trim."), NoMemory())(self.state)
        self.assertTrue(out["trader_investment_plan"].endswith("FINAL TRANSACTION PROPOSAL: **HOLD**"))

    def test_older_decisions_still_use_extraction(self):
        self.assertEqual(SignalProcessor(FakeLLM("SELL")).process_signal("## Rating: Sell"), "SELL")


if __name__ == "__main__":
    unittest.main()
