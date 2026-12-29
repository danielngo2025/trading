import random
import unittest
from collections import Counter

from tradingagents.simulation.ledger import Rating
from tradingagents.simulation.shuffle import challenge, shuffled

LABELS = ["BUY", "HOLD", "HOLD", "SELL", "UNDERWEIGHT", "OVERWEIGHT"]
RATINGS = [Rating(f"T{i}.TO", day, label, day) for day in ("2026-01-05", "2026-01-12") for i, label in enumerate(LABELS)]


def picking(total, verdict="edge looks real"):
    return {"verdict": verdict, "total_return": total, "reasons": ["first"]}


class ShuffledTests(unittest.TestCase):
    def test_keeps_stocks_dates_and_the_mix_of_ratings(self):
        out = shuffled(RATINGS, random.Random(1))
        self.assertEqual({(r.ticker, r.fill_after) for r in out}, {(r.ticker, r.fill_after) for r in RATINGS})
        for day in ("2026-01-05", "2026-01-12"):
            self.assertEqual(Counter(r.rating for r in out if r.date == day), Counter(LABELS))
        self.assertNotEqual({(r.ticker, r.rating) for r in out}, {(r.ticker, r.rating) for r in RATINGS})

    def test_a_stock_keeps_the_same_stand_in_on_every_date(self):
        out = shuffled(RATINGS, random.Random(1))
        first, second = ({r.ticker: r.rating for r in out if r.date == day} for day in ("2026-01-05", "2026-01-12"))
        self.assertEqual(first, second)


class ChallengeTests(unittest.TestCase):
    def run_with(self, as_good, verdict="edge looks real"):
        returns = iter([0.02] * as_good + [0.0] * (100 - as_good))
        return challenge(picking(0.02, verdict), RATINGS, lambda _: next(returns), shuffles=100)

    def test_verdict_drops_as_luck_explains_more(self):
        self.assertEqual([self.run_with(n)["verdict"] for n in (0, 8, 40)],
                         ["edge looks real", "promising but unproven", "no evidence of edge"])

    def test_never_raises_a_verdict(self):
        self.assertEqual(self.run_with(0, "promising but unproven")["verdict"], "promising but unproven")

    def test_reports_how_often_luck_matched(self):
        got = self.run_with(8)
        self.assertEqual((got["shuffle"]["as_good"], got["reasons"][0]), (8, "first"))
        self.assertIn("8 of 100", got["reasons"][-1])

    def test_ratings_without_opinions_are_never_an_edge(self):
        holds = [Rating(f"T{i}.TO", "2026-01-05", "HOLD") for i in range(5)]
        got = challenge(picking(0.01), holds, lambda rs: 0.01 if all(r.rating == "HOLD" for r in rs) else 0, 50)
        self.assertEqual(got["verdict"], "no evidence of edge")

    def test_weak_verdicts_skip_the_shuffles(self):
        weak = picking(0.0, "no evidence of edge")
        self.assertIs(challenge(weak, RATINGS, lambda _: self.fail("should not trade")), weak)


if __name__ == "__main__":
    unittest.main()
