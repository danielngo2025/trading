"""Could random ratings have done as well? Deals the same ratings to random stocks and trades them the same way."""

import random
from dataclasses import replace

from tradingagents.simulation.ledger import Rating
from tradingagents.simulation.stats import PROMISING_PROB, REAL_PROB

SHUFFLES = 200


def shuffled(ratings: list[Rating], rng: random.Random) -> list[Rating]:
    """Same dates and same mix of ratings each date, but on other stocks."""
    names = sorted({r.ticker for r in ratings})
    # One order for every date: a stock's ratings repeat over time, and separate draws would make luck look smaller.
    place = {name: rng.random() for name in names}
    dates: dict[str, list[Rating]] = {}
    for r in ratings:
        dates.setdefault(r.date, []).append(r)
    out = []
    for same_day in dates.values():
        dealt = sorted(same_day, key=lambda r: place[r.ticker])
        out += [replace(r, rating=d.rating) for r, d in zip(sorted(same_day, key=lambda r: r.ticker), dealt)]
    return out


def challenge(picking: dict, ratings: list[Rating], picked_return, shuffles: int = SHUFFLES) -> dict:
    """Lower a good stock-picking verdict when shuffled ratings do as well; `picked_return` trades a list of ratings."""
    if picking["verdict"] not in ("edge looks real", "promising but unproven"):
        return picking  # already weak, and shuffling is slow
    rng = random.Random(0)  # same answer on every refresh
    results = [picked_return(shuffled(ratings, rng)) for _ in range(shuffles)]
    as_good = sum(r >= picking["total_return"] - 1e-9 for r in results)
    chance = (as_good + 1) / (shuffles + 1)
    verdict = picking["verdict"]
    if chance > 1 - PROMISING_PROB:
        verdict = "no evidence of edge"
    elif chance > 1 - REAL_PROB:
        verdict = "promising but unproven"
    reason = (f"Random ratings did as well in {as_good} of {shuffles} shuffles "
              f"(a real edge needs {1 - REAL_PROB:.1%} or less).")
    return {**picking, "verdict": verdict, "reasons": [*picking["reasons"], reason],
            "shuffle": {"shuffles": shuffles, "as_good": as_good, "average_return": sum(results) / shuffles}}
