"""One trading pass: plan orders from the latest ratings, check limits, confirm, submit, journal."""

import json
import time
from pathlib import Path
from typing import Callable

from tradingagents.simulation.fx import currency_for
from tradingagents.simulation.runner import load_ratings, results_root
from tradingagents.trading.broker import Broker
from tradingagents.trading.orders import Order, halt_reason, latest_ratings, plan_orders

GATE_PASSED = "edge looks real"


def live_dir(config: dict) -> Path:
    return results_root(config) / "live"


def kill_switch_path(config: dict) -> Path:
    return live_dir(config) / "KILL"


def check_live_allowed(config: dict, live: bool, gate_verdict: str | None, ignore_gate: bool) -> str | None:
    """Why a live pass must not run, or None."""
    if not live:
        return None
    if not config["live"]["enabled"]:
        return "live trading is disabled: set DEFAULT_CONFIG['live']['enabled'] = True first"
    if gate_verdict != GATE_PASSED and not ignore_gate:
        return (f"the paper simulation verdict is '{gate_verdict}', not '{GATE_PASSED}'; "
                "pass --ignore-gate to trade live anyway")
    return None


def _journal(config: dict, entry: dict) -> None:
    path = live_dir(config) / "orders.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def trade_pass(broker: Broker, config: dict, account: str, submit: bool,
               approve: Callable[[Order], bool]) -> dict:
    """Plan and (optionally) send orders. `approve` is asked per order before it is sent."""
    sim, limits = config["simulation"], config["live"]
    ratings = latest_ratings(load_ratings(config))
    if not ratings:
        return {"halted": "no forward ratings saved yet", "orders": [], "notes": []}

    value = broker.net_liquidation()
    halted = halt_reason(broker.start_of_day_value(), value, limits, kill_switch_path(config).exists())
    if halted:
        return {"halted": halted, "orders": [], "notes": []}

    fx_rates = {}
    if any(currency_for(t) == "USD" for t in ratings):
        rate = broker.usd_cad()
        if rate:
            fx_rates["USD"] = rate
    orders, notes = plan_orders(ratings, broker.positions(sorted(ratings)), broker.prices(sorted(ratings)), value,
                                sim["rating_weights"], limits, sim.get("universe_size"), fx_rates)
    results = []
    for order in orders:
        status = "planned"
        if submit:
            if kill_switch_path(config).exists():
                notes.append("kill switch turned on mid-pass; stopped")
                break
            status = broker.place(order) if approve(order) else "declined"
            _journal(config, {"at": time.time(), "account": account, "status": status, **order.__dict__})
        results.append({**order.__dict__, "value": order.value, "status": status})
    return {"halted": None, "net_liquidation": value, "orders": results, "notes": notes}
