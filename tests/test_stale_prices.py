from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.dataflows import stockstats_utils as su
from tradingagents.graph import propagation
from web.api import runner


def _prices(monkeypatch, *days):
    frame = pd.DataFrame({"Date": pd.to_datetime(list(days)), "Close": [1.0] * len(days)})
    monkeypatch.setattr(su, "load_ohlcv", lambda *_: frame)


def test_accepts_a_holiday_weekend_gap(monkeypatch):
    _prices(monkeypatch, "2026-12-24")
    su.require_fresh_prices("RY.TO", "2026-12-24")
    su.require_fresh_prices("RY.TO", "2026-12-29")


def test_refuses_old_or_missing_history(monkeypatch):
    _prices(monkeypatch, "2026-11-27", "2026-11-30")
    with pytest.raises(ValueError, match="stop at 2026-11-30"):
        su.require_fresh_prices("BIP-UN.TO", "2026-12-23")
    _prices(monkeypatch)
    with pytest.raises(ValueError, match="No price history"):
        su.require_fresh_prices("GONE.TO", "2026-12-23")


def test_run_fails_the_stale_stock_before_any_agent_and_continues(monkeypatch):
    run = {"id": "r", "trade_date": "2026-12-23", "config": {}, "force": True, "stages": [],
           "items": [{"ticker": t, "status": "queued"} for t in ("BIP-UN.TO", "RY.TO")]}
    ends = {"BIP-UN.TO": "2026-11-30", "RY.TO": "2026-12-23"}
    monkeypatch.setattr(su, "load_ohlcv", lambda t, _: pd.DataFrame({"Date": pd.to_datetime([ends[t]])}))
    monkeypatch.setattr(propagation, "_last_trading_day", lambda d: d)
    monkeypatch.setattr(runner, "_resolve_trade_date", lambda d: d)
    monkeypatch.setattr(runner.store, "get_run", lambda _: run)
    monkeypatch.setattr(runner.store, "save_run", lambda _: None)
    monkeypatch.setattr(runner.store, "rerate", lambda *_: {})  # would rewrite the real saved ratings
    streamed = []

    def stream(state, **_):
        streamed.append(state["company_of_interest"])
        raise RuntimeError("agents reached")

    graph = SimpleNamespace(propagator=propagation.Propagator(), graph=SimpleNamespace(stream=stream))
    monkeypatch.setattr("tradingagents.graph.trading_graph.TradingAgentsGraph", lambda **_: graph)
    runner._execute("r")
    assert streamed == ["RY.TO"]
    assert [i["status"] for i in run["items"]] == ["failed", "failed"]
    assert "stop at 2026-11-30" in run["items"][0]["error"]
