from unittest import mock

import pytest

from tradingagents.dataflows import interface, lookahead, yfinance_news
from web.api import runner

DAY = "2026-03-04"


@pytest.fixture
def backtest():
    config = {"backtest_mode": True, "backtest_date": DAY}
    with mock.patch.object(lookahead, "get_config", return_value=config), \
            mock.patch.object(yfinance_news, "get_config", return_value=config):
        yield


@pytest.mark.parametrize("method,args,expected", [
    ("get_stock_data", ("RY.TO", "2026-01-01", "2026-12-24"), ("RY.TO", "2026-01-01", DAY)),
    ("get_stock_data", ("RY.TO", "2026-01-01", "2026-02-01"), ("RY.TO", "2026-01-01", "2026-02-01")),
    ("get_indicators", ("RY.TO", "rsi", "2026-12-24", 30), ("RY.TO", "rsi", DAY, 30)),
    ("get_news", ("RY.TO", "2026-02-25", "2026-12-24"), ("RY.TO", "2026-02-25", DAY)),
    ("get_income_statement", ("RY.TO", "quarterly", None), ("RY.TO", "quarterly", "2026-01-03")),
    ("get_balance_sheet", ("RY.TO", "annual", DAY), ("RY.TO", "annual", "2025-12-04")),
])
def test_requests_stop_at_the_backtest_date(backtest, method, args, expected):
    assert lookahead.limit_to_backtest_date(method, args) == (expected, None)


def test_current_only_sources_are_never_called(backtest):
    with mock.patch.dict(interface.VENDOR_METHODS["get_global_news"], {"yfinance": mock.Mock(side_effect=AssertionError)}):
        assert "Unavailable in backtest mode" in interface.route_to_vendor("get_global_news", "2026-03-04", 7, 5)


def test_live_runs_are_untouched():
    args = ("RY.TO", "2026-01-01", "2026-12-24")
    with mock.patch.object(lookahead, "get_config", return_value={"backtest_mode": False}):
        assert lookahead.limit_to_backtest_date("get_stock_data", args) == (args, None)


def test_undated_stock_news_is_dropped(backtest):
    articles = [{"title": "No date"}, {"content": {"title": "Dated", "pubDate": "2026-03-03T12:00:00Z"}}]
    with mock.patch.object(yfinance_news.yf, "Ticker") as ticker, \
            mock.patch.object(yfinance_news, "cached_fetch", side_effect=lambda c, k, fetch: fetch()):
        ticker.return_value.get_news.return_value = articles
        text = yfinance_news.get_news_yfinance("RY.TO", "2026-02-25", DAY)
    assert "Dated" in text and "No date" not in text


def test_backtest_runs_carry_their_date():
    with mock.patch.object(runner.store, "save_run"):
        run = runner.create_run([{"ticker": "RY.TO"}], DAY, True, backtest=True, enqueue=False,
                                knowledge_cutoff="2026-01-31")
        live = runner.create_run([{"ticker": "RY.TO"}], DAY, True, enqueue=False)
    assert (runner.full_config(run)["backtest_date"], runner.full_config(live)["backtest_date"]) == (DAY, None)
    assert run["config"]["knowledge_cutoff"] == "2026-01-31"
