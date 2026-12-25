import pytest

from tradingagents.agents.researchers.bear_researcher import create_bear_researcher
from tradingagents.agents.researchers.bull_researcher import create_bull_researcher
from tradingagents.agents.risk_mgmt.aggressive_debator import create_aggressive_debator
from tradingagents.agents.risk_mgmt.conservative_debator import create_conservative_debator
from tradingagents.agents.risk_mgmt.neutral_debator import create_neutral_debator
from tradingagents.agents.utils import agent_utils
from tradingagents.dataflows import stockstats_utils, y_finance


class FakeLLM:
    def invoke(self, prompt):
        self.prompt = prompt
        return type("Reply", (), {"content": "ok"})()


class NoMemory:
    def get_memories(self, *args, **kwargs):
        return []


def test_context_names_the_company_or_forbids_guessing(monkeypatch):
    assert "never guess" in agent_utils.build_instrument_context("WN.TO")
    monkeypatch.setattr(agent_utils, "company_name", lambda t: "George Weston Limited")
    assert "`WN.TO`, which is George Weston Limited" in agent_utils.build_instrument_context("WN.TO")


@pytest.mark.parametrize("create, args", [
    (create_bull_researcher, [NoMemory()]), (create_bear_researcher, [NoMemory()]),
    (create_aggressive_debator, []), (create_conservative_debator, []), (create_neutral_debator, [])])
def test_debaters_know_the_company(monkeypatch, create, args):
    monkeypatch.setattr(agent_utils, "company_name", lambda t: "George Weston Limited")
    llm = FakeLLM()
    reports = dict.fromkeys(("market_report", "sentiment_report", "news_report", "fundamentals_report",
                             "trader_investment_plan"), "")
    create(llm, *args)(reports | {"company_of_interest": "WN.TO", "investment_debate_state": {"count": 0},
                                  "risk_debate_state": {"count": 0}})
    assert "George Weston Limited" in llm.prompt


def test_failed_lookup_is_retried_and_a_name_is_kept(monkeypatch, tmp_path):
    monkeypatch.setattr(stockstats_utils, "_cache_path", lambda category, key: str(tmp_path / key))
    infos = [{}, {"longName": "Metro Inc."}]
    monkeypatch.setattr(y_finance.yf, "Ticker", lambda t: type("T", (), {"info": infos.pop(0)})())
    assert [y_finance.company_name("MRU.TO") for _ in range(3)] == [None, "Metro Inc.", "Metro Inc."]
