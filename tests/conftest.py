import pytest


@pytest.fixture(autouse=True)
def no_company_lookup(monkeypatch):
    """Prompts look the company up on Yahoo; tests stay offline."""
    monkeypatch.setattr("tradingagents.agents.utils.agent_utils.company_name", lambda ticker: None)
