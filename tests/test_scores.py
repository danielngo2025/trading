from tradingagents.agents.utils.forecast import forecast_score
from web.api import store


def _save(ticker, trade_date, pct, sigma=10.0):
    store.save_analysis({"ticker": ticker, "trade_date": trade_date, "rating": "HOLD", "reports": {},
                         "forecast": None if pct is None else {"expected_pct": pct, "volatility_pct": sigma}})


def _ranks(tmp_path, monkeypatch, *saved):
    monkeypatch.setattr(store, "ANALYSES", tmp_path)
    for row in saved:
        _save(*row)
    return {a["ticker"]: a["forecast_rank"] for a in store.latest_analyses()}


def test_ranks_strongest_first_and_ties_share_a_rank(tmp_path, monkeypatch):
    ranks = _ranks(tmp_path, monkeypatch, ("A", "2026-12-23", -3.0), ("B", "2026-12-23", 0.0),
                   ("C", "2026-12-23", -3.0), ("D", "2026-12-23", -5.0))
    assert ranks == {"B": 1, "A": 2, "C": 2, "D": 4}


def test_stale_and_missing_forecasts_are_not_ranked(tmp_path, monkeypatch):
    ranks = _ranks(tmp_path, monkeypatch, ("OLD", "2026-12-15", 9.0), ("WEEK", "2026-12-16", 1.0),
                   ("NEW", "2026-12-23", 2.0), ("NONE", "2026-12-24", None))
    assert ranks == {"OLD": None, "WEEK": 2, "NEW": 1, "NONE": None}


def test_no_forecasts_at_all(tmp_path, monkeypatch):
    assert _ranks(tmp_path, monkeypatch, ("A", "2026-11-20", None)) == {"A": None}


def test_rank_follows_the_volatility_adjusted_score(tmp_path, monkeypatch):
    ranks = _ranks(tmp_path, monkeypatch, ("STEADY", "2026-12-23", -3.0, 5.0), ("JUMPY", "2026-12-23", -4.0, 25.0))
    assert ranks == {"JUMPY": 1, "STEADY": 2}


def test_score_is_50_at_the_index_and_lines_up_with_the_rating_bands():
    scores = [forecast_score({"expected_pct": pct, "volatility_pct": 10.0}) for pct in (-7.5, -2.5, 0, 2.5, 7.5)]
    assert scores == [22.7, 40.1, 50.0, 59.9, 77.3]
    assert forecast_score(None) is None
