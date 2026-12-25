from tradingagents.agents.utils.forecast import forecast_score, recent_center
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


def test_score_is_50_at_the_average_and_lines_up_with_the_rating_bands():
    scores = [forecast_score({"expected_pct": pct, "volatility_pct": 10.0}) for pct in (-3, -1.5, 0, 1.5, 3)]
    assert scores == [38.2, 44.0, 50.0, 56.0, 61.8]
    assert forecast_score(None) is None


def _forecast(pct):
    return {"rating": "HOLD", "expected_pct": pct, "volatility_pct": 10.0, "benchmark": "XIU.TO", "horizon_days": 63,
            "scenarios": {s: {"p": 33.0, "excess_pct": pct} for s in ("bull", "base", "bear")}}


def test_rerate_removes_a_lean_shared_by_every_stock(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ANALYSES", tmp_path)
    final = "**Rating: HOLD** — old\n\nFor this stock, Hold is within ±2.5%.\n\nBody\n\nMore"
    for i, pct in enumerate([-6, -3.5, *[-2] * 7, -0.5, 1]):  # averages -2.09
        store.save_analysis({"ticker": f"T{i}", "trade_date": "2026-12-23", "rating": "HOLD",
                             "forecast": _forecast(pct), "reports": {"final": final}})
    ratings = store.rerate("2026-12-23")
    assert [ratings[f"T{i}"] for i in (0, 1, 2, 9, 10)] == ["SELL", "HOLD", "HOLD", "OVERWEIGHT", "BUY"]
    saved = store.get_analysis("T10", "2026-12-23")
    assert saved["rating"] == "BUY" and saved["forecast"]["expected_pct"] == 1
    assert saved["reports"]["final"].startswith("**Rating: BUY**")
    assert saved["reports"]["final"].endswith("\n\nBody\n\nMore")
    assert store.rerate("2026-12-23") == ratings


def test_average_uses_only_each_stocks_newest_recent_forecast(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ANALYSES", tmp_path)
    for i in range(10):
        _save(f"T{i}", "2026-12-23", -2.0)
        _save(f"T{i}", "2026-12-18", 50.0)
        _save(f"T{i}", "2026-12-30", 50.0)
    assert recent_center(tmp_path, "2026-12-23") == -2.0


def test_too_few_forecasts_are_not_averaged(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ANALYSES", tmp_path)
    for i in range(9):
        _save(f"T{i}", "2026-12-23", -2.0)
    assert recent_center(tmp_path, "2026-12-23") == 0.0
