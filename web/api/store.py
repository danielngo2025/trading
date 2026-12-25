"""JSON-file storage for web runs and per-ticker analyses."""

import json
import threading
import time
from datetime import date
from pathlib import Path

from tradingagents.agents.utils.forecast import RECENT_DAYS, forecast_score, recenter, recent_center, replace_header
from tradingagents.default_config import DEFAULT_CONFIG
from web.api.quality import data_warnings

ROOT = Path(DEFAULT_CONFIG["results_dir"]).resolve() / "web"
ANALYSES = ROOT / "analyses"
# Past-date runs live apart so they never show up as current ratings in the UI or forward simulation.
BACKTEST_ANALYSES = ROOT / "backtest" / "analyses"
RUNS = ROOT / "runs"

_lock = threading.Lock()


def _safe(ticker: str) -> str:
    # Tickers like BIP.UN.TO are fine as dir names; guard only against path tricks.
    return ticker.replace("/", "_").replace("..", "_")


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with _lock:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _analyses(backtest: bool) -> Path:
    return BACKTEST_ANALYSES if backtest else ANALYSES


def save_analysis(analysis: dict) -> None:
    root = _analyses(analysis.get("backtest", False))
    path = root / _safe(analysis["ticker"]) / f"{analysis['trade_date']}.json"
    old = _read(path)
    # Keep what a re-run replaces, so the simulation trades what was believed at the time.
    if old and not old.get("backtest") and any(old.get(k) != analysis.get(k) for k in ("rating", "created_at")):
        saved_at = old.get("rated_at") or old.get("created_at") or 0
        _write(root.with_name("superseded") / path.parent.name / f"{path.stem}-{int(saved_at * 1000)}.json", old)
    _write(path, analysis)


def get_analysis(ticker: str, trade_date: str, backtest: bool = False) -> dict | None:
    return _read(_analyses(backtest) / _safe(ticker) / f"{trade_date}.json")


def analysis_dates(ticker: str, backtest: bool = False) -> list[str]:
    folder = _analyses(backtest) / _safe(ticker)
    if not folder.exists():
        return []
    return sorted((p.stem for p in folder.glob("*.json")), reverse=True)


def rerate(trade_date: str, backtest: bool = False) -> dict[str, str]:
    """Rate every forecast made for `trade_date` against one shared average; returns the rating per ticker."""
    center, out = recent_center(_analyses(backtest), trade_date), {}
    for path in _analyses(backtest).glob(f"*/{trade_date}.json"):
        analysis = _read(path)
        if (analysis.get("forecast") or {}).get("expected_pct") is None:
            continue
        forecast = analysis["forecast"] = recenter(analysis["forecast"], center)
        if analysis["rating"] != forecast["rating"]:
            analysis["rated_at"] = time.time()  # the new rating wasn't known when the analysis was made
        analysis["rating"] = out[analysis["ticker"]] = forecast["rating"]
        reports = analysis.get("reports") or {}
        if reports.get("final"):
            reports["final"] = replace_header(reports["final"], forecast)
        save_analysis(analysis)
    return out


def _add_scores(summaries: list[dict]) -> None:
    dates = []
    for s in summaries:
        s["score"] = forecast_score(s.get("forecast"))
        if s["score"] is not None:
            dates.append(date.fromisoformat(s["trade_date"]))
    newest = max(dates, default=None)
    current = {s["ticker"]: s["score"] for s in summaries if s["score"] is not None
               and (newest - date.fromisoformat(s["trade_date"])).days <= RECENT_DAYS}
    for s in summaries:
        mine = current.get(s["ticker"])
        s["forecast_rank"] = None if mine is None else 1 + sum(v > mine for v in current.values())


def latest_analyses() -> list[dict]:
    """Newest analysis per ticker, without the long report bodies."""
    out = []
    if not ANALYSES.exists():
        return out
    for folder in ANALYSES.iterdir():
        dates = analysis_dates(folder.name)
        if not dates:
            continue
        full = get_analysis(folder.name, dates[0])
        if full:
            summary = {k: v for k, v in full.items() if k != "reports"}
            summary["warnings"] = data_warnings(full.get("reports") or {}, (full.get("quote") or {}).get("price"))
            summary["history"] = [
                {"trade_date": d, "rating": (get_analysis(folder.name, d) or {}).get("rating")}
                for d in dates[:6]
            ]
            out.append(summary)
    _add_scores(out)
    return out


def save_run(run: dict) -> None:
    _write(RUNS / f"{run['id']}.json", run)


def get_run(run_id: str) -> dict | None:
    return _read(RUNS / f"{run_id}.json")


def list_runs() -> list[dict]:
    if not RUNS.exists():
        return []
    runs = [r for r in (_read(p) for p in RUNS.glob("*.json")) if r]
    return sorted(runs, key=lambda r: r["created_at"], reverse=True)
