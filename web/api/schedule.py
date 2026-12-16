"""Weekly re-rate of the tracked TSX tickers, so the paper simulation keeps getting fresh ratings."""

import logging
import threading
import time
from datetime import datetime, timedelta

from web.api import runner, store
from web.api.watch import TSX_TZ

log = logging.getLogger(__name__)

STATE = store.ROOT / "schedule.json"
DEFAULT_SETTINGS = {
    "enabled": True,
    "weekday": 4,  # Friday; after the close so fills land on Monday's open
    "hour": 18,  # Toronto time
    "quick": False,  # full risk debate: this is the rating the simulation trades
    "tickers": [],  # empty = every ticker the web app has rated
}
_lock = threading.Lock()


def _load() -> dict:
    state = store._read(STATE) or {}
    state["settings"] = DEFAULT_SETTINGS | state.get("settings", {})
    return state


def _week(moment: datetime) -> str:
    year, week, _ = moment.isocalendar()
    return f"{year}-W{week:02d}"


def due_at(now: datetime, settings: dict) -> datetime:
    """This week's slot; a missed slot stays due until the week ends."""
    monday = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    return monday + timedelta(days=settings["weekday"], hours=settings["hour"])


def next_due(now: datetime, state: dict) -> datetime:
    slot = due_at(now, state["settings"])
    return slot + timedelta(days=7) if state.get("last_week") == _week(now) else slot


def _tickers(settings: dict) -> list[dict]:
    if settings["tickers"]:
        return [{"ticker": t} for t in settings["tickers"]]
    return [{"ticker": a["ticker"], "company": a.get("company")} for a in store.latest_analyses()]


def _start(state: dict, now: datetime) -> dict | None:
    tickers = _tickers(state["settings"])
    if not tickers:
        return None
    run = runner.create_run(tickers, None, state["settings"]["quick"])
    state.update(last_week=_week(now), last_run_id=run["id"], last_run_at=time.time())
    return run


def get_state() -> dict:
    with _lock:
        state = _load()
    now = datetime.now(TSX_TZ)
    return {**state, "next_due": next_due(now, state).isoformat(), "tickers_now": [t["ticker"] for t in _tickers(state["settings"])]}


def update_settings(changes: dict) -> dict:
    with _lock:
        state = _load()
        state["settings"] |= {k: v for k, v in changes.items() if k in DEFAULT_SETTINGS}
        store._write(STATE, state)
    return get_state()


def run_now() -> dict | None:
    with _lock:
        state = _load()
        run = _start(state, datetime.now(TSX_TZ))
        store._write(STATE, state)
    return run


def tick(now: datetime | None = None) -> dict | None:
    now = now or datetime.now(TSX_TZ)
    with _lock:
        state = _load()
        busy = any(r["status"] in ("queued", "running") for r in store.list_runs())
        if not state["settings"]["enabled"] or busy or state.get("last_week") == _week(now) \
                or now < due_at(now, state["settings"]):
            return None
        run = _start(state, now)
        store._write(STATE, state)
    return run


def _loop() -> None:
    while True:
        try:
            tick()
        except Exception:
            log.exception("Weekly schedule tick failed")
        time.sleep(300)


def start_scheduler() -> None:
    threading.Thread(target=_loop, daemon=True, name="ta-schedule").start()
