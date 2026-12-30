"""HTTP API for the TradingAgents web UI. Run: uv run python -m web.api.server"""

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from tradingagents.agents.utils.forecast import forecast_score
from tradingagents.simulation.runner import run_simulation
from web.api import market, models, paper, runner, schedule, store, watch
from web.api.explain import thesis_factors
from web.api.quality import data_warnings
from web.api.universe import DEFAULT_INDEX, add_ticker, get_sectors, get_universe, remove_ticker

load_dotenv()

UI_DIST = Path(__file__).resolve().parent.parent / "ui" / "dist"

IndexKey = Literal["tsx60", "nasdaq100", "sp100"]
MarketKey = Literal["CA", "US"]
MAX_BATCH = 200  # room for a whole 100-stock index plus added tickers


@asynccontextmanager
async def lifespan(_: FastAPI):
    runner.start_worker()
    watch.start_watcher()
    schedule.start_scheduler()
    yield


app = FastAPI(title="TradingAgents", lifespan=lifespan)


class NewTicker(BaseModel):
    symbol: str = Field(min_length=1, max_length=20)
    market: MarketKey
    index: IndexKey = DEFAULT_INDEX


class RunTicker(BaseModel):
    ticker: str
    company: str | None = None


class RunRequest(BaseModel):
    tickers: list[RunTicker] = Field(min_length=1, max_length=MAX_BATCH)
    trade_date: str | None = None
    quick: bool = False
    provider: str | None = None
    deep_model: str | None = None
    quick_model: str | None = None
    force: bool = False
    reuse_fundamentals: bool = True


class WatchSettings(BaseModel):
    enabled: bool | None = None
    auto: bool | None = None
    interval_min: int | None = Field(None, ge=5, le=240)
    move_pct: float | None = Field(None, gt=0, le=50)
    max_reruns_per_day: int | None = Field(None, ge=0, le=20)
    quick: bool | None = None


class ScheduleSettings(BaseModel):
    enabled: bool | None = None
    weekday: int | None = Field(None, ge=0, le=6)
    hour: int | None = Field(None, ge=0, le=23)
    quick: bool | None = None
    tickers: list[str] | None = None


class WatchLevels(BaseModel):
    above: float | None = Field(None, gt=0)
    below: float | None = Field(None, gt=0)


class PaperOrderRequest(BaseModel):
    ticker: str = Field(min_length=1, max_length=20)
    side: Literal["BUY", "SELL"]
    amount: float | None = Field(None, gt=0, allow_inf_nan=False)  # CAD, for buys
    shares: float | None = Field(None, gt=0, allow_inf_nan=False)  # for sells


class PaperOrders(BaseModel):
    orders: list[PaperOrderRequest] = Field(min_length=1, max_length=MAX_BATCH)
    market: MarketKey = "CA"


class PaperReset(BaseModel):
    market: MarketKey = "CA"
    starting_cash: float = Field(ge=100, le=100_000_000, allow_inf_nan=False)


@app.get("/api/universe")
def universe(index: IndexKey = DEFAULT_INDEX, refresh: bool = False):
    try:
        return get_universe(index, refresh)
    except RuntimeError as exc:
        raise HTTPException(502, str(exc))


@app.get("/api/sectors")
def sectors():
    return get_sectors()


@app.post("/api/universe/tickers")
def universe_add(body: NewTicker):
    try:
        return add_ticker(body.symbol, body.market, body.index)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Could not look up {body.symbol}: {exc}")


@app.delete("/api/universe/tickers/{ticker}")
def universe_remove(ticker: str, index: IndexKey = DEFAULT_INDEX):
    return remove_ticker(ticker, index)


@app.get("/api/models")
def list_models():
    return models.list_models()


@app.get("/api/analyses")
def analyses():
    return {"analyses": store.latest_analyses()}


@app.get("/api/analyses/{ticker}")
def analysis(ticker: str, date: str | None = None):
    dates = store.analysis_dates(ticker)
    if not dates:
        raise HTTPException(404, f"No analysis for {ticker}")
    found = store.get_analysis(ticker, date or dates[0])
    if not found:
        raise HTTPException(404, f"No analysis for {ticker} on {date}")
    reports = found.get("reports") or {}
    return {**found, "dates": dates, "warnings": data_warnings(reports, (found.get("quote") or {}).get("price")),
            "score": forecast_score(found.get("forecast")), "factors": thesis_factors(reports.get("final") or "")}


@app.get("/api/market/{ticker}")
def market_data(ticker: str):
    try:
        return {**market.chart(ticker), "events": market.events(ticker)}
    except Exception as exc:
        raise HTTPException(502, f"Could not load market data for {ticker}: {exc}")


@app.get("/api/runs")
def runs():
    return {"runs": store.list_runs()[:30]}


@app.get("/api/runs/{run_id}")
def run(run_id: str):
    found = store.get_run(run_id)
    if not found:
        raise HTTPException(404, "Run not found")
    return found


@app.post("/api/runs")
def create_run(body: RunRequest):
    active = [r for r in store.list_runs() if r["status"] in ("queued", "running")]
    if active:
        raise HTTPException(409, f"Run {active[0]['id']} is still in progress")
    if body.provider:
        default = models.list_models()["default"]
        error = models.validate(body.provider, body.deep_model or default["deep"], body.quick_model or default["quick"])
        if error:
            raise HTTPException(400, error)
    return runner.create_run(
        [t.model_dump() for t in body.tickers], body.trade_date, body.quick,
        provider=body.provider, deep_model=body.deep_model, quick_model=body.quick_model,
        force=body.force, reuse_fundamentals=body.reuse_fundamentals,
    )


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    found = runner.cancel_run(run_id)
    if not found:
        raise HTTPException(404, "Run not found")
    return found


@app.get("/api/watch")
def watch_state():
    return watch.get_state()


@app.put("/api/watch/settings")
def watch_settings(body: WatchSettings):
    return watch.update_settings(body.model_dump(exclude_none=True))


@app.put("/api/watch/levels/{ticker}")
def watch_levels(ticker: str, body: WatchLevels):
    watch.set_levels(ticker, body.above, body.below)
    return watch.get_state()


@app.post("/api/watch/seen")
def watch_seen(event_id: str | None = None):
    watch.mark_seen(event_id)
    return {"ok": True}


@app.post("/api/watch/events/{event_id}/rerun")
def watch_rerun(event_id: str):
    event = watch.rerun(event_id)
    if not event:
        raise HTTPException(404, "Alert not found")
    return event


@app.post("/api/watch/check")
def watch_check():
    watch.check_now()
    return {"ok": True}


SIM_TTL = 15 * 60
_sim_cache: dict[tuple, tuple[float, dict]] = {}
_sim_lock = threading.Lock()


@app.get("/api/simulation")
def simulation(source: str = "forward", include_contaminated: bool = False, refresh: bool = False):
    if source not in ("forward", "backtest"):
        raise HTTPException(400, "source must be forward or backtest")
    key = (source, include_contaminated)
    hit = _sim_cache.get(key)
    if hit and not refresh and time.time() - hit[0] < SIM_TTL:
        return hit[1]
    with _sim_lock:  # price fetches are slow; one rebuild at a time
        try:
            report = run_simulation(source=source, include_contaminated=include_contaminated)
        except Exception as exc:
            raise HTTPException(502, f"Simulation failed: {exc}")
        _sim_cache[key] = (time.time(), report)
    return report


def _paper(action, *args):
    try:
        return action(*args)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except LookupError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Could not price the paper account: {exc}")


@app.get("/api/paper")
def paper_account(market: MarketKey = "CA", refresh: bool = False):
    return _paper(paper.get_account, market, refresh)


@app.post("/api/paper/orders")
def paper_place(body: PaperOrders):
    return _paper(paper.place_orders, [o.model_dump() for o in body.orders], body.market)


@app.delete("/api/paper/orders/{order_id}")
def paper_cancel(order_id: str, market: MarketKey = "CA"):
    return _paper(paper.cancel_order, order_id, market)


@app.post("/api/paper/reset")
def paper_reset(body: PaperReset):
    return _paper(paper.reset, body.starting_cash, body.market)


@app.get("/api/schedule")
def schedule_state():
    return schedule.get_state()


@app.put("/api/schedule/settings")
def schedule_settings(body: ScheduleSettings):
    return schedule.update_settings(body.model_dump(exclude_none=True))


@app.post("/api/schedule/run")
def schedule_run():
    active = [r for r in store.list_runs() if r["status"] in ("queued", "running")]
    if active:
        raise HTTPException(409, f"Run {active[0]['id']} is still in progress")
    run = schedule.run_now()
    if not run:
        raise HTTPException(400, "No tickers to rate yet")
    return run


# Serve the built UI when present so one process is enough outside of dev.
if UI_DIST.exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        return FileResponse(UI_DIST / "index.html")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("TA_WEB_PORT", "8765")))
