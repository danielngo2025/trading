"""Rate tickers on past dates so the simulation has history. Run: uv run python -m web.api.backtest --help"""

from datetime import date, datetime, timedelta

import typer
from dotenv import load_dotenv

from tradingagents.default_config import DEFAULT_CONFIG
from web.api import runner, store

app = typer.Typer(add_completion=False)


def backtest_dates(start: str, end: str, every_days: int) -> list[str]:
    first, last = (datetime.strptime(d, "%Y-%m-%d").date() for d in (start, end))
    out, day = [], first
    while day <= last:
        out.append(day.isoformat())
        day += timedelta(days=every_days)
    return out


def forward_tickers() -> list[str]:
    return sorted(a["ticker"] for a in store.latest_analyses())


@app.command()
def main(
    start: str = typer.Option(..., help="First date, YYYY-MM-DD"),
    end: str = typer.Option((date.today() - timedelta(days=1)).isoformat(), help="Last date, YYYY-MM-DD"),
    every: int = typer.Option(7, help="Days between rating dates"),
    tickers: str = typer.Option("", help="Comma-separated; default = tickers the web app already rates"),
    knowledge_cutoff: str = typer.Option(DEFAULT_CONFIG["knowledge_cutoff"] or "",
                                         help="Model training cutoff, YYYY-MM-DD"),
    allow_contaminated: bool = typer.Option(False, help="Also rate dates the model may remember"),
    max_runs: int = typer.Option(50, help="Stop after this many new analyses (each is a full LLM run)"),
    quick: bool = typer.Option(True, help="Skip the risk debate to halve the cost"),
):
    """Rate tickers on past dates with today's agents; results go to results/web/backtest/."""
    load_dotenv()
    cutoff = knowledge_cutoff or None
    names = [t.strip().upper() for t in tickers.split(",") if t.strip()] or forward_tickers()
    if not names:
        typer.echo("No tickers. Pass --tickers or rate some in the web app first.")
        raise typer.Exit(1)

    dates = [runner._resolve_trade_date(d) for d in backtest_dates(start, end, every)]
    dates = sorted(set(dates))
    dirty = [d for d in dates if runner.is_contaminated(d, cutoff)]
    if dirty and not allow_contaminated:
        why = "the knowledge cutoff is unknown" if cutoff is None else f"they are on or before {cutoff}"
        typer.echo(f"{len(dirty)} of {len(dates)} dates may be remembered by the model ({why}).\n"
                   "Set --knowledge-cutoff, move --start later, or pass --allow-contaminated "
                   "to treat the result as an upper bound.")
        raise typer.Exit(1)

    todo = [(d, t) for d in dates for t in names if not store.get_analysis(t, d, backtest=True)]
    typer.echo(f"{len(names)} tickers x {len(dates)} dates: {len(todo)} to run, capped at {max_runs}.")
    typer.echo("Note: yfinance news only reaches back a few weeks, so older dates get little or no news.")
    todo = todo[:max_runs]
    for day in sorted({d for d, _ in todo}):
        items = [{"ticker": t} for d, t in todo if d == day]
        run = runner.create_run(items, day, quick, backtest=True, enqueue=False, knowledge_cutoff=cutoff)
        typer.echo(f"{day}: rating {', '.join(i['ticker'] for i in items)} (run {run['id']})")
        runner._execute(run["id"])
        for item in (store.get_run(run["id"]) or {}).get("items", []):
            typer.echo(f"  {item['ticker']}: {item.get('rating') or item['status']}")
    typer.echo("Done. Score it with: tradingagents simulate --source backtest"
               + (" --include-contaminated" if dirty else ""))


if __name__ == "__main__":
    app()
