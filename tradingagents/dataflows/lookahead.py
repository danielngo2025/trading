"""Keeps data requests made during a past-date run from reaching past that date."""

from datetime import date, timedelta

from .config import get_config

# These sources only return what is current today.
LIVE_ONLY = {"get_global_news", "get_insider_transactions"}
# Position of the date that ends each request.
END_DATE_ARG = {"get_stock_data": 2, "get_indicators": 2, "get_news": 2}
STATEMENTS = {"get_balance_sheet", "get_cashflow", "get_income_statement"}
# Statements are dated by period end but published weeks later; roughly the Canadian filing deadlines.
FILING_DAYS = {"quarterly": 60, "annual": 90}


def limit_to_backtest_date(method: str, args: tuple) -> tuple[tuple, str | None]:
    """The arguments cut off at the backtest date, or a message to return instead of calling the vendor."""
    config = get_config()
    if not config.get("backtest_mode"):
        return args, None
    as_of = config["backtest_date"]
    if method in LIVE_ONLY:
        return args, f"Unavailable in backtest mode: this source only has current data, not data as of {as_of}."
    out = list(args)
    if method in END_DATE_ARG:
        i = END_DATE_ARG[method]
        out[i] = min(out[i], as_of)
    elif method in STATEMENTS:
        freq = "quarterly" if str(out[1]).lower() == "quarterly" else "annual"
        out[2] = (date.fromisoformat(as_of) - timedelta(days=FILING_DAYS[freq])).isoformat()
    return tuple(out), None
