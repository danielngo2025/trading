"""Cash is Canadian dollars; US-listed prices are converted before they are sized or valued."""

import pandas as pd

USD_CAD = "CAD=X"  # Yahoo's symbol for Canadian dollars per US dollar


def currency_for(ticker: str) -> str:
    return "CAD" if ticker.upper().endswith((".TO", ".V")) else "USD"


def to_cad(prices: dict[str, pd.DataFrame], usd_cad: pd.DataFrame | None) -> dict[str, pd.DataFrame]:
    """US frames in CAD at each day's rate; Canadian frames unchanged."""
    out = {}
    for ticker, frame in prices.items():
        if currency_for(ticker) == "USD":
            if usd_cad is None or usd_cad.empty:
                raise RuntimeError(f"no USD/CAD rate to value {ticker}")
            # The two calendars differ, so a missing day uses the last known rate.
            rate = usd_cad[["Open", "Close"]].ffill().reindex(frame.index, method="ffill")
            frame = frame.assign(Open=frame["Open"] * rate["Open"], Close=frame["Close"] * rate["Close"],
                                 Dividends=frame["Dividends"] * rate["Close"])
        out[ticker] = frame
    return out
