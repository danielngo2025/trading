"""Interactive Brokers adapter. Needs `pip install ib_async` and TWS or IB Gateway running."""

from typing import Protocol

from tradingagents.trading.orders import Order


class Broker(Protocol):
    def net_liquidation(self) -> float: ...
    def start_of_day_value(self) -> float: ...
    def positions(self, tickers: list[str]) -> dict[str, int]: ...
    def prices(self, tickers: list[str]) -> dict[str, float]: ...
    def usd_cad(self) -> float | None: ...
    def place(self, order: Order) -> str: ...


def ib_symbol(ticker: str) -> tuple[str, str, str]:
    """Yahoo's CTC-A.TO is CTC.A at IBKR in Canada; its BRK-B is "BRK B" in the US."""
    ticker = ticker.upper()
    for suffix, exchange in ((".TO", "TSE"), (".V", "VENTURE")):
        if ticker.endswith(suffix):
            return ticker.removesuffix(suffix).replace("-", "."), exchange, "CAD"
    return ticker.replace("-", " "), "SMART", "USD"


class IBKRBroker:
    def __init__(self, host: str, port: int, client_id: int, expect_paper: bool):
        try:
            from ib_async import IB
        except ImportError as exc:
            raise RuntimeError("Install the broker extra first: uv pip install ib_async") from exc
        self.ib = IB()
        self.ib.connect(host, port, clientId=client_id, readonly=False)
        account = self.ib.managedAccounts()[0]
        # IBKR paper accounts start with D (e.g. DU1234567); refuse a mismatch rather than trade the wrong one.
        if expect_paper != account.startswith("D"):
            self.ib.disconnect()
            kind = "paper" if expect_paper else "live"
            raise RuntimeError(f"Connected account {account} is not a {kind} account; check the port.")
        self.account = account
        self._contracts: dict[str, object] = {}

    def _summary(self, tag: str) -> float:
        for v in self.ib.accountSummary(self.account):
            if v.tag == tag and v.currency in ("CAD", "BASE", ""):
                return float(v.value)
        return 0.0

    def net_liquidation(self) -> float:
        return self._summary("NetLiquidation")

    def start_of_day_value(self) -> float:
        return self._summary("PreviousDayEquityWithLoanValue") or self.net_liquidation()

    def positions(self, tickers: list[str]) -> dict[str, int]:
        # Matched by contract ID: a spelling mismatch would hide a holding and buy it twice.
        held = {p.contract.conId: int(p.position) for p in self.ib.positions(self.account)}
        contracts = {t: self._contract(t) for t in tickers}
        return {t: held[c.conId] for t, c in contracts.items() if c and c.conId in held}

    def _contract(self, ticker: str):
        """The broker's contract, or None when it doesn't recognise the ticker."""
        from ib_async import Stock
        if ticker not in self._contracts:
            contract = Stock(*ib_symbol(ticker))
            self.ib.qualifyContracts(contract)
            self._contracts[ticker] = contract if contract.conId else None
        return self._contracts[ticker]

    def _last_price(self, contract) -> float | None:
        data = self.ib.reqMktData(contract, snapshot=True)
        self.ib.sleep(2)
        price = data.marketPrice() if data.marketPrice() == data.marketPrice() else data.close
        return float(price) if price and price > 0 else None  # NaN and IBKR's -1 "no data" both fail

    def prices(self, tickers: list[str]) -> dict[str, float]:
        # A ticker the broker doesn't recognise gets no price, so the planner skips it with a note.
        known = {t: c for t in tickers if (c := self._contract(t))}
        found = {t: self._last_price(c) for t, c in known.items()}
        return {t: p for t, p in found.items() if p}

    def usd_cad(self) -> float | None:
        from ib_async import Forex
        contract = Forex("USDCAD")
        self.ib.qualifyContracts(contract)
        return self._last_price(contract)

    def place(self, order: Order) -> str:
        from ib_async import LimitOrder
        trade = self.ib.placeOrder(self._contract(order.ticker),
                                   LimitOrder(order.side, order.quantity, order.limit_price, tif="DAY"))
        self.ib.sleep(1)
        return f"{trade.order.orderId}:{trade.orderStatus.status}"

    def close(self) -> None:
        self.ib.disconnect()
