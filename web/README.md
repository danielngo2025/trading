# TradingAgents web UI

Batch-run TradingAgents over the S&P/TSX 60, NASDAQ-100 or S&P 100, plus any Canadian or US stock you add on the Run tab, and browse the results.

```bash
# one-time
cd web/ui && npm install && npm run build && cd ../..

# serve API + built UI at http://127.0.0.1:8765
uv run python -m web.api.server

# UI dev with hot reload (http://localhost:5180, proxies /api to 8765)
cd web/ui && npm run dev
```

- Results land in `results/web/` (`analyses/<TICKER>/<date>.json`, `runs/<id>.json`).
- Added tickers live in `results/web/custom_tickers.json`. Removing one from the list keeps its ratings, so the weekly re-rate still includes it.
- One run at a time; stocks are analysed sequentially. Restarting the server marks in-flight runs as interrupted.
- LLM provider/models come from `tradingagents/default_config.py`.
- Port: `TA_WEB_PORT` (default 8765).

## Backtest and paper simulation

```bash
# rate past dates (separate store: results/web/backtest/); refuses dates the model may remember
uv run python -m web.api.backtest --start 2026-10-01 --knowledge-cutoff YYYY-MM-DD --max-runs 20

# trade the ratings with paper money vs buy-and-hold
uv run tradingagents simulate                    # forward ratings, made at the time
uv run tradingagents simulate --source backtest  # past-date ratings
```

The server re-rates every tracked ticker weekly (default Friday 18:00 Toronto, after the close) so the paper portfolio keeps trading; change or disable it via `PUT /api/schedule/settings` or the Simulation page. A slot missed while the server was off runs later that week.

Forward ratings fill at the first market open after they were saved, and are scored from that open, so a rating made during the day waits for the next session. A re-run moves the rating it replaces to `results/web/superseded/`, and the simulation still trades it for the opens it was in force.

Slots are split between the stocks rated so far, and every holding is resized when a new stock joins. Buy-and-hold keeps equal money in the same stocks from their first rating. The report also compares the strategy with the same share of the account spread evenly over those stocks, which separates stock picking from holding cash. A good stock-picking verdict is then checked against the same ratings dealt to random stocks 200 times, and drops to "promising but unproven" when more than 2.5% of them do as well, or "no evidence of edge" above 20%. The live-trading gate still uses the buy-and-hold verdict.

Backtest mode hides the live fundamentals snapshot, global news and insider trades, cuts prices, indicators and stock news off at the rated date, and shows financial statements only 60 days (quarterly) or 90 days (annual) after the period ends, since they are published later. Each run is priced at that day's close. yfinance news only reaches back a few weeks, and without `--knowledge-cutoff` every past date counts as contaminated (the model may know what happened).

## Paper trading your own picks

The Paper trading tab has two pretend accounts, Canada and US, so you can see which market does better. You choose the trades: tick rated stocks, set the Canadian dollars per stock, and buy; sell any time. Each starts with $100,000 Canadian and has its own settings, separate from the Simulation page, which trades every rating by itself.

- With a quote under 30 minutes old in market hours, an order fills at that price. Otherwise it waits for the next open and can be cancelled until then.
- Buys are whole shares. Each trade pays `simulation.cost_bps`, dividends go to cash, splits are handled, and US stocks are converted to Canadian dollars.
- "Index instead" puts the same money into XIU or SPY at the same moments. The 1-month result is fixed one month after the first trade.
- Orders live in `results/web/paper.json` (Canada) and `results/web/paper_us.json`; starting over moves them to `results/web/paper_archive/`.

## How ratings are made

The Research Manager reads the bull/bear debate in both orders and averages the two forecasts, because a single forecast can move by a few points between runs. The Trader plans around the resulting rating but can't change it.

The Portfolio Manager doesn't pick a rating. It forecasts bull, base and bear returns against the index (XIU for `.TO`/`.V`, SPY otherwise) over 3 months, and `tradingagents/agents/utils/forecast.py` turns its expected return into a rating.

The model leans negative on nearly every stock, so the rating uses the forecast minus the average forecast across stocks rated in the last 7 days. Ratings are therefore relative: Overweight means better than your other stocks, not certain to beat the index. When a run finishes, every stock with that trade date is rated again against the same average. With fewer than 10 recent forecasts nothing is subtracted.

| Rating | Forecast minus the average | Slot held |
|---|---|---|
| Buy | at least +0.30σ | 100% |
| Overweight | +0.15σ to +0.30σ | 75% |
| Hold | within ±0.15σ | 50% |
| Underweight | -0.15σ to -0.30σ | 25% |
| Sell | -0.30σ or worse | 0% |

σ is the stock's own 3-month volatility against the index, so expect mostly Holds. Bands live in `rating` and slot sizes in `simulation.rating_weights` in the config; Interactive Brokers orders use the same sizes. An unreadable forecast is saved as `UNKNOWN` and never traded. A stock whose price history stops more than 5 days before the trade date fails instead of being rated on old prices.

Each stock also gets a score out of 100: the normal-curve position of its forecast minus the average, divided by σ, so 50 is an average stock, Hold is about 44-56, Buy starts near 62 and Sell below 38. It is a restatement of the forecast, not a measured chance of beating the index. Each stock's page has a "Why this score" box with the three cases, the calculation and the factors the Portfolio Manager listed. The Run tab ranks rated stocks by score, highest first, leaving out forecasts more than 7 days older than the newest. The rank is relative: number 1 can still be forecast to trail the index, and it never affects position sizes.

The simulation's cash is Canadian dollars: US prices and dividends are converted at each day's USD/CAD rate, so exchange-rate moves count in its results. Scores against the index stay in the stock's own currency.

The Simulation page scores every rating against the index after 1 and 3 months. Ratings made before forecasts existed are averaged separately.

It also ranks the same stocks on the same dates with three price-only rules (calmest over 3 months, 3-month momentum, 12-month momentum without the latest month) and scores them next to the AI's forecasts. Scores compare stocks rated on the same date, so a rising market doesn't count as skill. If a free rule scores as well as the AI, the ratings aren't adding much.

## Trading through Interactive Brokers

```bash
uv sync --extra broker          # installs ib_async
# start TWS or IB Gateway with the API enabled (paper: port 7497)
uv run tradingagents trade               # dry run: orders that would move the paper account to the latest ratings
uv run tradingagents trade --submit      # send them, approving each one (--yes skips that on paper only)
```

The account is assumed to be in Canadian dollars. US orders are sized and capped at the broker's USD/CAD rate, with the limit price in US dollars; without a rate they are skipped. Same sizing as the simulation, as DAY limit orders, capped by `live.max_position_pct` and `live.max_order_value`. A pass halts when the account is down `live.daily_loss_limit_pct` today or `results/live/KILL` exists. Every order is journaled to `results/live/orders.jsonl`.

Live trading needs `live.enabled = True` in the config, `--live`, typing `LIVE`, and a per-order approval; while the forward simulation's verdict is not "edge looks real" it also needs `--ignore-gate`. The connection refuses an account whose type (paper `D…` vs live) doesn't match.
