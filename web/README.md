# TradingAgents web UI

Batch-run TradingAgents over S&P/TSX 60 stocks and browse the results.

```bash
# one-time
cd web/ui && npm install && npm run build && cd ../..

# serve API + built UI at http://127.0.0.1:8765
uv run python -m web.api.server

# UI dev with hot reload (http://localhost:5180, proxies /api to 8765)
cd web/ui && npm run dev
```

- Results land in `results/web/` (`analyses/<TICKER>/<date>.json`, `runs/<id>.json`).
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

Backtest mode hides the live fundamentals snapshot and prices each run at that day's close. yfinance news only reaches back a few weeks, and without `--knowledge-cutoff` every past date counts as contaminated (the model may know what happened).
