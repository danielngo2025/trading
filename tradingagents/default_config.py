import os

DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", "./results"),
    "data_cache_dir": os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
        "dataflows/data_cache",
    ),
    # LLM settings
    "llm_provider": "claude-cli",
    "deep_think_llm": "claude-sonnet-4-6",
    "quick_think_llm": "claude-sonnet-4-6",
    # The 4 data analysts; Haiku writes ~2-3x faster. Claude providers only, others use quick_think_llm.
    "analyst_llm": "claude-haiku-4-5",
    # Analysts summarise fetched data, so skip extended thinking (claude-cli only).
    "analyst_thinking": False,
    "backend_url": None,
    # Provider-specific thinking configuration
    "google_thinking_level": None,      # "high", "minimal", etc.
    "openai_reasoning_effort": None,    # "medium", "high", "low"
    "anthropic_effort": None,           # "high", "medium", "low"
    # Output language for analyst reports and final decision
    # Internal agent debate stays in English for reasoning quality
    "output_language": "English",
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "skip_risk_debate": False,     # True = skip Aggressive/Conservative/Neutral, PM decides from trader plan directly
    "max_recur_limit": 100,
    # Data vendor configuration
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": "yfinance",       # Options: alpha_vantage, yfinance
        "technical_indicators": "yfinance",  # Options: alpha_vantage, yfinance
        "fundamental_data": "yfinance",      # Options: alpha_vantage, yfinance
        "news_data": "yfinance",             # Options: alpha_vantage, yfinance
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Example: "get_stock_data": "alpha_vantage",  # Override category default
    },
    # Past-date runs: blocks today's fundamentals snapshot; set by the backtest command
    "backtest_mode": False,
    "backtest_date": None,  # no data after this date reaches the agents in backtest mode
    # Last date the LLM may know market outcomes for; ratings on or before it are "contaminated".
    # None = unknown, so every past-date rating counts as contaminated.
    "knowledge_cutoff": None,
    # Forecast minus the recent average forecast, to rating; bands are multiples of the stock's own volatility
    "rating": {
        "horizon_days": 63,  # trading days, about 3 months
        "hold_band": 0.15,  # Hold inside this many standard deviations of the average
        "strong_band": 0.30,  # Buy or Sell beyond this many
        "fallback_volatility_pct": 12.0,  # used when a stock has too little price history
    },
    # Paper-money simulation that trades the saved ratings (`tradingagents simulate`)
    "simulation": {
        "starting_cash": 100_000.0,
        # Share of each ticker's slot (equity / number of tickers) to hold per rating
        "rating_weights": {"BUY": 1.0, "OVERWEIGHT": 0.75, "HOLD": 0.5, "UNDERWEIGHT": 0.25, "SELL": 0.0},
        "cost_bps": 10.0,  # per side, on traded value
        "universe_size": None,  # None = number of tickers rated so far
    },
    # Interactive Brokers execution (`tradingagents trade`); paper account unless live is enabled here
    "live": {
        "enabled": False,  # must be True, plus --live, before a live account is touched
        "host": "127.0.0.1",
        "paper_port": 7497,  # TWS defaults; IB Gateway uses 4002 / 4001
        "live_port": 7496,
        "client_id": 17,
        "max_position_pct": 0.10,  # no ticker above this share of net liquidation
        "max_order_value": 10_000.0,
        "daily_loss_limit_pct": 0.02,  # halt when the account is down this much today
        "limit_slippage_bps": 20.0,  # limit price = last price +/- this
    },
}
