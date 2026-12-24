# TradingAgents/graph/signal_processing.py

import re
from typing import Any

# Written by forecast_and_rate, so the saved rating is always the computed one.
_COMPUTED = re.compile(r"\*\*Rating: (BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL|UNKNOWN)\*\*")


class SignalProcessor:
    """Processes trading signals to extract actionable decisions."""

    def __init__(self, quick_thinking_llm: Any):
        """Initialize with an LLM for processing."""
        self.quick_thinking_llm = quick_thinking_llm

    def process_signal(self, full_signal: str) -> str:
        """
        Process a full trading signal to extract the core decision.

        Args:
            full_signal: Complete trading signal text

        Returns:
            Extracted rating (BUY, OVERWEIGHT, HOLD, UNDERWEIGHT, or SELL)
        """
        computed = _COMPUTED.match(full_signal)
        if computed:
            return computed.group(1)

        messages = [
            (
                "system",
                "You are an efficient assistant that extracts the trading decision from analyst reports. "
                "Extract the rating as exactly one of: BUY, OVERWEIGHT, HOLD, UNDERWEIGHT, SELL. "
                "Output only the single rating word, nothing else.",
            ),
            ("human", full_signal),
        ]

        return self.quick_thinking_llm.invoke(messages).content
