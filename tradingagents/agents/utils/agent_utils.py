from langchain_core.messages import HumanMessage, RemoveMessage

# Import tools from separate utility files
from tradingagents.agents.utils.core_stock_tools import (
    get_stock_data
)
from tradingagents.agents.utils.technical_indicators_tools import (
    get_indicators
)
from tradingagents.agents.utils.fundamental_data_tools import (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement
)
from tradingagents.dataflows.y_finance import company_name
from tradingagents.agents.utils.news_data_tools import (
    get_news,
    get_insider_transactions,
    get_global_news
)


ANALYST_REPORT_MAX_WORDS = 1000


def report_length_instruction() -> str:
    # Output length dominates run time (~50 tokens/s), and long reports also bloat every debate prompt.
    return (f" Keep the report under {ANALYST_REPORT_MAX_WORDS} words, table included: lead with what matters"
            " for a trade decision and skip generic background.")


def get_language_instruction() -> str:
    """Return a prompt instruction for the configured output language.

    Returns empty string when English (default), so no extra tokens are used.
    Only applied to user-facing agents (analysts, portfolio manager).
    Internal debate agents stay in English for reasoning quality.
    """
    from tradingagents.dataflows.config import get_config
    lang = get_config().get("output_language", "English")
    if lang.strip().lower() == "english":
        return ""
    return f" Write your entire response in {lang}."


def debate_format(words: int, columns: str) -> str:
    """Keeps debate turns short and scannable; readers skim tables, not essays."""
    return (
        f"\n\nFormat (strict): at most {words} words. No preamble, no restating the other side at length, no closing recap. "
        f"Lead with a markdown table | {columns} | of your 3-5 strongest points, each with a specific figure. "
        "Then at most 3 one-sentence bullets. No paragraphs."
    )


def build_instrument_context(ticker: str) -> str:
    """Describe the exact instrument so agents preserve exchange-qualified tickers."""
    name = company_name(ticker)
    # Without the name, agents guess one from the ticker and report on the wrong company.
    identity = (f"The instrument to analyze is `{ticker}`, which is {name}. Ignore news about any other company "
                "with a similar ticker or name. " if name else
                f"The instrument to analyze is `{ticker}`. Its company name could not be looked up: "
                "take it from the tool data, never guess it from the ticker. ")
    return (
        identity +
        "Use this exact ticker in every tool call, report, and recommendation, "
        "preserving any exchange suffix (e.g. `.TO`, `.L`, `.HK`, `.T`)."
    )

def create_msg_delete():
    def delete_messages(state):
        """Clear messages and add placeholder for Anthropic compatibility"""
        messages = state["messages"]

        # Remove all messages
        removal_operations = [RemoveMessage(id=m.id) for m in messages]

        # Add a minimal placeholder message
        placeholder = HumanMessage(content="Continue")

        return {"messages": removal_operations + [placeholder]}

    return delete_messages


        
