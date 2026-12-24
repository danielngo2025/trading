import functools

from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.forecast import computed_rating


def create_trader(llm, memory):
    def trader_node(state, name):
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        investment_plan = state["investment_plan"]
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        if past_memories:
            for i, rec in enumerate(past_memories, 1):
                past_memory_str += rec["recommendation"] + "\n\n"
        else:
            past_memory_str = "No past memories found."

        context = {
            "role": "user",
            "content": f"Based on a comprehensive analysis by a team of analysts, here is an investment plan tailored for {company_name}. {instrument_context} This plan incorporates insights from current technical market trends, macroeconomic indicators, and social media sentiment. The rating at the top was computed from the forecast and is final.\n\nProposed Investment Plan: {investment_plan}\n\nTurn it into a trade plan that fits that rating.",
        }

        messages = [
            {
                "role": "system",
                "content": f"""You are a trading agent planning how to execute a rating that has already been set. Do not change it, argue for another one, or state a rating yourself. This is a long-only book: do not propose short positions. Position size follows from the rating, so leave it out. Keep it under 200 words: one line of rationale, then a markdown table | Item | Detail | with Entry, Stop-loss, Target and Horizon, then at most 3 bullets on execution risks. Apply lessons from past decisions to strengthen your analysis. Here are reflections from similar situations you traded in and the lessons learned: {past_memory_str}""",
            },
            context,
        ]

        result = llm.invoke(messages)

        rating = computed_rating(investment_plan) or "UNKNOWN"
        return {
            "messages": [result],
            "trader_investment_plan": f"{result.content}\n\nFINAL TRANSACTION PROPOSAL: **{rating}**",
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
