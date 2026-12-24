
from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.forecast import forecast_and_rate, forecast_prompt


def create_research_manager(llm, memory):
    def research_manager_node(state) -> dict:
        instrument_context = build_instrument_context(state["company_of_interest"])
        market_research_report = state["market_report"]
        sentiment_report = state["sentiment_report"]
        news_report = state["news_report"]
        fundamentals_report = state["fundamentals_report"]

        investment_debate_state = state["investment_debate_state"]

        curr_situation = f"{market_research_report}\n\n{sentiment_report}\n\n{news_report}\n\n{fundamentals_report}"
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        def prompt_for(debate: str) -> str:
            return f"""As the portfolio manager and debate facilitator, your role is to critically evaluate this round of debate and forecast how the stock will do.

Summarize the key points from both sides concisely, focusing on the most compelling evidence or reasoning. Weigh arguments by how much they matter to value, not by how many there are: one decisive point can outweigh several minor ones. A risk is only bearish if it is not already in the price, so check it against the valuation.

Take into account your past mistakes on similar situations.

Output format (strict, at most 300 words, no paragraphs):
1. **View:** one sentence on what decided the forecast.
2. **Key issues** table | Issue | Bull says | Bear says | Weight (high/med/low) | Leans | covering the 3-5 points that decided it.
3. **Plan for the trader** table | Step | Detail | with entry, stop, target and horizon.
4. The forecast line described below.

{forecast_prompt(state["company_of_interest"])}

Here are your past reflections on mistakes:
\"{past_memory_str}\"

{instrument_context}

Here is the debate:
{debate}"""

        bull, bear = (investment_debate_state.get(k, "").strip() for k in ("bull_history", "bear_history"))
        plan, _ = forecast_and_rate(llm, {
            # Single forecasts vary by a few points; averaging both orders steadies them and cancels any order effect.
            "Bull case read first": prompt_for(f"{bull}\n\n{bear}"),
            "Bear case read first": prompt_for(f"{bear}\n\n{bull}"),
        }, state["company_of_interest"], state["trade_date"])

        new_investment_debate_state = {
            "judge_decision": plan,
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": plan,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": plan,
        }

    return research_manager_node
