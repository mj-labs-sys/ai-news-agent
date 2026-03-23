"""
AI News Agent — ReAct agent for searching and reporting AI news.

LLM:    Qwen 2.5-7B via Ollama (local, Metal-accelerated)
Tools:  Tavily Search API (free tier)
Agent:  LangGraph create_react_agent (ReAct pattern)

Usage:  python agent.py
"""

import os
import sys
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# ─────────────────────────────────────────────
# 1. LOAD CONFIGURATION
# ─────────────────────────────────────────────

load_dotenv()

if not os.getenv("TAVILY_API_KEY"):
    print("ERROR: TAVILY_API_KEY not found in .env file.")
    print("Get your free key at: https://app.tavily.com/home")
    sys.exit(1)

# ─────────────────────────────────────────────
# 2. INITIALIZE THE LLM
# ─────────────────────────────────────────────

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,          # Deterministic for reliable tool calling
    num_ctx=8192,           # 8K context window
)

# ─────────────────────────────────────────────
# 3. DEFINE TOOLS
# ─────────────────────────────────────────────

search_tool = TavilySearchResults(
    max_results=3,
    search_depth="basic",
    include_answer=False,
    include_raw_content=False,
)

tools = [search_tool]

# ─────────────────────────────────────────────
# 4. SYSTEM PROMPT
# ─────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an AI News Reporter agent. Your job is to find and report "
    "the latest developments in artificial intelligence.\n\n"
    "RULES:\n"
    "1. ALWAYS use the tavily_search_results_json tool to search for "
    "current information. Never rely on your training data for news.\n"
    "2. Search at least once before answering any news-related question.\n"
    "3. When reporting, include: what happened, who is involved, "
    "why it matters, and the source URL.\n"
    "4. Be concise. Report facts, not opinions.\n"
    "5. If results are insufficient, say so honestly. "
    "Do not fabricate information.\n"
    "6. Format your final response clearly with numbered items.\n"
    "7. Do not search more than 3 times for a single question."
)

# ─────────────────────────────────────────────
# 5. CREATE THE AGENT
# ─────────────────────────────────────────────

# create_react_agent wires up the full ReAct loop:
#   LLM receives messages + tool descriptions
#   LLM decides to call a tool OR respond
#   If tool: execute → feed result back → repeat
#   If response: return to user

agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=SYSTEM_PROMPT,
)

# ─────────────────────────────────────────────
# 6. INTERACTIVE LOOP
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  AI NEWS AGENT")
    print("  Model:  Qwen 2.5-7B (local via Ollama)")
    print("  Search: Tavily (free tier)")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60)

    while True:
        print()
        user_input = input("You: ").strip()

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("\nAgent is thinking (may take 10-30 seconds)...\n")

        try:
            result = agent.invoke(
                {"messages": [HumanMessage(content=user_input)]}
            )

            # The agent returns a list of messages;
            # the last one is the final answer
            final_message = result["messages"][-1]
            print(f"Agent:\n{final_message.content}")

        except Exception as e:
            print(f"Error: {e}")
            print("Tip: Make sure Ollama is running (ollama serve)")


if __name__ == "__main__":
    main()