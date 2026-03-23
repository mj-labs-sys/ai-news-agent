"""Test: Verify Tavily search returns results."""

import os
from dotenv import load_dotenv
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")
print(f"API Key loaded: {api_key[:6]}..." if api_key else "ERROR: No key found!")

search_tool = TavilySearchResults(
    max_results=3,
    search_depth="basic",
    include_answer=False,
    include_raw_content=False,
)

results = search_tool.invoke({"query": "latest AI news today"})

for i, result in enumerate(results, 1):
    print(f"\n--- Result {i} ---")
    print(f"URL:     {result.get('url', 'N/A')}")
    print(f"Snippet: {result.get('content', 'N/A')[:200]}...")