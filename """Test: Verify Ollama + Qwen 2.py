"""Test: Verify Ollama + Qwen 2.5-7B responds from Python."""

from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,        # Deterministic — good for reliable tool calling
    num_ctx=8192,         # Context window in tokens
)

response = llm.invoke("What is an AI agent? Answer in exactly 2 sentences.")
print(response.content)
