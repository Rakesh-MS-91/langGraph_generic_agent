"""
News Agent — extracts events (who, what, when, where) from news articles.

Output schema: NewsOutput (events: [{who, what, when, where}])
"""

from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.utils.schemas import GraphState

_llm = ChatOpenAI(
    model="gpt-5-mini",
    temperature=0,
    openai_api_base=os.environ.get("LITELLM_API_BASE", "http://localhost:4000/v1"),
    openai_api_key=os.environ.get("LITELLM_API_KEY", "sk-placeholder"),
)

_SYSTEM_PROMPT = """You are a news-article processing agent.
Given the news text below, extract every event described.

Return ONLY a JSON object in this exact format:
{
  "events": [
    {"who": "...", "what": "...", "when": "...", "where": "..."}
  ]
}

If a field is not mentioned, use an empty string.
Do NOT include any other text or explanation."""


def news_agent(state: GraphState) -> GraphState:
    """Extract events from news text."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
