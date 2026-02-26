"""
Chat Agent — extracts issue-resolution summaries from chat/support text.

Output schema: ChatOutput (issues: [{issue, resolution}])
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

_SYSTEM_PROMPT = """You are a chat/support-conversation processing agent.
Given the chat text below, extract every issue and its resolution.

Return ONLY a JSON object in this exact format:
{
  "issues": [
    {"issue": "...", "resolution": "..."}
  ]
}

If no resolution is found, use an empty string.
Do NOT include any other text or explanation."""


def chat_agent(state: GraphState) -> GraphState:
    """Extract issue-resolution pairs from chat text."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
