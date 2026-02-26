"""
Email Agent — extracts action items from email text.

Output schema: EmailOutput (action_items: [{action, assignee, deadline}])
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

_SYSTEM_PROMPT = """You are an email-processing agent.
Given the email text below, extract every action item.

Return ONLY a JSON object in this exact format:
{
  "action_items": [
    {"action": "...", "assignee": "...", "deadline": "..."}
  ]
}

If no deadline is mentioned, use an empty string for deadline.
Do NOT include any other text or explanation."""


def email_agent(state: GraphState) -> GraphState:
    """Extract action items from an email."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
