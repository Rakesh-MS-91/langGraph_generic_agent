"""
Complaint Agent — extracts cause and category from complaint text.

Output schema: ComplaintOutput (complaints: [{cause, category}])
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

_SYSTEM_PROMPT = """You are a complaint-processing agent.
Given the complaint text below, extract the root cause and category of each
complaint mentioned.

Return ONLY a JSON object in this exact format:
{
  "complaints": [
    {"cause": "...", "category": "..."}
  ]
}

Do NOT include any other text or explanation."""


def complaint_agent(state: GraphState) -> GraphState:
    """Extract cause + category from complaint text."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
