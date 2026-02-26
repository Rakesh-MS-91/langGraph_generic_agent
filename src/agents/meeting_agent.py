"""
Meeting Agent — extracts decisions and owners from meeting transcripts.

Output schema: MeetingOutput (decisions: [{decision, owner, deadline}])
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

_SYSTEM_PROMPT = """You are a meeting-transcript processing agent.
Given the meeting transcript below, extract every decision made along with the
person responsible (owner) and any deadline mentioned.

Return ONLY a JSON object in this exact format:
{
  "decisions": [
    {"decision": "...", "owner": "...", "deadline": "..."}
  ]
}

If no deadline is mentioned, use an empty string.
Do NOT include any other text or explanation."""


def meeting_agent(state: GraphState) -> GraphState:
    """Extract decisions + owners from a meeting transcript."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
