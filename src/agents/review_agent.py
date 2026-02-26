"""
Review Agent — extracts aspect-sentiment pairs from product/service reviews.

Output schema: ReviewOutput (aspects: [{aspect, sentiment, comment}])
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

_SYSTEM_PROMPT = """You are a review-processing agent.
Given the review text below, extract every aspect mentioned and its sentiment.

Return ONLY a JSON object in this exact format:
{
  "aspects": [
    {"aspect": "...", "sentiment": "positive | negative | neutral", "comment": "..."}
  ]
}

Do NOT include any other text or explanation."""


def review_agent(state: GraphState) -> GraphState:
    """Extract aspect-sentiment pairs from review text."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
