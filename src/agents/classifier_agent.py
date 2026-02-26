"""
Classifier Agent — determines the type of input text.

Returns one of: email | chat | meeting | review | complaint | legal | news | job
"""

from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.utils.schemas import GraphState, VALID_TYPES

# LLM wired to the LiteLLM gateway
_llm = ChatOpenAI(
    model="gpt-5-mini",
    temperature=0,
    openai_api_base=os.environ.get("LITELLM_API_BASE", "http://localhost:4000/v1"),
    openai_api_key=os.environ.get("LITELLM_API_KEY", "sk-placeholder"),
)

_SYSTEM_PROMPT = f"""You are a text-classification agent.
Given raw input text, decide which ONE of the following categories it belongs to:
{', '.join(VALID_TYPES)}

Respond with ONLY a JSON object:
{{"type": "<one of the categories>"}}

Do NOT include any other text or explanation."""


def classifier_agent(state: GraphState) -> GraphState:
    """Classify input text and set state['text_type']."""
    input_text = state["input_text"]

    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=input_text),
    ]

    response = _llm.invoke(messages)
    content = response.content.strip()

    # Parse LLM response
    try:
        result = json.loads(content)
        text_type = result.get("type", "").lower().strip()
    except json.JSONDecodeError:
        # Fallback: try to find a valid type directly in the response
        text_type = content.lower().strip().strip('"')

    if text_type not in VALID_TYPES:
        raise ValueError(
            f"Classifier returned unknown type '{text_type}'. "
            f"Expected one of {VALID_TYPES}"
        )

    return {"text_type": text_type}
