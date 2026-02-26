"""
Validator Agent — validates structured output against the Pydantic schema for
the detected text type.  If validation fails, asks the LLM to fix the output.
"""

from __future__ import annotations

import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from src.utils.schemas import GraphState, SCHEMA_MAP

_llm = ChatOpenAI(
    model="gpt-5-mini",
    temperature=0,
    openai_api_base=os.environ.get("LITELLM_API_BASE", "http://localhost:4000/v1"),
    openai_api_key=os.environ.get("LITELLM_API_KEY", "sk-placeholder"),
)

_MAX_FIX_ATTEMPTS = 2


def _validate(text_type: str, data: dict) -> tuple[bool, str | None]:
    """Return (is_valid, error_message)."""
    schema_cls = SCHEMA_MAP.get(text_type)
    if schema_cls is None:
        return False, f"No schema registered for type '{text_type}'"
    try:
        schema_cls.model_validate(data)
        return True, None
    except ValidationError as exc:
        return False, str(exc)


def _ask_llm_to_fix(text_type: str, data: dict, error: str) -> dict:
    """Send the invalid output + error back to the LLM for correction."""
    schema_cls = SCHEMA_MAP[text_type]
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)

    messages = [
        SystemMessage(
            content=(
                "You are a data-repair agent. The JSON object below failed "
                "Pydantic validation against the expected schema.\n\n"
                f"**Expected schema:**\n```json\n{schema_json}\n```\n\n"
                f"**Validation error:**\n{error}\n\n"
                "Fix the JSON so that it conforms to the schema. "
                "Return ONLY the corrected JSON object — no other text."
            )
        ),
        HumanMessage(content=json.dumps(data, indent=2)),
    ]
    response = _llm.invoke(messages)
    return json.loads(response.content.strip())


def validator_agent(state: GraphState) -> GraphState:
    """Validate and, if needed, auto-fix the structured output."""
    text_type = state["text_type"]
    data = state.get("structured_output", {})

    for attempt in range(_MAX_FIX_ATTEMPTS + 1):
        is_valid, error = _validate(text_type, data)
        if is_valid:
            return {
                "structured_output": data,
                "valid": True,
                "error": None,
            }

        if attempt < _MAX_FIX_ATTEMPTS:
            # Ask LLM to fix
            data = _ask_llm_to_fix(text_type, data, error)

    # Exhausted fix attempts — return last state with error
    return {
        "structured_output": data,
        "valid": False,
        "error": error,
    }
