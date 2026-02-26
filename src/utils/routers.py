"""
Router logic — maps text_type to the correct processing-agent node name.
"""

from __future__ import annotations

from src.utils.schemas import GraphState, VALID_TYPES

# Mapping: text_type → LangGraph node name
TYPE_TO_NODE: dict[str, str] = {
    "email": "email_agent",
    "chat": "chat_agent",
    "meeting": "meeting_agent",
    "review": "review_agent",
    "complaint": "complaint_agent",
    "legal": "legal_agent",
    "news": "news_agent",
    "job": "job_agent",
}


def route_by_type(state: GraphState) -> str:
    """
    Conditional-edge function consumed by ``StateGraph.add_conditional_edges``.

    Returns the node name that should execute next based on the classified
    ``text_type`` stored in the graph state.
    """
    text_type = state.get("text_type", "").lower().strip()
    if text_type not in TYPE_TO_NODE:
        raise ValueError(
            f"Unknown text_type '{text_type}'. Expected one of {VALID_TYPES}"
        )
    return TYPE_TO_NODE[text_type]
