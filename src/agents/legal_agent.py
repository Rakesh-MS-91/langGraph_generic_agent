"""
Legal Agent — extracts entities and relationships as a graph (nodes + edges)
from legal or contractual text.

Output schema: LegalOutput (nodes: [{id, label, type}], edges: [{source, target, relationship}])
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

_SYSTEM_PROMPT = """You are a legal-text processing agent.
Given the legal text below, extract all entities and the relationships between
them as a knowledge graph.

Return ONLY a JSON object in this exact format:
{
  "nodes": [
    {"id": "1", "label": "Entity Name", "type": "person | organization | clause | ..."}
  ],
  "edges": [
    {"source": "1", "target": "2", "relationship": "..."}
  ]
}

Do NOT include any other text or explanation."""


def legal_agent(state: GraphState) -> GraphState:
    """Extract entities + relationships from legal text."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
