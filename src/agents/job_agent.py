"""
Job Agent — extracts a skill matrix from job descriptions.

Output schema: JobOutput (skills: [{skill, level, category}])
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

_SYSTEM_PROMPT = """You are a job-description processing agent.
Given the job description below, extract all required skills as a skill matrix.

Return ONLY a JSON object in this exact format:
{
  "skills": [
    {"skill": "...", "level": "beginner | intermediate | advanced | expert", "category": "..."}
  ]
}

If a level is not explicitly stated, infer it from context. Use an empty string
if truly indeterminate.
Do NOT include any other text or explanation."""


def job_agent(state: GraphState) -> GraphState:
    """Extract skill matrix from a job description."""
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=state["input_text"]),
    ]
    response = _llm.invoke(messages)
    structured_output = json.loads(response.content.strip())
    return {"structured_output": structured_output}
