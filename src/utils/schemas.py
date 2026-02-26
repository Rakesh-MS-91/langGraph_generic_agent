"""
Shared state definition and per-type Pydantic output schemas.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# LangGraph shared state
# ---------------------------------------------------------------------------

class GraphState(TypedDict, total=False):
    """State dictionary shared across every node in the graph."""
    input_text: str
    text_type: str
    structured_output: Dict[str, Any]
    valid: bool
    error: Optional[str]


# ---------------------------------------------------------------------------
# Per-type output schemas
# ---------------------------------------------------------------------------

# --- Email ---
class EmailActionItem(BaseModel):
    action: str = Field(..., description="Action to be taken")
    assignee: str = Field(..., description="Person responsible")
    deadline: str = Field("", description="Due date if mentioned")


class EmailOutput(BaseModel):
    action_items: List[EmailActionItem] = Field(default_factory=list)


# --- Chat ---
class ChatIssueResolution(BaseModel):
    issue: str = Field(..., description="Issue raised")
    resolution: str = Field("", description="Resolution or response")


class ChatOutput(BaseModel):
    issues: List[ChatIssueResolution] = Field(default_factory=list)


# --- Meeting ---
class MeetingDecision(BaseModel):
    decision: str = Field(..., description="Decision made")
    owner: str = Field(..., description="Person responsible")
    deadline: str = Field("", description="Deadline if mentioned")


class MeetingOutput(BaseModel):
    decisions: List[MeetingDecision] = Field(default_factory=list)


# --- Review ---
class ReviewAspect(BaseModel):
    aspect: str = Field(..., description="Aspect being reviewed")
    sentiment: str = Field(..., description="positive | negative | neutral")
    comment: str = Field("", description="Supporting detail")


class ReviewOutput(BaseModel):
    aspects: List[ReviewAspect] = Field(default_factory=list)


# --- Complaint ---
class ComplaintEntry(BaseModel):
    cause: str = Field(..., description="Root cause of the complaint")
    category: str = Field(..., description="Category label")


class ComplaintOutput(BaseModel):
    complaints: List[ComplaintEntry] = Field(default_factory=list)


# --- Legal ---
class LegalNode(BaseModel):
    id: str = Field(..., description="Unique node identifier")
    label: str = Field(..., description="Entity name")
    type: str = Field("", description="Entity type")


class LegalEdge(BaseModel):
    source: str = Field(..., description="Source node id")
    target: str = Field(..., description="Target node id")
    relationship: str = Field(..., description="Relationship label")


class LegalOutput(BaseModel):
    nodes: List[LegalNode] = Field(default_factory=list)
    edges: List[LegalEdge] = Field(default_factory=list)


# --- News ---
class NewsEvent(BaseModel):
    who: str = Field(..., description="Person / org involved")
    what: str = Field(..., description="What happened")
    when: str = Field("", description="Date / time")
    where: str = Field("", description="Location")


class NewsOutput(BaseModel):
    events: List[NewsEvent] = Field(default_factory=list)


# --- Job ---
class SkillEntry(BaseModel):
    skill: str = Field(..., description="Skill name")
    level: str = Field("", description="Required proficiency")
    category: str = Field("", description="Skill category")


class JobOutput(BaseModel):
    skills: List[SkillEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema map  —  text_type string  →  Pydantic model class
# ---------------------------------------------------------------------------

SCHEMA_MAP: Dict[str, Type[BaseModel]] = {
    "email": EmailOutput,
    "chat": ChatOutput,
    "meeting": MeetingOutput,
    "review": ReviewOutput,
    "complaint": ComplaintOutput,
    "legal": LegalOutput,
    "news": NewsOutput,
    "job": JobOutput,
}

# All valid type labels (used by classifier & validator)
VALID_TYPES = list(SCHEMA_MAP.keys())
