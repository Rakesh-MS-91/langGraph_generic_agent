"""
main.py — builds and runs the multi-agent LangGraph text-classification,
routing, structuring, and validation workflow.

Usage:
    python -m src.main "Your input text here"
    python -m src.main --file path/to/input.txt
"""

from __future__ import annotations

import argparse
import json
import sys

from langgraph.graph import END, StateGraph

# -- agents ------------------------------------------------------------------
from src.agents.classifier_agent import classifier_agent
from src.agents.email_agent import email_agent
from src.agents.chat_agent import chat_agent
from src.agents.meeting_agent import meeting_agent
from src.agents.review_agent import review_agent
from src.agents.complaint_agent import complaint_agent
from src.agents.legal_agent import legal_agent
from src.agents.news_agent import news_agent
from src.agents.job_agent import job_agent
from src.agents.validator_agent import validator_agent

# -- utils --------------------------------------------------------------------
from src.utils.schemas import GraphState
from src.utils.routers import route_by_type, TYPE_TO_NODE


# ---------------------------------------------------------------------------
# Final output node
# ---------------------------------------------------------------------------

def final_output_node(state: GraphState) -> GraphState:
    """Produce clean structured output ready for downstream consumption."""
    return {
        "structured_output": {
            "type": state["text_type"],
            "structured_output": state.get("structured_output", {}),
            "valid": state.get("valid", False),
            "error": state.get("error"),
        }
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the multi-agent workflow graph."""
    graph = StateGraph(GraphState)

    # 1. Classification
    graph.add_node("classifier", classifier_agent)

    # 2. Processing agents (one per type)
    graph.add_node("email_agent", email_agent)
    graph.add_node("chat_agent", chat_agent)
    graph.add_node("meeting_agent", meeting_agent)
    graph.add_node("review_agent", review_agent)
    graph.add_node("complaint_agent", complaint_agent)
    graph.add_node("legal_agent", legal_agent)
    graph.add_node("news_agent", news_agent)
    graph.add_node("job_agent", job_agent)

    # 3. Validator
    graph.add_node("validator", validator_agent)

    # 4. Final output
    graph.add_node("final_output", final_output_node)

    # -- edges ---------------------------------------------------------------

    # Entry → classifier
    graph.set_entry_point("classifier")

    # Classifier → conditional routing to the correct processing agent
    graph.add_conditional_edges(
        "classifier",
        route_by_type,
        TYPE_TO_NODE,   # mapping returned value → node name
    )

    # Every processing agent → validator
    for node_name in TYPE_TO_NODE.values():
        graph.add_edge(node_name, "validator")

    # Validator → final output → END
    graph.add_edge("validator", "final_output")
    graph.add_edge("final_output", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-agent text classification & structuring pipeline"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("text", nargs="?", help="Raw input text to process")
    group.add_argument("--file", "-f", help="Path to a text file to process")
    args = parser.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            input_text = fh.read()
    else:
        input_text = args.text

    if not input_text or not input_text.strip():
        print("Error: empty input text.", file=sys.stderr)
        sys.exit(1)

    app = build_graph()
    result = app.invoke({"input_text": input_text})

    # Print the final structured output
    output = result.get("structured_output", {})
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
