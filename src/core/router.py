"""Conditional-edge functions for the LangGraph workflow.

These are pure functions of state, so they're trivially unit-testable. Each one
returns the name of the next node.

Routing overview::

    input_guardrail ──blocked──────────────────────────────────────────────▶ finalize
          │ ok
    query_handler ──research─▶ research_agent ⇄ research_tools ─▶ post_research_router
          │                                                             │
          ├─blog──────▶ blog_writer ⇄ blog_tools ─────┐                 │
          ├─linkedin──▶ linkedin_writer ⇄ linkedin_tools ─┤◀────────────┤
          ├─report────▶ content_strategist ───────────┤                 │
          │                                            ▼                 │
          │                                       quality_gate ──revise──▶ (same writer)
          │                                            │ pass / max revisions
          ├─image─────▶ image_generator ─────────────────────────────────▶ finalize
          ├─campaign──▶ campaign_dispatch ═╦═ Send ▶ campaign_branch (blog lane)     ╗
          │  (also after research)         ╠═ Send ▶ campaign_branch (LinkedIn lane) ╠▶ campaign_join ▶ finalize
          │                                ╚═ Send ▶ campaign_branch (image lane)    ╝
          └─general───▶ general ─────────────────────────────────────────▶ finalize

Each campaign lane is an isolated subgraph (writer ⇄ tools ▶ quality_gate ⇄ revise), so the
formats run at the same time and a campaign takes about as long as its slowest format.
"""

from __future__ import annotations

from langgraph.types import Send

from src.agents import should_continue_tools
from src.workflow.state_management import ContentState

WRITER_NODES = {
    "blog": "blog_writer",
    "linkedin": "linkedin_writer",
    "image": "image_generator",
    "report": "content_strategist",
}

__all__ = [
    "WRITER_NODES",
    "branch_input",
    "fan_out_campaign",
    "route_after_quality",
    "route_after_research",
    "route_initial",
    "route_input",
    "route_next_pending",
    "should_continue_tools",
]


def route_input(state: ContentState) -> str:
    return "finalize" if state.get("route") == "blocked" else "query_handler"


def route_initial(state: ContentState) -> str:
    route = state.get("route", "general")
    if route == "research":
        return "research_agent"
    if route == "campaign":
        return "campaign_dispatch" if state.get("pending_formats") else "finalize"
    if route in WRITER_NODES:
        return WRITER_NODES[route]
    return "general"


def route_after_research(state: ContentState) -> str:
    if state.get("pending_formats"):  # a campaign: start every format at once
        return "campaign_dispatch"
    return WRITER_NODES.get(state.get("next_after_research", "report"), "content_strategist")


# Read by the writers; everything else a lane needs starts empty, so lanes can't see each other.
_SHARED_KEYS = ("user_input", "request", "brand", "research", "sources")


def branch_input(state: ContentState, fmt: str) -> dict:
    """The isolated starting state for one campaign lane."""
    shared = {key: state[key] for key in _SHARED_KEYS if key in state}
    return {**shared, "campaign_format": fmt, "pending_formats": [fmt], "agent_scratch": [],
            "revision_count": 0, "revision_feedback": "", "quality_target": "", "quality": {},
            "outputs_this_turn": [], "warnings": [], "images": []}


def fan_out_campaign(state: ContentState) -> list[Send]:
    """One ``Send`` per campaign format: LangGraph runs the lanes in parallel."""
    formats = [f for f in dict.fromkeys(state.get("pending_formats", [])) if f in WRITER_NODES]
    return [Send("campaign_branch", branch_input(state, fmt)) for fmt in formats]


def route_next_pending(state: ContentState) -> str:
    """After an artifact is finished: continue the campaign queue, or finish the turn."""
    pending = state.get("pending_formats", [])
    return WRITER_NODES.get(pending[0], "finalize") if pending else "finalize"


def route_after_quality(state: ContentState) -> str:
    if state.get("revision_feedback") and state.get("quality_target") in WRITER_NODES:
        return WRITER_NODES[state["quality_target"]]
    return route_next_pending(state)
