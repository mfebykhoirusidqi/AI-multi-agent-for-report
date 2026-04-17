"""
core/graph.py
─────────────────────────────────────────────────────────────────────────────
Builds and compiles the LangGraph StateGraph for the physics research pipeline.

Pipeline flow:
    START
      │
      ▼
  [fetcher]  ──── searches arXiv, returns paper metadata
      │
      ▼
  [analyzer] ──── calls Gemini to analyze each paper deeply
      │
      ▼
  [writer]   ──── synthesizes all analyses into full Markdown report
      │
      ▼
  [critic]   ──── peer-reviews report, gives quality score 0-100
      │
      ├── score ≥ 80  ──────────────────────────────────────► END
      │   OR iteration ≥ max_iterations
      │
      └── score < 80  ──────────────────────────────────────► [writer]  (revision loop)
"""

import logging

from langgraph.graph import END, StateGraph

from agents.analyzer_agent import analyzer_node
from agents.critic_agent import critic_node
from agents.fetcher_agent import fetcher_node
from agents.writer_agent import writer_node
from core.config import settings
from core.state import ResearchState

logger = logging.getLogger(__name__)


# ─── Conditional Edge Logic ───────────────────────────────────────────────────

def should_revise(state: ResearchState) -> str:
    """
    Decide whether to send the writer back for revision or finalize.

    Returns:
        "revise" → loop back to writer node
        "end"    → terminate the graph
    """
    score = state.get("quality_score", 0)
    iteration = state.get("iteration", 0)

    logger.info(
        f"📊 [Graph] Critic decision | score={score}/100 | "
        f"iteration={iteration}/{settings.max_iterations}"
    )

    if score >= 80 or iteration >= settings.max_iterations:
        logger.info("✅ [Graph] Report finalized — proceeding to END")
        return "end"
    else:
        logger.info(f"🔄 [Graph] Requesting revision #{iteration + 1}")
        return "revise"


# ─── Graph Builder ────────────────────────────────────────────────────────────

def build_graph():
    """
    Build and compile the Physics Research Multi-Agent LangGraph.

    Returns:
        Compiled LangGraph CompiledStateGraph
    """
    builder = StateGraph(ResearchState)

    # Register agent nodes
    builder.add_node("fetcher",  fetcher_node)
    builder.add_node("analyzer", analyzer_node)
    builder.add_node("writer",   writer_node)
    builder.add_node("critic",   critic_node)

    # Entry point
    builder.set_entry_point("fetcher")

    # Linear edges
    builder.add_edge("fetcher",  "analyzer")
    builder.add_edge("analyzer", "writer")
    builder.add_edge("writer",   "critic")

    # Conditional edge: critic → writer (revise) | END (accept)
    builder.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise": "writer",
            "end":    END,
        },
    )

    compiled = builder.compile()
    logger.info("🕸️  [Graph] LangGraph compiled successfully")
    return compiled
