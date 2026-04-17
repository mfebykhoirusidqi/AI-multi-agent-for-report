"""
core/state.py
─────────────────────────────────────────────────────────────────────────────
LangGraph shared state definition for the Physics Research Multi-Agent System.
All agent nodes read from and write updates to this state.
"""

import operator
from typing import Annotated, List, Optional, TypedDict

from langchain_core.messages import BaseMessage


class PaperInfo(TypedDict):
    """Metadata for a single arXiv paper."""
    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    published: str      # ISO date string e.g. "2024-03-15"
    pdf_url: str


class PaperAnalysis(TypedDict):
    """Structured scientific analysis of a single paper."""
    arxiv_id: str
    title: str
    authors: List[str]
    published: str
    key_findings: List[str]
    methodology: str
    equations: List[str]
    contributions: List[str]
    limitations: List[str]
    relevance: str          # relevance to the main research topic


class ResearchState(TypedDict):
    """
    Shared state that flows through the LangGraph pipeline.

    Graph flow:
        START → fetcher → analyzer → writer → critic
                                        ↑         │
                                        └──revise──┘  (if score < 80)
                                                  │
                                                 END  (if score ≥ 80 or max iters)
    """

    # ── Input ─────────────────────────────────────────────────────────────────
    query: str                      # Research search query
    max_papers: int                 # Max number of papers to fetch
    topic: str                      # Human-readable topic label

    # ── Fetcher output ────────────────────────────────────────────────────────
    papers: List[PaperInfo]

    # ── Analyzer output ───────────────────────────────────────────────────────
    analyses: List[PaperAnalysis]

    # ── Writer output (evolves across iterations) ─────────────────────────────
    draft_report: str               # Current draft report (Markdown)

    # ── Critic output ─────────────────────────────────────────────────────────
    critic_feedback: str            # Structured feedback text
    final_report: str               # Accepted final report
    quality_score: int              # 0–100 quality score

    # ── Control flow ──────────────────────────────────────────────────────────
    iteration: int                  # Current writer iteration (starts at 0)
    status: str                     # Current pipeline status tag
    error: Optional[str]            # Error message if any

    # ── Message history (accumulated with operator.add) ───────────────────────
    messages: Annotated[List[BaseMessage], operator.add]
