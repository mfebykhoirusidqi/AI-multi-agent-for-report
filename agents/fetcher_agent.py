"""
agents/fetcher_agent.py
─────────────────────────────────────────────────────────────────────────────
Fetcher Agent Node — searches arXiv and retrieves paper metadata.

Responsibilities:
  • Accept the research query from state
  • Call arXiv API via search_arxiv()
  • Return structured PaperInfo list
"""

import logging

from core.state import ResearchState
from tools.arxiv_tool import search_arxiv

logger = logging.getLogger(__name__)


def fetcher_node(state: ResearchState) -> dict:
    """
    LangGraph node: Fetcher Agent.

    Args:
        state: Current ResearchState

    Returns:
        Dict with state updates: papers, status, error
    """
    query = state["query"]
    max_papers = state.get("max_papers", 5)

    logger.info(f"🔍 [Fetcher Agent] Query='{query}' | max_papers={max_papers}")

    try:
        papers = search_arxiv(query=query, max_results=max_papers)

        if not papers:
            logger.warning("⚠️  [Fetcher Agent] No papers found")
            return {
                "papers": [],
                "status": "no_papers_found",
                "error": f"No papers found for query: '{query}'. Try different keywords.",
            }

        logger.info(f"✅ [Fetcher Agent] Fetched {len(papers)} papers")
        return {
            "papers": papers,
            "status": "papers_fetched",
            "error": None,
        }

    except Exception as exc:
        logger.error(f"❌ [Fetcher Agent] {exc}", exc_info=True)
        return {
            "papers": [],
            "status": "fetch_error",
            "error": f"Fetcher error: {exc}",
        }
