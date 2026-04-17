"""
tools/arxiv_tool.py
─────────────────────────────────────────────────────────────────────────────
Wrapper around the `arxiv` Python library for paper search and retrieval.
Used by the Fetcher Agent node.
"""

import logging
from typing import List

import arxiv

from core.state import PaperInfo

logger = logging.getLogger(__name__)


def search_arxiv(query: str, max_results: int = 5) -> List[PaperInfo]:
    """
    Search arXiv for papers matching the query.

    Args:
        query:       Search query string (e.g., "dark matter WIMP direct detection")
        max_results: Maximum number of papers to retrieve

    Returns:
        List of PaperInfo TypedDicts with paper metadata
    """
    logger.info(f"📡 arXiv search: '{query}' | max={max_results}")

    client = arxiv.Client(
        page_size=max_results,
        delay_seconds=2.0,
        num_retries=3,
    )

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
        sort_order=arxiv.SortOrder.Descending,
    )

    papers: List[PaperInfo] = []

    for result in client.results(search):
        # Strip version suffix from arXiv ID (e.g., "2401.12345v2" → "2401.12345")
        raw_id = result.entry_id.split("/")[-1]
        arxiv_id = raw_id.rsplit("v", 1)[0] if ("v" in raw_id and raw_id.split("v")[-1].isdigit()) else raw_id

        paper: PaperInfo = {
            "arxiv_id": arxiv_id,
            "title": result.title.strip().replace("\n", " "),
            "authors": [str(a) for a in result.authors[:6]],
            "abstract": result.summary.replace("\n", " ").strip(),
            "published": result.published.strftime("%Y-%m-%d"),
            "pdf_url": result.pdf_url or "",
        }
        papers.append(paper)
        logger.info(f"  ✓ [{paper['published']}] {paper['title'][:70]}...")

    logger.info(f"✅ Retrieved {len(papers)} papers")
    return papers
