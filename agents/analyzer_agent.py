"""
agents/analyzer_agent.py
─────────────────────────────────────────────────────────────────────────────
Analyzer Agent Node — deep scientific analysis of each paper via Gemini.

Responsibilities:
  • Call Gemini LLM for each fetched paper
  • Extract: key findings, methodology, equations, contributions, limitations
  • Return structured PaperAnalysis list
"""

import json
import logging
import re
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import settings
from core.state import PaperAnalysis, ResearchState

logger = logging.getLogger(__name__)

# ─── Prompts ─────────────────────────────────────────────────────────────────

_SYSTEM = """You are an elite physics researcher specializing in dark matter,
astrophysics, and cosmology. You analyze academic papers with scientific
precision and extract structured information with expert-level accuracy."""

_USER_TEMPLATE = """Analyze this research paper and return a JSON object.

PAPER:
Title: {title}
Authors: {authors}
Published: {published}
Abstract:
{abstract}

Return ONLY valid JSON with this exact structure (no markdown, no extra text):
{{
  "key_findings": [
    "Specific, quantitative finding 1 (include numbers/values where available)",
    "Specific finding 2",
    "Specific finding 3"
  ],
  "methodology": "Concise description of the research approach — experimental/theoretical/computational, key instruments, datasets, or mathematical frameworks used",
  "equations": [
    "Key equation or constraint (e.g., sigma_SI < 4.1e-47 cm^2 at 30 GeV WIMP mass)",
    "Another important relation if applicable"
  ],
  "contributions": [
    "Primary scientific contribution to the dark matter / astrophysics field",
    "Secondary contribution or broader implication"
  ],
  "limitations": [
    "Key assumption or limitation",
    "Another limitation if applicable"
  ],
  "relevance": "2-3 sentences explaining how this paper advances dark matter research, what specific aspect it addresses, and what knowledge gap it fills"
}}"""


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _parse_json(content: str) -> dict:
    """Robustly extract JSON from an LLM response."""
    content = content.strip()

    # Direct parse
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    for pat in [r"```json\s*(.*?)\s*```", r"```\s*(.*?)\s*```"]:
        m = re.search(pat, content, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass

    # Last resort: find first {...} block
    m = re.search(r"\{.*\}", content, re.DOTALL)
    if m:
        return json.loads(m.group(0))

    raise ValueError(f"Cannot extract JSON from: {content[:300]}")


def _fallback_analysis(paper: dict, reason: str) -> PaperAnalysis:
    """Return a minimal analysis when Gemini call fails."""
    return PaperAnalysis(
        arxiv_id=paper["arxiv_id"],
        title=paper["title"],
        authors=paper["authors"],
        published=paper["published"],
        key_findings=[f"[Auto-analysis failed: {reason}]", paper["abstract"][:200]],
        methodology="See abstract",
        equations=[],
        contributions=["See abstract"],
        limitations=["Automated analysis failed"],
        relevance=paper["abstract"][:400],
    )


# ─── Node ────────────────────────────────────────────────────────────────────

def analyzer_node(state: ResearchState) -> dict:
    """
    LangGraph node: Analyzer Agent.

    Args:
        state: ResearchState with 'papers' populated

    Returns:
        Dict with state updates: analyses, status
    """
    papers = state.get("papers", [])

    if not papers:
        logger.warning("⚠️  [Analyzer Agent] No papers to analyze")
        return {"analyses": [], "status": "no_papers_to_analyze"}

    logger.info(f"🔬 [Analyzer Agent] Analyzing {len(papers)} papers with {settings.llm_model}...")

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.2,
    )

    analyses: List[PaperAnalysis] = []

    for i, paper in enumerate(papers):
        logger.info(f"  📄 [{i + 1}/{len(papers)}] {paper['title'][:65]}...")

        try:
            prompt = _USER_TEMPLATE.format(
                title=paper["title"],
                authors=", ".join(paper["authors"][:4]),
                published=paper["published"],
                abstract=paper["abstract"],
            )

            response = llm.invoke([
                SystemMessage(content=_SYSTEM),
                HumanMessage(content=prompt),
            ])

            data = _parse_json(response.content)

            analysis: PaperAnalysis = {
                "arxiv_id":     paper["arxiv_id"],
                "title":        paper["title"],
                "authors":      paper["authors"],
                "published":    paper["published"],
                "key_findings": data.get("key_findings", []),
                "methodology":  data.get("methodology", "Not specified"),
                "equations":    data.get("equations", []),
                "contributions":data.get("contributions", []),
                "limitations":  data.get("limitations", []),
                "relevance":    data.get("relevance", ""),
            }
            analyses.append(analysis)
            logger.info(f"    ✅ Done")

        except (json.JSONDecodeError, ValueError) as exc:
            logger.error(f"    ❌ JSON parse error: {exc}")
            analyses.append(_fallback_analysis(paper, "JSON parse error"))

        except Exception as exc:
            logger.error(f"    ❌ LLM error: {exc}", exc_info=True)
            analyses.append(_fallback_analysis(paper, str(exc)))

    logger.info(f"✅ [Analyzer Agent] Completed {len(analyses)} analyses")
    return {"analyses": analyses, "status": "papers_analyzed"}
