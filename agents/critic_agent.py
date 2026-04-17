"""
agents/critic_agent.py
─────────────────────────────────────────────────────────────────────────────
Critic Agent Node — scientific peer review of the draft report.

Responsibilities:
  • Review the draft for scientific accuracy, completeness, synthesis quality
  • Assign a quality score (0–100)
  • Provide structured feedback for revision
  • Set final_report when score ≥ 80 or verdict is ACCEPT
"""

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import settings
from core.state import ResearchState

logger = logging.getLogger(__name__)

# ─── Prompts ─────────────────────────────────────────────────────────────────

_SYSTEM = """You are a rigorous scientific peer reviewer for Physical Review Letters
and Nature Astronomy. You specialize in dark matter physics, cosmology, and
astrophysics. Your reviews are thorough, fair, constructive, and precise."""

_PROMPT_TEMPLATE = (
    "Review this research synthesis report and provide a structured evaluation.\n\n"
    "RESEARCH QUERY: \"{query}\"\n"
    "PAPERS ANALYZED: {paper_count}\n\n"
    "--- REPORT ---\n"
    "{report_text}\n"
    "--- END REPORT ---\n\n"
    "Evaluate on these criteria and return ONLY valid JSON (no markdown, no extra text):\n"
    "{{\n"
    '  "quality_score": <integer 0-100>,\n'
    '  "overall_assessment": "<2-3 sentence overall evaluation>",\n'
    '  "scientific_accuracy": "<High|Medium|Low> — <brief explanation>",\n'
    '  "completeness": "<assessment: are all papers adequately covered, all key findings included?>",\n'
    '  "synthesis_quality": "<assessment: how well are cross-paper insights connected?>",\n'
    '  "writing_quality": "<assessment: academic tone, clarity, structure>",\n'
    '  "strengths": ["<strength 1>", "<strength 2>", "<strength 3>"],\n'
    '  "weaknesses": ["<weakness 1>", "<weakness 2>"],\n'
    '  "revision_requests": ["<specific actionable request 1>", "<specific request 2>"],\n'
    '  "verdict": "ACCEPT" or "REVISE"\n'
    "}}\n\n"
    "Scoring rubric:\n"
    "90–100: Exceptional — publication-quality, scientifically rigorous\n"
    "80–89:  Strong — minor improvements possible, excellent for portfolio\n"
    "70–79:  Good — specific improvements needed\n"
    "60–69:  Adequate — significant gaps or inaccuracies\n"
    "<60:    Weak — major revision required\n"
)


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _parse_review(content: str) -> dict:
    """Safely extract JSON from LLM review response."""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"```(?:json)?\s*(.*?)\s*```", r"\1", content, flags=re.DOTALL)
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def _format_feedback(review: dict, score: int, verdict: str) -> str:
    """Build human-readable feedback string from review dict."""
    lines = [
        f"SCORE: {score}/100  |  VERDICT: {verdict}",
        f"\nOVERALL: {review.get('overall_assessment', '')}",
        f"\nSCIENTIFIC ACCURACY : {review.get('scientific_accuracy', '')}",
        f"COMPLETENESS        : {review.get('completeness', '')}",
        f"SYNTHESIS QUALITY   : {review.get('synthesis_quality', '')}",
        f"WRITING QUALITY     : {review.get('writing_quality', '')}",
        "\n✅ STRENGTHS:",
        *[f"  + {s}" for s in review.get("strengths", [])],
        "\n❌ WEAKNESSES:",
        *[f"  - {w}" for w in review.get("weaknesses", [])],
        "\n📝 REVISION REQUESTS:",
        *[f"  • {r}" for r in review.get("revision_requests", [])],
    ]
    return "\n".join(lines)


# ─── Node ────────────────────────────────────────────────────────────────────

def critic_node(state: ResearchState) -> dict:
    """
    LangGraph node: Critic Agent.

    Args:
        state: ResearchState with 'draft_report' populated

    Returns:
        Dict with state updates: quality_score, critic_feedback, final_report, status
    """
    draft_report = state.get("draft_report", "")
    query = state.get("query", "")
    analyses = state.get("analyses", [])
    iteration = state.get("iteration", 0)

    logger.info(f"🧐 [Critic Agent] Reviewing report (post-iteration {iteration})...")

    # Guard: skip review if report is empty or errored
    if not draft_report or draft_report.startswith("# Error") or draft_report.startswith("# Report Generation"):
        logger.warning("⚠️  [Critic Agent] Invalid report — skipping review")
        return {
            "quality_score": 0,
            "critic_feedback": "No valid report to review.",
            "final_report": draft_report,
            "status": "critic_error",
        }

    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=0.3,
    )

    # Truncate report to stay within token budget
    report_text = draft_report[:7000]
    if len(draft_report) > 7000:
        report_text += f"\n\n[... truncated — full report is {len(draft_report):,} chars ...]"

    prompt = _PROMPT_TEMPLATE.format(
        query=query,
        paper_count=len(analyses),
        report_text=report_text,
    )

    try:
        response = llm.invoke([
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=prompt),
        ])

        review = _parse_review(response.content)
        score = max(0, min(100, int(review.get("quality_score", 70))))
        verdict = review.get("verdict", "REVISE")
        feedback = _format_feedback(review, score, verdict)

        logger.info(f"📊 [Critic Agent] Score={score}/100 | Verdict={verdict}")

        # Accept if score ≥ 80 or explicit ACCEPT
        if score >= 80 or verdict == "ACCEPT":
            logger.info("✅ [Critic Agent] Report ACCEPTED")
            return {
                "quality_score": score,
                "critic_feedback": feedback,
                "final_report": draft_report,
                "status": "report_finalized",
            }
        else:
            logger.info(f"🔄 [Critic Agent] Revision needed (score {score} < 80)")
            return {
                "quality_score": score,
                "critic_feedback": feedback,
                "final_report": draft_report,   # keep as fallback
                "status": "revision_requested",
            }

    except (json.JSONDecodeError, ValueError) as exc:
        logger.error(f"❌ [Critic Agent] JSON parse error: {exc}")
        # Accept gracefully if we can't review
        return {
            "quality_score": 75,
            "critic_feedback": f"Review parsing failed: {exc}. Accepting current draft.",
            "final_report": draft_report,
            "status": "report_finalized",
        }

    except Exception as exc:
        logger.error(f"❌ [Critic Agent] Unexpected error: {exc}", exc_info=True)
        return {
            "quality_score": 70,
            "critic_feedback": f"Critic failed: {exc}",
            "final_report": draft_report,
            "status": "critic_error",
        }
