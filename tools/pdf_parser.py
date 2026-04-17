"""
tools/pdf_parser.py
─────────────────────────────────────────────────────────────────────────────
Utility for parsing paper content.
In the current pipeline we primarily use abstracts from arXiv.
This module provides helper utilities for more advanced text processing.
"""

import logging
import re
from typing import Dict

logger = logging.getLogger(__name__)


def parse_abstract_structure(abstract: str) -> Dict[str, str]:
    """
    Heuristically decompose an abstract into semantic sections.

    Args:
        abstract: Full abstract text from arXiv

    Returns:
        Dict with keys: motivation, problem, methodology, results, full_abstract
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', abstract) if s.strip()]

    return {
        "motivation":  sentences[0] if len(sentences) > 0 else "",
        "problem":     sentences[1] if len(sentences) > 1 else "",
        "methodology": sentences[2] if len(sentences) > 2 else "",
        "results":     " ".join(sentences[3:]) if len(sentences) > 3 else "",
        "full_abstract": abstract,
    }


def clean_text(text: str) -> str:
    """Remove excessive whitespace and normalize Unicode."""
    text = re.sub(r'\s+', ' ', text)
    text = text.replace('\u00ad', '')   # soft hyphen
    return text.strip()
