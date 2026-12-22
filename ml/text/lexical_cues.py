"""Interpretable lexical and punctuation surface cues for text emotion context."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ml.text.preprocessor import clean_text

NEGATION_WORDS = frozenset(
    {"not", "no", "never", "neither", "nor", "nothing", "nowhere", "hardly", "barely"}
)


@dataclass(frozen=True)
class LexicalCueSummary:
    """Interpretable lexical and punctuation indicators extracted from input text."""

    char_count: int
    token_count: int
    negation_count: int
    exclamation_count: int
    question_count: int
    uppercase_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_lexical_cues(text: str) -> LexicalCueSummary:
    """Extract surface cues from raw and normalized text."""
    raw = text or ""
    cleaned_tokens = clean_text(raw).split()
    neg_count = sum(1 for tok in cleaned_tokens if tok in NEGATION_WORDS)
    excl = raw.count("!")
    quest = raw.count("?")
    alpha_chars = [c for c in raw if c.isalpha()]
    upper_ratio = (
        sum(1 for c in alpha_chars if c.isupper()) / float(len(alpha_chars))
        if alpha_chars
        else 0.0
    )
    return LexicalCueSummary(
        char_count=len(raw),
        token_count=len(cleaned_tokens),
        negation_count=neg_count,
        exclamation_count=excl,
        question_count=quest,
        uppercase_ratio=round(upper_ratio, 4),
    )
