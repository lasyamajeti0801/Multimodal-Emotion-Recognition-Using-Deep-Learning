"""Unit tests for text lexical surface cue extraction."""

from __future__ import annotations

from ml.text.lexical_cues import extract_lexical_cues


def test_lexical_cues_counts_negations_punctuation_and_caps() -> None:
    cues = extract_lexical_cues("NO! I didn't expect THAT?!")
    assert cues.exclamation_count == 2
    assert cues.question_count == 1
    assert cues.negation_count >= 1
    assert cues.uppercase_ratio > 0.2


def test_empty_text_cues_return_zeroes() -> None:
    cues = extract_lexical_cues("")
    assert cues.token_count == 0
    assert cues.uppercase_ratio == 0.0
