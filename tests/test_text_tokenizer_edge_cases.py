"""Edge-case tests for text preprocessing and deterministic tokenization."""

from __future__ import annotations

from ml.text.preprocessor import SimpleWordTokenizer, clean_text


def test_clean_text_strips_urls_mentions_and_expands_contractions() -> None:
    cleaned = clean_text("@alice I'm really excited!! Check https://example.com today")
    assert "@alice" not in cleaned
    assert "https" not in cleaned
    assert "i am" in cleaned
    assert "!!" in cleaned


def test_tokenizer_fit_and_fixed_length_padding() -> None:
    tok = SimpleWordTokenizer.fit(["happy joyful calm", "angry frustrated"], max_vocab=20, max_length=6)
    ids, tokens = tok.encode("happy unknownword")
    assert len(ids) == 6
    assert tokens == ["happy", "unknownword"]
    assert ids[1] == tok.vocab[SimpleWordTokenizer.UNK_TOKEN]
    assert ids[2:] == [0, 0, 0, 0]
