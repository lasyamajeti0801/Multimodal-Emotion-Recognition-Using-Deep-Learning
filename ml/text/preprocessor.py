"""NLP preprocessing, contraction expansion, and deterministic word tokenizer."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

CONTRACTIONS: dict[str, str] = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "couldn't": "could not",
    "won't": "will not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "i'm": "i am",
    "you're": "you are",
    "they're": "they are",
    "we're": "we are",
    "it's": "it is",
    "that's": "that is",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
_TOKEN_RE = re.compile(r"[a-z0-9']+|[!?]+")


def clean_text(text: str) -> str:
    """Normalize unicode, expand contractions, strip URLs/mentions, preserve affect punctuation."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text).strip()
    norm = _URL_RE.sub(" ", norm)
    norm = _MENTION_RE.sub(" ", norm)
    norm = norm.lower()
    for src, dst in CONTRACTIONS.items():
        norm = re.sub(rf"\b{re.escape(src)}\b", dst, norm)
    tokens = _TOKEN_RE.findall(norm)
    return " ".join(tokens)


class SimpleWordTokenizer:
    """Compact deterministic tokenizer with saveable vocabulary for BiGRU-Attention."""

    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"

    def __init__(self, vocab: dict[str, int] | None = None, max_length: int = 64) -> None:
        self.max_length = max_length
        self.vocab: dict[str, int] = vocab or {self.PAD_TOKEN: 0, self.UNK_TOKEN: 1}

    @classmethod
    def fit(cls, texts: list[str], max_vocab: int = 8000, max_length: int = 64) -> SimpleWordTokenizer:
        counts: Counter[str] = Counter()
        for raw in texts:
            for tok in clean_text(raw).split():
                counts[tok] += 1
        vocab = {cls.PAD_TOKEN: 0, cls.UNK_TOKEN: 1}
        for tok, _ in counts.most_common(max(0, max_vocab - 2)):
            vocab[tok] = len(vocab)
        return cls(vocab=vocab, max_length=max_length)

    def tokenize(self, text: str) -> list[str]:
        cleaned = clean_text(text)
        return cleaned.split()[: self.max_length]

    def encode(self, text: str) -> tuple[list[int], list[str]]:
        tokens = self.tokenize(text)
        unk_id = self.vocab.get(self.UNK_TOKEN, 1)
        ids = [self.vocab.get(tok, unk_id) for tok in tokens]
        if len(ids) < self.max_length:
            ids = ids + [0] * (self.max_length - len(ids))
        return ids[: self.max_length], tokens
