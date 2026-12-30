"""Simple Bag-of-Words and TF-IDF text vectorizer."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Sequence


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class TfidfVectorizer:
    """Fit a vocabulary with smooth IDF weights and transform documents."""

    def __init__(self) -> None:
        self.vocab_: dict[str, int] = {}
        self.idf_: list[float] = []

    def fit(self, documents: Sequence[str]) -> "TfidfVectorizer":
        n_docs = len(documents)
        if n_docs == 0:
            raise ValueError("Cannot fit TfidfVectorizer on empty corpus.")
        doc_freq: Counter[str] = Counter()
        for doc in documents:
            doc_freq.update(set(tokenize_text(doc)))

        sorted_terms = sorted(doc_freq.keys())
        self.vocab_ = {term: idx for idx, term in enumerate(sorted_terms)}
        self.idf_ = [
            math.log((1 + n_docs) / (1 + doc_freq[term])) + 1.0
            for term in sorted_terms
        ]
        return self

    def transform(self, documents: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for doc in documents:
            tokens = tokenize_text(doc)
            counts = Counter(tokens)
            total = max(1, len(tokens))
            vec = [0.0] * len(self.vocab_)
            for term, cnt in counts.items():
                idx = self.vocab_.get(term)
                if idx is not None:
                    vec[idx] = (cnt / total) * self.idf_[idx]
            vectors.append(vec)
        return vectors
