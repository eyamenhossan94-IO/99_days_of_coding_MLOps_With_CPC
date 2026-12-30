"""Multinomial Naive Bayes text classifier with Laplace smoothing."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Sequence


class MultinomialNaiveBayes:
    """Simple bag-of-tokens Naive Bayes classifier."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.class_log_priors_: dict[str, float] = {}
        self.token_counts_: dict[str, Counter[str]] = defaultdict(Counter)
        self.class_totals_: dict[str, int] = defaultdict(int)
        self.vocab_: set[str] = set()

    def fit(self, documents: Sequence[Sequence[str]], labels: Sequence[str]) -> "MultinomialNaiveBayes":
        label_counts = Counter(labels)
        total_docs = len(labels)
        self.class_log_priors_ = {
            cls: math.log(cnt / total_docs) for cls, cnt in label_counts.items()
        }
        for doc, cls in zip(documents, labels):
            for tok in doc:
                self.token_counts_[cls][tok] += 1
                self.class_totals_[cls] += 1
                self.vocab_.add(tok)
        return self

    def predict(self, documents: Sequence[Sequence[str]]) -> list[str]:
        vocab_size = max(1, len(self.vocab_))
        preds: list[str] = []
        for doc in documents:
            best_cls = ""
            best_score = float("-inf")
            for cls, log_prior in self.class_log_priors_.items():
                denom = self.class_totals_[cls] + self.alpha * vocab_size
                score = log_prior
                for tok in doc:
                    score += math.log((self.token_counts_[cls][tok] + self.alpha) / denom)
                if score > best_score:
                    best_score = score
                    best_cls = cls
            preds.append(best_cls)
        return preds
