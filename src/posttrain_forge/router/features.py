"""Leak-free prompt feature extraction for the complexity router.

Structural signals are stateless (computed per prompt). Lexical semantics use
``TfidfVectorizer`` + ``TruncatedSVD`` fitted STRICTLY inside each CV training
fold (via this transformer's ``fit``), so validation/test rows never influence
the vocabulary or the embedding space (zero-leakage invariant, see
``tests/test_router_features.py``).
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

_STRUCTURAL_FEATURES = [
    "token_count",
    "char_count",
    "code_fence_count",
    "indent_depth_max",
    "math_operator_density",
    "constraint_count",
    "imperative_count",
    "lexical_entropy",
    "json_request_flag",
    "multi_hop_flag",
    "question_mark_count",
    "newline_count",
]
N_STRUCTURAL = len(_STRUCTURAL_FEATURES)
N_SEMANTIC = 8
SEMANTIC_FEATURES = [f"svd_{i}" for i in range(N_SEMANTIC)]
FEATURE_NAMES = _STRUCTURAL_FEATURES + SEMANTIC_FEATURES

_MATH_OPERATORS = re.compile(
    r"[+\-*/^=<>]|\\(?:frac|sum|prod|int|sqrt|log|exp|sin|cos|tan|leq|geq|cdot|times)"
)
_CONSTRAINTS = re.compile(
    r"\b(?:must|should|at most|at least|no more than|exactly|within|limit)\b", re.I
)
_IMPERATIVES = re.compile(
    r"\b(?:write|implement|create|build|generate|fix|refactor|optimize|compute|solve|derive|prove)\b",
    re.I,
)
_MULTI_HOP = re.compile(r"\b(?:then|after that|next|second|finally|followed by)\b", re.I)
_JSON_HINTS = re.compile(r"\b(?:json|schema|parse|validate|structured output|api response)\b", re.I)
_CODE_FENCE = re.compile(r"```")
_WHITESPACE_INDENT = re.compile(r"(?m)^[ \t]+")


def structural_features(text: str) -> list[float]:
    """Stateless structural features for one prompt."""
    words = text.split()
    fences = _CODE_FENCE.findall(text)
    indents = [len(m) for m in _WHITESPACE_INDENT.findall(text)]
    counts = Counter(words) if words else Counter()
    probs = np.array(list(counts.values()), dtype=np.float64)
    entropy = (
        float(-(probs / probs.sum() * np.log2(probs / probs.sum() + 1e-12)).sum())
        if len(probs) > 1
        else 0.0
    )
    n_math = len(_MATH_OPERATORS.findall(text))
    return [
        float(len(words)),
        float(len(text)),
        float(len(fences) // 2 + len(fences) % 2),
        float(max(indents) if indents else 0),
        n_math / max(1, len(text)),
        len(_CONSTRAINTS.findall(text)),
        len(_IMPERATIVES.findall(text)),
        entropy,
        1.0 if _JSON_HINTS.search(text) else 0.0,
        len(_MULTI_HOP.findall(text)),
        float(text.count("?")),
        float(text.count("\n")),
    ]


class PromptFeatureExtractor(BaseEstimator, TransformerMixin):
    """scikit-learn compatible extractor: structural + fitted lexical SVD."""

    def __init__(self, n_components: int = N_SEMANTIC, svd_seed: int = 0) -> None:
        self.n_components = n_components
        self.svd_seed = svd_seed

    def fit(self, X: list[str], y: np.ndarray | None = None) -> PromptFeatureExtractor:
        """Fit TF-IDF + SVD on the *training fold only*."""
        self.tfidf_ = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            min_df=2,
            ngram_range=(1, 2),
            max_features=4000,
        )
        matrix = self.tfidf_.fit_transform(X)
        self.svd_ = TruncatedSVD(n_components=self.n_components, random_state=self.svd_seed)
        self.svd_.fit(matrix)
        return self

    def transform(self, X: list[str]) -> np.ndarray:
        """Structural features for every row plus fitted SVD semantics."""
        structural = np.array([structural_features(text) for text in X], dtype=np.float64)
        semantic = self.svd_.transform(self.tfidf_.transform(X))
        return np.hstack([structural, semantic])

    def get_feature_names_out(self) -> list[str]:
        return list(FEATURE_NAMES)


def shannon_entropy_chars(text: str) -> float:
    """Character-level Shannon entropy (used by dataset builder)."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return float(-sum((c / total) * math.log2(c / total) for c in counts.values()))
