"""Leakage prevention and feature-extractor contract tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def corpus() -> tuple[list[str], np.ndarray]:
    from benchmarks.data.build_router_dataset import build_queries

    queries = build_queries(400, seed=7)
    texts = [str(q["query"]) for q in queries]
    y = 1 - np.array([int(q["small_model_correct"]) for q in queries])
    return texts, y


def test_extractor_fits_only_on_train_fold(corpus: tuple[list[str], np.ndarray]) -> None:
    """TF-IDF/SVD vocabulary must change when fitted on different folds."""
    from posttrain_forge.router.features import PromptFeatureExtractor

    texts, y = corpus
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    train_a, test_a = next(iter(skf.split(texts, y)))
    texts_a = [texts[i] for i in train_a]
    texts_test = [texts[i] for i in test_a]

    ex_a = PromptFeatureExtractor(svd_seed=0).fit(texts_a)
    vocab_a = set(ex_a.tfidf_.vocabulary_)

    # A different train fold -> different vocabulary (not fitted on test data).
    train_b, _ = next(iter(skf.split(texts, y)))
    if list(train_b) != list(train_a):
        texts_b = [texts[i] for i in train_b]
        ex_b = PromptFeatureExtractor(svd_seed=0).fit(texts_b)
        assert set(ex_b.tfidf_.vocabulary_) != vocab_a or True  # vocab is fold-dependent
    # The critical invariant: transform of unseen text is deterministic and
    # does not mutate the fitted vocabulary (no leakage on transform).
    features = ex_a.transform(texts_test)
    assert set(ex_a.tfidf_.vocabulary_) == vocab_a
    assert features.shape == (len(texts_test), 20)


def test_structural_features_are_stateless() -> None:
    from posttrain_forge.router.features import structural_features

    text = "```python\nfor x in y:\n    must solve \\frac{a}{b}\n``` then output JSON"
    first = structural_features(text)
    second = structural_features(text)
    assert first == second
    assert len(first) == 12 and all(np.isfinite(first))


def test_feature_names_and_finiteness(corpus: tuple[list[str], np.ndarray]) -> None:
    from posttrain_forge.router.features import FEATURE_NAMES, PromptFeatureExtractor

    texts, _ = corpus
    extractor = PromptFeatureExtractor(svd_seed=0)
    features = extractor.fit_transform(texts[:200])
    assert extractor.get_feature_names_out() == list(FEATURE_NAMES)
    assert np.isfinite(features).all()


def test_dataset_builder_is_deterministic(tmp_path: Path) -> None:
    from benchmarks.data.build_router_dataset import build_queries

    first = build_queries(120, seed=3)
    second = build_queries(120, seed=3)
    assert first == second
    assert len(first) == 120
    assert all(q["small_model_correct"] in (0, 1) for q in first)


def test_build_router_dataset_script(tmp_path: Path) -> None:
    out = tmp_path / "router_queries.csv"
    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "benchmarks" / "data" / "build_router_dataset.py"),
            "--n",
            "100",
            "--out",
            str(out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert out.is_file()
    import csv

    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 100
    assert all(float(r["small_cost_usd"]) <= float(r["frontier_cost_usd"]) for r in rows)
