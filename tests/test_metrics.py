"""Unit tests for the metric / bootstrap code in evaluate.py (checked against sklearn and by hand)."""
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.reporting.evaluate import (bootstrap_tables, contingency, detection_metrics, metric_rows, multiclass_metrics,
                      to_binary_table)
from src.data.preprocessing import CLASSES


@pytest.fixture
def random_preds():
    rng = np.random.default_rng(1)
    y = rng.choice(3, size=5000, p=[0.85, 0.12, 0.03])
    multi = np.where(rng.random(5000) < 0.8, y, rng.choice(3, size=5000))   # noisy classifier
    binary = (multi > 0).astype(int)
    return y, multi, binary


def test_contingency_counts():
    t = contingency(np.array([0, 0, 1, 2, 2]), np.array([0, 1, 1, 0, 1]), 2)
    np.testing.assert_array_equal(t, [[1, 1], [0, 1], [1, 1]])


def test_detection_metrics_by_hand():
    #            pred: Benign Attack
    t = np.array([[90, 10],     # Benign
                  [5, 15],      # DoS Hulk
                  [5, 0]])      # FTP-Patator
    m = detection_metrics(t)
    assert m[("attack", "precision")] == pytest.approx(15 / 25)
    assert m[("attack", "recall")] == pytest.approx(15 / 25)
    assert m[("benign", "fpr")] == pytest.approx(0.10)
    assert m[("all_flows", "accuracy")] == pytest.approx(105 / 125)
    assert m[("DoS Hulk", "recall")] == pytest.approx(0.75)
    assert m[("FTP-Patator", "recall")] == 0


def test_detection_metrics_match_sklearn(random_preds):
    y, _, binary = random_preds
    m = detection_metrics(contingency(y, binary, 2))
    yb = (y > 0).astype(int)
    assert m[("attack", "precision")] == pytest.approx(precision_score(yb, binary))
    assert m[("attack", "recall")] == pytest.approx(recall_score(yb, binary))
    assert m[("attack", "f1")] == pytest.approx(f1_score(yb, binary))
    assert m[("all_flows", "accuracy")] == pytest.approx(accuracy_score(yb, binary))


def test_multiclass_metrics_match_sklearn(random_preds):
    y, multi, _ = random_preds
    m = multiclass_metrics(contingency(y, multi, 3))
    assert m[("all_flows", "f1_macro")] == pytest.approx(f1_score(y, multi, average="macro"))
    assert m[("all_flows", "accuracy_multiclass")] == pytest.approx(accuracy_score(y, multi))
    for k, name in enumerate(CLASSES):
        assert m[(name, "class_recall")] == pytest.approx(recall_score(y, multi, labels=[k], average=None)[0])


def test_multiclass_collapses_to_detection(random_preds):
    y, multi, binary = random_preds
    np.testing.assert_array_equal(to_binary_table(contingency(y, multi, 3)), contingency(y, binary, 2))


def test_zero_division_gives_zero():
    t = np.array([[10, 0], [3, 0], [0, 0]])          # nothing flagged, no FTP rows
    m = detection_metrics(t)
    assert m[("attack", "precision")] == 0
    assert m[("FTP-Patator", "recall")] == 0


def test_bootstrap_preserves_size_and_is_deterministic(random_preds):
    y, _, binary = random_preds
    t = contingency(y, binary, 2)
    a, b = bootstrap_tables(t, 200, seed=7), bootstrap_tables(t, 200, seed=7)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (200, *t.shape)
    assert (a.sum(axis=(1, 2)) == t.sum()).all()
    assert not np.array_equal(a, bootstrap_tables(t, 200, seed=8))


def test_ci_contains_point_estimate(random_preds):
    y, multi, _ = random_preds
    rows = metric_rows(contingency(y, multi, 3), multiclass=True, n_boot=300)
    assert rows
    for r in rows:
        assert r["ci95_low"] - 1e-12 <= r["value"] <= r["ci95_high"] + 1e-12, r
        assert 0 <= r["ci95_low"] <= r["ci95_high"] <= 1


def test_ci_narrows_with_more_data():
    small = np.array([[90, 10], [20, 80], [0, 0]])
    width = lambda t: next(r["ci95_high"] - r["ci95_low"] for r in metric_rows(t, False, 500)
                           if r["metric"] == "recall" and r["scope"] == "attack")
    assert width(small * 100) < width(small)
