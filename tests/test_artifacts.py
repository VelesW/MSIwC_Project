"""
Invariants of the generated artifacts in dataset/processed/ (skipped when they are absent).

These catch leakage, mismatched test sets and stale artifacts (metrics JSON written by an older
model or older arrays) without re-running the pipeline.
"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.data_prep import ARTIFACTS_DIR, REPORT_DIR
from src.data.preprocessing import ATTACKS, CLASSES, attack_tag

pytestmark = pytest.mark.artifacts

ARRAY_DIRS = ["e1_rf", "e2_ae"] + [f"e3_{attack_tag(h)}_{m}" for h in ATTACKS for m in ("rf", "ae")]


def npz(processed, d, split, keys=("X", "y_bin", "y_multi")):
    with np.load(processed / d / f"{split}.npz") as z:
        return {k: z[k] for k in keys}


def splits(processed, d):
    return [s for s in ("train", "val", "test") if (processed / d / f"{s}.npz").exists()]


@pytest.mark.parametrize("d", ARRAY_DIRS)
def test_arrays_finite_float32_and_match_schema(processed, d):
    n_cols = len(json.loads((processed / d / "features.json").read_text())["columns"])
    for s in splits(processed, d):
        a = npz(processed, d, s)
        assert a["X"].dtype == np.float32
        assert a["X"].shape[1] == n_cols
        assert np.isfinite(a["X"]).all()
        assert len(a["X"]) == len(a["y_bin"]) == len(a["y_multi"])
        np.testing.assert_array_equal(a["y_bin"], (a["y_multi"] > 0).astype(a["y_bin"].dtype))


def test_autoencoder_trains_on_benign_only(processed):
    assert (npz(processed, "e2_ae", "train", ("y_multi",))["y_multi"] == 0).all()


def test_e1_split_sizes(processed):
    """Class counts per split (documented in README section 2)."""
    expected = {"train": [1_324_680, 120_788, 4_149], "val": [283_860, 25_883, 889], "test": [283_861, 25_883, 889]}
    for s, counts in expected.items():
        y = npz(processed, "e1_rf", s, ("y_multi",))["y_multi"]
        assert np.bincount(y, minlength=3).tolist() == counts, s


def test_e1_and_e2_share_test_rows(processed):
    a = npz(processed, "e1_rf", "test", ("y_multi",))["y_multi"]
    b = npz(processed, "e2_ae", "test", ("y_multi",))["y_multi"]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("holdout", ATTACKS)
def test_zero_day_holdout_absent_from_training(processed, holdout):
    k = CLASSES.index(holdout)
    for s in ("train", "val"):
        assert not (npz(processed, f"e3_{attack_tag(holdout)}_rf", s, ("y_multi",))["y_multi"] == k).any()


@pytest.mark.parametrize("holdout", ATTACKS)
def test_zero_day_rf_and_ae_see_same_test_rows(processed, holdout):
    tag = attack_tag(holdout)
    rf = npz(processed, f"e3_{tag}_rf", "test", ("y_multi",))["y_multi"]
    ae = npz(processed, f"e3_{tag}_ae", "test", ("y_multi",))["y_multi"]
    np.testing.assert_array_equal(rf, ae)
    e1 = npz(processed, "e1_rf", "test", ("y_multi",))["y_multi"]
    n_all = sum(int((npz(processed, "e1_rf", s, ("y_multi",))["y_multi"] == CLASSES.index(holdout)).sum())
                for s in ("train", "val", "test"))
    assert (rf == CLASSES.index(holdout)).sum() == n_all                 # every flow of the unseen attack
    assert len(rf) == len(e1) + n_all - int((e1 == CLASSES.index(holdout)).sum())


def test_saved_rf_reproduces_saved_metrics(processed):
    """Stale-artifact check: the saved model on the saved test set must give the saved confusion matrix."""
    models = joblib.load(ARTIFACTS_DIR / "e1_rf_models.joblib")
    metrics = json.loads((ARTIFACTS_DIR / "e1_rf_metrics.json").read_text())
    a = npz(processed, "e1_rf", "test")
    for task, y, labels in (("binary", a["y_bin"], [0, 1]), ("multiclass", a["y_multi"], [0, 1, 2])):
        pred = models[task].predict(a["X"])
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        np.add.at(cm, (y.astype(int), pred.astype(int)), 1)
        assert cm.tolist() == metrics[task]["confusion_matrix"], task


def test_saved_ae_errors_match_test_set(processed):
    z = np.load(ARTIFACTS_DIR / "ae_test_errors.npz")
    np.testing.assert_array_equal(z["y_multi"], npz(processed, "e2_ae", "test", ("y_multi",))["y_multi"])
    assert np.isfinite(z["err"]).all() and (z["err"] >= 0).all()


# --------------------------------------------------------------------------- #
# Result tables (only if src/reporting/evaluate.py has been run)
# --------------------------------------------------------------------------- #
TABLE_COLUMNS = {
    "metrics": {"experiment", "test_set", "holdout", "model", "variant", "scope", "metric",
                "value", "ci95_low", "ci95_high", "support", "n_test"},
    "confusion_matrices": {"experiment", "test_set", "model", "variant", "true_label", "pred_label", "count"},
    "e2_threshold_sweep": {"score", "percentile", "threshold", "precision", "recall", "f1", "fpr"},
    "ae_thresholds": {"score", "threshold_name", "value", "is_primary_score"},
    "e3_zero_day": {"holdout", "model", "variant", "recall_unseen", "recall_unseen_ci95_low", "fpr", "n_unseen"},
    "timing": {"experiment", "model", "task", "train_time_s", "predict_time_s"},
    "rf_feature_importance": {"rf_run", "rank", "feature", "importance"},
    "ae_training_history": {"epoch", "loss_mse", "val_loss_mse"},
    "summary": {"method", "accuracy", "f1_attack", "f1_attack_ci95_low", "f1_attack_ci95_high"},
}


@pytest.fixture(scope="module")
def tables():
    d = REPORT_DIR / "tables"
    if not d.is_dir():
        pytest.skip("results/tables not generated yet; run src/reporting/evaluate.py")
    return {n: pd.read_csv(d / f"{n}.csv", keep_default_na=False, na_values=[""]) for n in TABLE_COLUMNS}


@pytest.mark.parametrize("name", sorted(TABLE_COLUMNS))
def test_table_schema(tables, name):
    assert TABLE_COLUMNS[name] <= set(tables[name].columns)
    assert len(tables[name]) > 0


def test_metrics_table_values(tables):
    m = tables["metrics"]
    assert m["value"].notna().all()
    assert m["value"].between(0, 1).all()
    assert not m.duplicated(["test_set", "model", "variant", "scope", "metric"]).any()
    ci = m.dropna(subset=["ci95_low"])
    assert (ci.ci95_low <= ci.value + 1e-12).all() and (ci.value <= ci.ci95_high + 1e-12).all()


def test_confusion_table_matches_test_size(tables):
    c, m = tables["confusion_matrices"], tables["metrics"]
    totals = c.groupby(["test_set", "model", "variant"])["count"].sum()
    n_test = m.groupby("test_set")["n_test"].first()
    for (test_set, _, _), total in totals.items():
        assert total == n_test[test_set]


def test_summary_consistent_with_metrics(tables):
    s, m = tables["summary"], tables["metrics"]
    for _, row in s.iterrows():
        hit = m[(m.model == row.model) & (m.variant == row.variant) & (m.experiment.isin(["E1", "E2"]))
                & (m.scope == "attack") & (m.metric == "f1")]
        assert hit["value"].iloc[0] == pytest.approx(row.f1_attack)
