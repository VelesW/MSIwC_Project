"""Unit tests for splits and the Preprocessor: no leakage, conservation of rows, train-only fitting."""
import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (ATTACKS, CLASSES, Preprocessor, attack_tag, labels, supervised_split,
                           zero_day_split)


def _ids(df: pd.DataFrame) -> set:
    return set(df.index)


def test_supervised_split_disjoint_and_complete(clean_flows):
    tr, va, te = supervised_split(clean_flows)
    assert not (_ids(tr) & _ids(va) or _ids(tr) & _ids(te) or _ids(va) & _ids(te))
    assert _ids(tr) | _ids(va) | _ids(te) == _ids(clean_flows)
    assert (len(tr), len(va), len(te)) == (700, 150, 150)


def test_supervised_split_is_stratified(clean_flows):
    full = clean_flows["Label"].value_counts(normalize=True)
    for part in supervised_split(clean_flows):
        share = part["Label"].value_counts(normalize=True)
        assert (share - full).abs().max() < 0.01


def test_supervised_split_deterministic(clean_flows):
    a, b = supervised_split(clean_flows), supervised_split(clean_flows)
    assert all(x.index.equals(y.index) for x, y in zip(a, b))


@pytest.mark.parametrize("holdout", ATTACKS)
def test_zero_day_split_hides_holdout(clean_flows, holdout):
    tr, va, te = supervised_split(clean_flows)
    tr3, va3, te3 = zero_day_split(tr, va, te, holdout)
    assert not (tr3["Label"] == holdout).any()
    assert not (va3["Label"] == holdout).any()
    assert (te3["Label"] == holdout).sum() == (clean_flows["Label"] == holdout).sum()   # all its flows tested
    assert len(tr3) + len(va3) + len(te3) == len(clean_flows)                             # nothing lost
    assert not (_ids(tr3) & _ids(te3))


def test_zero_day_split_rejects_unknown():
    empty = pd.DataFrame({"Label": []})
    with pytest.raises(ValueError):
        zero_day_split(empty, empty, empty, "Benign")


def test_scaler_fitted_on_train_only(clean_flows):
    tr, va, te = supervised_split(clean_flows)
    pre = Preprocessor().fit(tr)
    X_tr = pre.transform(tr)
    np.testing.assert_allclose(X_tr.min(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(X_tr.max(axis=0)[X_tr.max(axis=0) > 0], 1, atol=1e-6)

    mins, maxs = pre.scaler.data_min_.copy(), pre.scaler.data_max_.copy()
    shifted = te.copy()
    shifted["Flow Duration"] *= 1000                 # far outside the training range
    X_te = pre.transform(shifted)
    np.testing.assert_array_equal(pre.scaler.data_min_, mins)   # transform never refits
    np.testing.assert_array_equal(pre.scaler.data_max_, maxs)
    assert X_te[:, pre.columns.index("Flow Duration")].max() > 1   # out-of-range stays out of range
    assert X_te.dtype == np.float32


def test_correlated_feature_dropped(clean_flows):
    pre = Preprocessor().fit(clean_flows)
    assert "Flow Duration x2" in pre.dropped_correlated
    assert "Flow Duration" in pre.columns


def test_protocol_one_hot_and_flags_not_logged(clean_flows):
    pre = Preprocessor().fit(clean_flows)
    assert {"Protocol_0", "Protocol_6", "Protocol_17"} <= set(pre.columns) | set(pre.dropped_correlated)
    assert "Protocol" not in pre.columns
    assert "Fwd PSH Flags" not in pre.log_cols


def test_top_k_needs_labels(clean_flows):
    with pytest.raises(ValueError, match="needs labels"):
        Preprocessor(top_k=3).fit(clean_flows)


def test_top_k_selects_k_columns(clean_flows):
    pre = Preprocessor(top_k=3).fit(clean_flows, y_multi=labels(clean_flows)[1])
    assert len(pre.columns) == 3
    assert pre.transform(clean_flows).shape == (len(clean_flows), 3)


def test_negative_values_rejected(clean_flows):
    pre = Preprocessor().fit(clean_flows)
    bad = clean_flows.copy()
    bad.loc[0, "Total Fwd Packets"] = -1
    with pytest.raises(ValueError, match="Negative"):
        pre.transform(bad)


def test_labels_encoding(clean_flows):
    y_bin, y_multi = labels(clean_flows)
    assert set(np.unique(y_multi)) == set(range(len(CLASSES)))
    np.testing.assert_array_equal(y_bin, (y_multi > 0).astype(np.int8))


def test_attack_tag():
    assert [attack_tag(a) for a in ATTACKS] == ["dos_hulk", "ftp-patator"]
