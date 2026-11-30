"""Unit tests for data_prep.clean_data on a hand-built frame where every row has a known fate."""
import numpy as np
import pandas as pd
import pytest

from src.data.data_prep import clean_data, feature_columns, normalize_labels

INF, NAN = np.inf, np.nan
# (label, Flow Duration, Total Fwd Packets, Init Fwd Win Bytes, Init Bwd Win Bytes)   expected fate
ROWS = [
    ("Benign", 10, 1, 100, 200),                     # r0  kept
    ("Benign", NAN, 1, 100, 200),                    # r1  NaN -> dropped
    ("Benign", INF, 1, 100, 200),                    # r2  Inf -> dropped
    ("DoS Hulk", -5, 1, 100, 200),                   # r3  impossible negative -> dropped
    ("Benign", 20, 2, -1, 200),                      # r4  kept, sentinel -1 -> 0 + Missing flag
    ("Benign", 30, 3, 300, 300),                     # r5  same features as r6, other label -> both dropped
    ("FTP-Patator", 30, 3, 300, 300),                # r6
    ("DoS Hulk", 40, 4, 400, 400),                   # r7  kept
    ("DoS Hulk", 40, 4, 400, 400),                   # r8  duplicate of r7 -> dropped
    ("Web Attack � Brute Force", 50, 5, 500, 500),  # r9  kept, label encoding repaired
    ("FTP-Patator", 60, 6, 600, -1),                 # r10 kept, Bwd sentinel
]


@pytest.fixture
def raw() -> pd.DataFrame:
    df = pd.DataFrame(ROWS, columns=["Label", " Flow Duration", "Total Fwd Packets",
                                     "Init Fwd Win Bytes", "Init Bwd Win Bytes"])
    df["Bwd PSH Flags"] = 0          # in COLUMNS_TO_DROP
    df["Always Seven"] = 7           # constant -> dropped
    df["Day"] = "Monday"
    return df


@pytest.fixture
def cleaned(raw) -> pd.DataFrame:
    return clean_data(raw)


def test_expected_rows_survive(cleaned):
    assert cleaned["Flow Duration"].tolist() == [10, 20, 40, 50, 60]
    assert cleaned["Label"].astype(str).tolist() == ["Benign", "Benign", "DoS Hulk",
                                                     "Web Attack - Brute Force", "FTP-Patator"]


def test_no_nan_inf_or_negative_features(cleaned):
    X = cleaned[feature_columns(cleaned)].astype(float).to_numpy()
    assert np.isfinite(X).all()
    assert (X >= 0).all()


def test_sentinel_mapped_to_zero_with_flag(cleaned):
    assert cleaned["Init Fwd Win Bytes"].tolist() == [100, 0, 400, 500, 600]
    assert cleaned["Init Fwd Win Bytes Missing"].tolist() == [0, 1, 0, 0, 0]
    assert cleaned["Init Bwd Win Bytes Missing"].tolist() == [0, 0, 0, 0, 1]


def test_conflicting_and_duplicate_rows_removed(cleaned):
    feats = feature_columns(cleaned)
    assert not cleaned.duplicated(subset=feats).any()
    assert 30 not in cleaned["Flow Duration"].tolist()


def test_constant_and_listed_columns_dropped(cleaned):
    assert "Always Seven" not in cleaned.columns
    assert "Bwd PSH Flags" not in cleaned.columns
    assert "Flow Duration" in cleaned.columns           # column names are stripped


def test_meta_columns(cleaned):
    assert cleaned["is_attack"].tolist() == [0, 0, 1, 1, 1]
    assert cleaned["Category"].astype(str).tolist() == ["Benign", "Benign", "DoS", "WebAttack", "BruteForce"]


def test_unknown_label_rejected():
    with pytest.raises(ValueError, match="Unmapped labels"):
        normalize_labels(pd.DataFrame({"Label": ["Benign", "Totally New Attack"]}))
