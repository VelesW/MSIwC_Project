"""Shared fixtures: tiny synthetic CIC-IDS2017-like frames (unit tests) and a guard for artifact tests."""
import numpy as np
import pandas as pd
import pytest

from src.data.data_prep import OUT_DIR

ARTIFACT_DIRS = ["e1_rf", "e2_ae", "e3_dos_hulk_rf", "e3_dos_hulk_ae", "e3_ftp-patator_rf", "e3_ftp-patator_ae",
                 "results"]


def make_clean_flows(counts: dict[str, int], seed: int = 0) -> pd.DataFrame:
    """A frame shaped like data_prep.clean_data() output (features >= 0, meta columns present)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i, (label, n) in enumerate(counts.items()):
        dur = rng.lognormal(mean=8 + 2 * i, sigma=1.5, size=n)
        parts.append(pd.DataFrame({
            "Protocol": rng.choice([0, 6, 17], size=n, p=[0.05, 0.85, 0.10]),
            "Flow Duration": dur,
            "Flow Duration x2": 2 * dur,                         # perfectly correlated -> must be dropped
            "Total Fwd Packets": rng.poisson(3 + 5 * i, size=n).astype(float),
            "Fwd Packet Length Max": rng.gamma(2.0, 100.0 * (i + 1), size=n),
            "Init Fwd Win Bytes": rng.integers(0, 65535, size=n).astype(float),
            "Fwd PSH Flags": rng.integers(0, 2, size=n),
            "Label": label,
        }))
    df = pd.concat(parts, ignore_index=True)
    df["Category"] = df["Label"]
    df["is_attack"] = (df["Label"] != "Benign").astype(np.int8)
    df["Day"] = "Synthetic"
    return df


@pytest.fixture
def clean_flows() -> pd.DataFrame:
    return make_clean_flows({"Benign": 700, "DoS Hulk": 200, "FTP-Patator": 100})


@pytest.fixture(scope="session")
def processed():
    """Path to dataset/processed; skips artifact tests on a fresh clone (the data is gitignored)."""
    missing = [d for d in ARTIFACT_DIRS if not (OUT_DIR / d).is_dir()]
    if missing:
        pytest.skip(f"processed artifacts not present ({', '.join(missing)}); run the pipeline first")
    return OUT_DIR
