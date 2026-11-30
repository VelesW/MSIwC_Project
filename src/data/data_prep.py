from pathlib import Path
import numpy as np
import pandas as pd
import json

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "dataset"
OUT_DIR = DATA_PATH / "processed"
CLEAN_PATH = OUT_DIR / "cicids2017_clean.parquet"
ARTIFACTS_DIR = OUT_DIR / "results"          # trained models + raw metric JSONs (large, gitignored)
PREDICTIONS_DIR = OUT_DIR / "predictions"    # per-flow scores/predictions (large, gitignored)
REPORT_DIR = PROJECT_ROOT / "results"        # tables (CSV), figures, summary (small, tracked in git)

FILES = {
    "Monday": "Benign-Monday-no-metadata.parquet",
    "Tuesday": "Bruteforce-Tuesday-no-metadata.parquet",
    "Wednesday": "DoS-Wednesday-no-metadata.parquet",
    "Thursday-WebAttacks": "WebAttacks-Thursday-no-metadata.parquet",
    "Thursday-Infiltration": "Infiltration-Thursday-no-metadata.parquet",
    "Friday-Botnet": "Botnet-Friday-no-metadata.parquet",
    "Friday-PortScan": "Portscan-Friday-no-metadata.parquet",
    "Friday-DDoS": "DDoS-Friday-no-metadata.parquet",
}

COLUMNS_TO_DROP = [
    # Zero variance / Bulk features
    # 
    # Dataset includes several features for tracking bulk transfers that 
    # are completely empty. Keeping them adds dead weights.
    'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'CWE Flag Count',
    'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
    'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
    
    # Perfect duplicates
    #
    # Dataset contains "Subflow" metrics which ends up being clones of "Total" flow metrics
    # Passing identical columns to Autoencoder can force it to learn redundant weights 
    # and can skew feature importance in Random Forest 
    'Subflow Fwd Packets', 'Subflow Bwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Bytes',
    'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
    
    # Mathematical redundancies
    #
    # `Packet Length Variance` Variance is simply the square of Standard Deviation.
    # Keep `Packet Length Std` and drop the variance to reduce dimensionality 
    # without losing any information.
    #
    #`Avg Packet Size` is highly correlated with `Packet Length Mean`
    'Packet Length Variance', 'Avg Packet Size'
]

# Filter data set from specific columns, prevent to learn model
# Wrong patterns eg. Brute Force == Tuesday
META_COLUMNS = ["Label", "Category", "is_attack", "Day"]

# Features where a specific placeholder value represents a behavioral state
# rather than an actual math measurement, required handling so the model 
# doesn't treat it as negative quantity
SENTINEL_COLUMNS = ["Init Fwd Win Bytes", "Init Bwd Win Bytes"]

# It groups fragmented highly specific raw labels into a broader standarized attack families
# which provide enough samples per class for the model to learn effectively.
CATEGORY_MAP = {
    "Benign": "Benign",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "Heartbleed": "Heartbleed",
    "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
    "Web Attack - Brute Force": "WebAttack", "Web Attack - XSS": "WebAttack",
    "Web Attack - Sql Injection": "WebAttack",
    "Infiltration": "Infiltration",
    "Bot": "Botnet",
    "PortScan": "PortScan",
}

def load_data():
    frames = []
    for day, fname in FILES.items():
        part = pd.read_parquet(DATA_PATH / fname)
        part["Day"] = day
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)
    return df

def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLUMNS]

def normalize_labels(df: pd.DataFrame) -> pd.DataFrame:
    label = df["Label"].astype(str).str.strip()

    # Fix the broken encoding
    label = label.str.replace(r"^Web Attack\s*[^\w\s]+\s*", "Web Attack - ", regex=True)
    unknown = set(label.unique()) - set(CATEGORY_MAP)
    if unknown:
        raise ValueError(f"Unmapped labels: {unknown}")
    
    df["Label"] = label
    df["Category"] = label.map(CATEGORY_MAP)
    df["is_attack"] = (label != "Benign").astype(np.int8)
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    # Clean column names
    df.columns = df.columns.str.strip()
    df = normalize_labels(df)

    # Handle Inf / NaN values
    feats = feature_columns(df)
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    initial_rows = len(df)
    df = df.dropna(subset=feats)
    print(f"Dropped {initial_rows - len(df)} rows containing NaN/Inf values.")

    # Fixed columns drop
    df = df.drop(columns=[c for c in COLUMNS_TO_DROP if c in df.columns])
    feats = feature_columns(df)

    # Negative durations / rates / IATs come from CICFlowMeter bugs (clock skew).
    # Sentinel columns legitimately contain -1 and are handled below.
    check = [c for c in feats if c not in SENTINEL_COLUMNS]
    corrupt = (df[check] < 0).any(axis=1)
    df = df[~corrupt].copy()
    print(f"Dropped {int(corrupt.sum())} rows with impossible negative values.")

    # Sentinel -1 -> 0 plus explicit "missing" indicator, so every feature is >= 0
    for c in SENTINEL_COLUMNS:
        df[f"{c} Missing"] = (df[c] < 0).astype(np.int8)
        df[c] = df[c].clip(lower=0)
    feats = feature_columns(df)

    # Drop zero-variance columns
    constant_cols = [c for c in feats if df[c].nunique() <= 1]
    if constant_cols:
        print(f"Dropping constant columns: {constant_cols}")
        df = df.drop(columns=constant_cols)
        feats = feature_columns(df)

    # Identical feature vectors with different labels are contradictory -> drop all
    n = len(df)
    n_labels = df.groupby(feats, observed=True, sort=False)["Label"].transform("nunique")
    df = df[n_labels == 1]
    print(f"Dropped {n - len(df)} rows with conflicting labels.")

    # Global dedup on features, so the same flow cannot land in both train and test
    n = len(df)
    df = df.drop_duplicates(subset=feats, keep="first")
    print(f"Removed {n - len(df)} duplicate rows.")

    for c in ("Label", "Category", "Day"):
        df[c] = df[c].astype("category")
    return df.reset_index(drop=True)

def main():
    print("Loading dataset")
    df = load_data()
    print(f"Initial dataset shape {df.shape}")
    df = clean_data(df)
    print(f"\nCleaned dataset: {df.shape}")
    print(df.groupby("Label", observed=True).size().to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"Saved -> {CLEAN_PATH}")

if __name__ == "__main__":
    main()
