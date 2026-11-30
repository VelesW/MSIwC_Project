"""
Pre-processing for the FlowWatch experiments (stage 2, after src/data/data_prep.py).

Scope (per project plan): Benign, DoS Hulk, FTP-Patator (Brute Force FTP).

Pipeline per experiment:
    split (stratified by Label)  ->  fit Preprocessor on TRAIN only  ->  transform val/test

Preprocessor = log1p on heavy-tailed features -> one-hot Protocol
               -> drop highly correlated features -> [optional: top-k by RF importance]
               -> Min-Max scaling.
Everything that learns from data (correlation filter, RF ranking, scaler) sees train only.

Experiments:
    E1  Random Forest      : train/val/test 70/15/15, binary + multiclass labels
    E2  Autoencoder        : train = benign only; val/test as in E1 (threshold tuning on val)
    E3  zero-day           : hold-out one attack family; RF trained without it, test contains it;
                             the autoencoder (E2 preprocessor) is evaluated on the same test set

Run:  python -m src.data.preprocessing     (needs dataset/processed/cicids2017_clean.parquet)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.data.data_prep import CLEAN_PATH, OUT_DIR, feature_columns

SEED = 42
SCOPE = ["Benign", "DoS Hulk", "FTP-Patator"]
CLASSES = SCOPE                      # class index = position in this list
ATTACKS = ["DoS Hulk", "FTP-Patator"]
PROTOCOLS = [0, 6, 17]
CORR_THRESHOLD = 0.95
RF_TOP_K = 30
RF_RANK_SAMPLE = 200_000             # rows used to rank features (speed)


def attack_tag(attack: str) -> str:
    """File/directory-safe name of an attack, e.g. 'DoS Hulk' -> 'dos_hulk'."""
    return attack.lower().replace(" ", "_")


# --------------------------------------------------------------------------- #
# Data selection and splits
# --------------------------------------------------------------------------- #
def load_scope(path: Path = CLEAN_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data.data_prep` first.")
    df = pd.read_parquet(path)
    df = df[df["Label"].isin(SCOPE)].copy()
    df["Label"] = df["Label"].astype(str)
    df["Day"] = df["Day"].astype(str)
    return df.reset_index(drop=True)


def supervised_split(df: pd.DataFrame, seed: int = SEED):
    """70/15/15 train/val/test, stratified by Label (keeps the Benign/attack ratios)."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df["Label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["Label"], random_state=seed)
    return train, val, test


def zero_day_split(train, val, test, holdout: str):
    """
    Leave-one-attack-out. The held-out attack is removed from train/val and ALL of its flows
    are moved to the test set (it is unseen, so using every sample for evaluation is fair).
    """
    if holdout not in ATTACKS:
        raise ValueError(f"holdout must be one of {ATTACKS}")
    moved = pd.concat([train[train["Label"] == holdout], val[val["Label"] == holdout]])
    tr = train[train["Label"] != holdout]
    va = val[val["Label"] != holdout]
    te = pd.concat([test, moved])
    return tr, va, te


# --------------------------------------------------------------------------- #
# Preprocessor
# --------------------------------------------------------------------------- #
class Preprocessor:
    """Fit on the training split only, then transform any split to a float32 matrix."""

    def __init__(self, corr_threshold: float = CORR_THRESHOLD, top_k: int | None = None,
                 seed: int = SEED):
        self.corr_threshold = corr_threshold
        self.top_k = top_k
        self.seed = seed
        self.log_cols: list[str] = []
        self.columns: list[str] = []          # final columns, in order
        self.dropped_correlated: list[str] = []
        self.importances: dict[str, float] | None = None
        self.scaler = MinMaxScaler()

    # features -> log1p + one-hot protocol (stateless apart from self.log_cols)
    def _expand(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[[c for c in df.columns if c in self._base_cols]].astype(np.float64)
        proto = X.pop("Protocol")
        if (X < 0).to_numpy().any():
            raise ValueError("Negative values found - run data_prep.py first.")
        X[self.log_cols] = np.log1p(X[self.log_cols])
        for p in PROTOCOLS:
            X[f"Protocol_{p}"] = (proto == p).astype(np.float64)
        return X

    def fit(self, df: pd.DataFrame, y_multi: np.ndarray | None = None) -> "Preprocessor":
        self._base_cols = feature_columns(df)
        base = df[self._base_cols]
        # heavy-tailed = anything that is not a 0/1 flag; Protocol is one-hot encoded instead
        self.log_cols = [c for c in self._base_cols
                         if c != "Protocol" and base[c].nunique() > 2]
        X = self._expand(df)

        # 1. correlated features (unsupervised, train only)
        corr = X.corr().abs().fillna(0.0).to_numpy()
        upper = np.triu(np.ones_like(corr, dtype=bool), k=1)
        names = X.columns.to_numpy()
        drop = {names[j] for j in range(len(names))
                if (corr[:j, j][upper[:j, j]] > self.corr_threshold).any()}
        self.dropped_correlated = sorted(drop)
        X = X.drop(columns=self.dropped_correlated)

        # 2. optional supervised selection (needs attack labels -> RF only, never the AE)
        if self.top_k is not None:
            if y_multi is None:
                raise ValueError("top_k selection needs labels")
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X), size=min(RF_RANK_SAMPLE, len(X)), replace=False)
            rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=self.seed,
                                        class_weight="balanced")
            rf.fit(X.iloc[idx], np.asarray(y_multi)[idx])
            imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
            self.importances = imp.to_dict()
            X = X[list(imp.index[: self.top_k])]

        self.columns = list(X.columns)
        self.scaler.fit(X.to_numpy())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._expand(df)[self.columns].to_numpy()
        return self.scaler.transform(X).astype(np.float32)

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scaler, directory / "scaler.joblib")
        info = {"columns": self.columns, "log_cols": self.log_cols,
                "dropped_correlated": self.dropped_correlated,
                "corr_threshold": self.corr_threshold, "top_k": self.top_k,
                "importances": self.importances}
        (directory / "features.json").write_text(json.dumps(info, indent=2))


# --------------------------------------------------------------------------- #
# Experiments
# --------------------------------------------------------------------------- #
def labels(df: pd.DataFrame):
    y_bin = df["is_attack"].to_numpy(np.int8)
    y_multi = df["Label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int8)
    return y_bin, y_multi


def save_arrays(directory: Path, splits: dict[str, tuple[np.ndarray, pd.DataFrame]]):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (X, df) in splits.items():
        y_bin, y_multi = labels(df)
        np.savez_compressed(directory / f"{name}.npz", X=X, y_bin=y_bin, y_multi=y_multi)


def build_rf(train, val, test, out: Path, holdout: str | None = None):
    pre = Preprocessor(top_k=RF_TOP_K)
    pre.fit(train, y_multi=labels(train)[1])
    pre.save(out)
    save_arrays(out, {"train": (pre.transform(train), train),
                      "val": (pre.transform(val), val),
                      "test": (pre.transform(test), test)})
    return pre


def build_ae(train, val, test, out: Path):
    benign = train[train["is_attack"] == 0]
    pre = Preprocessor(top_k=None)       # no supervised selection: the AE must not see attacks
    pre.fit(benign)
    pre.save(out)
    save_arrays(out, {"train": (pre.transform(benign), benign),
                      "val": (pre.transform(val), val),
                      "test": (pre.transform(test), test)})
    return pre


def describe(name: str, df: pd.DataFrame):
    counts = df["Label"].value_counts().reindex(CLASSES, fill_value=0)
    print(f"  {name:6s} n={len(df):8d}  " + "  ".join(f"{c}={n}" for c, n in counts.items()))


def main():
    df = load_scope()
    print(f"Scope {SCOPE}: {df.shape}")
    train, val, test = supervised_split(df)
    for n, d in [("train", train), ("val", val), ("test", test)]:
        describe(n, d)

    print("\nE1 Random Forest")
    pre_rf = build_rf(train, val, test, OUT_DIR / "e1_rf")
    print(f"  features: {len(pre_rf.columns)} "
          f"(dropped {len(pre_rf.dropped_correlated)} correlated, top-{RF_TOP_K} by RF importance)")

    print("\nE2 Autoencoder (benign-only train)")
    pre_ae = build_ae(train, val, test, OUT_DIR / "e2_ae")
    print(f"  features: {len(pre_ae.columns)} "
          f"(dropped {len(pre_ae.dropped_correlated)} correlated)")

    for h in ATTACKS:
        tag = attack_tag(h)
        print(f"\nE3 zero-day, holdout={h}")
        tr, va, te = zero_day_split(train, val, test, h)
        for n, d in [("train", tr), ("val", va), ("test", te)]:
            describe(n, d)
        build_rf(tr, va, te, OUT_DIR / f"e3_{tag}_rf")
        # AE preprocessor/train are identical to E2; only the test set changes
        out = OUT_DIR / f"e3_{tag}_ae"
        out.mkdir(parents=True, exist_ok=True)
        pre_ae.save(out)
        np.savez_compressed(out / "test.npz", X=pre_ae.transform(te),
                            y_bin=labels(te)[0], y_multi=labels(te)[1])

    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
