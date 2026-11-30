"""
Experimental evaluation (E1, E2, E3). Nothing is trained here.

Reloads the trained artifacts from random_forest.py / autoencoder.py, scores every test set,
checks that the result matches the metrics saved at training time (stale-artifact guard), and
writes tidy result tables.

    python -m src.reporting.evaluate      ->  dataset/processed/predictions/<test_set>.parquet  (per-flow, gitignored)
                                    results/tables/*.csv, results/manifest.json        (tracked)

Test sets (RF and AE see the SAME rows, only the preprocessing differs):
    e1_e2            E1 Random Forest and E2 autoencoder (Benign + DoS Hulk + FTP-Patator)
    e3_<attack>      E3 zero-day: the attack was left out of RF training; the AE never sees attacks

Every metric row has an explicit scope, so no number can be read out of context:
    all_flows        accuracy, ROC AUC, multiclass macro F1 - all test rows
    attack           precision / recall / F1 with every attack pooled as the positive class
    benign           false positive rate
    <attack name>    detection rate of that attack (flagged as any attack)
    <class name>     multiclass precision / recall / F1 of that exact class

Confidence intervals: 95% percentile bootstrap over the test rows. All counting metrics depend
only on the (true class x prediction) contingency table, so resampling rows with replacement is
exactly a multinomial draw over the table cells - 1000 resamples take milliseconds. The CIs cover
test-set sampling only, not training randomness (one training run, seed 42). AUC has no CI.
When zero events are observed (e.g. recall 0/n) the percentile CI collapses to [0, 0]; the exact
one-sided 95% upper bound is then ~3/n ("rule of three").
"""
import argparse
import hashlib
import json
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.data_prep import ARTIFACTS_DIR, OUT_DIR, PREDICTIONS_DIR, PROJECT_ROOT, REPORT_DIR
from src.data.preprocessing import ATTACKS, CLASSES, SEED, attack_tag

TABLES_DIR = REPORT_DIR / "tables"
N_BOOTSTRAP = 1000
CI_LEVEL = 0.95
AE_SCORES = ("mahalanobis", "mse")
PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "tensorflow", "keras", "matplotlib")


class StaleArtifactError(RuntimeError):
    """Saved artifacts disagree with each other - some pipeline step must be re-run."""


@dataclass(frozen=True)
class TestSet:
    name: str              # predictions/<name>.parquet
    rf_dir: str            # preprocessed arrays for the RF
    rf_run: str            # <rf_run>_models.joblib / <rf_run>_metrics.json
    ae_dir: str            # preprocessed arrays for the AE
    holdout: str | None    # attack missing from RF training (E3)

    @property
    def experiments(self) -> dict[str, str]:
        return {"random_forest": "E3" if self.holdout else "E1",
                "autoencoder": "E3" if self.holdout else "E2"}


TEST_SETS = [TestSet("e1_e2", "e1_rf", "e1_rf", "e2_ae", None)] + [
    TestSet(f"e3_{attack_tag(h)}", f"e3_{attack_tag(h)}_rf", f"e3_{attack_tag(h)}_rf",
            f"e3_{attack_tag(h)}_ae", h) for h in ATTACKS]


# --------------------------------------------------------------------------- #
# Metrics from a contingency table  T[..., true_class, pred]
#   true_class: index into CLASSES (0 = Benign);  pred: 0/1 (binary) or class index (multiclass)
# Leading axes are bootstrap replicates, so every function works on one table or on many.
# --------------------------------------------------------------------------- #
def contingency(y_multi: np.ndarray, pred: np.ndarray, n_pred: int) -> np.ndarray:
    t = np.zeros((len(CLASSES), n_pred), dtype=np.int64)
    np.add.at(t, (np.asarray(y_multi, dtype=np.int64), np.asarray(pred, dtype=np.int64)), 1)
    return t


def _div(a, b):
    """a / b with 0 where b == 0 (sklearn's zero_division=0)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.divide(a, b, out=np.zeros(np.broadcast(a, b).shape), where=b != 0)


def to_binary_table(t: np.ndarray) -> np.ndarray:
    """Multiclass predictions -> 'flagged as any attack' (pred != Benign)."""
    if t.shape[-1] == 2:
        return t
    return np.stack([t[..., 0], t[..., 1:].sum(-1)], axis=-1)


def detection_metrics(t: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """(scope, metric) -> value, for attack-vs-benign detection."""
    b = to_binary_table(t)
    tn, fp = b[..., 0, 0], b[..., 0, 1]
    fn, tp = b[..., 1:, 0].sum(-1), b[..., 1:, 1].sum(-1)
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    out = {("all_flows", "accuracy"): _div(tp + tn, tp + tn + fp + fn),
           ("attack", "precision"): precision,
           ("attack", "recall"): recall,
           ("attack", "f1"): _div(2 * precision * recall, precision + recall),
           ("benign", "fpr"): _div(fp, fp + tn)}
    for k, name in enumerate(CLASSES[1:], start=1):
        out[(name, "recall")] = _div(b[..., k, 1], b[..., k, :].sum(-1))
    return out


def multiclass_metrics(t: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """(scope, metric) -> value, for exact-class predictions (macro over all classes, like sklearn labels=[0,1,2])."""
    diag = np.diagonal(t, axis1=-2, axis2=-1)
    prec, rec = _div(diag, t.sum(-2)), _div(diag, t.sum(-1))
    f1 = _div(2 * prec * rec, prec + rec)
    out = {("all_flows", "accuracy_multiclass"): _div(diag.sum(-1), t.sum((-2, -1))),
           ("all_flows", "f1_macro"): f1.mean(-1)}
    for k, name in enumerate(CLASSES):
        out[(name, "class_precision")] = prec[..., k]
        out[(name, "class_recall")] = rec[..., k]
        out[(name, "class_f1")] = f1[..., k]
    return out


def bootstrap_tables(t: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> np.ndarray:
    """n_boot resampled tables. Row resampling == multinomial over cells with p = cell share."""
    n = int(t.sum())
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, t.ravel() / n, size=n_boot).reshape((n_boot, *t.shape))


def support(t: np.ndarray, scope: str) -> int:
    if scope == "all_flows":
        return int(t.sum())
    if scope == "attack":
        return int(t[1:].sum())
    if scope == "benign":
        return int(t[0].sum())
    return int(t[CLASSES.index(scope)].sum())


def metric_rows(t: np.ndarray, multiclass: bool, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> list[dict]:
    """Point estimate + bootstrap CI for every metric of one prediction table."""
    funcs = [detection_metrics] + ([multiclass_metrics] if multiclass else [])
    boot = bootstrap_tables(t, n_boot, seed)
    lo_q, hi_q = (1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2
    rows = []
    for f in funcs:
        point, reps = f(t), f(boot)
        for key, value in point.items():
            scope, metric = key
            lo, hi = np.quantile(reps[key], [lo_q, hi_q])
            rows.append({"scope": scope, "metric": metric, "value": float(value),
                         "ci95_low": float(lo), "ci95_high": float(hi), "support": support(t, scope)})
    return rows


def auc_rows(y_multi: np.ndarray, score: np.ndarray) -> list[dict]:
    """Threshold-free ranking quality: all attacks pooled, and each attack against benign only."""
    y_multi = np.asarray(y_multi)
    rows = [{"scope": "all_flows", "metric": "roc_auc",
             "value": float(roc_auc_score(y_multi > 0, score)), "support": int(len(y_multi))}]
    for k, name in enumerate(CLASSES[1:], start=1):
        m = (y_multi == 0) | (y_multi == k)
        if (y_multi == k).any():
            rows.append({"scope": name, "metric": "roc_auc_vs_benign",
                         "value": float(roc_auc_score(y_multi[m] == k, score[m])), "support": int((y_multi == k).sum())})
    return rows


# --------------------------------------------------------------------------- #
# Stage A: per-flow predictions from the saved artifacts
# --------------------------------------------------------------------------- #
def load_npz(d: str, split: str = "test"):
    z = np.load(OUT_DIR / d / f"{split}.npz")
    return z["X"], z["y_bin"], z["y_multi"]


def jload(name: str) -> dict:
    return json.loads((ARTIFACTS_DIR / name).read_text())


def check_equal(what: str, got, expected, rerun: str):
    if not np.array_equal(np.asarray(got), np.asarray(expected)):
        raise StaleArtifactError(f"{what}: recomputed {np.asarray(got).tolist()} != saved "
                                 f"{np.asarray(expected).tolist()}. Artifacts are stale - re-run {rerun}.")


def score_test_set(ts: TestSet, ae_model, ae_prec, ae_json: dict) -> pd.DataFrame:
    from autoencoder import scores                        # lazy: TensorFlow only when scoring

    Xr, yb, ym = load_npz(ts.rf_dir)
    Xa, yb_a, ym_a = load_npz(ts.ae_dir)
    check_equal(f"{ts.name}: RF vs AE test labels", ym, ym_a, "src/data/preprocessing.py")
    check_equal(f"{ts.name}: y_bin vs y_multi", yb, (ym > 0).astype(yb.dtype), "src/data/preprocessing.py")

    models = joblib.load(ARTIFACTS_DIR / f"{ts.rf_run}_models.joblib")
    rf_bin, rf_multi = models["binary"], models["multiclass"]
    df = pd.DataFrame({"y_bin": yb.astype(np.int8), "y_multi": ym.astype(np.int8)})
    df["label"] = pd.Categorical.from_codes(ym, categories=CLASSES)
    df["rf_bin_proba"] = rf_bin.predict_proba(Xr)[:, list(rf_bin.classes_).index(1)].astype(np.float32)
    df["rf_bin_pred"] = rf_bin.predict(Xr).astype(np.int8)
    df["rf_multi_pred"] = rf_multi.predict(Xr).astype(np.int8)

    sc = scores(ae_model, Xa, ae_prec)
    for name in AE_SCORES:
        df[f"ae_score_{name}"] = sc[name].astype(np.float32)
        thr = ae_json["scores"][name]
        df[f"ae_{name}_pred_p99"] = (sc[name] > thr["thresholds_val"]["p99"]).astype(np.int8)
        df[f"ae_{name}_pred_oracle"] = (sc[name] > thr["threshold_oracle_val"]).astype(np.int8)
    return df


def guard_against_stale(ts: TestSet, df: pd.DataFrame, ae_json: dict):
    """Recomputed results must equal what the training scripts saved."""
    def cm(y_multi, pred, n_pred):
        """Confusion matrix as saved by the training scripts: 3x3 multiclass, or 2x2 Benign/Attack."""
        t = contingency(y_multi.to_numpy(), pred.to_numpy(), n_pred)
        return t if n_pred == 3 else np.vstack([t[0], t[1:].sum(0)])

    rf_json = jload(f"{ts.rf_run}_metrics.json")
    check_equal(f"{ts.name}: RF binary confusion matrix", cm(df.y_multi, df.rf_bin_pred, 2),
                rf_json["binary"]["confusion_matrix"], "src/models/random_forest.py")
    check_equal(f"{ts.name}: RF multiclass confusion matrix", cm(df.y_multi, df.rf_multi_pred, 3),
                rf_json["multiclass"]["confusion_matrix"], "src/models/random_forest.py")
    for name in AE_SCORES:
        saved = ae_json["scores"][name]
        saved = saved["e3"][ts.holdout] if ts.holdout else saved["e2"]
        for variant in ("p99", "oracle"):
            key = "primary" if variant == "p99" else variant
            check_equal(f"{ts.name}: AE {name} {variant} confusion matrix",
                        cm(df.y_multi, df[f"ae_{name}_pred_{variant}"], 2),
                        saved[key]["confusion_matrix"], "src/models/autoencoder.py")
    if not ts.holdout:
        z = np.load(ARTIFACTS_DIR / "ae_test_errors.npz")
        check_equal(f"{ts.name}: AE test labels vs ae_test_errors.npz", df.y_multi, z["y_multi"], "src/models/autoencoder.py")
        if not np.allclose(df[f"ae_score_{ae_json['primary_score']}"], z["err"], rtol=1e-4, atol=1e-6):
            raise StaleArtifactError("AE scores differ from ae_test_errors.npz - re-run src/models/autoencoder.py")


# --------------------------------------------------------------------------- #
# Stage B: tables
# --------------------------------------------------------------------------- #
def variants(ae_primary: str):
    """(model, variant, prediction column, is multiclass, score column for AUC)."""
    out = [("random_forest", "binary", "rf_bin_pred", False, "rf_bin_proba"),
           ("random_forest", "multiclass", "rf_multi_pred", True, None)]
    for name in sorted(AE_SCORES, key=lambda s: s != ae_primary):   # primary score first
        for v in ("p99", "oracle"):
            out.append(("autoencoder", f"{name}_{v}", f"ae_{name}_pred_{v}", False, f"ae_score_{name}"))
    return out


def build_metrics(preds: dict[str, pd.DataFrame], ae_primary: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for ts in TEST_SETS:
        df = preds[ts.name]
        ym = df["y_multi"].to_numpy()
        for model, variant, col, multi, score_col in variants(ae_primary):
            t = contingency(ym, df[col].to_numpy(), 3 if multi else 2)
            body = metric_rows(t, multi, n_boot)
            if score_col:
                body += auc_rows(ym, df[score_col].to_numpy())
            for r in body:
                rows.append({"experiment": ts.experiments[model], "test_set": ts.name,
                             "holdout": ts.holdout or "", "model": model, "variant": variant,
                             "n_test": int(len(df)), **r})
    cols = ["experiment", "test_set", "holdout", "model", "variant", "scope", "metric",
            "value", "ci95_low", "ci95_high", "support", "n_test"]
    return pd.DataFrame(rows)[cols]


def build_confusion(preds: dict[str, pd.DataFrame], ae_primary: str) -> pd.DataFrame:
    rows = []
    for ts in TEST_SETS:
        df = preds[ts.name]
        for model, variant, col, multi, _ in variants(ae_primary):
            names = CLASSES if multi else ["Benign", "Attack"]
            t = contingency(df["y_multi"].to_numpy(), df[col].to_numpy(), len(names))
            for i, true in enumerate(CLASSES):
                for j, pred in enumerate(names):
                    rows.append({"experiment": ts.experiments[model], "test_set": ts.name,
                                 "holdout": ts.holdout or "", "model": model, "variant": variant,
                                 "true_label": true, "pred_label": pred, "count": int(t[i, j])})
    return pd.DataFrame(rows)


def build_sweep(df: pd.DataFrame, ae_json: dict) -> pd.DataFrame:
    """E2: effect of the anomaly threshold (percentile of benign VALIDATION score) on the test set."""
    rows = []
    ym = df["y_multi"].to_numpy()
    for name in AE_SCORES:
        for key, thr in ae_json["scores"][name]["thresholds_val"].items():
            m = detection_metrics(contingency(ym, (df[f"ae_score_{name}"].to_numpy() > thr).astype(int), 2))
            rows.append({"score": name, "percentile": float(key[1:]), "threshold": thr,
                         "precision": float(m[("attack", "precision")]), "recall": float(m[("attack", "recall")]),
                         "f1": float(m[("attack", "f1")]), "fpr": float(m[("benign", "fpr")]),
                         **{f"recall_{attack_tag(h).replace('-', '_')}": float(m[(h, "recall")]) for h in ATTACKS}})
    return pd.DataFrame(rows).sort_values(["score", "percentile"], kind="stable")


def build_thresholds(ae_json: dict) -> pd.DataFrame:
    """AE decision thresholds; all fitted on the VALIDATION split (oracle uses its attack labels)."""
    rows = []
    for name in AE_SCORES:
        d = ae_json["scores"][name]
        for key, thr in d["thresholds_val"].items():
            rows.append({"score": name, "threshold_name": key, "value": thr,
                         "rule": f"{key[1:]}th percentile of benign validation score"})
        rows.append({"score": name, "threshold_name": "oracle", "value": d["threshold_oracle_val"],
                     "rule": "maximizes F1 on validation (uses attack labels; upper bound)"})
    df = pd.DataFrame(rows)
    df["is_primary_score"] = df["score"] == ae_json["primary_score"]
    return df


def build_zero_day(metrics: pd.DataFrame) -> pd.DataFrame:
    """E3: RF (attack left out of training) vs AE, on the same test rows. One row per (holdout, model, variant)."""
    e3 = metrics[metrics["experiment"] == "E3"]
    rows = []
    for (h, model, variant), g in e3.groupby(["holdout", "model", "variant"], sort=False):
        get = lambda scope, metric: g[(g.scope == scope) & (g.metric == metric)].iloc[0]
        row = {"holdout": h, "model": model, "variant": variant,
               "n_unseen": int(get(h, "recall")["support"]), "n_test": int(g["n_test"].iloc[0])}
        for out, (scope, metric) in {"recall_unseen": (h, "recall"), "fpr": ("benign", "fpr"),
                                     "accuracy": ("all_flows", "accuracy"), "precision_attack": ("attack", "precision"),
                                     "f1_attack": ("attack", "f1")}.items():
            r = get(scope, metric)
            row |= {out: r["value"], f"{out}_ci95_low": r["ci95_low"], f"{out}_ci95_high": r["ci95_high"]}
        auc = g[(g.scope == h) & (g.metric == "roc_auc_vs_benign")]
        row["roc_auc_unseen_vs_benign"] = float(auc["value"].iloc[0]) if len(auc) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def build_timing(ae_json: dict) -> pd.DataFrame:
    rows = []
    for ts in TEST_SETS:
        rf = jload(f"{ts.rf_run}_metrics.json")
        for task in ("binary", "multiclass"):
            r = rf[task]
            rows.append({"experiment": ts.experiments["random_forest"], "test_set": ts.name, "model": "random_forest",
                         "task": task, "train_time_s": r["train_time_s"], "predict_time_s": r["predict_time_s"],
                         "predict_us_per_flow": r["predict_us_per_flow"], "n_test": r["n_test"]})
    n_e2 = int(len(load_npz("e2_ae")[1]))
    rows.append({"experiment": "E2", "test_set": "e1_e2", "model": "autoencoder", "task": "anomaly_score",
                 "train_time_s": ae_json["train_time_s"], "predict_time_s": ae_json["predict_time_s"],
                 "predict_us_per_flow": ae_json["predict_us_per_flow"], "n_test": n_e2})
    return pd.DataFrame(rows)


def build_importance() -> pd.DataFrame:
    rows = []
    for ts in TEST_SETS:
        imp = jload(f"{ts.rf_run}_metrics.json")["feature_importance"]
        for rank, (feat, v) in enumerate(sorted(imp.items(), key=lambda kv: -kv[1]), start=1):
            rows.append({"experiment": ts.experiments["random_forest"], "rf_run": ts.rf_run,
                         "rank": rank, "feature": feat, "importance": v})
    return pd.DataFrame(rows)


def build_history(ae_json: dict) -> pd.DataFrame:
    h = ae_json["history"]
    return pd.DataFrame({"epoch": np.arange(1, len(h["loss"]) + 1), "loss_mse": h["loss"],
                         "val_loss_mse": h["val_loss"], "learning_rate": h.get("learning_rate", [np.nan] * len(h["loss"]))})


def build_summary(metrics: pd.DataFrame, timing: pd.DataFrame, ae_primary: str) -> pd.DataFrame:
    """Headline table: E1/E2 on the shared test set, plus E3 recall on the unseen attack."""
    picks = [("Random Forest (binary)", "random_forest", "binary"),
             ("Autoencoder (p99)", "autoencoder", f"{ae_primary}_p99"),
             ("Autoencoder (oracle threshold)", "autoencoder", f"{ae_primary}_oracle")]
    rows = []
    for label, model, variant in picks:
        g = metrics[(metrics.model == model) & (metrics.variant == variant)]
        val = lambda exp, scope, metric, f="value": float(
            g[(g.experiment == exp) & (g.scope == scope) & (g.metric == metric)][f].iloc[0])
        exp = "E1" if model == "random_forest" else "E2"
        t = timing[(timing.model == model) & (timing.experiment == exp)].iloc[0]
        row = {"method": label, "model": model, "variant": variant,
               "accuracy": val(exp, "all_flows", "accuracy"),
               "precision_attack": val(exp, "attack", "precision"),
               "recall_attack": val(exp, "attack", "recall"),
               "f1_attack": val(exp, "attack", "f1"),
               "f1_attack_ci95_low": val(exp, "attack", "f1", "ci95_low"),
               "f1_attack_ci95_high": val(exp, "attack", "f1", "ci95_high"),
               "fpr": val(exp, "benign", "fpr")}
        for h in ATTACKS:
            g3 = g[g.holdout == h]
            hit = g3[(g3.scope == h) & (g3.metric == "recall")]
            row[f"e3_recall_unseen_{attack_tag(h).replace('-', '_')}"] = float(hit["value"].iloc[0])
        row |= {"train_time_s": float(t.train_time_s), "predict_time_s": float(t.predict_time_s)}
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except OSError:
        return {"commit": None, "dirty": None}


def rel(p: Path) -> str:
    return p.relative_to(PROJECT_ROOT).as_posix()


def write_manifest(inputs: list[Path], outputs: list[Path], n_boot: int):
    def pkg(p):
        try:
            return version(p)
        except Exception:
            return None
    # No timestamp on purpose: re-running on unchanged inputs must not produce a diff in this tracked file.
    manifest = {"generator": "src/reporting/evaluate.py", "git": git_state(), "python": platform.python_version(),
                "packages": {p: pkg(p) for p in PACKAGES}, "seed": SEED, "bootstrap_resamples": n_boot,
                "inputs": {rel(p): sha256(p) for p in sorted(inputs)},
                "tables": {rel(p): sha256(p) for p in sorted(outputs)}}
    path = REPORT_DIR / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if "figures" in old:                       # keep visualize.py's section until it re-runs
        manifest["figures"] = old["figures"]
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def write_csv(df: pd.DataFrame, name: str) -> Path:
    path = TABLES_DIR / name
    df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
    print(f"   {rel(path):45s} {len(df):6d} rows")
    return path


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP, help="bootstrap resamples for the CIs")
    args = ap.parse_args()

    import tensorflow as tf
    ae_json = jload("ae_metrics.json")
    ae_model = tf.keras.models.load_model(ARTIFACTS_DIR / "ae_model.keras")
    ae_prec = np.load(ARTIFACTS_DIR / "ae_residual_precision.npy")

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    preds = {}
    print("Scoring test sets with the saved models")
    for ts in TEST_SETS:
        df = score_test_set(ts, ae_model, ae_prec, ae_json)
        guard_against_stale(ts, df, ae_json)
        df.to_parquet(PREDICTIONS_DIR / f"{ts.name}.parquet", index=False, compression="zstd")
        preds[ts.name] = df
        print(f"   {ts.name:18s} n={len(df):7d}  matches saved metrics")

    ae_primary = ae_json["primary_score"]
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    print("Tables")
    metrics = build_metrics(preds, ae_primary, args.bootstrap)
    timing = build_timing(ae_json)
    outputs = [write_csv(metrics, "metrics.csv"),
               write_csv(build_confusion(preds, ae_primary), "confusion_matrices.csv"),
               write_csv(build_sweep(preds["e1_e2"], ae_json), "e2_threshold_sweep.csv"),
               write_csv(build_thresholds(ae_json), "ae_thresholds.csv"),
               write_csv(build_zero_day(metrics), "e3_zero_day.csv"),
               write_csv(timing, "timing.csv"),
               write_csv(build_importance(), "rf_feature_importance.csv"),
               write_csv(build_history(ae_json), "ae_training_history.csv"),
               write_csv(build_summary(metrics, timing, ae_primary), "summary.csv")]

    inputs = [ARTIFACTS_DIR / n for n in ("ae_metrics.json", "ae_model.keras", "ae_residual_precision.npy",
                                          "ae_test_errors.npz")]
    for ts in TEST_SETS:
        inputs += [OUT_DIR / ts.rf_dir / "test.npz", OUT_DIR / ts.ae_dir / "test.npz",
                   ARTIFACTS_DIR / f"{ts.rf_run}_models.joblib", ARTIFACTS_DIR / f"{ts.rf_run}_metrics.json"]
    write_manifest(inputs, outputs, args.bootstrap)
    print(f"   {rel(REPORT_DIR / 'manifest.json')}")


if __name__ == "__main__":
    main()
