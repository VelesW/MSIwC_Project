"""
Simple method: Random Forest (supervised), experiments E1 and the RF part of E3.

Reads the arrays produced by src/data/preprocessing.py and writes models + metrics to
dataset/processed/results/.

    python -m src.models.random_forest            # E1 + E3 (both hold-outs)
    python -m src.models.random_forest --e1-only

E1: binary (Benign vs attack) and multiclass (Benign / DoS Hulk / FTP-Patator) classifiers,
    trained on train, hyper-parameters (class_weight) chosen on val by macro F1, reported on test.
E3: the same classifiers trained WITHOUT one attack family; reported on the test set that
    contains that family, with recall on the unseen attack as the key number.
"""
import argparse
import json
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from src.data.data_prep import ARTIFACTS_DIR, OUT_DIR
from src.data.preprocessing import ATTACKS, CLASSES, SEED, attack_tag

RESULTS = ARTIFACTS_DIR
N_TREES = 100
# Small, deliberate grid: imbalance handling is the main lever (FTP-Patator is ~0.3% of rows)
CLASS_WEIGHTS = [None, "balanced_subsample"]


def load(d: str, split: str):
    z = np.load(OUT_DIR / d / f"{split}.npz")
    return z["X"], z["y_bin"], z["y_multi"]


def make_rf(class_weight):
    return RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1, random_state=SEED,
                                  class_weight=class_weight)


def metrics(y, pred, labels, names):
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "f1_weighted": f1_score(y, pred, labels=labels, average="weighted", zero_division=0),
        "precision_macro": precision_score(y, pred, labels=labels, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, labels=labels, average="macro", zero_division=0),
        "per_class": {n: {"precision": precision_score(y, pred, labels=[l], average=None, zero_division=0)[0],
                          "recall": recall_score(y, pred, labels=[l], average=None, zero_division=0)[0],
                          "f1": f1_score(y, pred, labels=[l], average=None, zero_division=0)[0],
                          "support": int((y == l).sum())}
                      for l, n in zip(labels, names)},
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "labels": names,
    }


def run_task(d: str, task: str, y_idx: int, labels, names, test_dir: str | None = None):
    """Train on d/train, pick class_weight on d/val, evaluate on test_dir (default d)/test."""
    Xtr, *ytr = load(d, "train")
    Xva, *yva = load(d, "val")
    Xte, *yte = load(test_dir or d, "test")
    ytr, yva, yte = ytr[y_idx - 1], yva[y_idx - 1], yte[y_idx - 1]

    best = None
    for cw in CLASS_WEIGHTS:
        rf = make_rf(cw)
        t0 = time.perf_counter()
        rf.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        # macro F1 over classes present in train (a held-out class is absent from val too)
        present = [l for l in labels if (ytr == l).any()]
        score = f1_score(yva, rf.predict(Xva), labels=present, average="macro", zero_division=0)
        print(f"    {task:10s} class_weight={cw!s:20s} val macro-F1={score:.4f} (fit {fit_s:.0f}s)")
        if best is None or score > best[0]:
            best = (score, cw, rf, fit_s)
    score, cw, rf, fit_s = best

    t0 = time.perf_counter()
    pred = rf.predict(Xte)
    pred_s = time.perf_counter() - t0
    res = metrics(yte, pred, labels, names)
    res.update(class_weight=cw, n_trees=N_TREES, val_f1_macro=score,
               train_time_s=fit_s, predict_time_s=pred_s,
               predict_us_per_flow=pred_s / len(Xte) * 1e6, n_test=int(len(Xte)))
    return rf, res


def run_experiment(name: str, d: str, test_dir: str | None = None, unseen: str | None = None):
    print(f"\n{name}  ({d})")
    out = {}
    bin_rf, out["binary"] = run_task(d, "binary", 1, [0, 1], ["Benign", "Attack"], test_dir)
    mc_rf, out["multiclass"] = run_task(d, "multiclass", 2, [0, 1, 2], CLASSES, test_dir)

    # Feature importance of the multiclass model (for the report)
    cols = json.loads((OUT_DIR / d / "features.json").read_text())["columns"]
    imp = sorted(zip(cols, mc_rf.feature_importances_), key=lambda t: -t[1])
    out["feature_importance"] = {c: float(v) for c, v in imp}

    if unseen:
        # Recall on the unseen attack, the zero-day number. A flow counts as detected when it is
        # flagged as ANY attack (binary: label 1; multiclass: any class other than Benign), since the
        # model cannot know the name of a class it never saw.
        Xte, _, ym = load(test_dir or d, "test")
        k = CLASSES.index(unseen)
        m = ym == k
        out["unseen"] = {"attack": unseen, "n": int(m.sum()),
                         "binary_recall": float((bin_rf.predict(Xte[m]) == 1).mean()),
                         "multiclass_detected_as_any_attack": float((mc_rf.predict(Xte[m]) != 0).mean())}
        print(f"    unseen {unseen}: detected as attack = {out['unseen']['binary_recall']:.4f} (binary), "
              f"{out['unseen']['multiclass_detected_as_any_attack']:.4f} (multiclass)")

    for t in ("binary", "multiclass"):
        r = out[t]
        print(f"    {t:10s} TEST acc={r['accuracy']:.4f} F1-macro={r['f1_macro']:.4f} "
              f"train={r['train_time_s']:.0f}s predict={r['predict_time_s']:.1f}s")
    RESULTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"binary": bin_rf, "multiclass": mc_rf}, RESULTS / f"{name}_models.joblib", compress=3)
    (RESULTS / f"{name}_metrics.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-only", action="store_true")
    args = ap.parse_args()

    run_experiment("e1_rf", "e1_rf")
    if not args.e1_only:
        for h in ATTACKS:
            tag = attack_tag(h)
            run_experiment(f"e3_{tag}_rf", f"e3_{tag}_rf", unseen=h)
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
