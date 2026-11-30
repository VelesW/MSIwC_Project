"""
Advanced method: autoencoder (unsupervised anomaly detection), experiments E2 and the AE part of E3.

Trained ONLY on benign flows (dataset/processed/e2_ae/train.npz). A flow whose anomaly score
(computed from the reconstruction residual, see below) exceeds a threshold is flagged as an attack.
No attack is used for training, so every attack in the test sets is effectively a zero-day.

Anomaly score: Mahalanobis distance of the reconstruction residual (primary) or plain MSE.

Threshold selection (on the validation split):
  * primary, unsupervised : p-th percentile of the benign validation errors (default p=99)
  * reference (oracle)    : threshold maximizing F1 on validation (uses attack labels, upper bound)
The effect of the threshold is reported as a sweep over percentiles 90..99.9 (E2 analysis).

    python -m src.models.autoencoder              # train + evaluate E2 and E3
    python -m src.models.autoencoder --epochs 5   # quick run
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.data.data_prep import ARTIFACTS_DIR, OUT_DIR
from src.data.preprocessing import ATTACKS, CLASSES, SEED, attack_tag

RESULTS = ARTIFACTS_DIR
PERCENTILES = [90, 95, 97, 98, 99, 99.5, 99.9]
PRIMARY_PERCENTILE = 99
ARCH = [128, 64, 32]        # encoder widths; decoder is the mirror image (chosen by validation AUC, see README)
PRIMARY_SCORE = "mahalanobis"


def load(d: str, split: str):
    z = np.load(OUT_DIR / d / f"{split}.npz")
    return z["X"], z["y_bin"], z["y_multi"]


def build_model(n_features: int, arch=ARCH) -> tf.keras.Model:
    inp = tf.keras.Input(shape=(n_features,))
    x = inp
    for w in arch:
        x = tf.keras.layers.Dense(w, activation="relu")(x)
    for w in reversed(arch[:-1]):
        x = tf.keras.layers.Dense(w, activation="relu")(x)
    out = tf.keras.layers.Dense(n_features, activation="sigmoid")(x)   # inputs are Min-Max in [0,1]
    model = tf.keras.Model(inp, out, name="flowwatch_ae")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    return model


def recon_residual(model, X, batch=8192) -> np.ndarray:
    out = np.empty(X.shape, dtype=np.float32)
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        out[i:i + batch] = xb - model.predict_on_batch(xb)
    return out


def fit_residual_precision(model, Xtr, n=300_000, ridge=1e-6):
    """Inverse covariance of the reconstruction residual on benign TRAIN data (for the Mahalanobis score)."""
    r = recon_residual(model, Xtr[:n]).astype(np.float64)
    return np.linalg.inv(np.cov(r.T) + ridge * np.eye(r.shape[1]))


def scores(model, X, prec) -> dict[str, np.ndarray]:
    """Two anomaly scores from the same reconstruction residual r = x - x_hat.
       mse         : mean(r^2)         (plain reconstruction error)
       mahalanobis : r^T C^-1 r        (residual scored against the benign residual covariance)"""
    r = recon_residual(model, X)
    mse = np.mean(r ** 2, axis=1)
    mah = np.einsum("ij,jk,ik->i", r, prec.astype(np.float32), r)
    return {"mse": mse, "mahalanobis": mah}


def binary_metrics(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def evaluate(err, y_bin, y_multi, thr):
    pred = (err > thr).astype(np.int8)
    res = binary_metrics(y_bin, pred)
    res["threshold"] = float(thr)
    res["roc_auc"] = float(roc_auc_score(y_bin, err))
    res["fpr"] = float(pred[y_bin == 0].mean())
    res["recall_per_attack"] = {n: float(pred[y_multi == k].mean())
                                for k, n in enumerate(CLASSES) if k > 0 and (y_multi == k).any()}
    return res


def best_f1_threshold(err, y):
    cand = np.unique(np.quantile(err, np.linspace(0.5, 0.9999, 400)))
    f1s = [f1_score(y, (err > t).astype(np.int8), zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f1s))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    Xtr, _, _ = load("e2_ae", "train")
    Xva, yva_b, _ = load("e2_ae", "val")
    Xte, yte_b, yte_m = load("e2_ae", "test")
    Xva_benign = Xva[yva_b == 0]
    print(f"train (benign only) {Xtr.shape}, val {Xva.shape} (benign {len(Xva_benign)}), test {Xte.shape}")

    model = build_model(Xtr.shape[1])
    model.summary(print_fn=lambda s: print("  " + s))
    t0 = time.perf_counter()
    hist = model.fit(Xtr, Xtr, validation_data=(Xva_benign, Xva_benign), epochs=args.epochs,
                     batch_size=args.batch, shuffle=True, verbose=2,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
                                tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2)])
    train_s = time.perf_counter() - t0
    print(f"trained {len(hist.history['loss'])} epochs in {train_s:.0f}s")

    prec = fit_residual_precision(model, Xtr)
    sc_va = scores(model, Xva, prec)
    t0 = time.perf_counter()
    sc_te = scores(model, Xte, prec)
    pred_s = time.perf_counter() - t0
    sc_e3 = {}
    for h in ATTACKS:
        tag = attack_tag(h)
        X3, yb3, ym3 = load(f"e3_{tag}_ae", "test")
        sc_e3[h] = (scores(model, X3, prec), yb3, ym3)

    results = {"architecture": ARCH, "primary_score": PRIMARY_SCORE, "epochs_run": len(hist.history["loss"]),
               "train_time_s": train_s, "predict_time_s": pred_s,
               "predict_us_per_flow": pred_s / len(Xte) * 1e6,
               "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
    by_score = {}
    for name in sc_va:
        ev, et = sc_va[name], sc_te[name]
        thr = {f"p{p}": float(np.percentile(ev[yva_b == 0], p)) for p in PERCENTILES}
        thr_primary, thr_oracle = thr[f"p{PRIMARY_PERCENTILE}"], best_f1_threshold(ev, yva_b)
        by_score[name] = {
            "thresholds_val": thr, "threshold_oracle_val": thr_oracle,
            "e2": {"primary": evaluate(et, yte_b, yte_m, thr_primary),
                   "oracle": evaluate(et, yte_b, yte_m, thr_oracle),
                   "threshold_sweep": {k: evaluate(et, yte_b, yte_m, v) for k, v in thr.items()},
                   "error_mean_per_class": {n: float(et[yte_m == k].mean()) for k, n in enumerate(CLASSES)}},
            "e3": {h: {"primary": evaluate(sc[name], yb3, ym3, thr_primary),
                       "oracle": evaluate(sc[name], yb3, ym3, thr_oracle)}
                   for h, (sc, yb3, ym3) in sc_e3.items()}}
    results["scores"] = by_score
    results.update(by_score[PRIMARY_SCORE])          # primary score at top level (used by visualize.py)

    def line(tag, r):
        pa = ", ".join(f"{k}={v:.4f}" for k, v in r["recall_per_attack"].items())
        print(f"  {tag:24s} acc={r['accuracy']:.4f} F1={r['f1']:.4f} P={r['precision']:.4f} "
              f"R={r['recall']:.4f} FPR={r['fpr']:.4f} AUC={r['roc_auc']:.4f} | recall: {pa}")
    for name, d in by_score.items():
        print(f"\n=== score: {name} ===\nE2 (test)")
        line(f"threshold p{PRIMARY_PERCENTILE}", d["e2"]["primary"])
        line("oracle (val-F1 max)", d["e2"]["oracle"])
        for k, r in d["e2"]["threshold_sweep"].items():
            line(f"  sweep {k}", r)
        for h, r in d["e3"].items():
            print(f"E3 hold-out {h}")
            line(f"threshold p{PRIMARY_PERCENTILE}", r["primary"])
            line("oracle", r["oracle"])
    err_te = sc_te[PRIMARY_SCORE]

    RESULTS.mkdir(parents=True, exist_ok=True)
    model.save(RESULTS / "ae_model.keras")
    (RESULTS / "ae_metrics.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(RESULTS / "ae_test_errors.npz", err=err_te, err_mse=sc_te["mse"], y_bin=yte_b, y_multi=yte_m)
    np.save(RESULTS / "ae_residual_precision.npy", prec)
    print(f"\nSaved to {RESULTS}")


if __name__ == "__main__":
    main()
