"""
Figures and summary for the report (E1, E2, E3). Reads ONLY the outputs of src/reporting/evaluate.py:

    results/tables/*.csv                       (metrics, CIs, confusion matrices, sweep, timing, ...)
    dataset/processed/predictions/*.parquet    (per-flow scores, for distributions and curves)

    python -m src.reporting.visualize     ->  results/figures/*.png, results/summary.md

Tables and figures therefore always agree. Nothing here computes a headline number itself;
curves (ROC / PR) and histograms are drawn from the per-flow scores.

Colors: Okabe-Ito (colorblind-safe), fixed per entity across all figures:
Random Forest = blue, Autoencoder = orange; Benign = gray (background class), DoS Hulk = vermillion,
FTP-Patator = green. Thresholds are dashed / dotted vertical lines; data lines are solid.
"""
import hashlib
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.data_prep import PREDICTIONS_DIR, PROJECT_ROOT, REPORT_DIR
from src.data.preprocessing import ATTACKS, CLASSES, attack_tag

TABLES = REPORT_DIR / "tables"
FIG = REPORT_DIR / "figures"
C_MODEL = {"random_forest": "#0072B2", "autoencoder": "#E69F00"}
C_AE_ORACLE = "#F0C674"
C_CLASS = {"Benign": "#7F7F7F", "DoS Hulk": "#D55E00", "FTP-Patator": "#009E73"}
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"
MODEL_NAME = {"random_forest": "Random Forest", "autoencoder": "Autoencoder"}

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 160, "font.size": 10, "axes.edgecolor": "#888888",
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def table(name: str) -> pd.DataFrame:
    path = TABLES / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.reporting.evaluate` first.")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def predictions(test_set: str) -> pd.DataFrame:
    path = PREDICTIONS_DIR / f"{test_set}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.reporting.evaluate` first.")
    return pd.read_parquet(path)


class Results:
    def __init__(self):
        self.metrics = table("metrics")
        self.cm = table("confusion_matrices")
        self.sweep = table("e2_threshold_sweep")
        self.thr = table("ae_thresholds")
        self.zero_day = table("e3_zero_day")
        self.timing = table("timing")
        self.importance = table("rf_feature_importance")
        self.history = table("ae_training_history")
        self.summary = table("summary")
        self.primary = self.thr.loc[self.thr.is_primary_score, "score"].iloc[0]

    def metric(self, test_set, model, variant, scope, metric) -> pd.Series:
        m = self.metrics
        hit = m[(m.test_set == test_set) & (m.model == model) & (m.variant == variant)
                & (m.scope == scope) & (m.metric == metric)]
        if len(hit) != 1:
            raise KeyError((test_set, model, variant, scope, metric))
        return hit.iloc[0]

    def threshold(self, name: str) -> float:
        t = self.thr
        return float(t[(t.score == self.primary) & (t.threshold_name == name)]["value"].iloc[0])

    def confusion(self, test_set, model, variant) -> tuple[np.ndarray, list[str]]:
        c = self.cm[(self.cm.test_set == test_set) & (self.cm.model == model) & (self.cm.variant == variant)]
        preds = list(dict.fromkeys(c.pred_label))
        mat = c.pivot(index="true_label", columns="pred_label", values="count").loc[CLASSES, preds]
        return mat.to_numpy(), preds

    @property
    def score_label(self) -> str:
        return {"mahalanobis": "Mahalanobis distance of the reconstruction residual",
                "mse": "reconstruction MSE"}.get(self.primary, self.primary)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def save(fig, name: str):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print("  ", (FIG / name).relative_to(PROJECT_ROOT))


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


def draw_confusion(ax, cm, rows, cols, title):
    """Counts with row-normalized shading (share of each true class)."""
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.grid(False)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{fmt_int(cm[i, j])}\n({norm[i, j]:.1%})", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else INK, fontsize=9)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True class")
    ax.set_title(title)


def bars_with_ci(ax, x, rows: list[pd.Series], width, offset, color, label):
    v = np.array([r["value"] for r in rows])
    err = np.array([[r["value"] - r["ci95_low"] for r in rows], [r["ci95_high"] - r["value"] for r in rows]])
    bars = ax.bar(x + offset, v, width, color=color, label=label, edgecolor="white", linewidth=1.5)
    ax.errorbar(x + offset, v, yerr=np.clip(err, 0, None), fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, min(val, 1) + 0.03, f"{val:.1%}", ha="center", fontsize=9)


# --------------------------------------------------------------------------- #
# E1 - Random Forest
# --------------------------------------------------------------------------- #
def fig_rf_confusion(r: Results):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [2, 3]}, layout="constrained")
    cm, cols = r.confusion("e1_e2", "random_forest", "binary")
    draw_confusion(axs[0], cm, CLASSES, cols, "Binary model")
    cm, cols = r.confusion("e1_e2", "random_forest", "multiclass")
    draw_confusion(axs[1], cm, CLASSES, cols, "Multiclass model")
    fig.suptitle("E1 Random Forest - confusion matrices (test set)")
    save(fig, "e1_rf_confusion.png")


def fig_rf_importance(r: Results, k=15):
    imp = r.importance[r.importance.rf_run == "e1_rf"].nsmallest(k, "rank").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.feature, imp.importance, color=C_MODEL["random_forest"], height=0.6)
    ax.set_xlabel("Feature importance (mean decrease in impurity, multiclass model)")
    ax.set_title(f"E1 Random Forest - top {k} features")
    ax.grid(axis="y", visible=False)
    save(fig, "e1_rf_feature_importance.png")


# --------------------------------------------------------------------------- #
# E2 - Autoencoder
# --------------------------------------------------------------------------- #
def fig_ae_distribution(r: Results, pred: pd.DataFrame):
    score = pred[f"ae_score_{r.primary}"].to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.logspace(np.log10(max(score.min(), 1e-7)), np.log10(score.max()), 80)
    for k, name in enumerate(CLASSES):
        e = score[pred.y_multi.to_numpy() == k]
        w = np.full(len(e), 1.0 / len(e))     # share of the class per bin (comparable across class sizes)
        ax.hist(e, bins=bins, weights=w, histtype="stepfilled", alpha=0.35, color=C_CLASS[name], linewidth=0,
                label=f"{name} (n={fmt_int(len(e))})")
        ax.hist(e, bins=bins, weights=w, histtype="step", color=C_CLASS[name], linewidth=1.4)
    ymax = ax.get_ylim()[1]
    for name, ls, ha, y in (("p99", "--", "right", 0.97), ("oracle", ":", "left", 0.85)):
        t = r.threshold(name)
        ax.axvline(t, color=INK, ls=ls, lw=1.2)
        ax.text(t, ymax * y, f" {name} " if ha == "left" else f"{name} ", ha=ha, va="top", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel(f"Anomaly score ({r.score_label}, log scale)")
    ax.set_ylabel("Share of class per bin")
    ax.set_title("E2 Autoencoder - anomaly score by class (test set)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "e2_ae_error_distribution.png")


def fig_ae_roc_pr(r: Results, pred: pd.DataFrame):
    y = pred.y_bin.to_numpy()
    score = pred[f"ae_score_{r.primary}"].to_numpy()
    c = C_MODEL["autoencoder"]
    points = {lab: (r.metric("e1_e2", "autoencoder", f"{r.primary}_{v}", "benign", "fpr")["value"],
                    r.metric("e1_e2", "autoencoder", f"{r.primary}_{v}", "attack", "recall")["value"],
                    r.metric("e1_e2", "autoencoder", f"{r.primary}_{v}", "attack", "precision")["value"])
              for lab, v in (("p99", "p99"), ("oracle", "oracle"))}

    # ROC
    fpr, tpr, _ = roc_curve(y, score)
    auc = r.metric("e1_e2", "autoencoder", f"{r.primary}_p99", "all_flows", "roc_auc")["value"]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot(fpr, tpr, color=c, lw=2, label=f"Autoencoder (AUC = {auc:.3f})")
    diag = np.logspace(-5, 0, 200)
    ax.plot(diag, diag, color="#999999", lw=1, ls="--", label="random")
    for (lab, (f, rec, _)), off, ha in zip(points.items(), ((8, -14), (-8, 8)), ("left", "right")):
        ax.scatter(f, rec, s=45, color=INK, zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{lab} (FPR {f:.2%})", (f, rec), textcoords="offset points", xytext=off, ha=ha, fontsize=9)
    ax.set_xscale("log")              # an IDS operates at FPR << 1%; a linear axis hides that region
    ax.set_xlim(1e-5, 1)
    ax.set_xlabel("False positive rate (log scale)")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("E2 Autoencoder - ROC (test set)")
    ax.legend(loc="upper left", frameon=False)
    save(fig, "e2_ae_roc.png")

    # Precision-recall: more honest than ROC when attacks are ~9% of flows
    prec, rec, _ = precision_recall_curve(y, score)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot(rec, prec, color=c, lw=2, label="Autoencoder")
    ax.axhline(y.mean(), color="#999999", lw=1, ls="--", label=f"random (attack share {y.mean():.1%})")
    for lab, (_, rc, pr) in points.items():
        ax.scatter(rc, pr, s=45, color=INK, zorder=3, edgecolor="white", linewidth=1.5)
        ax.annotate(lab, (rc, pr), textcoords="offset points", xytext=(-10, -14), ha="right", fontsize=9)
    ax.set_xlabel("Recall (attack)")
    ax.set_ylabel("Precision (attack)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.set_title("E2 Autoencoder - precision-recall (test set)")
    ax.legend(loc="lower left", frameon=False)
    save(fig, "e2_ae_pr_curve.png")


def fig_ae_sweep(r: Results):
    sw = r.sweep[r.sweep.score == r.primary].sort_values("percentile")
    x = np.arange(len(sw))
    ticks = [f"p{p:g}" for p in sw.percentile]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout="constrained")
    ax = axs[0]
    # Pooled metrics in neutral inks (blue / vermillion are reserved for Random Forest / DoS Hulk),
    # told apart by marker and a direct label at the line end.
    for col, color, marker, lw, label in (("f1", "#000000", "D", 2.6, "F1"), ("precision", "#444444", "o", 1.6, "Precision"),
                                          ("recall", "#777777", "s", 1.6, "Recall"), ("fpr", "#AAAAAA", "^", 1.6, "FPR")):
        ax.plot(x, sw[col], color=color, marker=marker, lw=lw, ms=6, label=label)
        ax.annotate(label, (x[-1], sw[col].iloc[-1]), textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, color=INK)
    ax.set_xlim(-0.4, len(x) - 0.2)
    ax.set_title("All attacks pooled")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    ax = axs[1]
    for h in ATTACKS:
        ax.plot(x, sw[f"recall_{attack_tag(h).replace('-', '_')}"], color=C_CLASS[h], marker="o", lw=1.8, ms=6,
                label=f"Recall {h}")
    ax.set_title("Recall per attack")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for ax in axs:
        ax.set_xticks(x, ticks)
        ax.set_xlabel("Threshold = percentile of benign validation score")
        ax.set_ylim(0, 1.02)
        p99 = ticks.index("p99")
        ax.axvline(p99, color=INK, ls="--", lw=1)
    axs[0].set_ylabel("Metric on test set")
    fig.suptitle("E2 Autoencoder - effect of the anomaly threshold (dashed: p99, the default)")
    save(fig, "e2_ae_threshold_sweep.png")


def fig_ae_confusion(r: Results):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    cm, cols = r.confusion("e1_e2", "autoencoder", f"{r.primary}_p99")
    draw_confusion(ax, cm, CLASSES, cols, "E2 Autoencoder (p99) - test set")
    save(fig, "e2_ae_confusion.png")


def fig_ae_history(r: Results):
    h = r.history
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(h.epoch, h.loss_mse, color=C_MODEL["autoencoder"], lw=2, label="train (benign)")
    ax.plot(h.epoch, h.val_loss_mse, color=INK, lw=2, label="validation (benign)")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss (log scale)")
    ax.set_title("Autoencoder training curve")
    ax.legend(frameon=False)
    save(fig, "ae_training_curve.png")


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
def fig_known_vs_unknown(r: Results):
    """Per-attack detection rate on the shared E1/E2 test set."""
    x = np.arange(len(ATTACKS))
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for i, (model, variant, label) in enumerate([
            ("random_forest", "binary", "Random Forest (attack seen in training)"),
            ("autoencoder", f"{r.primary}_p99", "Autoencoder p99 (no attacks in training)")]):
        rows = [r.metric("e1_e2", model, variant, h, "recall") for h in ATTACKS]
        bars_with_ci(ax, x, rows, 0.36, (i - 0.5) * 0.36, C_MODEL[model], label)
    ax.set_xticks(x, ATTACKS)
    ax.set_ylabel("Detection rate (recall) on test set")
    ax.set_ylim(0, 1.15)
    ax.set_title("E1 vs E2 - recall per attack (error bars: 95% bootstrap CI)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    save(fig, "e1_vs_e2_recall.png")


def fig_zero_day(r: Results):
    x = np.arange(len(ATTACKS))
    series = [("random_forest", "binary", "Random Forest (trained without this attack)", C_MODEL["random_forest"]),
              ("autoencoder", f"{r.primary}_p99", "Autoencoder (p99)", C_MODEL["autoencoder"]),
              ("autoencoder", f"{r.primary}_oracle", "Autoencoder (oracle threshold)", C_AE_ORACLE)]
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for i, (model, variant, label, color) in enumerate(series):
        rows = [r.metric(f"e3_{attack_tag(h)}", model, variant, h, "recall") for h in ATTACKS]
        bars_with_ci(ax, x, rows, 0.26, (i - 1) * 0.26, color, label)
    ax.set_xticks(x, [f"{h}\n(unseen in training, n={fmt_int(r.metric(f'e3_{attack_tag(h)}', 'random_forest', 'binary', h, 'recall')['support'])})"
                      for h in ATTACKS])
    ax.set_ylabel("Recall on the unseen attack")
    ax.set_ylim(0, 1.1)
    ax.set_title("E3 Zero-day detection - Random Forest vs Autoencoder (same test rows)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "e3_zero_day_recall.png")


def fig_zero_day_confusion(r: Results):
    fig, axs = plt.subplots(len(ATTACKS), 2, figsize=(9.5, 7.8), layout="constrained")
    for i, h in enumerate(ATTACKS):
        ts = f"e3_{attack_tag(h)}"
        for j, (model, variant, label) in enumerate([("random_forest", "binary", "Random Forest (binary)"),
                                                     ("autoencoder", f"{r.primary}_p99", "Autoencoder (p99)")]):
            cm, cols = r.confusion(ts, model, variant)
            draw_confusion(axs[i, j], cm, CLASSES, cols, f"{label} - {h} unseen")
    fig.suptitle("E3 Zero-day - confusion matrices on the same test rows")
    save(fig, "e3_confusion.png")


def fig_zero_day_roc(r: Results):
    """Unseen attack vs benign only: can the model RANK the new attack above normal traffic?"""
    fig, axs = plt.subplots(1, len(ATTACKS), figsize=(10.5, 4.9), sharey=True, layout="constrained")
    for ax, h in zip(axs, ATTACKS):
        ts = f"e3_{attack_tag(h)}"
        pred = predictions(ts)
        k = CLASSES.index(h)
        m = pred.y_multi.isin([0, k]).to_numpy()
        y = (pred.y_multi.to_numpy()[m] == k)
        for model, col, variant in (("random_forest", "rf_bin_proba", "binary"),
                                    ("autoencoder", f"ae_score_{r.primary}", f"{r.primary}_p99")):
            fpr, tpr, _ = roc_curve(y, pred[col].to_numpy()[m])
            auc = r.metric(ts, model, variant, h, "roc_auc_vs_benign")["value"]
            ax.plot(fpr, tpr, color=C_MODEL[model], lw=2, label=f"{MODEL_NAME[model]} (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="random")
        ax.set_title(f"{h} unseen (n={fmt_int(y.sum())})")
        ax.set_xlabel("False positive rate (benign)")
        ax.legend(loc="lower right", frameon=False)
    axs[0].set_ylabel("Recall on the unseen attack")
    fig.suptitle("E3 Zero-day - ROC, unseen attack vs benign")
    save(fig, "e3_roc_rf_vs_ae.png")


def fig_timing(r: Results):
    """Two panels, one axis each (training and prediction differ by ~3 orders of magnitude)."""
    t = r.timing[r.timing.experiment.isin(["E1", "E2"])]
    labels = [f"{MODEL_NAME[m]}\n({task.replace('_', ' ')})" for m, task in zip(t.model, t.task)]
    colors = [C_MODEL[m] for m in t.model]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for ax, col, title, unit in ((axs[0], "train_time_s", "Training", "s"),
                                 (axs[1], "predict_us_per_flow", "Prediction", "µs per flow")):
        y = np.arange(len(t))[::-1]
        ax.barh(y, t[col], color=colors, height=0.55)
        for yi, v in zip(y, t[col]):
            ax.text(v, yi, f"  {v:.0f} {unit}" if v >= 10 else f"  {v:.2f} {unit}", va="center", fontsize=9)
        ax.set_yticks(y, labels)
        ax.set_xlim(0, t[col].max() * 1.3)
        ax.set_xlabel(f"{title} time [{unit}]")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axs[1].tick_params(labelleft=False)
    fig.suptitle("E1/E2 - training and prediction time (CPU, 16 cores)")
    save(fig, "timing.png")


# --------------------------------------------------------------------------- #
# Summary (Markdown rendering of the CSV tables)
# --------------------------------------------------------------------------- #
def write_summary(r: Results):
    def row(*c):
        return "| " + " | ".join(str(x) for x in c) + " |"

    def ci(v, lo, hi, d=4):
        return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"

    s = r.summary
    L = ["# Summary of experiments", "",
         "Generated by `src/reporting/visualize.py` from `results/tables/*.csv` - do not edit by hand.",
         "Brackets: 95% bootstrap CI over the test rows (test-set sampling only; one training run, seed 42).", "",
         "## E1 / E2 - shared test set (Benign + DoS Hulk + FTP-Patator)", "",
         row("Method", "Accuracy", "Precision (attack)", "Recall (attack)", "F1 (attack)", "FPR", "Train [s]", "Predict [s]"),
         row(*["---"] * 8)]
    for _, x in s.iterrows():
        L.append(row(x.method, f"{x.accuracy:.4f}", f"{x.precision_attack:.4f}", f"{x.recall_attack:.4f}",
                     ci(x.f1_attack, x.f1_attack_ci95_low, x.f1_attack_ci95_high), f"{x.fpr:.4f}",
                     f"{x.train_time_s:.0f}", f"{x.predict_time_s:.1f}"))
    L += ["", "## E3 - zero-day (same test rows for both models)", "",
          "`Recall (unseen)` is the detection rate of the attack missing from RF training. `F1 (attack)` pools "
          "every attack in the test set, including the one the RF was trained on.", "",
          row("Unseen attack", "Model", "Recall (unseen)", "FPR", "F1 (attack, pooled)", "AUC unseen vs benign"),
          row(*["---"] * 6)]
    z = r.zero_day
    keep = {("random_forest", "binary"): "Random Forest", ("autoencoder", f"{r.primary}_p99"): "Autoencoder (p99)",
            ("autoencoder", f"{r.primary}_oracle"): "Autoencoder (oracle)"}
    for _, x in z.iterrows():
        if (x.model, x.variant) in keep:
            auc = "" if pd.isna(x.roc_auc_unseen_vs_benign) else f"{x.roc_auc_unseen_vs_benign:.3f}"
            L.append(row(f"{x.holdout} (n={fmt_int(x.n_unseen)})", keep[(x.model, x.variant)],
                         ci(x.recall_unseen, x.recall_unseen_ci95_low, x.recall_unseen_ci95_high),
                         f"{x.fpr:.4f}", f"{x.f1_attack:.4f}", auc))
    n_unseen = z.groupby("holdout", sort=False)["n_unseen"].first()
    bounds = ", ".join(f"{3 / n:.1e} for {h}" for h, n in n_unseen.items())
    L += ["", "When a rate is 0 out of n, the bootstrap interval collapses to [0, 0]; the exact one-sided 95% "
          f"upper bound is then ~3/n (rule of three): {bounds}.",
          "", "Full tables: `results/tables/`. Provenance (git commit, package versions, checksums): "
          "`results/manifest.json`."]
    (REPORT_DIR / "summary.md").write_text("\n".join(L) + "\n")
    print("  ", (REPORT_DIR / "summary.md").relative_to(PROJECT_ROOT))


def update_manifest():
    path = REPORT_DIR / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest["figures"] = {p.relative_to(PROJECT_ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(FIG.glob("*.png"))}
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    r = Results()
    e12 = predictions("e1_e2")
    print("Figures ->", FIG.relative_to(PROJECT_ROOT))
    fig_rf_confusion(r)
    fig_rf_importance(r)
    fig_ae_distribution(r, e12)
    fig_ae_roc_pr(r, e12)
    fig_ae_sweep(r)
    fig_ae_confusion(r)
    fig_ae_history(r)
    fig_known_vs_unknown(r)
    fig_zero_day(r)
    fig_zero_day_confusion(r)
    fig_zero_day_roc(r)
    fig_timing(r)
    write_summary(r)
    update_manifest()


if __name__ == "__main__":
    main()
