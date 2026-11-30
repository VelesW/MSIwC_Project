"""
LaTeX fragments for the Polish report, generated from results/tables/*.csv (single source of truth).

    python -m src.reporting.report_tables   ->  docs_pl/report/latex/generated/liczby.tex   (\\newcommand per number in the text)
                                      docs_pl/report/latex/generated/tab_*.tex    (booktabs tabular bodies)

Captions and labels stay in report_pl.tex; these files hold only numbers, formatted the Polish way
(decimal comma, thin-space thousands separator, \\pct). Re-run after src/reporting/evaluate.py; tests/test_report.py
fails if the committed fragments no longer match the tables.
"""
import math

import pandas as pd

from src.data.data_prep import PROJECT_ROOT, REPORT_DIR
from src.data.preprocessing import ATTACKS, attack_tag

TABLES = REPORT_DIR / "tables"
OUT_DIR = PROJECT_ROOT / "docs_pl" / "report" / "latex" / "generated"
HEADER = "% Wygenerowano przez src/reporting/report_tables.py z results/tables/*.csv -- nie edytować ręcznie.\n"

MODEL_PL = {("random_forest", "binary"): "Las losowy (binarny)",
            ("random_forest", "multiclass"): "Las losowy (wieloklasowy)"}
SCORE_PL = {"mahalanobis": "Mahalanobis", "mse": "MSE"}
THR_PL = {"p99": "p99", "oracle": "wyrocznia"}


# --------------------------------------------------------------------------- #
# Polish number formatting
# --------------------------------------------------------------------------- #
def dec(x: float, d: int = 3) -> str:
    """0.8357 -> '0,836';  1414.77 -> '1\\,414,8' (d=1)."""
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", "\\,")


def integer(n) -> str:
    """2070882 -> '2\\,070\\,882'."""
    return f"{int(round(n)):,}".replace(",", "\\,")


def pct(x: float, d: int = 1) -> str:
    """0.8208 -> '82,1\\pct'."""
    return f"{dec(100 * x, d)}\\pct"


def ci(lo: float, hi: float, d: int = 1) -> str:
    """Bracketed 95% CI in percent; '[82,0; 82,3]\\pct'."""
    if any(map(math.isnan, (lo, hi))):
        return ""
    return f"[{dec(100 * lo, d)}; {dec(100 * hi, d)}]\\pct"


def tex_escape(s: str) -> str:
    for a, b in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("$", "\\$")):
        s = s.replace(a, b)
    return s


def variant_pl(model: str, variant: str) -> str:
    if model == "random_forest":
        return MODEL_PL[(model, variant)]
    score, thr = variant.rsplit("_", 1)
    return f"Autoenkoder ({SCORE_PL[score]}, {THR_PL[thr]})"


# --------------------------------------------------------------------------- #
# Access to the long metrics table
# --------------------------------------------------------------------------- #
class Tables:
    def __init__(self, tables_dir=TABLES):
        read = lambda n: pd.read_csv(tables_dir / f"{n}.csv", keep_default_na=False, na_values=[""])
        self.metrics = read("metrics")
        self.sweep = read("e2_threshold_sweep")
        self.thr = read("ae_thresholds")
        self.zero_day = read("e3_zero_day")
        self.timing = read("timing")
        self.importance = read("rf_feature_importance")
        self.history = read("ae_training_history")
        self.summary = read("summary")
        self.confusion = read("confusion_matrices")
        self.primary = self.thr.loc[self.thr.is_primary_score, "score"].iloc[0]

    def row(self, test_set, model, variant, scope, metric) -> pd.Series:
        m = self.metrics
        hit = m[(m.test_set == test_set) & (m.model == model) & (m.variant == variant)
                & (m.scope == scope) & (m.metric == metric)]
        if len(hit) != 1:
            raise KeyError((test_set, model, variant, scope, metric))
        return hit.iloc[0]

    def v(self, *key) -> float:
        return float(self.row(*key)["value"])

    def vci(self, *key, d=1) -> str:
        r = self.row(*key)
        return f"{pct(r['value'], d)} {ci(r['ci95_low'], r['ci95_high'], d)}"


MIDRULE = None   # a row equal to MIDRULE draws a \\midrule between row groups


def tabular(colspec: str, header: list[str], rows: list[list[str] | None]) -> str:
    lines = [HEADER, f"\\begin{{tabular}}{{{colspec}}}\\toprule",
             " & ".join(header) + "\\\\\\midrule"]
    lines += ["\\midrule" if r is MIDRULE else " & ".join(r) + "\\\\" for r in rows]
    lines[-1] += "\\bottomrule"
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def tab_e1(t: Tables) -> str:
    """E1 Random Forest on the shared test set: binary vs multiclass model."""
    def cell(variant, scope, metric, d=2):
        return t.vci("e1_e2", "random_forest", variant, scope, metric, d=d)

    def frac(variant, scope, metric):
        r = t.row("e1_e2", "random_forest", variant, scope, metric)
        return f"{dec(r['value'], 4)} [{dec(r['ci95_low'], 4)}; {dec(r['ci95_high'], 4)}]"
    rows = [["Dokładność (atak / ruch normalny)", cell("binary", "all_flows", "accuracy"),
             cell("multiclass", "all_flows", "accuracy")],
            ["Precyzja (atak)", cell("binary", "attack", "precision"), cell("multiclass", "attack", "precision")],
            ["Czułość (atak)", cell("binary", "attack", "recall"), cell("multiclass", "attack", "recall")],
            ["F1 (atak)", frac("binary", "attack", "f1"), frac("multiclass", "attack", "f1")],
            ["FPR (ruch normalny)", cell("binary", "benign", "fpr", 3), cell("multiclass", "benign", "fpr", 3)]]
    rows += [[f"Czułość -- {h}", cell("binary", h, "recall"), cell("multiclass", h, "recall")] for h in ATTACKS]
    rows += [["Dokładność wieloklasowa", "--", cell("multiclass", "all_flows", "accuracy_multiclass")],
             ["Makro-F1 (3 klasy)", "--", frac("multiclass", "all_flows", "f1_macro")],
             ["ROC-AUC", dec(t.v("e1_e2", "random_forest", "binary", "all_flows", "roc_auc"), 4), "--"]]
    return tabular("lll", ["Miara", "Model binarny", "Model wieloklasowy"], rows)


def tab_e2(t: Tables) -> str:
    """E2 autoencoder: both anomaly scores, both thresholds."""
    rows = []
    for score in sorted(SCORE_PL, key=lambda s: s != t.primary):
        for thr in ("p99", "oracle"):
            var = f"{score}_{thr}"
            g = lambda scope, metric: t.v("e1_e2", "autoencoder", var, scope, metric)
            f1 = t.row("e1_e2", "autoencoder", var, "attack", "f1")
            rows.append([SCORE_PL[score], THR_PL[thr], pct(g("all_flows", "accuracy"), 2),
                         pct(g("attack", "precision")), pct(g("attack", "recall")),
                         f"{dec(f1['value'])} [{dec(f1['ci95_low'])}; {dec(f1['ci95_high'])}]",
                         pct(g("benign", "fpr"), 2), pct(g(ATTACKS[0], "recall")), pct(g(ATTACKS[1], "recall")),
                         dec(g("all_flows", "roc_auc"))])
    return tabular("llrrrlrrrr", ["Miara anomalii", "Próg", "Dokładność", "Precyzja", "Czułość", "F1 [przedz. ufn. 95\\pct]",
                                  "FPR", "Czuł. DoS Hulk", "Czuł. FTP-Patator", "ROC-AUC"], rows)


def tab_sweep(t: Tables) -> str:
    sw = t.sweep[t.sweep.score == t.primary].sort_values("percentile")
    cols = [f"recall_{attack_tag(h).replace('-', '_')}" for h in ATTACKS]
    rows = [[f"p{dec(r.percentile, 1).rstrip('0').rstrip(',')}", dec(r.threshold, 1), pct(r.precision),
             pct(r.recall), dec(r.f1), pct(r.fpr, 2), pct(getattr(r, cols[0])), pct(getattr(r, cols[1]))]
            for r in sw.itertuples()]
    return tabular("lrrrrrrr", ["Percentyl", "Próg", "Precyzja", "Czułość", "F1", "FPR",
                                "Czuł. DoS Hulk", "Czuł. FTP-Patator"], rows)


def tab_e3(t: Tables) -> str:
    keep = [("random_forest", "binary"), ("random_forest", "multiclass"),
            ("autoencoder", f"{t.primary}_p99"), ("autoencoder", f"{t.primary}_oracle"),
            ("autoencoder", "mse_p99")]
    rows = []
    for h in ATTACKS:
        z = t.zero_day[t.zero_day.holdout == h]
        first = True
        for model, variant in keep:
            r = z[(z.model == model) & (z.variant == variant)].iloc[0]
            auc = "--" if pd.isna(r.roc_auc_unseen_vs_benign) else dec(r.roc_auc_unseen_vs_benign)
            label = f"{h} ($n = {integer(r.n_unseen)}$)" if first else ""
            rows.append([label, variant_pl(model, variant),
                         f"{pct(r.recall_unseen)} {ci(r.recall_unseen_ci95_low, r.recall_unseen_ci95_high)}",
                         pct(r.fpr, 4), dec(r.f1_attack), auc])
            first = False
        if h != ATTACKS[-1]:
            rows.append(MIDRULE)
    return tabular("llllrr", ["Atak nieznany", "Model", "Czułość nieznanego ataku [przedz. ufn. 95\\pct]", "FPR",
                              "F1 (wszystkie ataki)", "AUC (nieznany atak / ruch normalny)"], rows)


def tab_summary(t: Tables) -> str:
    names = {"random_forest": "Las losowy (binarny)", "autoencoder": "Autoenkoder"}
    rows = []
    for r in t.summary.itertuples():
        thr = "" if r.model == "random_forest" else f", {THR_PL[r.variant.rsplit('_', 1)[1]]}"
        rows.append([names[r.model] + thr, pct(r.accuracy, 2), pct(r.precision_attack, 2), pct(r.recall_attack, 2),
                     f"{dec(r.f1_attack, 4)} [{dec(r.f1_attack_ci95_low, 4)}; {dec(r.f1_attack_ci95_high, 4)}]",
                     pct(r.fpr, 3), pct(r.e3_recall_unseen_dos_hulk), pct(r.e3_recall_unseen_ftp_patator)])
    return tabular("lrrrlrrr", ["Metoda", "Dokładność", "Precyzja", "Czułość", "F1 [przedz. ufn. 95\\pct]", "FPR",
                                "E3: DoS Hulk", "E3: FTP-Patator"], rows)


def tab_timing(t: Tables) -> str:
    exp_pl = {"E1": "E1", "E2": "E2", "E3": "E3"}
    task_pl = {"binary": "binarny", "multiclass": "wieloklasowy", "anomaly_score": "wynik anomalii"}
    rows = []
    for r in t.timing.itertuples():
        holdout = {"e3_dos_hulk": " (bez DoS Hulk)", "e3_ftp-patator": " (bez FTP-Patator)"}.get(r.test_set, "")
        rows.append([exp_pl[r.experiment] + holdout, f"{'Las losowy' if r.model == 'random_forest' else 'Autoenkoder'}"
                     f" ({task_pl[r.task]})", dec(r.train_time_s, 1), dec(r.predict_time_s, 2),
                     dec(r.predict_us_per_flow, 2), integer(r.n_test)])
    return tabular("llrrrr", ["Eksperyment", "Model", "Trening [s]", "Predykcja [s]", "$\\mu$s / przepływ",
                              "Przepływy testowe"], rows)


def tab_features(t: Tables, k: int = 10) -> str:
    imp = t.importance[t.importance.rf_run == "e1_rf"].nsmallest(k, "rank")
    rows = [[str(r.rank), f"\\texttt{{{tex_escape(r.feature)}}}", dec(r.importance)] for r in imp.itertuples()]
    return tabular("rlr", ["Pozycja", "Cecha", "Ważność"], rows)


# --------------------------------------------------------------------------- #
# Macros for numbers quoted in the prose
# --------------------------------------------------------------------------- #
def macros(t: Tables) -> str:
    p, P = t.primary, f"{t.primary}_p99"
    O = f"{t.primary}_oracle"
    e12 = "e1_e2"
    ae = lambda var, scope, metric, ts=e12: t.v(ts, "autoencoder", var, scope, metric)
    rf = lambda var, scope, metric, ts=e12: t.v(ts, "random_forest", var, scope, metric)
    sw = t.sweep[t.sweep.score == p].set_index("percentile")
    zd = lambda h, model, var: t.zero_day[(t.zero_day.holdout == h) & (t.zero_day.model == model)
                                          & (t.zero_day.variant == var)].iloc[0]
    tm = t.timing.set_index(["experiment", "model", "task", "test_set"])
    n_attack = t.row(e12, "autoencoder", P, "attack", "recall")["support"]
    d, f = ATTACKS
    zd_d, zd_f = zd(d, "autoencoder", P), zd(f, "autoencoder", P)

    m = {
        # test set
        "NTest": integer(t.row(e12, "autoencoder", P, "all_flows", "accuracy")["support"]),
        "NTestAttack": integer(n_attack),
        "NTestBenign": integer(t.row(e12, "autoencoder", P, "benign", "fpr")["support"]),
        "NTestDos": integer(t.row(e12, "autoencoder", P, d, "recall")["support"]),
        "NTestFtp": integer(t.row(e12, "autoencoder", P, f, "recall")["support"]),
        "AttackShare": pct(n_attack / t.row(e12, "autoencoder", P, "all_flows", "accuracy")["support"]),
        # E1
        "RFFone": dec(rf("binary", "attack", "f1"), 4),
        "RFFoneCI": f"[{dec(t.row(e12, 'random_forest', 'binary', 'attack', 'f1')['ci95_low'], 4)}; "
                    f"{dec(t.row(e12, 'random_forest', 'binary', 'attack', 'f1')['ci95_high'], 4)}]",
        "RFRecall": pct(rf("binary", "attack", "recall"), 2),
        "RFPrecision": pct(rf("binary", "attack", "precision"), 2),
        "RFAccuracy": pct(rf("binary", "all_flows", "accuracy"), 2),
        "RFFPR": pct(rf("binary", "benign", "fpr"), 3),
        "RFRecallDos": pct(rf("binary", d, "recall"), 2),
        "RFRecallFtp": pct(rf("binary", f, "recall"), 2),
        "RFMultiFmacro": dec(rf("multiclass", "all_flows", "f1_macro"), 4),
        "RFMultiAcc": pct(rf("multiclass", "all_flows", "accuracy_multiclass"), 2),
        "RFAUC": dec(rf("binary", "all_flows", "roc_auc"), 4),
        # E2 primary score, p99 threshold
        "AEFone": dec(ae(P, "attack", "f1")),
        "AEFoneCI": f"[{dec(t.row(e12, 'autoencoder', P, 'attack', 'f1')['ci95_low'])}; "
                    f"{dec(t.row(e12, 'autoencoder', P, 'attack', 'f1')['ci95_high'])}]",
        "AERecall": pct(ae(P, "attack", "recall")),
        "AEPrecision": pct(ae(P, "attack", "precision")),
        "AEAccuracy": pct(ae(P, "all_flows", "accuracy"), 2),
        "AEFPR": pct(ae(P, "benign", "fpr"), 2),
        "AERecallDos": pct(ae(P, d, "recall")),
        "AERecallDosCI": ci(t.row(e12, "autoencoder", P, d, "recall")["ci95_low"],
                            t.row(e12, "autoencoder", P, d, "recall")["ci95_high"]),
        "AERecallFtp": pct(ae(P, f, "recall")),
        "AEAUC": dec(ae(P, "all_flows", "roc_auc")),
        "AEAUCDos": dec(ae(P, d, "roc_auc_vs_benign")),
        "AEAUCFtp": dec(ae(P, f, "roc_auc_vs_benign")),
        # E2 oracle and the alternative score
        "AEOracleFone": dec(ae(O, "attack", "f1")),
        "AEOracleRecall": pct(ae(O, "attack", "recall")),
        "AEOraclePrecision": pct(ae(O, "attack", "precision")),
        "AEOracleFPR": pct(ae(O, "benign", "fpr"), 2),
        "AEMseFone": dec(ae("mse_p99", "attack", "f1")),
        "AEMseAUC": dec(ae("mse_p99", "all_flows", "roc_auc")),
        "AEThrPrimary": dec(float(t.thr[(t.thr.score == p) & (t.thr.threshold_name == "p99")]["value"].iloc[0]), 1),
        "AEThrOracle": dec(float(t.thr[(t.thr.score == p) & (t.thr.threshold_name == "oracle")]["value"].iloc[0]), 1),
        # threshold sweep (primary score)
        "SwpNinetyRecallFtp": pct(sw.loc[90.0, "recall_ftp_patator"]),
        "SwpNinetyRecallDos": pct(sw.loc[90.0, "recall_dos_hulk"]),
        "SwpNinetyFPR": pct(sw.loc[90.0, "fpr"]),
        "SwpNinetyFiveRecallFtp": pct(sw.loc[95.0, "recall_ftp_patator"]),
        "SwpNinetySevenRecallFtp": pct(sw.loc[97.0, "recall_ftp_patator"]),
        "SwpHalfFone": dec(sw.loc[99.5, "f1"]),
        "SwpHalfRecallDos": pct(sw.loc[99.5, "recall_dos_hulk"]),
        "SwpTenthRecallDos": pct(sw.loc[99.9, "recall_dos_hulk"]),
        "SwpTenthFone": dec(sw.loc[99.9, "f1"]),
        # E3
        "EThreeNDos": integer(zd_d.n_unseen), "EThreeNFtp": integer(zd_f.n_unseen),
        "EThreeNTestDos": integer(zd_d.n_test), "EThreeNTestFtp": integer(zd_f.n_test),
        "EThreeAERecallDos": pct(zd_d.recall_unseen),
        "EThreeAERecallDosCI": ci(zd_d.recall_unseen_ci95_low, zd_d.recall_unseen_ci95_high),
        "EThreeAERecallFtp": pct(zd_f.recall_unseen),
        "EThreeAERecallFtpCI": ci(zd_f.recall_unseen_ci95_low, zd_f.recall_unseen_ci95_high),
        "EThreeAEOracleRecallDos": pct(zd(d, "autoencoder", O).recall_unseen),
        "EThreeAEMseRecallDos": pct(zd(d, "autoencoder", "mse_p99").recall_unseen),
        "EThreeAEMseRecallFtp": pct(zd(f, "autoencoder", "mse_p99").recall_unseen),
        "EThreeAEAUCDos": dec(zd_d.roc_auc_unseen_vs_benign),
        "EThreeAEAUCFtp": dec(zd_f.roc_auc_unseen_vs_benign),
        "EThreeAEFoneDos": dec(zd_d.f1_attack), "EThreeAEFoneFtp": dec(zd_f.f1_attack),
        "EThreeRFRecallDos": pct(zd(d, "random_forest", "binary").recall_unseen),
        "EThreeRFRecallFtp": pct(zd(f, "random_forest", "binary").recall_unseen),
        "EThreeRFAUCDos": dec(zd(d, "random_forest", "binary").roc_auc_unseen_vs_benign),
        "EThreeRFAUCFtp": dec(zd(f, "random_forest", "binary").roc_auc_unseen_vs_benign),
        "EThreeRFFoneDos": dec(zd(d, "random_forest", "binary").f1_attack),
        "EThreeRFFoneFtp": dec(zd(f, "random_forest", "binary").f1_attack),
        "EThreeRFFPRDos": pct(zd(d, "random_forest", "binary").fpr, 4),
        "RuleOfThreeDos": dec(300 / zd(d, "random_forest", "binary").n_unseen, 4) + "\\pct",
        "RuleOfThreeFtp": dec(300 / zd(f, "random_forest", "binary").n_unseen, 3) + "\\pct",
        # time
        "RFTrainS": dec(tm.loc[("E1", "random_forest", "binary", e12), "train_time_s"], 0),
        "RFPredictUs": dec(tm.loc[("E1", "random_forest", "binary", e12), "predict_us_per_flow"], 2),
        "AETrainS": dec(tm.loc[("E2", "autoencoder", "anomaly_score", e12), "train_time_s"], 0),
        "AETrainMin": dec(tm.loc[("E2", "autoencoder", "anomaly_score", e12), "train_time_s"] / 60, 1),
        "AEPredictS": dec(tm.loc[("E2", "autoencoder", "anomaly_score", e12), "predict_time_s"], 1),
        "AEPredictUs": dec(tm.loc[("E2", "autoencoder", "anomaly_score", e12), "predict_us_per_flow"], 2),
        # training
        "AEEpochs": str(len(t.history)),
        # math-mode values: {,} keeps TeX from adding a space after the decimal comma
        "AEValLoss": dec(t.history.val_loss_mse.iloc[-1] * 1e5, 1).replace(",", "{,}") + "\\cdot 10^{-5}",
        "AEValLossFirst": dec(t.history.val_loss_mse.iloc[0] * 1e4, 1).replace(",", "{,}") + "\\cdot 10^{-4}",
    }
    cm = t.confusion[(t.confusion.test_set == e12) & (t.confusion.model == "random_forest")
                     & (t.confusion.variant == "binary")]
    m["RFFalseAlarms"] = integer(cm[(cm.true_label == "Benign") & (cm.pred_label == "Attack")]["count"].sum())
    m["RFMissed"] = integer(cm[(cm.true_label != "Benign") & (cm.pred_label == "Benign")]["count"].sum())
    lines = [HEADER] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    return "\n".join(lines) + "\n"


def render_all(tables_dir=TABLES) -> dict[str, str]:
    t = Tables(tables_dir)
    out = {"liczby.tex": macros(t), "tab_e1.tex": tab_e1(t), "tab_e2.tex": tab_e2(t),
            "tab_sweep.tex": tab_sweep(t), "tab_e3.tex": tab_e3(t), "tab_summary.tex": tab_summary(t),
            "tab_timing.tex": tab_timing(t), "tab_features.tex": tab_features(t)}
    # \pct is a control word and would swallow the following space ("82,1\pct [..." -> "82,1 %[...")
    return {name: text.replace("\\pct", "\\pct{}") for name, text in out.items()}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in render_all().items():
        (OUT_DIR / name).write_text(text, encoding="utf-8")
        print("  ", (OUT_DIR / name).relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
