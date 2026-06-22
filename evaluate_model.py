"""
evaluate_model.py
------------------
Module 5: Evaluation on the HELD-OUT TEST SET ONLY

Every metric in this script is computed on the 20% test set that the models
never saw during training. It evaluates the Isolation Forest (main model)
using the saved test detection results, evaluates the Random Forest baseline
by applying it to the same test set, and produces the comparison figures.

Run:
    python evaluate_model.py
"""

import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TEST_FILE      = os.path.join("data", "test_set.csv")
DETECTION_FILE = os.path.join("data", "detection_results_test.csv")
MODELS_DIR     = "models"
REPORTS_DIR    = "reports"
FIGURES_DIR    = "figures"
CHARTS_DIR     = os.path.join("static", "charts")    # subset copied for the dashboard

CATEGORICAL_FEATURES = ["country", "resource_accessed", "action_type", "admin_action"]
NUMERICAL_FEATURES   = ["failed_logins", "session_duration", "data_download_mb", "risk_score"]

THREAT_COLOURS = {"Low": "#3b82f6", "Medium": "#f59e0b", "High": "#ef4444", "Critical": "#7c2d12"}
ATTACK_COLOURS = {"normal": "#10b981", "brute_force": "#ef4444", "data_exfiltration": "#8b5cf6",
                  "privilege_escalation": "#f59e0b", "geographic_anomaly": "#0ea5e9"}


def metrics_row(y_true, y_pred, name):
    return {
        "model": name,
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def preprocess_for_rf(df, encoders, scaler, feature_columns):
    work = df.copy()
    for col in CATEGORICAL_FEATURES:
        enc = encoders[col]
        known = set(enc.classes_)
        work[col] = work[col].astype(str).apply(
            lambda v: enc.transform([v])[0] if v in known else -1
        )
    work[NUMERICAL_FEATURES] = scaler.transform(work[NUMERICAL_FEATURES])
    return work[feature_columns]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_confusion(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, linewidths=1,
                linecolor="white", annot_kws={"size": 16, "weight": "bold"},
                xticklabels=["Normal (0)", "Suspicious (1)"],
                yticklabels=["Normal (0)", "Suspicious (1)"], ax=ax)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix - Isolation Forest (Test Set)",
                 fontsize=13, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_comparison(metrics_df, out_path):
    names = ["accuracy", "precision", "recall", "f1_score"]
    pretty = ["Accuracy", "Precision", "Recall", "F1 Score"]
    x = np.arange(len(names)); w = 0.35
    iso = metrics_df[metrics_df["model"] == "Isolation Forest"].iloc[0]
    rf  = metrics_df[metrics_df["model"] == "Random Forest"].iloc[0]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, [iso[m] for m in names], w, label="Isolation Forest (main)", color="#2563eb")
    b2 = ax.bar(x + w/2, [rf[m] for m in names],  w, label="Random Forest (baseline)", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color="#111827")
    ax.set_xticks(x); ax.set_xticklabels(pretty, fontsize=11)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Model Performance Comparison (Test Set)", fontsize=13, fontweight="bold", pad=14)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_rf_importance(rf, feature_columns, out_path):
    imp = pd.Series(rf.feature_importances_, index=feature_columns).sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(imp.index, imp.values, color="#2563eb", edgecolor="white")
    for i, v in enumerate(imp.values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=9.5, fontweight="bold")
    ax.set_title("Random Forest Feature Importance (Baseline)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Importance", fontsize=11)
    ax.set_xlim(0, imp.max() * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_threat_levels(det_df, out_path):
    order = ["Low", "Medium", "High", "Critical"]
    counts = det_df["threat_level"].value_counts().reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=[THREAT_COLOURS[l] for l in counts.index], edgecolor="white", linewidth=1.2)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{v:,}",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_title("Threat Level Distribution (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Threat Level", fontsize=11); ax.set_ylabel("Number of Events", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_attack_types(det_df, out_path):
    order = ["normal", "brute_force", "data_exfiltration", "privilege_escalation", "geographic_anomaly"]
    counts = det_df["attack_type"].value_counts().reindex(order).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y = np.arange(len(order))[::-1]
    bars = ax.barh(y, counts.values, color=[ATTACK_COLOURS[a] for a in counts.index],
                   edgecolor="white", linewidth=1.2)
    ax.set_yticks(y); ax.set_yticklabels([a.replace("_", " ").title() for a in counts.index], fontsize=11)
    xm = counts.max() if counts.max() > 0 else 1
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_width()+xm*0.01, bar.get_y()+bar.get_height()/2, f"{v:,}",
                va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, xm*1.12)
    ax.set_title("Attack Type Distribution (Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Events", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("=" * 64)
    print(" Evaluation on the HELD-OUT TEST SET ONLY")
    print("=" * 64)
    for d in (REPORTS_DIR, FIGURES_DIR, CHARTS_DIR):
        os.makedirs(d, exist_ok=True)

    det = pd.read_csv(DETECTION_FILE)
    test = pd.read_csv(TEST_FILE)
    y_true = det["label"].values
    iso_pred = det["prediction"].values

    # Random Forest predictions on the SAME held-out test set
    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.joblib"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.joblib"))
    feat_cols = joblib.load(os.path.join(MODELS_DIR, "feature_columns.joblib"))
    X_test = preprocess_for_rf(test, encoders, scaler, feat_cols)
    rf_pred = rf.predict(X_test)

    iso_m = metrics_row(y_true, iso_pred, "Isolation Forest")
    rf_m  = metrics_row(y_true, rf_pred, "Random Forest")

    cm_iso = confusion_matrix(y_true, iso_pred, labels=[0, 1])
    cm_rf  = confusion_matrix(y_true, rf_pred, labels=[0, 1])

    # ---- Save metric CSVs (separately, as requested) -------------------
    iso_df = pd.DataFrame([{**iso_m, "TN": cm_iso[0,0], "FP": cm_iso[0,1],
                            "FN": cm_iso[1,0], "TP": cm_iso[1,1], "evaluated_on": "test set (20%)"}])
    rf_df  = pd.DataFrame([{**rf_m,  "TN": cm_rf[0,0],  "FP": cm_rf[0,1],
                            "FN": cm_rf[1,0],  "TP": cm_rf[1,1],  "evaluated_on": "test set (20%)"}])
    iso_df.to_csv(os.path.join(REPORTS_DIR, "isolation_forest_test_metrics.csv"), index=False)
    rf_df.to_csv(os.path.join(REPORTS_DIR, "random_forest_test_metrics.csv"), index=False)

    metrics_df = pd.DataFrame([iso_m, rf_m])

    # ---- Figures (thesis) ----------------------------------------------
    plot_confusion(y_true, iso_pred, os.path.join(FIGURES_DIR, "confusion_matrix_isolation_forest_test.png"))
    plot_comparison(metrics_df,       os.path.join(FIGURES_DIR, "model_performance_comparison_test.png"))
    plot_rf_importance(rf, feat_cols, os.path.join(FIGURES_DIR, "random_forest_feature_importance.png"))
    plot_threat_levels(det,           os.path.join(FIGURES_DIR, "threat_level_distribution.png"))
    plot_attack_types(det,            os.path.join(FIGURES_DIR, "attack_type_distribution.png"))

    # ---- Copy the dashboard subset into static/charts ------------------
    import shutil
    for fn in ["confusion_matrix_isolation_forest_test.png", "model_performance_comparison_test.png",
               "threat_level_distribution.png", "attack_type_distribution.png",
               "random_forest_feature_importance.png", "anomaly_score_distribution.png",
               "representative_decision_tree.png"]:
        src = os.path.join(FIGURES_DIR, fn)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(CHARTS_DIR, fn))

    # ---- Console report -------------------------------------------------
    print("\nIsolation Forest (MAIN) - test-set classification report")
    print("-" * 60)
    print(classification_report(y_true, iso_pred, target_names=["Normal", "Suspicious"]))
    print("Random Forest (BASELINE) - test-set classification report")
    print("-" * 60)
    print(classification_report(y_true, rf_pred, target_names=["Normal", "Suspicious"]))
    print("Test-set metric summary")
    print("-" * 60)
    print(metrics_df.to_string(index=False))
    print(f"\nIsolation Forest confusion matrix (test): "
          f"TN={cm_iso[0,0]} FP={cm_iso[0,1]} FN={cm_iso[1,0]} TP={cm_iso[1,1]}")
    print("\nEvaluation complete. All metrics above are TEST-SET ONLY.")


if __name__ == "__main__":
    main()
