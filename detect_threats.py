"""
detect_threats.py
------------------
Module 3: Threat Detection on the HELD-OUT TEST SET

Applies the trained Isolation Forest (the main model) to the held-out test
set only. Because the model never saw these rows during training, the
predictions here are an honest reflection of detection performance.

The script converts Isolation Forest output to 0 = normal / 1 = suspicious,
records an anomaly score for each test record, derives a threat level and a
recommended action, and saves data/detection_results_test.csv.

Run:
    python detect_threats.py
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TEST_FILE   = os.path.join("data", "test_set.csv")
OUTPUT_FILE = os.path.join("data", "detection_results_test.csv")
MODELS_DIR  = "models"
FIGURES_DIR = "figures"

CATEGORICAL_FEATURES = ["country", "resource_accessed", "action_type", "admin_action"]
NUMERICAL_FEATURES   = ["failed_logins", "session_duration", "data_download_mb", "risk_score"]


def load_artefacts():
    paths = {
        "model":    os.path.join(MODELS_DIR, "isolation_forest.joblib"),
        "scaler":   os.path.join(MODELS_DIR, "scaler.joblib"),
        "encoders": os.path.join(MODELS_DIR, "encoders.joblib"),
        "columns":  os.path.join(MODELS_DIR, "feature_columns.joblib"),
    }
    for label, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing artefact: {p}. Run train_model.py first.")
    return (joblib.load(paths["model"]), joblib.load(paths["scaler"]),
            joblib.load(paths["encoders"]), joblib.load(paths["columns"]))


def preprocess(df, encoders, scaler, feature_columns):
    """Apply the TRAIN-fitted encoders and scaler to the test set.
    Unknown categories are mapped to -1 so unseen values never crash."""
    work = df.copy()
    for col in CATEGORICAL_FEATURES:
        enc = encoders[col]
        known = set(enc.classes_)
        work[col] = work[col].astype(str).apply(
            lambda v: enc.transform([v])[0] if v in known else -1
        )
    work[NUMERICAL_FEATURES] = scaler.transform(work[NUMERICAL_FEATURES])
    return work[feature_columns]


def classify_threat_level(row):
    is_anomaly = row["prediction"] == 1
    failed, download, risk = row["failed_logins"], row["data_download_mb"], row["risk_score"]
    if failed >= 10 or download >= 2000 or risk >= 90:
        return "Critical"
    if is_anomaly and (failed >= 5 or download >= 1000 or risk >= 75):
        return "High"
    if is_anomaly and (failed >= 3 or download >= 500 or risk >= 60):
        return "Medium"
    return "Low"


def recommend_action(row):
    level = row["threat_level"]
    if row["prediction"] == 0:
        return "No Action Required"
    if level == "Critical":
        if row["failed_logins"] >= 10:
            return "Block IP address"
        if row["data_download_mb"] >= 2000:
            return "Terminate session"
        return "Temporarily lock account"
    if level == "High":
        return "Temporarily lock account"
    if level == "Medium":
        return "Require MFA verification"
    return "Monitor activity"


def plot_anomaly_score_distribution(df, out_path):
    """Histogram of anomaly scores on the test set, split by true label.
    Higher score = more anomalous."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    normal = df[df["label"] == 0]["anomaly_score"]
    suspicious = df[df["label"] == 1]["anomaly_score"]
    bins = np.linspace(df["anomaly_score"].min(), df["anomaly_score"].max(), 40)
    ax.hist(normal, bins=bins, alpha=0.7, label="Normal (true)", color="#10b981")
    ax.hist(suspicious, bins=bins, alpha=0.7, label="Suspicious (true)", color="#ef4444")
    ax.set_title("Anomaly Score Distribution on Test Set", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Anomaly score (higher = more anomalous)", fontsize=11)
    ax.set_ylabel("Number of test records", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    print("=" * 64)
    print(" Threat Detection on the HELD-OUT TEST SET")
    print("=" * 64)

    os.makedirs(FIGURES_DIR, exist_ok=True)

    model, scaler, encoders, feature_columns = load_artefacts()
    if not os.path.exists(TEST_FILE):
        raise FileNotFoundError(f"{TEST_FILE} not found. Run train_model.py first.")
    df = pd.read_csv(TEST_FILE)
    print(f"\n[1/3] Loaded held-out test set: {len(df):,} records")

    X = preprocess(df, encoders, scaler, feature_columns)
    raw = model.predict(X)                      # -1 = anomaly, 1 = normal
    df["prediction"] = np.where(raw == -1, 1, 0)  # convert: 1 = suspicious, 0 = normal
    df["anomaly_score"] = np.round(-model.score_samples(X), 4)  # higher = more anomalous
    df["threat_level"] = df.apply(classify_threat_level, axis=1)
    df["recommended_action"] = df.apply(recommend_action, axis=1)
    print("[2/3] Isolation Forest applied to test set (predictions + anomaly scores).")

    df.to_csv(OUTPUT_FILE, index=False)
    plot_anomaly_score_distribution(
        df, os.path.join(FIGURES_DIR, "anomaly_score_distribution.png")
    )

    total = len(df)
    flagged = int((df["prediction"] == 1).sum())
    print(f"[3/3] Saved {OUTPUT_FILE} and anomaly_score_distribution.png")
    print("\nTest-set detection summary")
    print("-" * 40)
    print(f"Test records       : {total:,}")
    print(f"Flagged suspicious : {flagged:,} ({flagged / total:.1%})")
    for level in ["Low", "Medium", "High", "Critical"]:
        print(f"  {level:<8} : {int((df['threat_level'] == level).sum()):,}")
    print("\nThreat detection complete (test set only).")


if __name__ == "__main__":
    main()
