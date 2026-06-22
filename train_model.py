"""
train_model.py
---------------
Module 2: Train/Test Split, Preprocessing and Model Training

This module is the methodological core of the project. It performs a single
stratified train/test split ON THE RAW DATA, then fits all preprocessing
(encoders, scaler) and all models USING THE TRAINING SET ONLY. The held-out
test set is saved untouched so that every downstream script (detection,
response, evaluation) reports results on data the models never saw.

WHY A TRAIN/TEST SPLIT IS USED
------------------------------
If a model is evaluated on the same records it was fitted on, the reported
accuracy is optimistic and not defensible: it measures memorisation, not
generalisation. Splitting the data into an 80% training set and a 20%
held-out test set, and reporting metrics only on the test set, gives an
honest estimate of how the system would behave on unseen cloud activity.

WHY ENCODERS / SCALERS ARE FITTED ONLY ON TRAINING DATA
-------------------------------------------------------
Fitting a LabelEncoder or a StandardScaler on the full dataset leaks
information from the test set into preprocessing (e.g. the scaler's mean and
standard deviation, or the set of known categories, would be computed using
test rows). To avoid this data leakage we fit on the training set only and
then APPLY the fitted transforms to the test set.

Run:
    python train_model.py
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_FILE   = os.path.join("data", "cloud_activity_logs.csv")
MODELS_DIR  = "models"
DATA_DIR    = "data"
REPORTS_DIR = "reports"
FIGURES_DIR = "figures"

CATEGORICAL_FEATURES = ["country", "resource_accessed", "action_type", "admin_action"]
NUMERICAL_FEATURES   = ["failed_logins", "session_duration", "data_download_mb", "risk_score"]
FEATURE_COLUMNS      = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN        = "label"

RANDOM_STATE = 42
TEST_SIZE    = 0.20

# Isolation Forest contamination.
# The Isolation Forest is fitted on NORMAL training records only, so this value
# represents the assumed proportion of naturally-occurring outliers WITHIN
# legitimate cloud activity (e.g. a one-off large download by a real user). It
# calibrates the anomaly-score threshold on normal traffic. It is NOT the
# dataset's suspicious ratio. Documented value: 0.10.
IF_CONTAMINATION = 0.10
N_ESTIMATORS     = 200
DT_MAX_DEPTH     = 4          # shallow on purpose: the tree is for explanation only


# ---------------------------------------------------------------------------
# Helper: safe categorical encoding that tolerates unseen test categories
# ---------------------------------------------------------------------------

def fit_label_encoders(df_train: pd.DataFrame) -> dict:
    """Fit one LabelEncoder per categorical column, on the TRAINING set only."""
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        enc = LabelEncoder()
        enc.fit(df_train[col].astype(str))
        encoders[col] = enc
    return encoders


def apply_label_encoders(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply fitted encoders. Any category not seen during training is mapped
    to the sentinel value -1 so the test set never crashes preprocessing.
    """
    out = df.copy()
    for col in CATEGORICAL_FEATURES:
        enc = encoders[col]
        known = set(enc.classes_)
        out[col] = out[col].astype(str).apply(
            lambda v: enc.transform([v])[0] if v in known else -1
        )
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 64)
    print(" Train/Test Split, Preprocessing and Model Training")
    print("=" * 64)

    for d in (MODELS_DIR, DATA_DIR, REPORTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)

    # ---- 1. Load the FULL generated dataset ----------------------------
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"{DATA_FILE} not found. Run generate_logs.py first.")
    df = pd.read_csv(DATA_FILE)
    print(f"\n[1/7] Loaded full dataset: {len(df):,} records")

    # ---- 2. Stratified split BEFORE any preprocessing ------------------
    # We split the raw rows first. Preprocessing is fitted afterwards, on the
    # training rows only, to prevent any information leaking from test to train.
    y = df[TARGET_COLUMN]
    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,                # keep the 80/20 normal-suspicious ratio in both splits
    )
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    # Persist the raw splits so downstream scripts use the EXACT same test set
    train_path = os.path.join(DATA_DIR, "train_set.csv")
    test_path  = os.path.join(DATA_DIR, "test_set.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"[2/7] Stratified split (random_state={RANDOM_STATE}, stratify=y):")
    print(f"      Training set : {len(train_df):,} rows  "
          f"({(train_df[TARGET_COLUMN] == 1).mean():.1%} suspicious)")
    print(f"      Test set     : {len(test_df):,} rows  "
          f"({(test_df[TARGET_COLUMN] == 1).mean():.1%} suspicious)")

    # ---- 3. Fit preprocessing on TRAINING data only --------------------
    encoders = fit_label_encoders(train_df)

    train_enc = apply_label_encoders(train_df, encoders)
    test_enc  = apply_label_encoders(test_df, encoders)

    scaler = StandardScaler()
    scaler.fit(train_enc[NUMERICAL_FEATURES])              # fit on TRAIN only

    train_enc[NUMERICAL_FEATURES] = scaler.transform(train_enc[NUMERICAL_FEATURES])
    test_enc[NUMERICAL_FEATURES]  = scaler.transform(test_enc[NUMERICAL_FEATURES])

    X_train = train_enc[FEATURE_COLUMNS]
    X_test  = test_enc[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].values
    y_test  = test_df[TARGET_COLUMN].values
    print("[3/7] Encoders and scaler fitted on TRAINING data only (no leakage).")

    # ---- 4. Isolation Forest (MAIN model) ------------------------------
    # WHY ISOLATION FOREST IS THE MAIN MODEL:
    # In a real cloud environment, reliable attack labels are rarely available.
    # Isolation Forest is unsupervised: it learns the shape of normal behaviour
    # and flags records that are easy to "isolate" (i.e. anomalous). We fit it
    # on NORMAL training records only so it models legitimate behaviour, which
    # is the textbook setup for anomaly detection.
    X_train_normal = X_train[y_train == 0]
    iso = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=IF_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    iso.fit(X_train_normal)
    print(f"[4/7] Isolation Forest trained on {len(X_train_normal):,} NORMAL "
          f"training records (contamination={IF_CONTAMINATION}).")

    # ---- 5. Random Forest (BASELINE only) ------------------------------
    # WHY RANDOM FOREST IS ONLY A BASELINE:
    # Random Forest is supervised and needs labelled data, which would not
    # normally exist in production. It is included purely to quantify how much
    # detection performance an unsupervised method gives up versus a fully
    # supervised one on the same data.
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_features="sqrt",
        class_weight="balanced",          # dataset is imbalanced (80/20)
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    print("[5/7] Random Forest baseline trained on the full training set.")

    # ---- 6. Representative Decision Tree (EXPLANATION only) ------------
    # WHY A REPRESENTATIVE DECISION TREE IS INCLUDED:
    # Isolation Forest and Random Forest are ensembles of hundreds of trees and
    # cannot be drawn legibly. A single shallow DecisionTree (max_depth=4),
    # trained on the same features, produces a human-readable figure that lets
    # the thesis show WHICH features drive a "suspicious" decision. It is an
    # explanatory aid, not the deployed detector.
    dt = DecisionTreeClassifier(
        max_depth=DT_MAX_DEPTH,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    dt.fit(X_train, y_train)

    fig, ax = plt.subplots(figsize=(16, 9))
    plot_tree(
        dt,
        feature_names=FEATURE_COLUMNS,
        class_names=["Normal", "Suspicious"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Representative Decision Tree (max_depth={DT_MAX_DEPTH}) - explanatory only",
        fontsize=14, fontweight="bold",
    )
    tree_path = os.path.join(FIGURES_DIR, "representative_decision_tree.png")
    fig.savefig(tree_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[6/7] Representative decision tree saved to {tree_path}")

    # ---- 7. Persist models + metadata reports --------------------------
    joblib.dump(iso,            os.path.join(MODELS_DIR, "isolation_forest.joblib"))
    joblib.dump(rf,             os.path.join(MODELS_DIR, "random_forest.joblib"))
    joblib.dump(dt,             os.path.join(MODELS_DIR, "decision_tree.joblib"))
    joblib.dump(scaler,         os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(encoders,       os.path.join(MODELS_DIR, "encoders.joblib"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(MODELS_DIR, "feature_columns.joblib"))

    # feature_table.csv -- the features used and their type
    feature_table = pd.DataFrame(
        [{"feature": f, "type": "categorical"} for f in CATEGORICAL_FEATURES] +
        [{"feature": f, "type": "numerical"}   for f in NUMERICAL_FEATURES]
    )
    feature_table.to_csv(os.path.join(REPORTS_DIR, "feature_table.csv"), index=False)

    # model_parameters.csv -- exact hyper-parameters for the thesis appendix
    params = [
        {"model": "IsolationForest", "parameter": "n_estimators",  "value": N_ESTIMATORS},
        {"model": "IsolationForest", "parameter": "contamination", "value": IF_CONTAMINATION},
        {"model": "IsolationForest", "parameter": "trained_on",    "value": "normal training records only"},
        {"model": "IsolationForest", "parameter": "random_state",  "value": RANDOM_STATE},
        {"model": "RandomForest",    "parameter": "n_estimators",  "value": N_ESTIMATORS},
        {"model": "RandomForest",    "parameter": "max_features",  "value": "sqrt"},
        {"model": "RandomForest",    "parameter": "class_weight",  "value": "balanced"},
        {"model": "RandomForest",    "parameter": "random_state",  "value": RANDOM_STATE},
        {"model": "DecisionTree",    "parameter": "max_depth",     "value": DT_MAX_DEPTH},
        {"model": "DecisionTree",    "parameter": "class_weight",  "value": "balanced"},
        {"model": "DecisionTree",    "parameter": "random_state",  "value": RANDOM_STATE},
        {"model": "DecisionTree",    "parameter": "role",          "value": "explanation only"},
    ]
    pd.DataFrame(params).to_csv(os.path.join(REPORTS_DIR, "model_parameters.csv"), index=False)

    # training_testing_summary.md
    summary = f"""# Training / Testing Summary

| Item | Value |
|------|-------|
| Total records | {len(df):,} |
| Training set (80%) | {len(train_df):,} |
| Test set (20%, held-out) | {len(test_df):,} |
| Split method | stratified train_test_split |
| random_state | {RANDOM_STATE} |
| stratify | label column (keeps 80/20 ratio) |
| Suspicious ratio (train) | {(train_df[TARGET_COLUMN] == 1).mean():.1%} |
| Suspicious ratio (test) | {(test_df[TARGET_COLUMN] == 1).mean():.1%} |
| Encoders fitted on | training set only |
| Scaler fitted on | training set only |
| Isolation Forest fitted on | normal training records only ({len(X_train_normal):,} rows) |
| Random Forest fitted on | full training set |
| Decision Tree fitted on | full training set (explanation only) |

All evaluation metrics reported by the project are computed on the held-out
test set, which none of the models saw during training.
"""
    with open(os.path.join(REPORTS_DIR, "training_testing_summary.md"), "w") as f:
        f.write(summary)

    print(f"[7/7] Saved models, feature_table.csv, model_parameters.csv, "
          f"training_testing_summary.md")
    print("\nTraining complete. The test set is held out for all evaluation.")


if __name__ == "__main__":
    main()
