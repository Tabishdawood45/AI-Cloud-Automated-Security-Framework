# Thesis Results Summary (Test-Set Methodology)

> Companion document for Chapter 7 (Implementation) and Chapter 8 (Results
> & Discussion). All metrics are computed on the **held-out 20% test set**
> using `random_state = 42`, and are fully reproducible.

---

## 1. Methodology (Chapter 7)

The dataset is split **before any preprocessing** with a stratified
train/test split: 80% training (8,000 rows) and 20% held-out test (2,000
rows), `random_state=42`, `stratify=label`. Both splits keep the 20%
suspicious ratio.

To prevent data leakage, the label encoders and the `StandardScaler` are
**fitted on the training set only** and then applied to the test set;
unknown test categories are mapped to a safe sentinel value. Reporting
metrics on data the models never saw makes the evaluation defensible.

| Model | Role | Parameters |
|-------|------|------------|
| Isolation Forest | **Main** (unsupervised) | `n_estimators=200`, `contamination=0.10`, `random_state=42`, fitted on normal training records only (6,400 rows) |
| Random Forest | **Baseline** (supervised) | `n_estimators=200`, `max_features="sqrt"`, `class_weight="balanced"`, `random_state=42` |
| Decision Tree | **Explanation only** | `max_depth=4`, `class_weight="balanced"`, `random_state=42` |

The Isolation Forest is the deployed detector because production cloud
environments rarely have reliable attack labels. The Random Forest exists
only to quantify the gap to a fully supervised method. The decision tree is
a single readable figure used to explain which features drive a decision.

---

## 2. Test-set results (Chapter 8)

All values below are on the 2,000-row held-out test set (1,600 normal,
400 suspicious).

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Isolation Forest (main)** | 0.913 | 0.697 | 1.000 | 0.821 |
| Random Forest (baseline) | 1.000 | 1.000 | 1.000 | 1.000 |

### Isolation Forest confusion matrix (test set)

|                          | Predicted Normal | Predicted Suspicious |
|--------------------------|------------------|----------------------|
| **Actual Normal** (0)    | TN = 1,426       | FP = 174             |
| **Actual Suspicious** (1)| FN = 0           | TP = 400             |

---

## 3. Interpreting the Isolation Forest result

The main model achieves **perfect recall (1.000) and zero false negatives**:
it flagged every one of the 400 real attacks in the test set. The cost is
**174 false positives** (precision 0.697) — legitimate events that sat in a
sparse region of feature space and were flagged for review.

This is the central discussion point of Chapter 8: an unsupervised detector
trained only on normal behaviour can be tuned (via `contamination`) to miss
no attacks, at the price of extra low-confidence alerts. In a real SOC these
false positives are routed to an analyst with a low-severity "Monitor
activity" action rather than an automatic block, so the trade-off is
acceptable.

---

## 4. Why the Random Forest reaches 100%

The supervised baseline reaches perfect scores on the test set. This is not
a bug; it follows from the data. The **representative decision tree figure**
makes it visible: the tree splits once on `risk_score` and separates the two
classes perfectly (gini = 0 on both leaves). In the synthetic data,
`risk_score` is strongly correlated with the label (normal 0-45, suspicious
50-100), so any supervised model with access to it can separate the classes
trivially.

The honest reading is that **1.000 is the ceiling achievable on this
particular synthetic dataset given label access**, not a claim about real
cloud logs. The gap between the Random Forest (F1 = 1.000) and the
Isolation Forest (F1 = 0.821) quantifies what is lost by moving from a fully
labelled supervised setup to the label-free unsupervised approach that would
actually be deployed.

---

## 5. Limitations to state in the thesis

- The dataset is synthetic and more separable than real cloud logs;
  `risk_score` behaves almost like a label proxy, inflating the supervised
  baseline.
- The 20% attack ratio is unrealistically high; real environments are
  heavily imbalanced (often <1%).
- Metrics demonstrate that the pipeline works end-to-end; they are not a
  prediction of real-world performance. This is a research prototype, not a
  production system.

---

## 6. Figures to include

| Figure | File (in `figures/`) |
|--------|----------------------|
| Confusion matrix (IF, test) | `confusion_matrix_isolation_forest_test.png` |
| Model performance comparison (test) | `model_performance_comparison_test.png` |
| Anomaly score distribution (test) | `anomaly_score_distribution.png` |
| Random Forest feature importance | `random_forest_feature_importance.png` |
| Representative decision tree | `representative_decision_tree.png` |
| Threat level distribution (test) | `threat_level_distribution.png` |
| Attack type distribution (test) | `attack_type_distribution.png` |

Supporting tables: `reports/training_testing_summary.md`,
`reports/feature_table.csv`, `reports/model_parameters.csv`,
`reports/isolation_forest_test_metrics.csv`,
`reports/random_forest_test_metrics.csv`.

---

## 7. Screenshots to include

1. Terminal — `train_model.py` (shows the 80/20 split and "fitted on training data only").
2. `reports/training_testing_summary.md` rendered.
3. Terminal — `detect_threats.py` (test-set detection summary).
4. Terminal — `evaluate_model.py` (both test-set classification reports + metric table).
5. The seven figures listed above.
6. Flask dashboard full page — note the banner stating "held-out test-set results".
7. Dashboard zoom — Latest Alerts table and the Model Evaluation Metrics (Test Set Only) table.
