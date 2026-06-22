"""
app.py
-------
Module 6: Flask Web Dashboard (TEST-SET evaluation view)

IMPORTANT: This dashboard displays TEST-SET EVALUATION RESULTS. Every number,
chart and alert shown is computed on the held-out 20% test set that the models
never saw during training. It is not a view of the full generated dataset.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import os
import sqlite3

import pandas as pd
from flask import Flask, render_template, send_from_directory

DETECTION_FILE = os.path.join("data", "detection_results_test.csv")
IF_METRICS     = os.path.join("reports", "isolation_forest_test_metrics.csv")
RF_METRICS     = os.path.join("reports", "random_forest_test_metrics.csv")
SQLITE_DB      = "cloud_security.db"
FIGURES_DIR    = "figures"

app = Flask(__name__)


@app.route("/figures/<path:filename>")
def figures(filename):
    """Serve thesis figures so the dashboard and the thesis use the same files."""
    return send_from_directory(FIGURES_DIR, filename)


def load_detection_summary():
    if not os.path.exists(DETECTION_FILE):
        return {"total_events": 0, "normal_events": 0, "suspicious_events": 0}
    df = pd.read_csv(DETECTION_FILE)
    return {
        "total_events": len(df),
        "normal_events": int((df["prediction"] == 0).sum()),
        "suspicious_events": int((df["prediction"] == 1).sum()),
    }


def load_alerts():
    if not os.path.exists(SQLITE_DB):
        return pd.DataFrame()
    conn = sqlite3.connect(SQLITE_DB)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alerts';")
        if cur.fetchone() is None:
            return pd.DataFrame()
        return pd.read_sql_query("SELECT * FROM alerts;", conn)
    finally:
        conn.close()


def load_metrics():
    rows = []
    for path in (IF_METRICS, RF_METRICS):
        if os.path.exists(path):
            d = pd.read_csv(path).iloc[0]
            rows.append({
                "model": d["model"],
                "accuracy": f"{float(d['accuracy']):.4f}",
                "precision": f"{float(d['precision']):.4f}",
                "recall": f"{float(d['recall']):.4f}",
                "f1_score": f"{float(d['f1_score']):.4f}",
            })
    return rows


@app.route("/")
def dashboard():
    summary = load_detection_summary()
    alerts = load_alerts()

    total_alerts = len(alerts)
    crit = int((alerts["threat_level"] == "Critical").sum()) if total_alerts else 0
    high = int((alerts["threat_level"] == "High").sum()) if total_alerts else 0
    med  = int((alerts["threat_level"] == "Medium").sum()) if total_alerts else 0
    low  = int((alerts["threat_level"] == "Low").sum()) if total_alerts else 0

    latest = (alerts.sort_values("timestamp", ascending=False).head(20).to_dict("records")
              if not alerts.empty else [])

    if not alerts.empty:
        top = (alerts.groupby("user_id")
               .agg(alert_count=("alert_id", "count"),
                    critical_count=("threat_level", lambda x: int((x == "Critical").sum())),
                    max_risk_score=("risk_score", "max"))
               .sort_values("alert_count", ascending=False).head(10).reset_index()
               .to_dict("records"))
    else:
        top = []

    return render_template(
        "dashboard.html",
        total_events=summary["total_events"],
        normal_events=summary["normal_events"],
        suspicious_events=summary["suspicious_events"],
        total_alerts=total_alerts, critical_alerts=crit, high_alerts=high,
        medium_alerts=med, low_alerts=low,
        latest_alerts=latest, top_users=top, metrics_rows=load_metrics(),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
