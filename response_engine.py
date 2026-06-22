"""
response_engine.py
-------------------
Module 4: Automated Response Engine (TEST-SET predictions)

Reads the test-set detection results and generates one alert per suspicious
test record. Alerts are written to data/alerts.csv and to the SQLite database
cloud_security.db so the dashboard can display them.

NOTE: All alerts here are derived from the held-out test set, so the dashboard
and the response summary reflect evaluation results, not the full dataset.

Run:
    python response_engine.py
"""

import os
import sqlite3
from datetime import datetime

import pandas as pd

DETECTION_FILE = os.path.join("data", "detection_results_test.csv")
ALERTS_CSV     = os.path.join("data", "alerts.csv")
SQLITE_DB      = "cloud_security.db"

ALERT_COLUMNS = [
    "alert_id", "event_id", "timestamp", "user_id", "ip_address", "country",
    "resource_accessed", "action_type", "attack_type", "failed_logins",
    "data_download_mb", "risk_score", "anomaly_score", "threat_level",
    "recommended_action", "status", "created_at",
]


def build_alerts(df):
    suspicious = df[df["prediction"] == 1].copy().reset_index(drop=True)
    suspicious["alert_id"] = [f"A{i:06d}" for i in range(1, len(suspicious) + 1)]
    suspicious["status"] = "OPEN"
    suspicious["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return suspicious[ALERT_COLUMNS]


def save_sqlite(alerts, db_path):
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("DROP TABLE IF EXISTS alerts;")
        cur.execute("""
            CREATE TABLE alerts (
                alert_id TEXT PRIMARY KEY, event_id TEXT, timestamp TEXT,
                user_id TEXT, ip_address TEXT, country TEXT, resource_accessed TEXT,
                action_type TEXT, attack_type TEXT, failed_logins INTEGER,
                data_download_mb REAL, risk_score INTEGER, anomaly_score REAL,
                threat_level TEXT, recommended_action TEXT, status TEXT, created_at TEXT
            );""")
        alerts.to_sql("alerts", conn, if_exists="append", index=False)
        conn.commit()
    finally:
        conn.close()


def main():
    print("=" * 64)
    print(" Automated Response Engine (TEST-SET predictions)")
    print("=" * 64)
    if not os.path.exists(DETECTION_FILE):
        raise FileNotFoundError(f"{DETECTION_FILE} not found. Run detect_threats.py first.")

    df = pd.read_csv(DETECTION_FILE)
    total = len(df)
    suspicious = int((df["prediction"] == 1).sum())
    print(f"\n[1/2] Test records: {total:,}   |   Flagged suspicious: {suspicious:,}")

    alerts = build_alerts(df)
    os.makedirs(os.path.dirname(ALERTS_CSV), exist_ok=True)
    alerts.to_csv(ALERTS_CSV, index=False)
    save_sqlite(alerts, SQLITE_DB)

    crit = int((alerts["threat_level"] == "Critical").sum())
    high = int((alerts["threat_level"] == "High").sum())
    med  = int((alerts["threat_level"] == "Medium").sum())
    low  = int((alerts["threat_level"] == "Low").sum())

    print(f"[2/2] Alerts saved to {ALERTS_CSV} and {SQLITE_DB}")
    print("\nResponse summary (test set)")
    print("-" * 40)
    print(f"Alerts generated : {len(alerts):,}")
    print(f"  Critical : {crit:,}   High : {high:,}   Medium : {med:,}   Low : {low:,}")
    print("\nRecommended action breakdown:")
    for a, c in alerts["recommended_action"].value_counts().items():
        print(f"  {a:<28} : {c:,}")
    print("\nAlerts by attack type:")
    for a, c in alerts["attack_type"].value_counts().items():
        print(f"  {a:<22} : {c:,}")
    print("\nResponse engine complete (test-set alerts).")


if __name__ == "__main__":
    main()
