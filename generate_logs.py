"""
generate_logs.py
-----------------
Module 1: Dataset Generator

Generates a synthetic dataset of 10,000 simulated cloud activity log records,
mixing normal user behaviour with suspicious / attacker-like behaviour.

The resulting CSV file (data/cloud_activity_logs.csv) is used by all later
modules: model training, threat detection, automated response, evaluation
and the Flask dashboard.

Run:
    python generate_logs.py
"""

import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TOTAL_RECORDS = 10_000
NORMAL_RATIO = 0.80                       # 80% normal, 20% suspicious
NORMAL_RECORDS = int(TOTAL_RECORDS * NORMAL_RATIO)
SUSPICIOUS_RECORDS = TOTAL_RECORDS - NORMAL_RECORDS

OUTPUT_DIR = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "cloud_activity_logs.csv")

# Countries that normal employees usually log in from
NORMAL_COUNTRIES = [
    "United States", "United Kingdom", "Germany", "Canada", "France",
    "Japan", "Australia", "India", "Spain", "Netherlands",
    "Sweden", "Finland", "Norway", "Ireland", "Singapore",
]

# Countries / locations that frequently appear in threat intelligence feeds
# (used here only as a synthetic "unusual origin" signal for demonstration).
SUSPICIOUS_COUNTRIES = [
    "Anonymous Proxy", "Tor Exit Node", "Unknown",
    "North Korea", "Belarus", "Nigeria", "Romania", "Ukraine",
]

# Cloud resources that may be accessed
NORMAL_RESOURCES = [
    "/api/users", "/api/data", "/api/files",
    "/storage/bucket-public", "/compute/instances",
    "/logs/audit", "/database/staging",
]

SENSITIVE_RESOURCES = [
    "/admin/settings", "/admin/users", "/iam/roles",
    "/database/production", "/storage/bucket-private",
    "/network/firewall", "/backup/snapshots", "/vpc/security-groups",
]

ALL_RESOURCES = NORMAL_RESOURCES + SENSITIVE_RESOURCES

# Possible action types performed on a resource
NORMAL_ACTIONS = ["read", "list", "login", "logout", "update", "download", "upload"]
SUSPICIOUS_ACTIONS = ["delete", "configure", "write", "download"]   # weighted toward exfiltration / tampering

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def random_ip(suspicious: bool = False) -> str:
    """Return a random IPv4 address.

    Suspicious traffic is biased toward less common address ranges so that
    IP-based features (if used) have weak signal too.
    """
    if suspicious and random.random() < 0.5:
        # uncommon / non-standard ranges
        first_octet = random.choice([5, 45, 91, 185, 196, 213])
    else:
        first_octet = random.choice([8, 24, 52, 64, 72, 104, 172, 192, 198])
    return f"{first_octet}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"


def random_timestamp() -> datetime:
    """Random timestamp during the last 30 days."""
    base = datetime.now() - timedelta(days=30)
    return base + timedelta(
        days=random.randint(0, 29),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59),
        seconds=random.randint(0, 59),
    )


# ---------------------------------------------------------------------------
# Record generators
# ---------------------------------------------------------------------------

def generate_normal_record(event_id: int) -> dict:
    """Create one record representing benign user behaviour."""
    failed_logins = np.random.choice([0, 0, 0, 1, 2], p=[0.55, 0.20, 0.10, 0.10, 0.05])

    # Sessions for real users are usually a few minutes to a couple of hours
    session_duration = int(np.random.normal(loc=1800, scale=900))         # ~30 min
    session_duration = max(60, min(session_duration, 7200))               # clamp 1 min – 2 h

    # Most legitimate downloads are modest
    data_download_mb = round(max(0.0, np.random.exponential(scale=25)), 2)

    # Admin actions are rare for normal users
    admin_action = "Yes" if random.random() < 0.05 else "No"

    # Resource: mostly low-sensitivity
    resource = random.choices(
        ALL_RESOURCES,
        weights=[6] * len(NORMAL_RESOURCES) + [1] * len(SENSITIVE_RESOURCES),
        k=1,
    )[0]

    action_type = random.choice(NORMAL_ACTIONS)

    # Risk score: low, with a small tail toward medium
    risk_score = int(np.clip(np.random.normal(loc=15, scale=8), 0, 45))

    return {
        "event_id": f"E{event_id:06d}",
        "timestamp": random_timestamp().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": f"U{random.randint(1, 500):04d}",
        "ip_address": random_ip(suspicious=False),
        "country": random.choice(NORMAL_COUNTRIES),
        "resource_accessed": resource,
        "action_type": action_type,
        "failed_logins": int(failed_logins),
        "session_duration": session_duration,
        "data_download_mb": data_download_mb,
        "admin_action": admin_action,
        "risk_score": risk_score,
        "attack_type": "normal",
        "label": 0,
    }


def generate_suspicious_record(event_id: int) -> dict:
    """Create one record representing attacker / insider-threat behaviour."""
    # Suspicious activity has several possible "flavours". Pick one
    # so the suspicious class is not perfectly homogeneous.
    flavour = random.choice([
        "brute_force",
        "data_exfiltration",
        "privilege_escalation",
        "geographic_anomaly",
    ])

    # Defaults (will be overridden per flavour)
    failed_logins = np.random.randint(3, 8)
    session_duration = int(np.random.normal(loc=120, scale=60))           # short session
    data_download_mb = round(np.random.uniform(50, 500), 2)
    admin_action = "No"
    country = random.choice(SUSPICIOUS_COUNTRIES)
    resource = random.choice(SENSITIVE_RESOURCES)
    action_type = random.choice(SUSPICIOUS_ACTIONS)
    base_risk = 65

    if flavour == "brute_force":
        # Lots of failed logins, very short sessions
        failed_logins = np.random.randint(8, 20)
        session_duration = np.random.randint(5, 60)
        data_download_mb = round(np.random.uniform(0, 10), 2)
        action_type = "login"
        base_risk = 75

    elif flavour == "data_exfiltration":
        # Massive downloads, long-running sessions
        failed_logins = np.random.randint(0, 3)
        session_duration = np.random.randint(1800, 7200)
        data_download_mb = round(np.random.uniform(1500, 9000), 2)
        action_type = "download"
        base_risk = 85

    elif flavour == "privilege_escalation":
        # Non-admin user performing admin actions on sensitive resources
        failed_logins = np.random.randint(0, 4)
        session_duration = np.random.randint(60, 900)
        data_download_mb = round(np.random.uniform(0, 200), 2)
        admin_action = "Yes"
        action_type = random.choice(["configure", "write", "delete"])
        base_risk = 80

    elif flavour == "geographic_anomaly":
        # Suspicious location combined with sensitive resource access
        failed_logins = np.random.randint(1, 5)
        session_duration = np.random.randint(60, 600)
        data_download_mb = round(np.random.uniform(10, 600), 2)
        action_type = random.choice(SUSPICIOUS_ACTIONS)
        base_risk = 70

    # Clamp session_duration to a sensible range
    session_duration = max(5, min(int(session_duration), 7200))

    # Risk score: high, with some noise
    risk_score = int(np.clip(np.random.normal(loc=base_risk, scale=10), 50, 100))

    return {
        "event_id": f"E{event_id:06d}",
        "timestamp": random_timestamp().strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": f"U{random.randint(1, 500):04d}",
        "ip_address": random_ip(suspicious=True),
        "country": country,
        "resource_accessed": resource,
        "action_type": action_type,
        "failed_logins": int(failed_logins),
        "session_duration": session_duration,
        "data_download_mb": data_download_mb,
        "admin_action": admin_action,
        "risk_score": risk_score,
        "attack_type": flavour,
        "label": 1,
    }


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def generate_dataset() -> pd.DataFrame:
    """Build the full synthetic dataset as a pandas DataFrame."""
    records = []

    # Normal events
    for i in range(1, NORMAL_RECORDS + 1):
        records.append(generate_normal_record(event_id=i))

    # Suspicious events
    for i in range(NORMAL_RECORDS + 1, TOTAL_RECORDS + 1):
        records.append(generate_suspicious_record(event_id=i))

    df = pd.DataFrame(records)

    # Shuffle so normal and suspicious rows are interleaved
    df = df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    # Re-assign event_id so they are sequential after shuffling
    df["event_id"] = [f"E{i:06d}" for i in range(1, len(df) + 1)]

    return df


def main() -> None:
    print("=" * 60)
    print(" Cloud Activity Log Generator")
    print("=" * 60)

    # Create output folder if needed
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Generating {TOTAL_RECORDS:,} synthetic log records ...")
    df = generate_dataset()

    df.to_csv(OUTPUT_FILE, index=False)

    # Quick summary printed for the thesis demo / screenshot
    normal_count = (df["label"] == 0).sum()
    suspicious_count = (df["label"] == 1).sum()
    print(f"\nDataset saved to: {OUTPUT_FILE}")
    print(f"Total records      : {len(df):,}")
    print(f"Normal events      : {normal_count:,} ({normal_count / len(df):.1%})")
    print(f"Suspicious events  : {suspicious_count:,} ({suspicious_count / len(df):.1%})")

    # Attack-type breakdown (helpful for thesis screenshots)
    print("\nAttack type distribution:")
    for attack_type, count in df["attack_type"].value_counts().items():
        print(f"  {attack_type:<22} : {count:,}")

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nDataset generation complete.")


if __name__ == "__main__":
    main()
