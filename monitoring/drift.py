
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
import json
from datetime import datetime, timezone




# 1. Définir les chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "cisa_kev_clean.csv"
REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Charger le dataset
print("Chargement du dataset CVE...")

df = pd.read_csv(DATA_PATH, low_memory=False)

print(f"Dataset chargé : {df.shape[0]} lignes et {df.shape[1]} colonnes")


# 3. Préparer les données chronologiques
df["date_added"] = pd.to_datetime(
    df["date_added"],
    errors="coerce"
)

df = (
    df.dropna(subset=["date_added"])
    .sort_values("date_added")
    .reset_index(drop=True)
)

if len(df) < 10:
    raise ValueError("Pas assez de données pour comparer les deux périodes.")

# 4. Séparer les données selon une date de coupure unique
split_index = int(len(df) * 0.70)
split_date = df.iloc[split_index]["date_added"]

reference = df[df["date_added"] < split_date].copy()
current = df[df["date_added"] >= split_date].copy()

print(f"\nDate de séparation : {split_date.date()}")
print(f"Reference : {len(reference)} vulnérabilités")
print(f"Current : {len(current)} vulnérabilités")
# 5. Choisir les variables à surveiller
features = [
    "cvss",
    "vector",
    "complexity",
    "severity",
    "cwe_main",
    "cwe_count",
    "remediation_days",
    "kev_lag_days",
    "has_cvss",
    "has_notes",
    "past_due_at_add",
    "added_before_pub",
    "action_type",
    "vendor_top",
]

# Garder uniquement les colonnes disponibles et non entièrement vides
features = [
    col for col in features
    if col in df.columns
    and reference[col].notna().any()
    and current[col].notna().any()
]

if not features:
    raise ValueError("Aucune variable exploitable pour le Data Drift.")

reference = reference[features]
current = current[features]


# 6. Créer le rapport Evidently
print("\nGénération du rapport Data Drift...")

report = Report([
    DataDriftPreset(columns=features)
])

result = report.run(
    current_data=current,
    reference_data=reference
)


# 7. Enregistrer les rapports HTML et JSON
report_path = REPORT_DIR / "data_drift_report.html"
json_report_path = REPORT_DIR / "data_drift_report.json"

result.save_html(str(report_path))
result.save_json(str(json_report_path))

# 8. Lire les métriques du rapport Evidently
with open(json_report_path, "r", encoding="utf-8") as file:
    report_data = json.load(file)

metrics = report_data["metrics"]

# Récupérer la métrique globale de drift
drift_metric = next(
    metric for metric in metrics
    if metric["config"]["type"].endswith("DriftedColumnsCount")
)

drifted_count = int(drift_metric["value"]["count"])
drift_share = drift_metric["value"]["share"]
drift_threshold = drift_metric["config"]["drift_share"]

# Identifier les variables ayant subi un drift
drifted_features = []

for metric in metrics:
    config = metric.get("config", {})

    if config.get("type", "").endswith("ValueDrift"):
        p_value = metric["value"]
        threshold = config.get("threshold", 0.05)

        if p_value < threshold:
            drifted_features.append({
                "feature": config["column"],
                "p_value": p_value,
                "threshold": threshold
            })

# Déterminer le statut global
dataset_drift = drift_share > drift_threshold
status = "DRIFT DETECTED" if dataset_drift else "NO DRIFT"

# Construire le résumé de l'alerte
alert = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "status": status,
    "dataset_drift": dataset_drift,
    "drifted_features_count": drifted_count,
    "total_features": len(drift_metric["config"]["columns"]),
    "drift_share": round(drift_share, 4),
    "drift_threshold": drift_threshold,
    "drifted_features": drifted_features
}

# Enregistrer l'alerte
alert_path = REPORT_DIR / "drift_alerts.json"

with open(alert_path, "w", encoding="utf-8") as file:
    json.dump(alert, file, indent=4, ensure_ascii=False)

print("\n===== DATA DRIFT ALERT =====")
print(f"Status : {status}")
print(f"Drifted features : {drifted_count}")
print(f"Drift share : {drift_share:.2%}")
print(f"Alert saved to : {alert_path}")

