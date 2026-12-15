
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

# Dataset de référence
reference = pd.read_csv("data/cisa_kev_clean.csv")

# Exemple de données récentes pour la démonstration.
# À remplacer par les nouvelles données CVE réelles.
current = pd.read_csv("data/cisa_kev_clean.csv").sample(
    frac=0.5,
    random_state=42
)

report = Report([
    DataDriftPreset()
])

result = report.run(
    reference_data=reference,
    current_data=current
)

result.save_html("monitoring/drift_report.html")

print("Drift report generated!")
