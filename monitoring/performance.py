
import csv
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock


# Chemin du fichier CSV
PROJECT_DIR = Path(__file__).resolve().parents[1]

LOG_FILE = PROJECT_DIR / "monitoring" / "predictions_log.csv"

# Créer le dossier si nécessaire
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# Protection contre les écritures simultanées
log_lock = Lock()


def log_prediction(
    status,
    duration,
    description_length,
    models_used
):
    """Enregistre les informations d'une prédiction."""

    file_exists = LOG_FILE.exists()

    try:
        with log_lock:
            with open(
                LOG_FILE,
                mode="a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=[
                        "timestamp",
                        "status",
                        "duration_seconds",
                        "description_length",
                        "models_used"
                    ]
                )

                # Créer l'en-tête si le fichier est nouveau
                if not file_exists or LOG_FILE.stat().st_size == 0:
                    writer.writeheader()

                writer.writerow({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "status": status,
                    "duration_seconds": round(duration, 6),
                    "description_length": description_length,
                    "models_used": ",".join(models_used)
                })

        return True

    except OSError as error:
        print(f"Erreur Performance Monitoring : {error}")
        return False
