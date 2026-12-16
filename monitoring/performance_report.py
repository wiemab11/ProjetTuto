
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
LOG_FILE = PROJECT_DIR / "monitoring" / "predictions_log.csv"
REPORT_DIR = PROJECT_DIR / "monitoring" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def generate_performance_report():

    if not LOG_FILE.exists():
        print("Aucun fichier de monitoring trouvé.")
        return

    df = pd.read_csv(LOG_FILE)

    if df.empty:
        print("Aucune prédiction enregistrée.")
        return

    df["duration_seconds"] = pd.to_numeric(
        df["duration_seconds"], errors="coerce"
    )

    df = df.dropna(subset=["duration_seconds"])

    if df.empty:
        print("Aucune durée valide.")
        return

    total = len(df)
    successful = (df["status"] == "success").sum()
    failed = (df["status"] == "error").sum()

    success_rate = successful / total * 100
    failure_rate = failed / total * 100

    average_duration = df["duration_seconds"].mean()

    print("\n===== PERFORMANCE MONITORING REPORT =====")
    print(f"Total predictions: {total}")
    print(f"Successful predictions: {successful}")
    print(f"Failed predictions: {failed}")
    print(f"Success rate: {success_rate:.2f}%")
    print(f"Failure rate: {failure_rate:.2f}%")
    print(f"Average duration: {average_duration:.6f} seconds")

    # Graphique 1 : temps d'exécution
    plt.figure(figsize=(10, 5))
    plt.plot(
        range(1, total + 1),
        df["duration_seconds"],
        marker="o"
    )
    plt.title("Prediction Execution Time")
    plt.xlabel("Prediction Number")
    plt.ylabel("Duration (seconds)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "prediction_duration.png")
    plt.close()

    # Graphique 2 : statut des prédictions
    plt.figure(figsize=(7, 5))
    plt.bar(
        ["Success", "Error"],
        [successful, failed]
    )
    plt.title("Prediction Status Distribution")
    plt.ylabel("Number of Predictions")

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "prediction_status.png")
    plt.close()

    print("\nGraphs generated successfully:")
    print(REPORT_DIR / "prediction_duration.png")
    print(REPORT_DIR / "prediction_status.png")

    print("=========================================\n")


if __name__ == "__main__":
    generate_performance_report()
