from pathlib import Path
import re
import math

import joblib
import mlflow
import pandas as pd


# 1. Chemins du projet
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models"
RESULT_DIR = PROJECT_DIR / "resultats"

# 2. Connexion au serveur MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("CVE-Vulnerability-Prediction")


# 3. Correspondance entre les noms des métriques et les noms MLflow
METRIC_NAMES = {
    "Rappel": "recall",
    "Précision": "precision",
    "Exactitude équilibrée": "balanced_accuracy",
    "ROC-AUC": "roc_auc",
    "PR-AUC": "pr_auc",
    "F1 macro": "f1_macro",
}


def log_number(name, value):
    """Enregistre une métrique uniquement si sa valeur est numérique et finie."""
    try:
        number = float(value)
        if math.isfinite(number):
            mlflow.log_metric(name, number)
    except (TypeError, ValueError):
        pass


def log_evaluation_csv(file_path, prefix):
    """Enregistre les métriques et leurs intervalles de confiance depuis un CSV."""
    if not file_path.exists():
        print(f"Fichier absent : {file_path.name}")
        return

    df = pd.read_csv(file_path, index_col=0)

    for label, value in df.iloc[:, 0].items():
        metric_name = METRIC_NAMES.get(str(label).strip())

        if not metric_name:
            continue

        # Exemple : 0.884 [0.778 ; 0.972]
        match = re.search(
            r"^\s*(-?\d+(?:[.,]\d+)?)"
            r"(?:\s*\[\s*(-?\d+(?:[.,]\d+)?)"
            r"\s*;\s*(-?\d+(?:[.,]\d+)?)\s*\])?",
            str(value)
        )

        if not match:
            continue

        def to_float(number):
            return float(number.replace(",", ".")) if number else None

        log_number(f"{prefix}_{metric_name}", to_float(match.group(1)))

        if match.group(2) and match.group(3):
            log_number(
                f"{prefix}_{metric_name}_ci_lower",
                to_float(match.group(2))
            )
            log_number(
                f"{prefix}_{metric_name}_ci_upper",
                to_float(match.group(3))
            )


# 4. Configuration des trois tâches
TASKS = {
    "gravite": {
        "selection_metric": "average_precision",
    },
    "vecteur": {
        "selection_metric": "balanced_accuracy",
    },
    "familles": {
        "selection_metric": "f1_macro",
    },
}


# 5. Création d'une exécution MLflow par modèle
for task, config in TASKS.items():

    model_path = MODEL_DIR / f"{task}.joblib"
    cv_path = RESULT_DIR / f"{task}_cv.csv"
    test_path = RESULT_DIR / f"{task}_test.csv"
    temporal_path = RESULT_DIR / f"{task}_temporel.csv"

    print(f"\n--- Enregistrement du modèle : {task} ---")

    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")

    if not cv_path.exists():
        raise FileNotFoundError(f"Résultats CV introuvables : {cv_path}")

    bundle = joblib.load(model_path)
    selected_model = bundle["model_name"]

    cv_df = pd.read_csv(cv_path, index_col=0)
    cv_df.index = cv_df.index.astype(str).str.strip()

    if selected_model not in cv_df.index:
        raise ValueError(
            f"Modèle '{selected_model}' absent de {cv_path.name}. "
            f"Modèles disponibles : {list(cv_df.index)}"
        )

    selected_metrics = cv_df.loc[selected_model]

    with mlflow.start_run(run_name=f"{task}-final-model"):

        # Paramètres du modèle
        mlflow.log_param("task", task)
        mlflow.log_param("selected_model", selected_model)
        mlflow.log_param("selection_metric", config["selection_metric"])
        mlflow.log_param("dataset", "cisa_kev_clean.csv")
        mlflow.log_param("evaluation_source", "existing_result_files")

        for key in [
            "n_train",
            "threshold",
            "positive_label",
            "negative_label",
            "sklearn_version",
            "date",
        ]:
            if key in bundle and bundle[key] is not None:
                mlflow.log_param(key, str(bundle[key]))

        if "classes" in bundle:
            mlflow.log_param("classes", str(bundle["classes"]))

        # Métriques de validation croisée du modèle sélectionné
        for metric_name, value in selected_metrics.items():
            log_number(f"cv_{metric_name}", value)

        # Résultats sur le jeu de test et sur le découpage temporel
        log_evaluation_csv(test_path, "test")
        log_evaluation_csv(temporal_path, "temporal")

        # Fichier du modèle exporté
        mlflow.log_artifact(str(model_path), artifact_path="model")

        # Fichiers de résultats
        for result_path in [cv_path, test_path, temporal_path]:
            if result_path.exists():
                mlflow.log_artifact(str(result_path), artifact_path="results")

        print(f"Modèle : {selected_model}")
        print("Métriques CV, test et temporelles enregistrées.")
        print("Modèle et fichiers de résultats enregistrés.")

print("\nEnregistrement des trois modèles terminé.")
