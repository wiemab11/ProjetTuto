
from pathlib import Path

import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

MODEL_DIR = Path("models")

mlflow.set_experiment("CVE-Vulnerability-Prediction")

with mlflow.start_run(run_name="CVE-models-tracking"):

    mlflow.log_param("dataset", "cisa_kev_clean.csv")
    mlflow.log_param("model_directory", str(MODEL_DIR))

    for model_file in MODEL_DIR.glob("*.joblib"):
        mlflow.log_artifact(str(model_file))

    print("Model artifacts logged successfully!")
