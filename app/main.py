import time
import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from monitoring.performance import log_prediction
from triage_api import predire, modeles_disponibles

app = FastAPI(
    title="CVE Prediction API",
    description="""
    API de prédiction des vulnérabilités CISA KEV.
    Elle estime la gravité, le vecteur d'attaque et la famille CWE.
    Les résultats sont des estimations et ne remplacent pas
    les classifications officielles.
    """,
    version="1.1.0"
)
# Configuration MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("CVE-API-Predictions")

# -------------------------
# Modèle de requête
# -------------------------

class Vulnerability(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    description: str = Field(
        min_length=10,
        max_length=5000,
        description="Description textuelle de la vulnérabilité",
        examples=[
            "Remote attacker can execute arbitrary code "
            "through a vulnerability in the software."
        ]
    )


# -------------------------
# Modèle de réponse
# -------------------------

class PredictionResponse(BaseModel):
    gravite: dict | None = None
    vecteur: dict | None = None
    famille_cwe: dict | None = None


# -------------------------
# Endpoints
# -------------------------

@app.get("/")
def home():
    return {
        "message": "CVE MLOps API is running",
        "version": "1.1.0"
    }


@app.get("/health")
def health():
    models = modeles_disponibles()

    return {
        "status": "ok" if len(models) == 3 else "degraded",
        "models": models,
        "models_count": len(models)
    }




@app.post("/predict", response_model=PredictionResponse)
def predict(data: Vulnerability):
    start_time = time.perf_counter()
    models = modeles_disponibles()

    try:
        # 1. Effectuer la prédiction
        result = predire(data.description)

        # 2. Calculer la durée
        duration = time.perf_counter() - start_time

        # 3. Enregistrer dans le fichier CSV
        log_prediction(
            status="success",
            duration=duration,
            description_length=len(data.description),
            models_used=models
        )

        # 4. Enregistrer les métriques dans MLflow
        try:
            with mlflow.start_run(run_name="API-prediction"):
                mlflow.log_param("operation", "prediction")
                mlflow.log_param("description_length", len(data.description))
                mlflow.log_param("models_used", ",".join(models))
                mlflow.log_metric("prediction_duration_seconds", duration)

                if "gravite" in result:
                    mlflow.log_metric(
                        "probability_critical",
                        result["gravite"]["proba_critical"]
                    )

                if "vecteur" in result:
                    mlflow.log_metric(
                        "probability_network",
                        result["vecteur"]["proba_network"]
                    )

        except Exception as mlflow_error:
            print(f"Erreur MLflow : {mlflow_error}")

        return result

    except (ValueError, RuntimeError) as e:
        duration = time.perf_counter() - start_time

        log_prediction(
            status="error",
            duration=duration,
            description_length=len(data.description),
            models_used=models
        )

        raise HTTPException(
            status_code=503 if isinstance(e, RuntimeError) else 400,
            detail=str(e)
        )