
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from triage_api import predire, modeles_disponibles

app = FastAPI(
    title="CVE Prediction API",
    description="API de prédiction des vulnérabilités",
    version="1.0.0"
)

class Vulnerability(BaseModel):
    description: str

@app.get("/")
def home():
    return {"message": "CVE MLOps API is running"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": modeles_disponibles()
    }

@app.post("/predict")
def predict(data: Vulnerability):
    try:
        result = predire(data.description)
        return result
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
