
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "CVE MLOps API is running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"

    models = response.json()["models"]

    assert "gravite" in models
    assert "vecteur" in models
    assert "familles" in models


def test_predict():
    response = client.post(
        "/predict",
        json={
            "description": (
                "Remote attacker can execute arbitrary code "
                "through a vulnerability in the software."
            )
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert "gravite" in result
    assert "vecteur" in result
    assert "famille_cwe" in result

def test_predict_short_description():
    response = client.post(
        "/predict",
        json={"description": "abc"}
    )

    assert response.status_code == 422


def test_predict_missing_description():
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422



def test_predict_empty_description():
    response = client.post(
        "/predict",
        json={"description": ""}
    )

    assert response.status_code == 422
