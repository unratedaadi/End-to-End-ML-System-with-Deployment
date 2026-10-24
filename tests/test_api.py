from fastapi.testclient import TestClient

from ml_system.app.main import app


def test_health_endpoint_reports_readiness():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] in {"ready", "model_not_found"}


def test_predict_requires_a_complete_request():
    client = TestClient(app)

    response = client.post("/predict", json={"age": 39})

    assert response.status_code == 422
