from fastapi.testclient import TestClient

from src.api.main import app


def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_run_workflow_mock_mode():
    with TestClient(app) as client:
        response = client.post("/workflows/run", json={"prompt": "Explain what a cache is."})
        assert response.status_code == 200
        body = response.json()
        assert "id" in body
        assert body["prompt"] == "Explain what a cache is."
        assert body["output"]


def test_evaluation_endpoint():
    with TestClient(app) as client:
        response = client.post("/evaluation/run")
        assert response.status_code == 200
        body = response.json()
        assert body["total_cases"] > 0
        assert 0.0 <= body["pass_rate"] <= 1.0
