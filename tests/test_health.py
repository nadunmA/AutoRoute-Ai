from fastapi.testclient import TestClient
from autoroute.api.app import app

client = TestClient(app)


def test_health_check_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["version"] == "0.2.0"
    assert "routing_strategy" in data
    assert "local_model" in data
