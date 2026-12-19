from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "success": True,
        "status": "healthy",
        "service": "sudohire",
    }


def test_health_rejects_post():
    response = client.post("/api/v1/health")

    assert response.status_code == 405
