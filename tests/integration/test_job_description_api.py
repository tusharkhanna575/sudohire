
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


VALID_JD = """
We are looking for a Python Backend Developer.

Responsibilities:
- Build scalable backend applications.
- Develop REST APIs using FastAPI.
- Work with AWS services such as Lambda and S3.
- Write clean, maintainable and testable Python code.

Requirements:
- Strong Python programming skills.
- Knowledge of REST APIs and PostgreSQL.
- Understanding of AWS cloud services.
"""


def test_parse_job_description_success():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": VALID_JD},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["status"] == "processed"
    assert data["character_count"] > 0
    assert data["word_count"] > 0
    assert "Python Backend Developer" in data["cleaned_text"]


def test_parse_job_description_empty():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": ""},
    )

    assert response.status_code == 422


def test_parse_job_description_whitespace():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": "     "},
    )

    assert response.status_code == 400


def test_parse_job_description_too_short():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={"text": "Python developer"},
    )

    assert response.status_code == 400


def test_parse_job_description_missing_field():
    response = client.post(
        "/api/v1/job-descriptions/parse",
        json={},
    )

    assert response.status_code == 422
