import mongomock
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.db import session
from backend.app.main import app


@pytest.fixture
def client(monkeypatch, tmp_path):
    """API client backed by an in-memory MongoDB and a temporary upload folder."""
    monkeypatch.setattr(session, "_client", mongomock.MongoClient())
    monkeypatch.setattr(session, "_indexes_ready", False)
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth(client):
    """Headers for a freshly signed-up user."""
    return sign_up(client, "user@example.com")


def sign_up(client, email):
    password = "test-password"
    assert client.post("/api/auth/signup", json={"email": email, "password": password}).status_code == 201
    response = client.post("/api/auth/login", data={"username": email, "password": password})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
