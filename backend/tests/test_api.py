import os

from pymongo.errors import ServerSelectionTimeoutError
from starlette.testclient import WebSocketDisconnect

from backend.app.core.config import settings
from backend.app.db import session
from backend.app.main import app
from backend.app.services import agent_service
from backend.tests.conftest import sign_up
from fastapi.testclient import TestClient


class DeadMongo:
    """Behaves like a client whose server never answers."""
    def __getitem__(self, _name):
        raise ServerSelectionTimeoutError("unreachable")
    admin = property(lambda self: self["admin"])


def test_server_starts_and_reports_an_unreachable_database(monkeypatch):
    monkeypatch.setattr(session, "_client", DeadMongo())
    monkeypatch.setattr(session, "_indexes_ready", False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 503
        response = client.post("/api/auth/login", data={"username": "a@b.co", "password": "x"})
        assert response.status_code == 503
        assert "temporarily unavailable" in response.json()["detail"]


def test_health_is_ok_when_the_database_answers(client, monkeypatch):
    monkeypatch.setattr(type(session.get_client().admin), "command", lambda *a, **k: {"ok": 1}, raising=False)
    assert client.get("/health").json() == {"status": "ok", "database": "ok"}


def test_login_rejects_a_wrong_password(client, auth):
    response = client.post("/api/auth/login", data={"username": "user@example.com", "password": "wrong"})
    assert response.status_code == 400
    assert client.get("/api/auth/me", headers=auth).json()["email"] == "user@example.com"


def test_upload_cannot_escape_the_user_folder(client, auth, tmp_path):
    files = {"files": ("../../escaped.txt", b"hello world")}
    response = client.post("/api/documents/upload", files=files, headers=auth)
    assert response.json()[0]["filename"] == "escaped.txt"
    written = [os.path.join(d, f) for d, _, names in os.walk(tmp_path) for f in names]
    assert len(written) == 1 and written[0].startswith(settings.UPLOAD_DIR)


def test_users_cannot_see_each_others_documents(client, auth):
    client.post("/api/documents/upload", files={"files": ("a.txt", b"private")}, headers=auth)
    other = sign_up(client, "other@example.com")
    assert client.get("/api/documents/", headers=other).json() == []


def test_analysis_runs_on_the_sample_corpus(client, auth):
    docs = client.post("/api/documents/preload-corpus?corpus_key=primary", headers=auth).json()
    payload = {"document_ids": [d["id"] for d in docs]}
    results = client.post("/api/nlp/analyze", json=payload, headers=auth).json()["results"]
    assert len(docs) == 9 and results["embedding_method"] == "tfidf"
    assert len(results["topics"]) == 3 and len(results["pca_scatter"]) == 9


def test_research_job_is_saved_and_replayed_over_websocket(client, auth, monkeypatch):
    class FakeAgent:
        def stream(self, _state):
            yield {"planner": {"task_list": ["one"]}}
            yield {"synthesizer": {"report_draft": "# Title\nbody"}}
            yield {"reviewer": {"status": "complete", "revision_count": 1}}

    monkeypatch.setattr(agent_service, "build_graph", FakeAgent)
    job = client.post("/api/research/", json={"query": "q"}, headers=auth).json()
    token = auth["Authorization"].split()[1]

    with client.websocket_connect(f"/api/research/ws/{job['id']}?token={token}") as ws:
        while (message := ws.receive_json())["type"] != "completed":
            pass
    assert message["report_draft"] == "# Title\nbody"
    assert client.get("/api/research/reports", headers=auth).json()[0]["title"] == "Title"


def test_websocket_rejects_a_bad_token(client):
    try:
        with client.websocket_connect("/api/research/ws/x?token=bad") as ws:
            ws.receive_json()
        raise AssertionError("connection was accepted")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008
