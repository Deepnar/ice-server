"""/projects: an app reads and changes a project's goal, tasks and decisions."""
import uuid

import pytest

from src.memory.models import Decision, Project


@pytest.fixture
def app(empty_replay_database):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app as ice
    db = database.SessionLocal()
    db.add_all([Project(name="Shed", slug="shed", roots=["/x"]), Project(name="Boat", slug="boat", roots=["/y"])])
    db.commit()
    yield db, TestClient(ice, base_url="http://localhost:8000")
    db.close()


def test_goal_and_tasks(app):
    db, http = app
    assert [p["slug"] for p in http.get("/projects").json()] == ["shed", "boat"]
    http.put("/projects/shed/goal", json={"goal": "dry by June"})
    assert http.get("/projects/shed").json()["goal"] == "dry by June" and http.get("/projects/boat").json()["goal"] is None
    task = http.post("/projects/shed/tasks", json={"title": "buy felt"}).json()["task_id"]
    assert http.get("/projects/shed").json()["tasks_open"] == 1 and http.get("/projects/boat/tasks").json() == []
    assert http.put(f"/projects/boat/tasks/{task}", json={"status": "done"}).status_code == 404       # another project's task
    assert http.put(f"/projects/shed/tasks/{task}", json={"status": "done"}).status_code == 200
    assert [t["status"] for t in http.get("/projects/shed/tasks").json()] == ["done"]


def test_decisions(app, monkeypatch):
    from src.workers import decision_extractor
    db, http = app
    monkeypatch.setattr(decision_extractor, "_embed", lambda _text: [1.0] + [0.0] * 1023)
    assert http.post("/projects/shed/decisions", json={"decision": "Use a felt roof", "why": "cheap"}).json()["type"] == "decision"
    db.expire_all()
    assert db.query(Decision).count() == 1
    assert [(d["decision"], d["rationale"]) for d in http.get("/projects/shed/decisions").json()] == [("Use a felt roof", "cheap")]
    assert http.get("/projects/boat/decisions").json() == []


def test_what_cannot_be_done_is_said_plainly(app):
    _db, http = app
    assert http.get("/projects/nope").status_code == 404
    assert http.post("/projects", json={"name": "New", "folder": "/no/such/folder"}).status_code == 400
    assert http.post("/projects/shed/tasks", json={"title": " "}).status_code == 400
    assert http.put("/projects/shed/tasks/x", json={"status": "done"}).status_code == 400
    assert http.put(f"/projects/shed/tasks/{uuid.uuid4()}", json={"status": "perhaps"}).status_code == 422
