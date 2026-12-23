"""What an app needs beside chats: settings, sent files, every memory in one file, and saying no to a change."""
import io
import json
import uuid
import zipfile

import pytest
from sqlalchemy import text

from src.api.config import settings
from src.memory.models import Conversation, Document, EpisodicMemory, EpisodicPiece, ReviewQueue
from src.services import app_settings, ingestion, uploads


@pytest.fixture
def app(empty_replay_database, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app as ice
    monkeypatch.setattr(uploads, "FOLDER", tmp_path / "uploads")
    before = {name: getattr(settings, name) for name in app_settings.CHANGEABLE}
    session = database.SessionLocal()
    yield session, TestClient(ice, base_url="http://localhost:8000")
    session.close()
    for name, value in before.items():
        setattr(settings, name, value)


def test_a_setting_changes_at_once_and_is_still_changed_after_a_restart(app):
    db, client = app
    shown = {s["name"]: s for s in client.get("/settings").json()}
    assert shown["session_gap_minutes"]["value"] == settings.session_gap_minutes and shown["memory_fading_enabled"]["type"] == "boolean"
    default = settings.session_gap_minutes
    assert client.put("/settings/session_gap_minutes", json={"value": 90}).json()["value"] == 90 == settings.session_gap_minutes
    settings.session_gap_minutes = default                  # a restart: the file's value again, then what was kept
    app_settings.load(db)
    assert settings.session_gap_minutes == 90
    assert client.put("/settings/session_gap_minutes", json={"value": None}).json()["value"] == default
    app_settings.load(db)
    assert settings.session_gap_minutes == default


@pytest.mark.parametrize("name, value, code", [("session_gap_minutes", 0, 400), ("session_gap_minutes", 10_000, 400), ("memory_fading_enabled", 7, 400),
                                               ("allowed_hosts", 1, 404), ("database_url", 1, 404)])
def test_a_wrong_value_or_a_setting_that_is_not_the_apps_is_refused(app, name, value, code):
    _, client = app
    before = getattr(settings, name)
    assert client.put(f"/settings/{name}", json={"value": value}).status_code == code
    assert getattr(settings, name) == before


def test_a_kept_setting_that_no_longer_fits_does_not_stop_ice(app):
    from src.memory.store_meta import set_meta
    db, _ = app
    set_meta(db, app_settings.KEY, {"gone_since": 1, "session_gap_minutes": -4})
    db.commit()
    before = settings.session_gap_minutes
    app_settings.load(db)
    assert settings.session_gap_minutes == before


def test_a_sent_document_is_kept_read_and_removed_with_the_document(app, monkeypatch):
    from src.services import documents
    db, client = app
    chat = Conversation(title="x")
    db.add(chat)
    db.commit()
    monkeypatch.setattr(documents, "_run_ingest", lambda *_a, **_k: dict(stored=1, failed=0, complete=True))
    sent = dict(content=b"The boiler is serviced every March.", params=dict(filename="../../house.md", conversation_id=str(chat.id), kind="document"))
    assert client.post("/upload/document", **sent).status_code == 200
    db.expire_all()
    doc = db.query(Document).one()
    assert doc.filename == "house.md" and doc.source_path.startswith(str(uploads.FOLDER))
    assert client.post("/upload/document", **sent).json()["deduplicated"] is True
    assert len(list(uploads.FOLDER.iterdir())) == 1         # the second copy is not kept
    gone = client.delete(f"/user-control/documents/{doc.id}")
    assert gone.status_code == 200 and gone.json()["document"]["filename"] == "house.md"
    assert not list(uploads.FOLDER.iterdir())


def test_files_that_are_too_large_empty_or_nameless_leave_nothing_behind(app, monkeypatch):
    _, client = app
    monkeypatch.setattr(settings, "upload_max_mb", 0)
    assert client.post("/upload/document", content=b"abc", params=dict(filename="a.txt")).status_code == 400
    monkeypatch.setattr(settings, "upload_max_mb", 1)
    assert client.post("/upload/document", content=b"", params=dict(filename="a.txt")).status_code == 400
    assert client.post("/upload/document", content=b"abc", params=dict(filename="..")).status_code == 400
    assert not uploads.FOLDER.exists() or not list(uploads.FOLDER.iterdir())


def test_only_files_an_app_sent_are_ever_removed(app, tmp_path):
    own = tmp_path / "mine" / "notes.txt"
    own.parent.mkdir()
    own.write_text("mine")
    uploads.forget(str(own))
    uploads.forget(None)
    assert own.exists()


def test_a_sent_import_is_tried_first_and_then_kept_until_it_is_done(app, monkeypatch):
    db, client = app
    export = [{"title": "Trip", "create_time": 1700000000, "mapping": {
        "a": {"id": "a", "parent": None, "children": ["b"], "message": {"author": {"role": "user"}, "create_time": 1700000000, "content": {"content_type": "text", "parts": ["Where to in May?"]}}},
        "b": {"id": "b", "parent": "a", "children": [], "message": {"author": {"role": "assistant"}, "create_time": 1700000001, "content": {"content_type": "text", "parts": ["Lisbon."]}}}},
        "current_node": "b"}]
    sent = dict(content=json.dumps(export).encode(), params=dict(filename="conversations.json"))
    tried = client.post("/upload/import", content=sent["content"], params={**sent["params"], "dry_run": True})
    assert tried.status_code == 200 and tried.json()["total_conversations"] == 1 and open(tried.json()["source_path"], "rb").read() == sent["content"]
    seen = {}
    monkeypatch.setattr(ingestion, "start_import", lambda _db, path, policy, **_k: seen.update(path=path, policy=policy) or {"status": "running"})
    assert client.post("/upload/import", **sent).json() == {"status": "running"}
    assert open(seen["path"], "rb").read() == sent["content"] and seen["policy"] == "hybrid"


def test_every_memory_comes_in_one_file_and_nothing_is_left_on_the_server(app):
    import glob
    import tempfile
    db, client = app
    chat = Conversation(title="Trip")
    db.add(chat)
    db.flush()
    turn = EpisodicMemory(conversation_id=chat.id, batch_id=uuid.uuid4(), idempotency_key=uuid.uuid4().hex, context_reliance="x", raw_text="User: Lisbon in May\n\nAssistant: Good.")
    db.add(turn)
    db.flush()
    db.add(EpisodicPiece(turn_id=turn.id, piece=0, start=0, stop=5, embedding=[1.0] + [0.0] * 1023))      # derived: cut again after an import
    db.commit()
    db.execute(text("CREATE TABLE IF NOT EXISTS alembic_version (version_num varchar)"))        # a store made without the migrations
    db.commit()
    got = client.get("/export")
    assert got.status_code == 200 and got.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(got.content)) as z:
        name = next(n for n in z.namelist() if n.endswith("episodic_memory.jsonl"))
        assert "Lisbon in May" in z.read(name).decode()
        assert any(n.endswith("manifest.json") for n in z.namelist())
    assert not glob.glob(tempfile.gettempdir() + "/ice-export-*")


def test_a_proposed_change_can_be_refused_once(app):
    db, client = app
    item = ReviewQueue(item_type="entity_merge", item_content={}, status="pending")
    db.add(item)
    db.commit()
    assert client.post(f"/user-control/review-queue/{item.id}/refuse").json() == {"status": "rejected"}
    assert client.post(f"/user-control/review-queue/{item.id}/refuse").status_code == 400
