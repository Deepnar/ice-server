"""What ICE does by itself: seen from an app, started by hand, and kept to the hours a person chose."""
import asyncio
import threading
from datetime import datetime, timedelta, timezone

import pytest

from src.api.config import Settings, settings
from src.workers import hours
from src.workers import runtime as rt

INDIA = "22:00-07:00 Asia/Kolkata"


@pytest.mark.parametrize("utc, is_open", [("16:29", False), ("16:30", True), ("23:00", True), ("01:29", True), ("01:30", False), ("10:00", False)])
def test_hours_are_the_persons_own_and_may_pass_midnight(utc, is_open):
    now = datetime.fromisoformat(f"2026-12-23T{utc}:00+00:00")
    assert hours.open_now(INDIA, now) is is_open
    assert hours.open_now("", now) is True
    assert hours.open_now("09:00-17:00 UTC", now) is (utc == "16:29" or utc == "16:30" or utc == "10:00")


@pytest.mark.parametrize("wrong", ["at night", "22:00-07:00", "25:00-07:00 UTC", "22:00-07:00 Mars/Base", "22:00-22:00 UTC"])
def test_hours_that_cannot_be_read_are_refused_everywhere(wrong):
    with pytest.raises(ValueError):
        hours.read(wrong)
    with pytest.raises(ValueError):
        Settings(background_hours=wrong)
    from src.services import app_settings
    from src.services.errors import ValidationError
    with pytest.raises(ValidationError):
        app_settings._checked("background_hours", wrong)


@pytest.fixture
def run(monkeypatch):
    """A runtime whose jobs only say they ran, in a chat that has been quiet for an hour."""
    ran = []
    monkeypatch.setattr(rt, "is_gpu_busy", lambda: False)
    monkeypatch.setattr(settings, "bg_release_after_drain", False)

    def go(steps, is_open):
        monkeypatch.setattr(rt.hours, "open_now", lambda _text, now=None: is_open)

        async def inside():
            r = rt.MaintenanceRuntime()
            r._last_activity = datetime.now(timezone.utc) - timedelta(hours=1)
            monkeypatch.setattr(r, "_ledger_claim", lambda *_a: True)
            monkeypatch.setattr(r, "_ledger_finish", lambda *_a: None)
            monkeypatch.setattr(r, "_call", lambda spec, kwargs: ran.append(spec.path.split(":")[1]))
            await steps(r)
            return r
        return asyncio.run(inside())
    return go, ran


async def settle(r):
    await r._pump()
    while r._tasks:
        await asyncio.gather(*list(r._tasks))


def test_outside_the_hours_learning_waits_and_what_a_person_sent_does_not(run):
    go, ran = run

    async def steps(r):
        r.enqueue("post_flight", batch_id="1")
        r.enqueue("ingest_document", document_id="2")
        r._waiting_since = {k: v - 10_000 for k, v in r._waiting_since.items()}      # waited longer than background_longest_wait_seconds
        await settle(r)
        s = r.status()
        assert s["state"] == "waiting_for_hours" and s["waiting"] == [{"job": "post_flight", "about": rt.ABOUT["post_flight"], "count": 1}]
    go(steps, is_open=False)
    assert ran == ["run_document_ingest"]


def test_run_now_does_what_waits_and_then_keeps_to_the_hours_again(run):
    go, ran = run

    async def steps(r):
        assert r.run_now() == 0 and not r._run_now
        r.enqueue("post_flight", batch_id="1")
        await settle(r)
        assert ran == [] and r.run_now() == 1
        await settle(r)
        assert ran == ["evaluate_turn"]
        await settle(r)
        r.enqueue("post_flight", batch_id="2")
        await settle(r)
        assert ran == ["evaluate_turn"] and r.status()["state"] == "waiting_for_hours"
    go(steps, is_open=False)


def test_run_now_still_lets_an_answer_being_written_go_first(run):
    go, ran = run

    async def steps(r):
        r.enqueue("post_flight", batch_id="1")
        r.generation_started()
        r.run_now()
        await settle(r)
        assert ran == []
        r.generation_finished()
        await settle(r)
        assert ran == ["evaluate_turn"]
    go(steps, is_open=False)


def test_a_topic_just_made_is_filled_at_once_but_after_an_answer(run):
    go, ran = run

    async def steps(r):
        r._loop = asyncio.get_running_loop()
        r.note_user_activity()                      # someone is here right now: other work waits for quiet
        r.enqueue("post_flight", batch_id="1")
        r.generation_started()
        r.enqueue("topic_fill", topic_id="1")
        await settle(r)
        assert ran == []
        r.generation_finished()
        await settle(r)
        assert ran == ["fill"]
    go(steps, is_open=False)


def test_inside_the_hours_nothing_changes(run):
    go, ran = run

    async def steps(r):
        r.enqueue("post_flight", batch_id="1")
        await settle(r)
    go(steps, is_open=True)
    assert ran == ["evaluate_turn"]


def test_waiting_for_the_hours_does_not_hold_the_card(run, monkeypatch):
    go, _ = run
    freed = threading.Event()

    async def steps(r):
        monkeypatch.setattr(r, "_release_bg_model_once", freed.set)
        r.enqueue("post_flight", batch_id="1")
        await settle(r)
    go(steps, is_open=False)
    assert freed.is_set()


def test_every_job_has_words_and_the_app_can_read_them():
    assert set(rt.ABOUT) == set(rt.JOBS) and rt.ASKED_FOR <= set(rt.JOBS)


def test_the_app_reads_starts_and_sets_it(empty_replay_database, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app
    from src.api.routers import app as door
    client = TestClient(app, base_url="http://localhost:8000")
    assert client.get("/background").json() == {"state": "off"} and client.post("/background/run").json() == {"waiting": 0}
    r = rt.MaintenanceRuntime()
    r._db_factory = database.SessionLocal
    monkeypatch.setattr(door, "_core", lambda: {"runtime": r})
    r._ledger_claim("cluster_merge", None)
    r._ledger_finish("cluster_merge", "error", "no model")
    seen = client.get("/background").json()
    assert seen["state"] == "resting" and seen["running"] == []
    merge = next(j for j in seen["regular"] if j["job"] == "cluster_merge")
    assert merge["last_status"] == "error" and merge["last_error"] == "no model" and 0 < merge["due_in_seconds"] <= merge["every_seconds"]
    try:
        assert client.put("/settings/background_hours", json={"value": INDIA}).json()["type"] == "text"
        assert client.get("/background").json()["hours"] == INDIA
        assert client.put("/settings/background_hours", json={"value": "nights"}).status_code == 400
    finally:
        settings.background_hours = ""
