"""ICE used by an app that knows nothing about ICE: chats recognised, its own small jobs kept out, answers in the shape it asked for."""
import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.api import answers, client_chat
from src.memory.models import ChatKey, Conversation, EpisodicMemory
from src.memory.source import chat_provenance


def chat(*said):
    """An app's request: the whole chat so far, questions and answers in turn."""
    return client_chat.read([dict(role="user" if i % 2 == 0 else "assistant", content=t) for i, t in enumerate(said)])


@pytest.fixture
def db(empty_replay_database):
    from src.api import db as database
    session = database.SessionLocal()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def nothing_just_ended():
    client_chat._recent.clear()


def store(db, conv, user, answer, ago=0, **more):
    row = EpisodicMemory(conversation_id=conv.id, batch_id=uuid.uuid4(), idempotency_key=uuid.uuid4().hex, context_reliance="x", raw_text=f"User: {user}\n\nAssistant: {answer}",
                         source_spans=chat_provenance(user, answer), timestamp=datetime.now(timezone.utc) - timedelta(minutes=ago), **more)
    db.add(row)
    db.commit()
    return row


def test_message_parts_are_read_and_pictures_left_out():
    r = client_chat.read([dict(role="user", content=[dict(type="text", text="what is"), dict(type="image_url", image_url={}), dict(type="text", text="this?")])])
    assert r.message == "what is\nthis?"
    assert client_chat.read([]).message == "" and client_chat.read(None).message == ""


def test_a_chat_is_the_same_chat_at_every_message(db):
    first = client_chat.resolve(db, {}, chat("my cat is Biscuit"))
    second = client_chat.resolve(db, {}, chat("my cat is Biscuit", "Nice!", "how old can cats get?"))
    third = client_chat.resolve(db, {}, chat("my cat is  Biscuit", "<think>hm</think>Nice!", "how old can cats get?", "About 15.", "and dogs?"))
    assert first.id == second.id == third.id and first.title == "my cat is Biscuit"
    assert client_chat.resolve(db, {}, chat("something else")).id != first.id


def test_an_answer_asked_for_again_or_a_message_edited_stays_in_its_chat(db):
    conv = client_chat.resolve(db, {}, chat("a"))
    client_chat.resolve(db, {}, chat("a", "1", "b"))
    assert client_chat.resolve(db, {}, chat("a", "1", "b")).id == conv.id
    assert client_chat.resolve(db, {}, chat("a", "1", "b, but shorter")).id == conv.id


def test_two_chats_that_open_alike_are_told_apart_by_the_answer(db):
    one, two = client_chat.resolve(db, {}, chat("hi")), client_chat.resolve(db, {}, chat("hi"))
    assert one.id != two.id
    store(db, one, "hi", "Hello! What are we building?")
    store(db, two, "hi", "Hey there.")
    assert client_chat.resolve(db, {}, chat("hi", "Hello! What are we building?", "a shed")).id == one.id
    assert client_chat.resolve(db, {}, chat("hi", "Hey there.", "a boat")).id == two.id


def test_an_app_that_names_its_chat_is_believed(db):
    known = uuid.uuid4()
    assert client_chat.resolve(db, {"X-ICE-Conversation-ID": str(known)}, chat("hi")).id == known
    other = client_chat.resolve(db, {"X-Conversation-ID": "chat 42"}, chat("hi"))
    assert client_chat.resolve(db, {"X-Conversation-ID": "chat 42"}, chat("new words")).id == other.id != known


def test_a_chat_begun_elsewhere_is_followed_from_here(db):
    first = client_chat.resolve(db, {}, chat("old question", "old answer", "new question"))
    assert client_chat.resolve(db, {}, chat("old question", "old answer", "new question", "x", "next")).id == first.id


def test_an_apps_own_job_is_known_by_the_exchange_it_quotes():
    question, answer = "how do I glaze a mug?", "Brush on two thin coats, then fire at 1220 degrees."
    client_chat.ended(question, answer)
    job = f"Generate a title for this chat.\nUSER: {question}\nASSISTANT: {answer}\nReply as JSON."
    assert client_chat.is_apps_own_job({}, chat(job))
    assert not client_chat.is_apps_own_job({}, chat(question))                              # asked again by a person
    assert not client_chat.is_apps_own_job({}, chat("what did you mean by two thin coats?"))
    assert not client_chat.is_apps_own_job({"X-ICE-Conversation-ID": str(uuid.uuid4())}, chat(job))
    assert not client_chat.is_apps_own_job({}, chat("x", "y", job))                         # inside a chat, a person wrote it


def test_deleting_a_chat_forgets_how_it_was_recognised(db):
    from src.services.conversations import delete_conversation
    conv = client_chat.resolve(db, {}, chat("secret plan"))
    chat_id = conv.id
    store(db, conv, "secret plan", "ok")
    delete_conversation(db, str(chat_id))
    assert db.query(ChatKey).count() == 0 and db.query(Conversation).filter_by(id=chat_id).first() is None


def test_the_chat_list_search_and_messages(db):
    from src.services import chats
    from src.services.errors import NotFoundError
    a, b = client_chat.resolve(db, {}, chat("kiln order")), client_chat.resolve(db, {}, chat("holiday"))
    client_chat.resolve(db, {}, chat("never answered"))
    store(db, a, "kiln order", "due 19 March", ago=5, memories_used=[dict(kind="episodic", text="m")])
    store(db, a, "and glaze?", "100% ready", ago=1)
    store(db, b, "holiday", "Goa", ago=3)
    assert [c["title"] for c in chats.list_chats(db)] == ["kiln order", "holiday"]
    assert [c["title"] for c in chats.list_chats(db, search="march KILN")] == ["kiln order"] and chats.list_chats(db, search="50%") == []
    seen = chats.chat_messages(db, str(a.id))["messages"]
    assert [(m["user"], m["assistant"]) for m in seen] == [("kiln order", "due 19 March"), ("and glaze?", "100% ready")]
    assert seen[0]["memories"][0]["text"] == "m"
    assert [m["user"] for m in chats.chat_messages(db, str(a.id), before=seen[1]["id"])["messages"]] == ["kiln order"]
    assert chats.rename_chat(db, str(a.id), " Kiln  2 ")["title"] == "Kiln 2"
    with pytest.raises(NotFoundError):
        chats.chat_messages(db, str(uuid.uuid4()))


def event(name, **data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def words(text):
    return "data: " + json.dumps(dict(choices=[dict(index=0, delta=dict(content=text), finish_reason=None)])) + "\n\n"


async def _all(stream):
    return "".join([c async for c in stream])


def test_other_apps_get_only_the_answer():
    out = asyncio.run(_all(answers.only_the_answer([event("classified", a=1), words("hel"), event("memories", memories=[]), words("lo"), "data: [DONE]\n\n"])))
    assert "event:" not in out and out.count("data: ") == 3


def test_a_model_that_does_not_answer_is_an_error_not_silence():
    stream = [event("generating", model="m"), event("degraded", reason="model_unreachable")]
    assert "model_unreachable" in asyncio.run(_all(answers.only_the_answer(stream)))
    assert "model_unreachable" in asyncio.run(answers.collect(stream, "m"))["error"]["message"]


def test_a_whole_answer_even_when_the_stream_is_cut_mid_line():
    whole = words("hel") + words("lo") + 'data: {"choices": [], "usage": {"total_tokens": 7}}\n\ndata: [DONE]\n\n'
    got = asyncio.run(answers.collect([whole[:25], whole[25:90], whole[90:]], "m"))
    assert got["choices"][0]["message"]["content"] == "hello" and got["usage"]["total_tokens"] == 7


def test_the_model_list_starts_with_ices_own_choice():
    ids = [m["id"] for m in client_chat.model_list({"b": dict(confirmed=True), "c": dict(confirmed=False), "a": dict(confirmed=True)}, "a")["data"]]
    assert ids == ["ice-proxy", "a", "b"]


def test_exchanges_left_by_a_restart_are_processed(db):
    from src.api import db as database
    from src.workers.recovery import requeue_unprocessed
    conv = client_chat.resolve(db, {}, chat("a"))
    late = store(db, conv, "a", "1")
    store(db, conv, "b", "2", lossless_flag=True)
    store(db, conv, "c", "3", is_private=True)
    queued = []
    assert requeue_unprocessed(database.SessionLocal, type("R", (), dict(enqueue=lambda self, name, **k: queued.append((name, k))))()) == 1
    assert queued[0][0] == "post_flight" and queued[0][1]["batch_id"] == str(late.batch_id) and queued[0][1]["response"] == "1"


def test_documents_left_half_read_by_a_restart_go_on(db):
    from src.api import db as database
    from src.memory.models import Conversation, Document
    from src.workers.recovery import requeue_unprocessed
    ids = {}
    for status, kind in (("ingesting", "document"), ("pending", "document"), ("ready", "document"), ("failed", "document"), ("ingesting", "transcript")):
        conv = Conversation(id=uuid.uuid4(), kind=kind, memory_scope_type="auto")
        db.add(conv)
        db.flush()
        doc = Document(id=uuid.uuid4(), conversation_id=conv.id, filename="a.txt", file_type="txt", kind=kind, origin="upload", sha256=uuid.uuid4().hex, byte_size=1, status=status)
        db.add(doc)
        ids[status, kind] = str(doc.id)
    db.commit()
    queued = []
    requeue_unprocessed(database.SessionLocal, type("R", (), dict(enqueue=lambda self, name, **k: queued.append((name, k))))())
    assert {k["document_id"] for name, k in queued if name == "ingest_document"} == {ids["ingesting", "document"], ids["pending", "document"]}


def test_a_server_that_is_never_quiet_still_processes_what_waited(monkeypatch):
    from src.api.config import settings
    from src.workers import runtime as R
    done = []
    monkeypatch.setattr(R.MaintenanceRuntime, "_call", lambda self, spec, kwargs: done.append((kwargs["n"], self.should_yield())))
    for name in ("_ledger_claim", "_ledger_finish"):
        monkeypatch.setattr(R.MaintenanceRuntime, name, lambda self, *a, **k: True)

    async def busy():
        rt = R.MaintenanceRuntime(jobs={"post_flight": R.JobSpec("x:y", "gpu")})
        rt.note_user_activity()
        rt.generation_started()
        rt.enqueue("post_flight", n=1)
        rt._dispatch_events()
        await asyncio.sleep(0.05)
        assert done == []                                                  # someone is chatting: it waits
        monkeypatch.setattr(settings, "background_longest_wait_seconds", 0)
        rt._dispatch_events()
        await asyncio.sleep(0.2)
        assert done == [(1, False)]                                        # it waited too long: it runs, and does not step aside
        assert rt.should_yield() and not rt._waiting_since
    asyncio.run(busy())


def test_other_websites_cannot_use_the_server():
    from fastapi.testclient import TestClient

    from src.api.main import app
    client = TestClient(app, base_url="http://localhost:8000")             # without the lifespan: no models are loaded
    assert client.get("/health").status_code == 200
    assert client.get("/health", headers={"Origin": "http://localhost:8000"}).status_code == 200
    assert client.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/health", headers={"Host": "evil.example:8000"}).status_code == 403
    assert "ICE" in client.get("/").text and client.get("/v1/models").json()["data"][0]["id"] == "ice-proxy"


def test_leaving_half_way_ends_the_answer_at_once():
    ended = []

    async def answering():
        try:
            yield event("generating", model="m")
            yield words("one")
            yield words("two")
        finally:
            ended.append(True)

    async def leave():
        stream = answers.only_the_answer(answering())
        await anext(stream)
        await stream.aclose()
        assert ended == [True]
    asyncio.run(leave())


def test_a_stand_in_catches_up_when_it_takes_over(monkeypatch):
    """After a crash the old lease is still fresh: the new process starts as a stand-in, and must not leave the backlog behind."""
    from src.workers import recovery
    from src.workers import runtime as R
    fresh, caught = [True, True, False, False, False], []
    monkeypatch.setattr(R, "runtime_lease_fresh", lambda *a, **k: fresh.pop(0) if fresh else False)
    monkeypatch.setattr(recovery, "requeue_unprocessed", lambda db_factory, runtime: caught.append(runtime.standby))
    monkeypatch.setattr(R, "tick_delay", lambda *a, **k: 0.01)
    monkeypatch.setattr(R.MaintenanceRuntime, "_lease_stamp", lambda self: None)
    monkeypatch.setattr(R.MaintenanceRuntime, "_lease_release", lambda self: None)

    async def pump(self, force_overdue=False):
        if len(fresh) == 4:
            assert caught == []                                            # still a stand-in: not its work yet
    monkeypatch.setattr(R.MaintenanceRuntime, "_pump", pump)

    async def run():
        rt = R.MaintenanceRuntime(jobs={})
        rt.start(lambda: None, standby=True)
        await asyncio.sleep(0.4)
        await rt.stop()
        assert caught == [False]                                           # once, as the owner
    asyncio.run(run())
