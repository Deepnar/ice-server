"""/facts: an app shows, corrects, removes and puts back what ICE believes, and the search for memories follows."""
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.memory.models import (
    CodexEntity,
    CodexFact,
    CodexFactEntity,
    CodexFactSource,
    Conversation,
    EpisodicMemory,
)
from src.memory.source import chat_provenance, digest

NOW = datetime.now(timezone.utc)


@pytest.fixture
def app(empty_replay_database):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app as ice
    session = database.SessionLocal()
    yield session, TestClient(ice, base_url="http://localhost:8000")
    session.close()


def learn(db, chat, sentence, ago=0, about=()):
    turn = EpisodicMemory(conversation_id=chat.id, batch_id=uuid.uuid4(), idempotency_key=uuid.uuid4().hex, context_reliance="x", raw_text=f"User: {sentence}\n\nAssistant: ok",
                          source_spans=chat_provenance(sentence, "ok"), timestamp=NOW - timedelta(days=ago))
    fact = CodexFact(text=sentence, text_sha256=digest(sentence), speaker="user", modality="asserted", mentioned_at=turn.timestamp, valid_from=turn.timestamp)
    db.add_all([turn, fact])
    db.flush()
    db.add(CodexFactSource(fact_id=fact.id, source_batch=turn.batch_id, window_sha256="w", episodic_id=turn.id, conversation_id=chat.id, window={},
                           quote=sentence, recorded_at=turn.timestamp, verification={}))
    for role, name in about:
        entity = CodexEntity(canonical_name=name, entity_type="entity")
        db.add(entity)
        db.flush()
        db.add(CodexFactEntity(fact_id=fact.id, entity_id=entity.id, role=role))
    db.commit()
    return str(fact.id)


def chat(db, title):
    row = Conversation(title=title)
    db.add(row)
    db.commit()
    return row


def recalled(db, question):
    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    db.expire_all()
    return " | ".join(f.text for f in HybridRetrievalOrchestrator(db, None)._facts_leg(question, None))


def test_the_list_searches_pages_and_keeps_to_one_chat(app):
    db, http = app
    pets, work = chat(db, "pets"), chat(db, "work")
    learn(db, pets, "The user's cat is called Biscuit.", ago=2)
    learn(db, pets, "The user's dog is 100% deaf.", ago=1)
    learn(db, work, "The user works on ICE.")
    got = http.get("/facts").json()
    assert got["total"] == 3 and got["facts"][0]["text"] == "The user works on ICE."
    assert [f["text"] for f in http.get("/facts", params={"search": "bisc cat"}).json()["facts"]] == ["The user's cat is called Biscuit."]
    assert http.get("/facts", params={"search": "100%"}).json()["total"] == 1 and http.get("/facts", params={"search": "%"}).json()["total"] == 1
    assert http.get("/facts", params={"chat_id": str(pets.id)}).json()["total"] == 2
    page = http.get("/facts", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 3 and [f["text"] for f in page["facts"]] == ["The user's dog is 100% deaf."]


def test_a_fact_shows_the_words_and_the_chat_it_came_from(app):
    db, http = app
    pets = chat(db, "pets")
    got = http.get(f"/facts/{learn(db, pets, 'The cat is called Biscuit.', about=[('object', 'biscuit')])}").json()
    assert got["about"] == ["biscuit"] and got["replaced"] == [] and got["replaced_by"] is None
    assert got["sources"][0]["quote"] == "The cat is called Biscuit." and got["sources"][0]["chat"] == "pets" and got["sources"][0]["chat_id"] == str(pets.id)


def test_a_correction_is_what_ice_recalls_and_can_be_taken_back(app):
    db, http = app
    old = learn(db, chat(db, "pets"), "The user's cat is called Biscuit.", about=[("subject", "cat"), ("object", "biscuit")])
    assert "Biscuit" in recalled(db, "what is the cat called?")
    new = http.put(f"/facts/{old}", json={"text": "  The user's cat is called   Muffin. "}).json()
    assert new["text"] == "The user's cat is called Muffin." and new["corrected_by_you"] and new["about"] == ["cat"]
    assert new["replaced"][0]["id"] == old and new["sources"][0]["quote"] == new["text"]
    assert "Muffin" in recalled(db, "what is the cat called?") and "Biscuit" not in recalled(db, "what is the cat called?")
    assert http.get(f"/facts/{old}").json()["replaced_by"]["id"] == new["id"]
    assert http.put(f"/facts/{old}", json={"text": "again"}).status_code == 409
    again = http.put(f"/facts/{new['id']}", json={"text": "The user's cat is called Crumpet."}).json()
    assert recalled(db, "what is the cat called?").count("called") == 1 and http.get(f"/facts/{new['id']}").json()["replaced_by"]["id"] == again["id"]
    assert http.post(f"/facts/{old}/restore").json()["state"] == "current"
    assert recalled(db, "what is the cat called?").count("called") == 1 and "Biscuit" in recalled(db, "what is the cat called?")


def test_a_removed_fact_is_not_recalled_until_it_is_put_back(app):
    db, http = app
    fact = learn(db, chat(db, "pets"), "The user's cat is called Biscuit.")
    assert http.delete(f"/facts/{fact}").json()["state"] == "removed" and recalled(db, "what is the cat called?") == ""
    assert http.get("/facts").json()["total"] == 0 and http.get("/facts", params={"state": "removed"}).json()["total"] == 1
    assert http.delete(f"/facts/{fact}").status_code == 409
    assert http.post(f"/facts/{fact}/restore").status_code == 200 and "Biscuit" in recalled(db, "what is the cat called?")
    assert http.post(f"/facts/{fact}/restore").status_code == 409


def test_a_fact_whose_messages_were_deleted_is_never_shown_or_put_back(app):
    db, http = app
    fact = learn(db, chat(db, "pets"), "The user's cat is called Biscuit.")
    http.delete(f"/facts/{fact}")
    db.query(CodexFactSource).delete()
    db.commit()
    assert http.get("/facts", params={"state": "removed"}).json()["total"] == 0
    assert http.get(f"/facts/{fact}").status_code == 404 and http.post(f"/facts/{fact}/restore").status_code == 404


def test_what_cannot_be_done_is_said_plainly(app):
    db, http = app
    fact = learn(db, chat(db, "pets"), "The user's cat is called Biscuit.")
    assert http.get("/facts/nonsense").status_code == 400 and http.get(f"/facts/{uuid.uuid4()}").status_code == 404
    assert http.get("/facts", params={"state": "maybe"}).status_code == 400 and http.get("/facts", params={"chat_id": "x"}).json()["total"] == 0
    for wrong in ("", "   ", "x" * 2001, "The user's cat is called Biscuit."):
        assert http.put(f"/facts/{fact}", json={"text": wrong}).status_code == 400


def test_an_apps_own_chat_id_works_at_every_address(app):
    from src.memory.chat_ids import chat_uuid
    db, http = app
    own = "thread_01/ab"
    assert http.put("/chats/thread_01/memory", json={"uses": "this_chat"}).status_code == 200
    assert db.get(Conversation, chat_uuid("thread_01")) is not None
    assert http.get("/chats/thread_01/memory").json()["uses"] == "this_chat"
    assert http.put("/chats/thread_01/title", json={"title": "Boats"}).status_code == 200 and http.get("/chats/thread_01").status_code == 200
    assert http.get("/facts", params={"chat_id": "thread_01"}).status_code == 200 and http.get("/topics", params={"chat_id": "thread_01"}).status_code == 200
    assert http.get("/chats/subjects", params={"chat_id": "thread_01"}).status_code == 200 and http.get("/chats/ratings", params={"chat_id": "thread_01"}).status_code == 200
    assert http.get("/chats/another/memory").status_code == 404
    from src.api.client_chat import named
    assert named({"X-ICE-Conversation-ID": own}) == chat_uuid(own) and chat_uuid(str(chat_uuid(own))) == chat_uuid(own)
