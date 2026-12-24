"""Another agent answers: it gets ICE's memory for a message, and hands back the finished exchange."""
import json
import uuid
from types import SimpleNamespace

import pytest

from src.api import main, memory_preparation
from src.classifier.schemas import ClassificationResult
from src.memory.models import Conversation, EpisodicMemory, MemorySlot
from src.retrieval.orchestrator import ContextFragment
from tests.smoke.test_stopping import model, serve


@pytest.fixture
def ice(empty_replay_database, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app
    said = []

    model.middleware_stack = None                    # another test file may have started this stand-in already

    @model.middleware("http")
    async def listen(request, call_next):
        said.append(json.loads(await request.body()))
        return await call_next(request)

    from tests.smoke import test_stopping
    test_stopping.seen.update(reading=0)
    server, thread, url = serve(model)
    monkeypatch.setattr(main.settings, "ollama_base_url", url)
    monkeypatch.setattr(main, "core", None)
    monkeypatch.setattr(main, "SessionLocal", database.SessionLocal)
    monkeypatch.setattr(main, "classifier", SimpleNamespace(classify=lambda *_a, **_k: ClassificationResult(["Health"], [], "Long_Term_Memory", [], 0.99, p_ltm=0.99),
                                                            embedder=SimpleNamespace(encode=lambda *_a, **_k: [1.0] + [0.0] * 1023)))
    monkeypatch.setattr(main, "decide_memory_retrieval", lambda *_a, **_k: SimpleNamespace(retrieve=True, breakdown={}))
    for name in ("get_model_context_window", "serving_window"):
        monkeypatch.setattr(main, name, lambda *_a: 32768)
    monkeypatch.setattr(main, "log_window_truth", lambda *_a: None)
    monkeypatch.setattr(main, "record_graph_access", lambda *_a, **_k: None)
    asked_for = {}

    class Search:
        recent_token_budget = 4000

        def __init__(self, *_a):
            pass

        def set_budget_from_turn_count(self, *_a, total_budget, **_k):
            asked_for["budget"] = total_budget

        def record_exposure(self, *_a, **_k):
            pass

        def retrieve(self, **_k):
            return [ContextFragment(text="[2026-05-03] My cat is called Biscuit.", source_type="fact", score=1.0, token_count=12)]
    monkeypatch.setattr(memory_preparation, "HybridRetrievalOrchestrator", Search)
    session = database.SessionLocal()
    session.add(MemorySlot(slot_name="user_preferences", content="Answer in short sentences.", is_active=True, scope_tier="global", updated_by="user"))
    session.commit()
    yield SimpleNamespace(client=TestClient(app, base_url="http://localhost:8000"), db=session, said=said, asked_for=asked_for)
    session.close()
    server.should_exit = True
    thread.join(5)
    model.user_middleware.clear()
    model.middleware_stack = None


def test_the_memory_is_the_same_as_ice_gives_its_own_answer(ice):
    chat = str(uuid.uuid4())
    got = ice.client.post("/memory/recall", json=dict(conversation_id=chat, message="What is my cat called?")).json()
    assert got["conversation_id"] == chat and got["private"] is False
    assert [m["text"] for m in got["memories"]] == ["[2026-05-03] My cat is called Biscuit."]
    assert "Answer in short sentences." in got["text"] and "Biscuit" in got["text"]
    assert "What is my cat called?" not in got["text"] and "Think step-by-step" not in got["text"]
    budget = ice.asked_for["budget"]
    ice.client.post("/v1/chat/completions", headers={"X-ICE-Conversation-ID": chat}, json=dict(model="slow", messages=[dict(role="user", content="What is my cat called?")]))
    sent = "\n\n".join(m["content"] for m in ice.said[-1]["messages"])
    body = got["text"].split("\n\n", 1)[1].split("Current date and time")[0].strip()
    standing, found = body.split("=== RETRIEVED CONTEXT ===")
    assert standing.strip() in sent and found.strip() in sent and ice.asked_for["budget"] == budget


def test_recalling_keeps_no_exchange_and_does_not_touch_an_answer_being_written(ice):
    from src.api import stopping
    chat = uuid.uuid4()
    running = stopping.answering(chat)
    ice.client.post("/memory/recall", json=dict(conversation_id=str(chat), message="/remember this"))
    assert ice.db.query(EpisodicMemory).count() == 0
    assert stopping.stop(chat) and running.is_set()


def test_a_smaller_memory_can_be_asked_for(ice):
    ice.client.post("/memory/recall", json=dict(conversation_id="x", message="hi", memory_tokens=2000))
    assert ice.asked_for["budget"] == 2000


def test_a_finished_exchange_is_kept_once(ice):
    done = dict(conversation_id="run-7", id="turn-1", message="My gate code is 4417.", answer="Noted.", model="pi", memories=[{"text": "x"}])
    first = ice.client.post("/memory/keep", json=done).json()
    again = ice.client.post("/memory/keep", json=done).json()
    assert first["already_kept"] is False and again == {"id": first["id"], "already_kept": True}
    row = ice.db.query(EpisodicMemory).one()
    assert row.raw_text == "User: My gate code is 4417.\n\nAssistant: Noted." and row.memories_used == [{"text": "x"}] and row.is_private is False
    ice.client.post("/memory/keep", json={**done, "id": "turn-2"})
    assert ice.db.query(EpisodicMemory).count() == 2 and ice.db.query(Conversation).count() == 1


def test_an_incognito_chat_stays_private(ice):
    chat = Conversation(memory_scope_type="none")
    ice.db.add(chat)
    ice.db.commit()
    assert ice.client.post("/memory/recall", json=dict(conversation_id=str(chat.id), message="hi")).json()["private"] is True
    ice.client.post("/memory/keep", json=dict(conversation_id=str(chat.id), id="1", message="a secret", answer="ok"))
    assert ice.db.query(EpisodicMemory).one().is_private is True


@pytest.mark.parametrize("wrong", [dict(message=" "), dict(answer=""), dict(conversation_id=""), dict(id="")])
def test_an_incomplete_exchange_is_refused(ice, wrong):
    assert ice.client.post("/memory/keep", json={**dict(conversation_id="c", id="1", message="a", answer="b"), **wrong}).status_code == 422
