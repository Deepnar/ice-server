"""Stopping an answer, over real connections: ICE in one server, a slow model in another."""
import asyncio
import json
import threading
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from src.api import main, memory_preparation, stopping
from src.classifier.schemas import ClassificationResult
from src.memory.models import EpisodicMemory

model = FastAPI()
seen = {}


@model.post("/api/chat")
async def slow_model():
    async def words():
        try:
            await asyncio.sleep(seen["reading"])
            for n in range(200):
                yield json.dumps({"message": {"role": "assistant", "content": f"word{n} "}, "done": False}) + "\n"
                seen["words"] = n
                await asyncio.sleep(0.05)
            yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"}) + "\n"
        finally:
            seen["ended_after"] = time.monotonic() - seen["began"]
    seen["began"] = time.monotonic()
    return StreamingResponse(words(), media_type="application/x-ndjson")


def serve(app):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, lifespan="off", log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.02)
    return server, thread, f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"


@pytest.fixture
def ice(empty_replay_database, monkeypatch):
    from src.api import db as database
    seen.clear()
    seen["reading"] = 0
    model_server, model_thread, model_url = serve(model)
    monkeypatch.setattr(main.settings, "ollama_base_url", model_url)
    monkeypatch.setattr(main.settings, "memory_source_gate_enabled", False)
    monkeypatch.setattr(main, "core", None)
    monkeypatch.setattr(main, "SessionLocal", database.SessionLocal)
    monkeypatch.setattr(main, "classifier", SimpleNamespace(classify=lambda *_a, **_k: ClassificationResult([], [], "Zero_Shot", [], 0.99, p_ltm=0.01),
                                                            embedder=SimpleNamespace(encode=lambda *_a, **_k: [1.0] + [0.0] * 1023)))
    monkeypatch.setattr(main, "decide_memory_retrieval", lambda *_a, **_k: SimpleNamespace(retrieve=False, breakdown={}))
    for name in ("get_model_context_window", "serving_window"):
        monkeypatch.setattr(main, name, lambda *_a: 8192)
    monkeypatch.setattr(main, "log_window_truth", lambda *_a: None)
    monkeypatch.setattr(main, "record_graph_access", lambda *_a, **_k: None)
    ledger = SimpleNamespace(fits=lambda: True, log=lambda _log: None)
    monkeypatch.setattr(memory_preparation, "assemble_budgeted_prompt", lambda **_k: SimpleNamespace(
        messages=[{"role": "user", "content": "hi"}], ledger=ledger, removed=[], item_counts={"slots": 0, "bookmarks": 0}))
    server, thread, url = serve(main.app)
    yield url, database.SessionLocal
    for s, t in ((server, thread), (model_server, model_thread)):
        s.should_exit = True
        t.join(5)


def ask(url, chat, **more):
    return dict(method="POST", url=url + "/v1/chat/completions", headers={"X-ICE-Conversation-ID": str(chat)}, timeout=20,
                json={"model": "slow", "messages": [{"role": "user", "content": "My gate code is 4417. Tell me a story."}], **more})


def stored(session, chat, wait=4.0):
    until = time.monotonic() + wait
    while time.monotonic() < until:
        with session() as db:
            row = db.query(EpisodicMemory).filter_by(conversation_id=chat).one_or_none()
            if row is not None:
                return row.raw_text
        time.sleep(0.05)
    return None


def test_asking_to_stop_ends_the_answer_and_keeps_what_was_said(ice):
    url, session = ice
    chat, said = uuid.uuid4(), ""
    with httpx.stream(**ask(url, chat, stream=True)) as answer:
        for line in answer.iter_lines():
            said += line
            if "word3 " in line:
                assert httpx.post(f"{url}/chats/{chat}/stop").json() == {"stopped": True}
    assert said.endswith("data: [DONE]") and "word60 " not in said
    kept = stored(session, chat)
    assert kept.startswith("User: My gate code is 4417.") and "word3 " in kept and "word60 " not in kept
    assert seen["ended_after"] < 4                          # the model stopped working too
    assert httpx.post(f"{url}/chats/{chat}/stop").json() == {"stopped": False}


def test_an_app_that_closes_the_connection_stops_it_as_well(ice):
    url, session = ice
    chat = uuid.uuid4()
    with httpx.stream(**ask(url, chat, stream=True)) as answer:
        for line in answer.iter_lines():
            if "word3 " in line:
                break
    kept = stored(session, chat)
    assert kept and "4417" in kept and "word3 " in kept and "word60 " not in kept
    assert seen["ended_after"] < 4


def test_an_answer_not_streamed_can_be_stopped(ice):
    url, session = ice
    chat = uuid.uuid4()

    def stop():
        while seen.get("words", 0) < 5:
            time.sleep(0.02)
        httpx.post(f"{url}/chats/{chat}/stop")
    threading.Thread(target=stop, daemon=True).start()
    answer = httpx.request(**ask(url, chat)).json()["choices"][0]["message"]["content"]
    assert answer.startswith("word0 ") and "word60 " not in answer
    assert "4417" in stored(session, chat)


def test_stopped_before_the_first_word_nothing_is_kept(ice):
    url, session = ice
    seen["reading"] = 5
    chat = uuid.uuid4()
    threading.Timer(0.5, lambda: httpx.post(f"{url}/chats/{chat}/stop")).start()
    began = time.monotonic()
    httpx.request(**ask(url, chat))
    assert time.monotonic() - began < 3 and stored(session, chat, 0.7) is None


def test_a_whole_answer_is_passed_on_unchanged():
    async def run():
        async def three():
            for n in range(3):
                yield str(n)
        chat = uuid.uuid4()
        event = stopping.answering(chat)
        got = [c async for c in stopping.until_stopped(three(), event)]
        stopping.finished(chat, event)
        return got, stopping.stop(chat)
    assert asyncio.run(run()) == (["0", "1", "2"], False)
