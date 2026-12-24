"""Answers side by side, and background work that steps aside for them: over real connections, with a slow model in a server of its own."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.api import foreground_transport, main
from src.workers import bg_native_transport, runtime as rt
from src.workers.bg_client_factory import get_bg_client, local_model_call
from tests.smoke.test_stopping import ice, seen, serve  # noqa: F401  (a fixture)

model = FastAPI()
calls = []
loaded = []


@model.post("/api/chat")
async def background_model(request: Request):
    body = await request.json()
    calls.append("began")
    for _ in range(20):
        await asyncio.sleep(0.05)
        if await request.is_disconnected():
            calls.append("cut")
            return {}
    calls.append("done")
    return {"message": {"content": body["messages"][0]["content"].upper()}, "done": True, "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 2}


@model.get("/api/ps")
async def ps():
    return {"models": [{"name": n} for n in loaded]}


@model.post("/api/generate")
async def load(request: Request):
    calls.append(await request.json())
    return {}


@pytest.fixture
def job(monkeypatch):
    """Runs a function as a job of the runtime, in a thread; and the runtime."""
    calls.clear()
    loaded.clear()
    server, thread, url = serve(model)
    monkeypatch.setattr(rt.settings, "ollama_base_url", url)
    monkeypatch.setattr(rt.settings, "background_model_mode", "shared")
    monkeypatch.setattr(bg_native_transport, "model_maximum", lambda _m: 8192)
    runtime = rt.MaintenanceRuntime()
    runtime._db_factory = None
    monkeypatch.setattr(rt, "_active_runtime", runtime)
    out = {}

    def run(work):
        def body():
            mark = rt._in_job.set(True)
            try:
                out["result"] = work()
            except BaseException as exc:
                out["result"] = exc
            finally:
                rt._in_job.reset(mark)
        t = threading.Thread(target=body)
        t.start()
        return t
    yield run, runtime, out
    server.should_exit = True
    thread.join(timeout=5)


def ask(words="hello"):
    return get_bg_client().chat.completions.create(model="small", max_tokens=5, messages=[{"role": "user", "content": words}]).choices[0].message.content


def until(what, seconds=5):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_a_call_steps_aside_for_a_message_and_is_made_again(job):
    run, runtime, out = job
    t = run(ask)
    until(lambda: "began" in calls)
    runtime.message_arrived()
    until(lambda: "cut" in calls, 1.5)                    # the model is free at once, not when the call is done
    time.sleep(0.5)
    assert calls == ["began", "cut"]                     # and stays free while the answer is made
    with local_model_call("small"):                      # a picture in the message may need that same model
        pass
    runtime.generation_started()
    runtime.message_prepared()
    runtime.generation_finished()
    t.join(timeout=8)
    assert out["result"] == "HELLO" and calls == ["began", "cut", "began", "done"]


def test_a_call_for_the_message_itself_does_not_wait_for_it(job):
    _, runtime, _ = job
    runtime.message_arrived()
    assert ask() == "HELLO" and calls == ["began", "done"]


def test_work_that_waited_too_long_is_not_put_off_again(job):
    run, runtime, out = job
    runtime._overdue_running = 1
    runtime.generation_started()
    run(ask).join(timeout=8)
    assert out["result"] == "HELLO"


@pytest.mark.parametrize("why", ["others wait for a row", "ICE is stopping"])
def test_it_stands_down_altogether_when_waiting_would_do_harm(job, why, monkeypatch):
    run, runtime, out = job
    runtime.generation_started()
    if why == "ICE is stopping":
        runtime._stopping = True
    else:
        monkeypatch.setattr(runtime, "_holds_someone_up", lambda: True)

    def careless():                                      # as many workers are written
        try:
            return ask()
        except Exception:
            return "a default"
    run(careless).join(timeout=8)
    assert isinstance(out["result"], rt.JobYielded) and not calls


def test_who_waits_for_a_row_is_seen(empty_replay_database):
    from src.api.db import SessionLocal
    runtime = rt.MaintenanceRuntime()
    runtime._db_factory = SessionLocal
    with SessionLocal() as holds, SessionLocal() as waits:
        holds.execute(text("SELECT pg_advisory_xact_lock(77)"))
        assert not runtime._holds_someone_up()
        t = threading.Thread(target=lambda: waits.execute(text("SELECT pg_advisory_xact_lock(77)")))
        t.start()
        until(runtime._holds_someone_up)
        holds.rollback()
        t.join(timeout=5)


def test_the_answering_model_is_loaded_ahead_only_when_it_is_not_there(job):
    asyncio.run(foreground_transport.load_ahead("big", 100_000))
    assert calls == [{"model": "big", "options": {"num_ctx": rt.settings.bg_num_ctx_floor}}]
    loaded.append("big:latest")
    asyncio.run(foreground_transport.load_ahead("big", 100_000))
    assert len(calls) == 1


def test_thinking_can_be_left_out(monkeypatch):
    def body(**k):
        return foreground_transport.build_generation_request("m", [], 10, 4096, "http://x", True, **k).body
    assert "think" not in body() and body(think=False)["think"] is False
    monkeypatch.setattr(main.settings, "answer_thinking", False)
    assert body()["think"] is False


def test_two_chats_are_answered_side_by_side_and_no_query_holds_up_the_others(ice):  # noqa: F811
    url, _ = ice
    seen["reading"] = 0.3
    on_loop = []

    def watch(_conn, _cur, statement, *_):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        on_loop.append(statement[:120])
    event.listen(Engine, "before_cursor_execute", watch)

    async def chat(client, n, wait):
        await asyncio.sleep(wait)
        words, told = [], []
        async with client.stream("POST", f"{url}/v1/chat/completions", headers={"X-ICE-Events": "1", "X-ICE-Conversation-ID": f"side-{n}"},
                                 json={"model": "m", "stream": True, "messages": [{"role": "user", "content": f"question {n}"}]}) as r:
            async for line in r.aiter_lines():
                if line == "event: waiting":
                    told.append(time.monotonic())
                if '"content"' in line:
                    words.append(time.monotonic())
        return SimpleNamespace(words=words, told=told)

    async def both():
        async with httpx.AsyncClient(timeout=60) as client:
            return await asyncio.gather(chat(client, 1, 0), chat(client, 2, 1.5))
    try:
        one, two = asyncio.run(both())
    finally:
        event.remove(Engine, "before_cursor_execute", watch)
    assert len(one.words) == len(two.words) == 200
    assert two.words[0] < one.words[-1]
    assert not one.told and two.told                     # the second is told that another is being written
    assert main._writing == 0
    assert on_loop == []


def test_thinking_reaches_the_app_beside_the_answer():
    line = json.dumps({"message": {"role": "assistant", "thinking": "hm", "content": ""}, "done": False}) + "\n" + \
        json.dumps({"message": {"role": "assistant", "content": "Yes."}, "done": True, "done_reason": "stop", "prompt_eval_count": 1, "eval_count": 1})

    async def got():
        spec = foreground_transport.build_generation_request("m", [], 1, 4096, "http://x", True)
        return "".join([c async for c in foreground_transport.stream_generation_response(httpx.Response(200, text=line), spec, {})])
    stream = asyncio.run(got())
    assert '"reasoning_content": "hm"' in stream and main._parse_sse_text(stream)[0] == "Yes."
