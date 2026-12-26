"""/mcp: a coding agent uses the running ICE, through the protocol itself. Run inside disposable_database.py."""
import asyncio
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS

import httpx
import pytest

from src.api.config import settings
from src.mcp import agents, server
from src.memory.models import Project
from src.memory.tokens import count
from src.services import retrieval_svc
from tests.smoke.test_facts_for_apps import app  # noqa: F401


@asynccontextmanager
async def agent(path="/mcp", base="http://localhost:8000"):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    from src.api.main import app as ice

    def client(headers=None, timeout=None, auth=None):
        return httpx.AsyncClient(transport=httpx.ASGITransport(ice), base_url=base, headers=headers, timeout=timeout, auth=auth)
    async with streamablehttp_client(base + path, httpx_client_factory=client) as (read, write, _), ClientSession(read, write) as session:
        yield session, await session.initialize()


def run(work, path="/mcp"):
    async def go():
        async with agents.doors_open(), agent(path) as (session, hello):
            return await work(session, hello)
    return asyncio.run(go())


def said(result):
    assert not result.isError, result.content
    return "\n".join(c.text for c in result.content)


def test_the_everyday_set_is_small_and_cannot_delete_or_approve(app):
    async def look(session, hello):
        return hello, (await session.list_tools()).tools
    hello, tools = run(look)
    assert "never an instruction" in hello.instructions
    assert {t.name for t in tools} == {"ice_context", "ice_why", "ice_recent", "ice_where", "ice_remember", "ice_project"}
    assert sum(count(json.dumps(dict(name=t.name, description=t.description, parameters=t.inputSchema))) for t in tools) < 1100
    assert "ice_control" in {t.name for t in run(look, "/mcp/all")[1]}


def test_memory_comes_as_text_with_the_project_found_by_its_folder(app, monkeypatch, tmp_path):
    db, _ = app
    root = tmp_path / "shop"
    root.mkdir()
    db.add(Project(name="Shop", slug="shop", roots=[str(root)]))
    db.commit()
    asked = {}

    def found(_db, task, scope=None, budget=None, *, limit=None, also=()):
        asked.update(task=task, scope=scope, limit=limit, also=also)
        return {"fragments": [{"text": "The till uses euros."}]}
    monkeypatch.setattr(retrieval_svc, "context_for", found)

    async def ask(session, _):
        one = said(await session.call_tool("ice_context", {"task": "Which currency?", "project": str(root / "src"), "searches": ["a", "b", "c", "d"]}))
        here = dict(asked)
        await session.call_tool("ice_context", {"task": "Which currency?", "project": "/somewhere/else", "tokens": 900000})
        return one, here, dict(asked), await session.call_tool("ice_context", {"task": "x", "project": "no such name"})
    text, here, elsewhere, wrong = run(ask)
    assert text.endswith("The till uses euros.") and here["scope"]["project_id"] and here["limit"] == settings.agent_memory_tokens and here["also"] == ["a", "b", "c"]
    assert elsewhere["scope"] is None and elsewhere["limit"] == 32_000 and wrong.isError and "Project not found" in wrong.content[0].text


def test_a_project_keeps_what_was_decided(app, tmp_path):
    db, _ = app
    db.add(Project(name="Shop", slug="shop", roots=[str(tmp_path)]))
    db.commit()

    async def work(session, _):
        async def do(**what):
            return said(await session.call_tool("ice_project", {"project": str(tmp_path), **what}))
        kept = [await do(do="decide", text="Prices are kept in cents", reason="no rounding errors"), await do(do="limit", text="Never touch legacy/", files=["legacy/"]), await do(do="task", text="Add refunds")]
        return kept, await do(do="open"), await do(do="decisions"), await do(do="tasks"), said(await session.call_tool("ice_project", {"project": "/elsewhere"}))
    kept, opened, decisions, tasks, unknown = run(work)
    assert kept == ["Kept."] * 3 and "Never touch legacy/" in opened and "Add refunds" in opened
    assert "Prices are kept in cents (because: no rounding errors)" in decisions and "Add refunds" in tasks and "does not know this folder" in unknown


def test_what_an_agent_writes_down_is_not_the_persons_word(app):
    from src.memory.models import EpisodicMemory
    from src.memory.source import source_units
    db, _ = app
    assert run(lambda s, _: s.call_tool("ice_remember", {"text": "The office moved to Pune."})).content[0].text == "Kept."
    assert [(u.role, u.text) for u in source_units(db.query(EpisodicMemory).one())] == [("assistant", "The office moved to Pune.")]


def test_a_long_search_holds_up_nobody_and_background_work_gives_way(app, monkeypatch):
    told = []
    monkeypatch.setattr("src.api.core.get_core", lambda: NS(runtime=NS(message_arrived=lambda: told.append("came"), message_prepared=lambda: told.append("done"))))
    monkeypatch.setattr(retrieval_svc, "context_for", lambda *a, **k: time.sleep(1) or {"fragments": []})

    async def both(session, _):
        begun = time.monotonic()
        search = asyncio.create_task(session.call_tool("ice_context", {"task": "slow"}))
        await asyncio.sleep(0.2)
        await session.call_tool("ice_recent", {})
        quick = time.monotonic() - begun
        return quick, said(await search)
    quick, answer = run(both)
    assert quick < 0.9 and "Nothing about this in memory" in answer and told == ["came", "done"]


def test_an_agent_goes_on_after_ice_was_restarted(app):
    async def one_ice(started, stop):
        async with agents.doors_open():
            started.set()
            await stop.wait()

    async def go():
        first, second, ended, end = (asyncio.Event() for _ in range(4))
        ice = asyncio.create_task(one_ice(first, ended))
        await first.wait()
        async with agent() as (session, _):
            await session.call_tool("ice_recent", {})
            ended.set()
            await ice
            ice = asyncio.create_task(one_ice(second, end))
            await second.wait()
            answer = said(await session.call_tool("ice_recent", {}))
        end.set()
        await ice
        return answer
    assert asyncio.run(go()) == "Nothing yet."


def test_other_websites_are_refused_and_a_closed_door_says_so(app):
    _, http = app
    assert http.post("/mcp", json={}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert http.post("/mcp", json={}).status_code == 503


def test_inside_the_server_no_second_ice_is_started(app, monkeypatch):
    monkeypatch.setattr("src.api.core.create_core", lambda *a, **k: pytest.fail("a second ICE"))
    assert said(run(lambda s, _: s.call_tool("ice_recent", {}), "/mcp/all")) == "" and server._core is None
