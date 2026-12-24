"""Models on other servers: a service that wants a key, and servers at home, over real connections. Run inside disposable_database.py."""
import json
import logging
import stat
import time
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import text

from src.api.config import settings
from src.memory.models import Conversation
from src.services import providers
from src.services.errors import ValidationError
from tests.smoke.test_stopping import ice, serve, stored  # noqa: F401

KEY = "sk-test-0123456789abcdef-WXYZ"
service = FastAPI()
got = {}


def _open(request):
    return got.get("open_list") or request.headers.get("authorization") == f"Bearer {KEY}"


@service.get("/v1/models")
async def models(request: Request):
    if not _open(request):
        return JSONResponse({"error": {"message": f"Incorrect API key provided: {request.headers.get('authorization')}"}}, 401)
    return {"data": [{"id": "big/one", "context_length": 64000}, {"id": "plain"},
                     {"id": "painter", "architecture": {"output_modalities": ["image"]}}]}


@service.post("/v1/chat/completions")
async def answer(request: Request):
    got["body"], got["auth"] = await request.json(), request.headers.get("authorization")
    status = got.get("status", 200)
    pictured = isinstance(got["body"]["messages"][-1]["content"], list)
    got.setdefault("pictured", []).append(pictured)
    if pictured and got.get("no_pictures"):
        return JSONResponse({"error": {"message": "this model takes no image input"}}, got["no_pictures"])
    if status != 200:
        return JSONResponse({"error": {"message": f"your key {got['auth']} is bad", "code": "x"}}, status)

    async def words():
        yield 'data: {"choices":[{"index":0,"delta":{"content":"From far "}}]}\n\n' if not got.get("broken") else ": wait\n\n"
        if got.get("broken"):
            yield 'data: {"error":{"code":502,"message":"upstream ' + KEY + '"}}\n\n'
        yield 'data: {"choices":[{"index":0,"delta":{"content":"away."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    return StreamingResponse(words(), media_type="text/event-stream")


@pytest.fixture
def world(ice, tmp_path, monkeypatch):
    got.clear()
    monkeypatch.setattr(providers, "KEYS", tmp_path / "keys" / "model_keys.json")
    server, thread, address = serve(service)
    yield SimpleNamespace(ice=ice[0], session=ice[1], address=address, http=httpx.Client(base_url=ice[0], timeout=20))
    settings.answer_model = ""
    server.should_exit = True
    thread.join(5)


def add(world, **more):
    return world.http.post("/providers", json={"url": world.address, "name": "far", "key": KEY, **more})


def ask(world, model="far/big/one", chat=None, **more):
    return world.http.post("/v1/chat/completions", headers={"X-ICE-Conversation-ID": str(chat or uuid.uuid4())},
                           json={"model": model, "messages": [{"role": "user", "content": "My gate code is 4417. Tell me a story."}], **more})


def said(answer):
    return answer.json()["choices"][0]["message"]["content"]


def test_it_answers_is_remembered_and_the_key_is_nowhere(world, capfd, caplog, tmp_path, monkeypatch):
    from src.memory import backup
    caplog.set_level(logging.DEBUG)
    shown = add(world).json()
    assert [m["id"] for m in shown["models"]] == ["far/big/one", "far/plain"] and shown["models"][0]["window"] == 64000
    assert shown["key"] == "…WXYZ" and shown["key_checked"] is True and shown["url"].endswith("/v1")
    chat = uuid.uuid4()
    assert said(ask(world, chat=chat)) == "From far away." and got["auth"] == f"Bearer {KEY}" and got["body"]["model"] == "big/one"
    assert "4417" in stored(world.session, chat)
    got["status"] = 401
    refused = ask(world)
    assert refused.status_code == 502 and "far refused the key" in refused.text
    got.update(status=200, broken=True)
    assert "far has trouble" in ask(world).text
    # everything ICE wrote or said: every table, the logs, its answers, a backup's settings
    with world.session() as db:
        tables = [r[0] for r in db.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"))]
        kept = " ".join(str(db.execute(text(f'SELECT string_agg(to_jsonb(t)::text, \' \') FROM "{t}" t')).scalar()) for t in tables)
    (tmp_path / ".env").write_text(f"OPENROUTER_API_KEY={KEY}\nexport HF_TOKEN='{KEY}'\nBACKGROUND_HOURS=22:00-07:00\n")
    monkeypatch.setattr(backup, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(backup, "snapshot_db", lambda out, **_k: out.write_text(""))
    monkeypatch.setattr(backup, "_backup_info", lambda *_a: {})
    import tarfile
    with tarfile.open(backup.run_backup(tmp_path / "out")) as tar:
        env = tar.extractfile(next(m for m in tar.getmembers() if m.name.endswith("env.snapshot"))).read().decode()
        assert not any("model_keys" in m.name for m in tar.getmembers())
    assert "BACKGROUND_HOURS=22:00-07:00" in env and "HF_TOKEN=\n" in env
    out = capfd.readouterr()
    everything = " ".join([kept, env, out.out, out.err, caplog.text, refused.text, world.http.get("/providers").text, world.http.get("/v1/models").text])
    assert "far" in kept and "provider_added" in everything and KEY not in everything
    assert stat.S_IMODE(providers.KEYS.stat().st_mode) == 0o600 and KEY in providers.KEYS.read_text()
    assert "WXYZ" not in repr(providers.find(world.session(), "far/plain"))


def test_no_other_model_answers_in_its_name_and_the_choice_can_be_left_to_it(world):
    add(world)
    got["status"] = 429
    refused = ask(world)
    assert "too many requests" in refused.text and "word0" not in refused.text
    got["status"] = 200
    assert said(ask(world, "ice-proxy")).startswith("word0")              # not asked for by name: ICE's own Ollama
    assert world.http.put("/settings/answer_model", json={"value": "far/plain"}).json()["value"] == "far/plain"
    assert said(ask(world, "ice-proxy")) == "From far away." and got["body"]["model"] == "plain"
    assert world.http.delete("/providers/far").json() == {"removed": "far"}
    assert settings.answer_model == "" and world.http.get("/providers").json() == [] and KEY not in providers.KEYS.read_text()


def test_the_person_is_told_where_it_goes(world, monkeypatch):
    add(world)
    assert next(m for m in world.http.get("/v1/models").json()["data"] if m["id"] == "far/plain")["where"] == providers.HERE
    monkeypatch.setattr(providers, "where", lambda _url: providers.ONLINE)
    shown = world.http.get("/providers").json()[0]
    assert shown["where"] == "online" and shown["leaves_your_network"] is True
    events = world.http.post("/v1/chat/completions", headers={"X-ICE-Conversation-ID": str(uuid.uuid4()), "X-ICE-Events": "1"},
                             json={"model": "far/plain", "stream": True, "messages": [{"role": "user", "content": "hello"}]}).text
    sent = json.loads(events.split("event: generating\ndata: ")[1].split("\n")[0])
    assert (sent["where"], sent["server"]) == ("online", "far")


def test_a_provider_may_be_kept_from_what_other_chats_hold(world, monkeypatch):
    from src.api import main, memory_preparation
    given = []
    real = memory_preparation.prepare_memory_context
    monkeypatch.setattr(main, "prepare_memory_context", lambda **k: given.append(k) or real(**k))
    add(world)
    chat = uuid.uuid4()
    ask(world, chat=chat)
    assert "conversation_ids" not in given[-1]["scope"]
    assert world.http.put("/providers/far", json={"memories": False}).json()["memories"] is False
    ask(world, chat=chat)
    assert given[-1]["scope"] == {"conversation_ids": [str(chat)]}
    with world.session() as db:
        assert db.get(Conversation, chat).memory_scope_type == "auto"      # the chat itself is as it was


def test_a_key_goes_only_where_it_was_meant_for(world):
    assert add(world, key="").json()["detail"] == "This server wants a key."
    assert add(world, key="sk-wrong").json()["detail"] == "The key was refused."
    for bad in ("sk-one\nX-Other: 1", "sk one"):
        refused = add(world, key=bad)
        assert refused.status_code == 400 and "sk" not in refused.text
    assert world.http.get("/providers").json() == [] and add(world).status_code == 200 and add(world).status_code == 400
    server, thread, elsewhere = serve(service)
    got["open_list"] = True
    assert world.http.put("/providers/far", json={"url": elsewhere}).json()["detail"] == "Give the key again with a new address."
    assert world.http.put("/providers/far", json={"url": elsewhere, "key": KEY}).json()["key_checked"] is False       # anyone sees that list
    server.should_exit = True
    thread.join(5)
    for url in ("http://93.184.216.34/v1", "https://me:pw@example.org/v1", "https://example.org/v1?key=1", "ftp://example.org", ""):
        with pytest.raises(ValidationError):
            providers._clean_url(url)
    assert providers._clean_url("openrouter") == providers.KNOWN["openrouter"]
    assert providers._clean_url("localhost:1234/v1/chat/completions/") == "http://localhost:1234/v1"
    settings.ollama_base_url, before = "http://host.docker.internal:11434", settings.ollama_base_url         # ICE in Docker
    assert providers._clean_url("localhost:1234") == "http://host.docker.internal:1234"
    settings.ollama_base_url = before


@pytest.mark.parametrize("host,place", [("http://localhost:1", "this computer"), ("http://127.0.0.1", "this computer"), ("http://192.168.1.5", "your network"),
                                        ("http://100.101.102.103", "your network"), ("https://93.184.216.34", "online"), ("https://no-such-host.invalid", "online"),
                                        ("http://host.docker.internal:1234", "this computer")])
def test_where_an_address_is(host, place):
    assert providers.where(host) == place


def test_servers_at_home_say_how_much_they_hold(world, monkeypatch):
    studio, llama, ollama = FastAPI(), FastAPI(), FastAPI()

    @studio.get("/api/v0/models")
    async def a():
        return {"data": [{"id": "loaded", "type": "llm", "state": "loaded", "max_context_length": 131072, "loaded_context_length": 20000},
                         {"id": "waiting", "type": "vlm", "state": "not-loaded", "max_context_length": 131072}, {"id": "vectors", "type": "embeddings"}]}

    @llama.get("/v1/models")
    async def b():
        return {"data": [{"id": "one.gguf", "meta": {"n_ctx_train": 131072}}]}

    @llama.get("/props")
    async def c():
        return {"default_generation_settings": {"n_ctx": 12288}}

    @ollama.get("/api/tags")
    async def d():
        return {"models": [{"name": "small:2b"}]}

    @ollama.post("/api/show")
    async def e():
        return {"model_info": {"tiny.context_length": 4096}}
    running = [serve(x) for x in (studio, llama, ollama)]
    seen = [providers.look(address) for _, _, address in running]
    assert [s["kind"] for s in seen] == ["lm-studio", "llama-cpp", "ollama"]
    assert seen[0]["models"] == {"loaded": 20000, "waiting": settings.unknown_window_home} and seen[1]["models"] == {"one.gguf": 12288}
    added = world.http.post("/providers", json={"url": running[2][2], "name": "attic"}).json()
    assert added["key"] is None and added["key_missing"] is False
    with world.session() as db:
        found = providers.find(db, "attic/small:2b")
        assert (found.native, found.window, found.model) == (True, 4096, "small:2b") and providers.find(db, "hf.co/x/y:Q4") is None
    world.http.put("/providers/attic", json={"windows": {"attic/small:2b": 2048}})
    for server, thread, _ in running:
        server.should_exit = True
        thread.join(5)
    with world.session() as db:                          # it is off now: the list stays, and what the person said holds
        kept = providers._all(db)
        kept["attic"]["seen_at"] = time.time() - 9999
        providers._save(db, kept)
        assert providers.find(db, "attic/small:2b").window == 2048
    assert "attic did not answer: it cannot be reached" in ask(world, "attic/small:2b").text


def test_a_cloud_model_in_ollama_counts_as_online(monkeypatch):
    from src.model_registry import runtime_probe
    monkeypatch.setattr(runtime_probe, "observed_context_window", lambda name: {"remote": name.endswith("cloud")})
    assert runtime_probe.where_it_runs("big:cloud", "http://localhost:11434") == "online"
    assert runtime_probe.where_it_runs("small", "http://localhost:11434") == "this computer"


@pytest.mark.parametrize("status", [400, 500])
def test_pictures_go_to_it_and_one_that_refuses_them_gets_words_from_then_on(world, monkeypatch, status):
    from src.api import pictures
    from src.services import attachments
    from tests.smoke.test_media import B64
    pictures.blind.clear()
    monkeypatch.setattr(attachments, "read", lambda _f: "A tabby cat.")
    add(world)
    question = [{"role": "user", "content": [{"type": "text", "text": "Who is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + B64}}]}]
    assert said(ask(world, messages=question)) == "From far away." and got["body"]["messages"][-1]["content"][1]["type"] == "image_url"
    got.update(no_pictures=status, pictured=[])
    words = []
    for _ in range(2):
        assert said(ask(world, messages=question)) == "From far away."
        words.append(got["body"]["messages"][-1]["content"])
    assert got["pictured"] == [True, False, False] and "A tabby cat." in words[0]           # refused once, and not tried again
