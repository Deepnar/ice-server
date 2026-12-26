"""One list of commands for every app, and one way to ask before doing. Run inside disposable_database.py."""
import uuid

import pytest

from src.api import chat_commands
from src.memory.models import CodexFact, Conversation, EpisodicMemory, MemorySlot, ReviewQueue
from tests.smoke.test_facts_for_apps import app, chat, learn  # noqa: F401
from tests.smoke.test_memory_for_agents import ice  # noqa: F401

# Commands of the two projects ICE's apps are built on: theirs win, so ICE's may not have the same name.
T3_CODE = {"model", "plan", "default", "secret", "side", "btw", "fork", "clear"}
PI = {"settings", "model", "tree", "thinking", "scoped-models", "export", "import", "share", "bug", "copy", "name", "session", "changelog", "hotkeys", "fork", "clone",
      "trust", "login", "logout", "new", "compact", "resume", "reload", "quit"}


@pytest.mark.parametrize("message", ["/home/me/app.py fails, why?", "/etc/hosts", "/* a comment */ int x;", "// todo\nfix it", "/", "/ hello", "/9j/4AAQSk", "hello /tasks", "/r/python is nice", "/v1.2 is out"])
def test_a_path_or_code_is_a_message_not_a_command(message):
    assert not chat_commands.is_command(message)


def test_the_names_are_free_in_t3_code_and_pi_and_fit_their_lists():
    names = [n for c in chat_commands.COMMANDS for n in (c.name, *c.old)]
    assert len(names) == len(set(names)) and not set(names) & (T3_CODE | PI)
    assert all(c.about and not c.about.endswith(".") and len(c.about) < 80 and c.group in chat_commands.GROUPS for c in chat_commands.COMMANDS)
    assert chat_commands._match("/ice tasks buy felt") == chat_commands._match("/ice-tasks buy felt") == ("tasks", "buy felt", "")


@pytest.fixture
def say(app, monkeypatch):
    from types import SimpleNamespace

    from src.services import conversations
    db, http = app
    monkeypatch.setattr(conversations, "_forget_embedder", lambda: SimpleNamespace(encode=lambda *_a, **_k: [1.0] + [0.0] * 1023))
    chat_commands._WAITING.clear()
    here = str(chat(db, "here").id)

    def run(text, where=here):
        got = http.post("/commands", json={"chat_id": where, "text": text})
        assert got.status_code == 200, got.text
        db.expire_all()
        return got.json()
    run.db, run.http, run.here = db, http, here
    yield run
    chat_commands._WAITING.clear()


def test_the_list_an_app_shows(say):
    rows = {c["name"]: c for c in say.http.get("/commands", params={"chat_id": say.here}).json()}
    assert rows["tasks"]["available"] is False and "no project" in rows["tasks"]["why_not"] and rows["remember"]["available"] is True
    assert rows["remember"]["input"] == {"hint": "what to remember"} and "input" not in rows["bookmark"]
    assert [c["value"] for c in say.http.get("/commands/uses/choices", params={"typed": "pr"}).json()] == ["project", "private"]
    assert say.http.get("/commands/nope/choices").status_code == 404
    shown = say("/help")["text"]
    assert all(f"`/{name}" in shown for name in rows)
    assert say("/tsks")["outcome"] == "unknown" and "`/tasks`" in say("/tsks")["text"]
    assert say.http.post("/commands", json={"chat_id": say.here, "text": "/etc/hosts"}).status_code == 400


def test_a_project_its_tasks_and_decisions(say, monkeypatch):
    monkeypatch.setattr("src.workers.fact_extractor._ask_many", lambda earlier, newer: [dict(same_information=False, both_can_be_true=False, same_item=True) for _ in earlier])
    assert say("/tasks")["outcome"] == "refused"
    asked = say("/project Garden shed")
    assert asked["outcome"] == "asked" and "Garden shed" in asked["ask"]["question"] and say.http.get("/projects").json() == []
    assert "in **Garden shed** now" in say("/yes")["text"] and say("/yes")["outcome"] == "refused"
    for title in ("buy felt", "paint door", "fix roof"):
        assert say(f"/tasks {title}")["outcome"] == "done"
    assert say("/tasks start 2")["text"] == "Started: paint door" and "1. buy felt\n2. paint door (started)\n3. fix roof" in say("/tasks")["text"]
    assert say("/tasks done 1")["text"] == "Done: buy felt" and say("/tasks done 9")["outcome"] == "refused"
    assert [c["label"] for c in say.http.get("/commands/tasks/choices", params={"chat_id": say.here}).json()] == ["paint door", "fix roof"]
    assert (got := say("/decisions felt, not shingles\nit is lighter"))["outcome"] == "done", got
    asked = say("/rules never cut the oak")           # the test's encoder finds every sentence alike
    assert asked["ask"]["question"] == "Do both still hold?" and "felt, not shingles" in asked["text"] and say("/decisions")["text"] == "None yet."
    assert "is back" in say("/yes")["text"]
    assert "felt, not shingles — it is lighter" in say("/decisions")["text"] and "oak" not in say("/decisions")["text"] and "oak" in say("/rules")["text"]
    assert say("/goal dry by June")["outcome"] == "done" and "dry by June" in say("/project")["text"] and "2 open tasks" in say("/project")["text"]
    assert say("/project none")["outcome"] == "done" and say("/tasks")["outcome"] == "refused"


def test_forgetting_deletes_only_what_was_chosen(say):
    db = say.db
    for name, sentence in (("one", "My gate code is 4417."), ("two", "I like the sea."), ("three", "My bike is blue.")):
        learn(db, chat(db, name), sentence)
    db.query(EpisodicMemory).update({"embedding": [1.0] + [0.0] * 1023})
    db.commit()
    before = db.query(EpisodicMemory).count()
    asked = say("/forget gate code")
    options = asked["ask"]["options"]
    assert asked["outcome"] == "asked" and len(options) >= 3 and db.query(EpisodicMemory).count() == before
    assert say("/yes")["outcome"] == "refused" and say("/yes 99")["outcome"] == "refused" and db.query(EpisodicMemory).count() == before
    number = next(o["value"] for o in options if "4417" in o["label"] and o["label"].startswith("exchange"))
    assert say(f"/yes {number}")["outcome"] == "done"
    left = " ".join(r[0] for r in db.query(EpisodicMemory.raw_text))
    assert "4417" not in left and "sea" in left and "bike" in left
    assert not db.query(CodexFact).filter(CodexFact.text.contains("4417"), CodexFact.valid_until.is_(None)).count()
    say("/forget the sea")
    assert say("/no")["text"] == "Nothing was changed." and db.query(EpisodicMemory).filter(EpisodicMemory.raw_text.contains("sea")).count() == 1
    assert db.query(ReviewQueue).filter_by(status="pending").count() == 0 and say("/yes all")["outcome"] == "refused"


def test_telling_it_things(say):
    assert say("/remember my sister is called Ada")["outcome"] == "done"
    assert say.db.query(EpisodicMemory).filter(EpisodicMemory.raw_text == "my sister is called Ada").one().is_bookmarked
    assert say.db.query(MemorySlot).count() == 0                                  # found when it fits, not in every prompt
    say("/always answer in short sentences")
    say("/always this chat is about boats @chat")
    assert {(s.scope_tier, s.slot_name) for s in say.db.query(MemorySlot)} == {("global", "user_preferences"), ("conversation", "conversation_focus")}
    assert "short sentences" in say("/notes")["text"] and "short sentences" not in say("/notes chat")["text"] and "boats" in say("/slots chat")["text"]
    learn(say.db, chat(say.db, "x"), "The boat is called Mira.")
    assert "Mira" in say("/knows boat")["text"] and "No fact" in say("/knows submarine")["text"]


def test_what_is_told_in_a_project_belongs_to_that_project(say):
    from src.services.bookmarks import notes_chat
    from src.services.scoping import resolve_retrieval_scope
    say("/project Shed")
    say("/yes")
    here = say.db.get(Conversation, uuid.UUID(say.here))
    assert "in this project" in say("/remember the shed key hangs behind the clock")["text"]
    say("/remember the shed is four metres long")
    notes = notes_chat(here.project_id)
    assert {c for c, in say.db.query(EpisodicMemory.conversation_id)} == {notes} != {notes_chat()}      # one chat of notes for the project
    assert say.db.get(Conversation, notes).project_id == here.project_id == uuid.UUID(str(resolve_retrieval_scope(say.db, here)["project_id"]))
    say("/uses this-chat")
    assert "does not use" in say("/remember I like tea")["text"]
    assert say.db.query(EpisodicMemory).filter_by(conversation_id=notes_chat()).one().raw_text == "I like tea"


def test_what_this_chat_uses_and_deleting_it(say):
    learn(say.db, chat(say.db, "other"), "The boat is called Mira.")
    assert "everything" in say("/uses")["text"] and "1 other chats" in say("/uses")["text"]
    assert "this-chat" in say("/uses this-chat")["text"] and "private" in say("/scope none")["text"] and say("/uses sometimes")["outcome"] == "refused"
    say("/uses everything")
    say("/keep-here")
    assert say.db.get(Conversation, uuid.UUID(say.here)).used_elsewhere is False
    say("/keep-here off")
    assert say.db.get(Conversation, uuid.UUID(say.here)).used_elsewhere is True
    assert say("/delete-chat")["outcome"] == "asked" and say.db.query(Conversation).filter_by(id=uuid.UUID(say.here)).count() == 1
    assert say("/yes")["outcome"] == "done" and say.db.query(Conversation).filter_by(id=uuid.UUID(say.here)).count() == 0


def test_typed_in_a_chat_the_question_reaches_the_app(ice):
    here = str(uuid.uuid4())
    ask = lambda text, **headers: ice.client.post("/v1/chat/completions", headers={"X-ICE-Conversation-ID": here, **headers},
                                                  json={"model": "ice-proxy", "stream": True, "messages": [{"role": "user", "content": text}]}).text
    plain, own = ask("/project Shed"), ask("/project Shed", **{"X-ICE-Events": "1"})
    assert "event:" not in plain and "Make a project" in plain and plain.rstrip().endswith("[DONE]")
    assert own.startswith("event: command") and '"yes": "/yes"' in own
    assert "is in **Shed** now" in ask("/yes") and ice.said == []                  # no model was asked


def test_work_can_be_started_from_a_thread():
    import asyncio

    from src.workers.runtime import MaintenanceRuntime
    runtime, pumped = MaintenanceRuntime.__new__(MaintenanceRuntime), []

    async def main():
        import threading
        runtime._lock, runtime._queue, runtime._tasks, runtime._loop = threading.Lock(), [("x", {}, 0)], set(), asyncio.get_running_loop()

        async def pump():
            pumped.append(1)
        runtime._pump = pump
        assert await asyncio.to_thread(runtime.run_now) == 1
        await asyncio.sleep(0.05)
    asyncio.run(main())
    assert pumped == [1]
