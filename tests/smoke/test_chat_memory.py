"""What a chat may remember: chosen in plain words, held by every search. Run inside disposable_database.py."""
import uuid

import pytest

from src.memory.models import (
    ContextCluster,
    Conversation,
    EpisodicClusterLink,
    EpisodicMemory,
    MemorySlot,
    Project,
)
from src.services.scoping import resolve_retrieval_scope
from tests.smoke.test_facts_for_apps import app, chat, learn  # noqa: F401
from tests.smoke.test_memory_for_agents import ice  # noqa: F401

SAID = {"trip": "The hotel in Goa is called Palms.", "work": "The hotel booking system uses Postgres.", "diary": "The hotel dream was strange."}


@pytest.fixture
def world(app):
    db, http = app
    rows = {name: chat(db, name) for name in (*SAID, "here")}
    for name, sentence in SAID.items():
        learn(db, rows[name], sentence)
    yield db, http, {name: str(row.id) for name, row in rows.items()}


def seen(db, chat_id, look_in=None):
    """The chats whose words reach this one, through the exchanges and through the facts alike."""
    from types import SimpleNamespace

    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    db.expire_all()
    conv = db.get(Conversation, uuid.UUID(chat_id)) if chat_id else None
    scope = resolve_retrieval_scope(db, conv, [uuid.UUID(i) for i in look_in or []])
    search = HybridRetrievalOrchestrator(db, None)
    search._resolve_exclusion_sets(scope)
    asked = SimpleNamespace(prompt="hotel", intent_tags=[], topic_tags=[])
    turns = " ".join(f.text for f in search._bm25_episodic(asked, scope, scope.get("conversation_id")))
    facts = " ".join(f.text for f in search._facts_leg("hotel", None, scope))
    found = [{n for n, s in SAID.items() if s in text} for text in (turns, facts)]
    assert found[0] == found[1], found
    return found[0]


def put(http, chat_id, **body):
    got = http.put(f"/chats/{chat_id}/memory", json=body)
    assert got.status_code == 200, got.text
    return got.json()


def test_each_choice_changes_what_is_found(world):
    db, http, ids = world
    here = ids["here"]
    assert http.get(f"/chats/{here}/memory").json()["uses"] == "everything" and seen(db, here) == {"trip", "work", "diary"}
    got = put(http, here, uses="chosen", chats=[ids["trip"]])
    assert got["chats"] == [{"id": ids["trip"], "title": "trip"}] and got["other_chats_now"] == 1 and seen(db, here) == {"trip"}
    assert put(http, here, uses="this_chat")["other_chats_now"] == 0 and seen(db, here) == set()
    assert put(http, here, uses="everything", leave_out={"chats": [ids["work"]]})["other_chats_now"] == 2 and seen(db, here) == {"trip", "diary"}
    assert put(http, here, leave_out={"chats": []})["leave_out"]["chats"] == [] and len(seen(db, here)) == 3
    assert put(http, here, uses="private")["used_elsewhere"] is False


def test_a_chat_kept_to_itself_is_used_by_none_but_itself_and_who_picks_it(world):
    db, http, ids = world
    assert put(http, ids["diary"], used_elsewhere=False)["uses"] == "everything"
    assert seen(db, ids["here"]) == {"trip", "work"} and seen(db, None) == {"trip", "work"}
    assert seen(db, ids["diary"]) == {"trip", "work", "diary"}
    put(http, ids["here"], uses="chosen", chats=[ids["diary"]])
    assert seen(db, ids["here"]) == {"diary"}


def test_a_picked_chat_made_private_later_is_no_longer_read(world):
    db, http, ids = world
    put(http, ids["here"], uses="chosen", chats=[ids["trip"], ids["diary"]])
    put(http, ids["diary"], uses="private")
    assert seen(db, ids["here"]) == {"trip"}
    assert http.put(f"/chats/{ids['work']}/memory", json={"uses": "chosen", "chats": [ids["diary"]]}).status_code == 400


def test_a_project_of_chats_only_kept_apart_and_removed(world):
    db, http, ids = world
    http.post("/projects", json={"name": "Goa"})
    for name in ("trip", "here"):
        assert put(http, ids[name], project="goa")["uses"] == "project"
    assert seen(db, ids["here"]) == {"trip"} and seen(db, ids["work"]) == {"trip", "work", "diary"}
    assert put(http, ids["here"], uses="everything")["project"]["name"] == "Goa" and len(seen(db, ids["here"])) == 3
    assert http.put("/projects/goa", json={"kept_apart": True, "name": "Goa trip"}).json()["kept_apart"] is True
    assert seen(db, ids["work"]) == {"work", "diary"} and seen(db, None) == {"work", "diary"} and len(seen(db, ids["here"])) == 3
    assert {c["title"] for c in http.get("/projects/goa").json()["chats"]} == {"trip", "here"}
    assert http.delete("/projects/goa", params={"dry_run": True}).json()["chats_kept"] == 2 and db.query(Project).count() == 1
    http.delete("/projects/goa")
    db.expire_all()
    assert db.query(Project).count() == 0 and http.get(f"/chats/{ids['here']}/memory").json()["uses"] == "everything" and len(seen(db, ids["work"])) == 3


def test_only_some_subjects_or_all_but_some_and_a_merge_follows(world):
    from src.memory.cluster_labels import rebase_cold_members
    db, http, ids = world
    subject = {}
    for name in ("trip", "work"):                      # the diary is not sorted yet
        row = ContextCluster(name=f"about {name}", conversation_id=uuid.UUID(ids[name]))
        db.add(row)
        db.flush()
        db.add(EpisodicClusterLink(episodic_id=db.query(EpisodicMemory.id).filter_by(conversation_id=uuid.UUID(ids[name])).scalar(), cluster_id=row.id))
        subject[name] = str(row.id)
    db.commit()
    listed = http.get("/chats/subjects", params={"search": "TRIP"}).json()
    assert listed["total"] == 1 and listed["subjects"][0]["id"] == subject["trip"] and listed["subjects"][0]["chat"]["title"] == "trip"
    assert put(http, ids["here"], subjects=[subject["trip"]])["subjects"][0]["name"] == "about trip" and seen(db, ids["here"]) == {"trip"}
    put(http, ids["here"], subjects=[], leave_out={"subjects": [subject["trip"]]})
    assert seen(db, ids["here"]) == {"work", "diary"}
    rebase_cold_members(db, uuid.UUID(subject["trip"]), uuid.UUID(subject["work"]))
    db.commit()
    assert http.get(f"/chats/{ids['here']}/memory").json()["leave_out"]["subjects"][0]["id"] == subject["work"]


def test_named_for_one_message_only(world):
    db, http, ids = world
    put(http, ids["here"], uses="this_chat")
    put(http, ids["diary"], used_elsewhere=False)
    assert seen(db, ids["here"], [ids["diary"]]) == {"diary"} and seen(db, ids["here"]) == set()


def test_a_choice_can_come_before_the_first_message_and_new_chats_follow_the_setting(world):
    from src.api.config import settings
    db, http, ids = world
    new = str(uuid.uuid4())
    assert http.get(f"/chats/{new}/memory").status_code == 404
    assert put(http, new, used_elsewhere=False)["uses"] == "everything" and new not in {c["id"] for c in http.get("/chats").json()}
    assert http.put("/settings/new_chats_use", json={"value": "nobody"}).status_code == 400
    setting = http.put("/settings/new_chats_use", json={"value": "this_chat"}).json()
    try:
        assert setting["choices"] == ["everything", "this_chat", "private"] and put(http, str(uuid.uuid4()), used_elsewhere=True)["uses"] == "this_chat"
    finally:
        http.put("/settings/new_chats_use", json={"value": None})
    assert settings.new_chats_use == "everything"


def test_nonsense_is_refused_and_changes_nothing(world):
    _, http, ids = world
    here = f"/chats/{ids['here']}/memory"
    before = http.get(here).json()
    for body, code in (({"uses": "sometimes"}, 400), ({"uses": "project"}, 400), ({"project": "nowhere"}, 404), ({"chats": ["7"]}, 404),
                       ({"chats": [str(uuid.uuid4())]}, 404), ({"subjects": [str(uuid.uuid4())]}, 404)):
        assert http.put(here, json=body).status_code == code, body
    assert http.get(here).json() == before


def test_in_the_chat_itself(ice, monkeypatch):
    """A private chat is told nothing about the person; a named chat is searched even when the classifier sees no need."""
    from types import SimpleNamespace

    from src.api import main, memory_preparation
    client, db = ice.client, ice.db
    monkeypatch.setattr(main, "decide_memory_retrieval", lambda *_a, **_k: SimpleNamespace(retrieve=False, breakdown={}))
    monkeypatch.setattr(main.settings, "memory_source_gate_enabled", False)
    scopes = []
    real = memory_preparation.HybridRetrievalOrchestrator.retrieve
    monkeypatch.setattr(memory_preparation.HybridRetrievalOrchestrator, "retrieve", lambda self, **k: scopes.append(k["scope"]) or real(self, **k))
    trip, here = uuid.uuid4(), str(uuid.uuid4())
    db.add(Conversation(id=trip, title="trip"))
    db.commit()
    ask = lambda **more: client.post("/memory/recall", json={"conversation_id": here, "message": "Which hotel?", **more})
    assert "short sentences" in ask().json()["text"] and scopes == []
    assert "Biscuit" in ask(look_in=[str(trip)]).json()["text"] and scopes[0]["conversation_ids"] == [here, str(trip)]
    assert ask(look_in=[str(uuid.uuid4())]).status_code == 404
    client.put(f"/chats/{here}/memory", json={"uses": "private"})
    got = ask().json()
    assert got["private"] is True and "short sentences" not in got["text"]
    assert db.query(MemorySlot).count() == 1


def test_removing_a_code_project_takes_its_map_and_ices_own_hook_and_leaves_the_folder(world, tmp_path):
    import subprocess

    from src.memory.models import CodexEntity
    from src.services import projects
    db, http, _ = world
    (tmp_path / "till.py").write_text("def pay():\n    return total()\n\ndef total():\n    return 1\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert projects.register_project(db, "Till", str(tmp_path), install_git_hook=True)["hook"]["installed"]
    http.post("/projects/till/tasks", json={"title": "refunds"})
    http.post("/projects/till/decisions", json={"decision": "cents, not floats"})
    hook = tmp_path / ".git/hooks/post-commit"
    assert hook.exists() and db.query(CodexEntity).filter_by(source="static_analysis").count() == 3
    gone = http.delete("/projects/till").json()
    assert (gone["tasks"], gone["decisions"]) == (1, 1) and db.query(CodexEntity).filter_by(source="static_analysis").count() == 0
    assert not hook.exists() and (tmp_path / "till.py").exists() and http.get("/projects/till").status_code == 404
