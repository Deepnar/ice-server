"""Where a project stopped: what an exchange left open is noticed, closed by a commit or the person and not by the assistant's word, and shown to the next
session with the last answer as it was said. Run inside disposable_database.py."""
import math
import subprocess
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.api.config import settings
from src.memory.models import Conversation, Decision, EpisodicMemory, Project, ProjectTask
from src.memory.source import chat_provenance, exchange_text
from src.services import conversations, projects
from src.workers import open_work as it

NOW = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(days=5)


@pytest.fixture
def shop(empty_replay_database, tmp_path):
    from src.api.db import SessionLocal
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-C", str(tmp_path)]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "start"], check=True)
    with SessionLocal() as db:
        project = Project(id=uuid.uuid4(), name="shop", slug="shop", roots=[str(tmp_path)])
        db.add(project)
        db.commit()
        yield db, project


@pytest.fixture(autouse=True)
def meaning(monkeypatch):
    """Alike when they begin with the same word."""
    monkeypatch.setattr(it, "_embed", lambda texts: [[float(ord(c)) - 77.5 for c in (words.split()[0] * 8)[:8].upper()] for words in texts])


def model(left=(), so=(), asked=None):
    def answer(prompt, _tokens, schema):
        if asked is not None:
            asked.append(prompt)
        if prompt.startswith(it.SECOND_LOOK):
            return {"answers": [{"id": name, "at_the_end": "", "so": "not work" if f"{name}: Offer" in prompt else "not finished"} for name in schema["properties"]["answers"]["items"]["properties"]["id"]["enum"]]}
        out = {"left": list(left)}
        if "earlier" in schema["properties"]:
            out["earlier"] = [{"id": f"W{n}", "now": "", "so": word} for n, word in enumerate(so, 1)]
        return out
    return answer


def note(db, project, days=0, said="User: x\n\nAssistant: y", **more):
    return it.note_open_work(db, project.id, said, when=NOW + timedelta(days=days), **more)


def tasks(db):
    db.expire_all()
    return {t.title: t.status for t in db.query(ProjectTask)}


def said(db, project, person, answer, days=0, private=False):
    chat = Conversation(id=uuid.uuid4(), project_id=project.id)
    db.add(chat)
    db.flush()
    turn = EpisodicMemory(conversation_id=chat.id, batch_id=uuid.uuid4(), timestamp=NOW + timedelta(days=days), context_reliance="Standalone", is_private=private, idempotency_key=uuid.uuid4().hex,
                          raw_text=exchange_text(person, answer), source_spans=chat_provenance(person, answer))
    db.add(turn)
    db.commit()
    return turn


def test_the_assistants_word_closes_nothing_a_commit_does(shop):
    db, project = shop
    note(db, project, llm=model(["Write the list.", " "]))
    assert tasks(db) == {"Write the list.": "left"}
    asked = []
    assert note(db, project, 1, llm=model(so=["finished"], asked=asked))["earlier"][0]["status"] == "left"
    assert "W1: Write the list." in asked[0]
    shown = projects.session_start_data(db, project)
    assert (shown["left"], shown["said_done"]) == ([], ["Write the list."])
    assert it.close_committed(db, project.id, NOW) == 0                      # committed before it was said
    assert it.close_committed(db, project.id, NOW + timedelta(days=2)) == 1
    db.commit()
    assert tasks(db) == {"Write the list.": "done"}


def test_a_commits_message_finishes_and_leaves_nothing(shop):
    db, project = shop
    assert note(db, project, origin="commit:1", llm=lambda *_a, **_k: pytest.fail("nothing is open"))["status"] == "noop"
    note(db, project, llm=model(["Write the list.", "Sort the report."]))
    note(db, project, 1, origin="commit:2", said="list", llm=model(["Something."], ["finished", "open"]))
    assert sorted(tasks(db).values()) == ["done", "left"]


def test_a_project_of_chats_has_no_commits_so_the_word_closes_it(shop):
    db, project = shop
    project.roots = []
    note(db, project, llm=model(["Write the letter."]))
    note(db, project, 1, llm=model(so=["finished"]))
    assert tasks(db) == {"Write the letter.": "done"}


def test_what_the_person_planned_is_not_dropped_by_ice(shop):
    db, project = shop
    projects.task_add(db, project.id, "Mine")
    db.query(ProjectTask).update({"created_at": NOW, "updated_at": NOW})
    note(db, project, 1, llm=model(["Ices"], ["dropped"]))
    note(db, project, 2, llm=model(so=["dropped", "dropped"]))
    assert tasks(db) == {"Mine": "pending", "Ices": "dropped"}


def test_the_same_thing_left_again_is_one_thing_in_its_newest_words(shop):
    db, project = shop
    note(db, project, llm=model(["Warnings: 13 are left."]))
    note(db, project, 1, llm=model(["Warnings: 9 are left.", "Imprint page."], ["open"]))
    assert tasks(db) == {"Warnings: 9 are left.": "left", "Imprint page.": "left"}


def test_what_the_second_look_does_not_find_unfinished_is_not_noted(shop):
    db, project = shop
    note(db, project, llm=model(["Offer: a dark theme.", "Write the report."]))
    assert tasks(db) == {"Write the report.": "left"}


def test_of_many_open_things_the_nearest_are_asked_about(shop, monkeypatch):
    monkeypatch.setattr(it, "_embed", lambda texts: [[math.cos(ord(t[0]) / 10), math.sin(ord(t[0]) / 10)] for t in texts])      # the nearer in the alphabet, the more alike
    monkeypatch.setattr(settings, "open_work_same_threshold", 0.999)
    db, project = shop
    names = [f"{a}{a} thing" for a in "ABCDEFGHIJKL"]
    for name in names:
        note(db, project, llm=model([name]))
    asked = []
    note(db, project, 1, said="LL is done", llm=model(so=["finished"] + ["open"] * 7, asked=asked))
    assert "W1: LL thing" in asked[0] and "W8:" in asked[0] and "W9:" not in asked[0] and "AA thing" not in asked[0]
    db.query(ProjectTask).filter_by(title="AA thing").update({"updated_at": NOW - timedelta(days=40)})
    db.commit()
    assert projects.session_start_data(db, project)["left_in_all"] == 10          # one said to be done, one forgotten for long


def test_no_answer_changes_nothing(shop):
    db, project = shop
    note(db, project, llm=model(["Write the list."]))
    assert note(db, project, 1, llm=lambda *_a, **_k: None)["status"] == "not_read"
    assert tasks(db) == {"Write the list.": "left"}


def test_the_next_session_sees_the_last_answer_as_it_was_said(shop):
    db, project = shop
    said(db, project, "older", "older answer")
    last = said(db, project, "make the report", "It prints one block for each shelf. " + "word " * 600 + "Left: a last line with the total.", days=1)
    said(db, project, "secret", "secret answer", days=2, private=True)
    db.add(Decision(project_id=project.id, decision="A price of 0 means not known.", decision_type="incident", valid_from=NOW))
    db.commit()
    note(db, project, 1, source_batch=last.batch_id, llm=model([f"{w} it" for w in ("Ax", "By", "Cz", "Dw", "Ev", "Fu", "Gt")]))
    words = projects.chat_session_start(db, project.id)
    assert 'The person: "make the report"' in words and "> It prints one block" in words and "Left: a last line with the total." in words and "[…]" in words
    assert "secret" not in words and "older" not in words
    assert words.count(f" it ({(NOW + timedelta(days=1)):%Y-%m-%d}, when the person said \"make the report\")") == 5 and "and 2 more" in words
    assert "Traps" in words and "A price of 0 means not known." in words
    assert "older answer" in projects.chat_session_start(db, project.id, but_not=last.conversation_id)      # the chat that asks is not "the last session"
    assert projects.count_tokens(words) < 1000


def test_a_deleted_chat_takes_what_it_left_open_with_it(shop):
    db, project = shop
    turn = said(db, project, "a", "b")
    note(db, project, source_batch=turn.batch_id, llm=model(["From this chat."]))
    projects.task_add(db, project.id, "Mine")
    conversations.delete_conversation(db, str(turn.conversation_id))
    assert tasks(db) == {"Mine": "pending"}
