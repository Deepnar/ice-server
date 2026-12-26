"""Sessions of a coding agent reach ICE through the agent's own hooks: each exchange once, in the project of its repository. Run inside disposable_database.py."""
import subprocess
import uuid

import pytest

from src.api import agent_sessions
from src.memory.chat_ids import chat_uuid
from src.memory.models import Conversation, EpisodicMemory, Project
from src.services import projects
from tests.smoke.test_memory_for_agents import ice  # noqa: F401


@pytest.fixture
def agent(ice, monkeypatch):  # noqa: F811
    agent_sessions.forget_waiting()

    def event(kind, session="s-1", repository="", **more):
        done = ice.client.post("/agents/event", json={"hook_event_name": kind, "session_id": session, "cwd": "/x", **more}, headers={"X-ICE-Repository": repository})
        assert done.status_code == 200 and done.json() == {}, done.text
        ice.db.expire_all()

    def exchange(message, answer, **more):
        event("UserPromptSubmit", prompt=message, **{k: v for k, v in more.items() if k in ("session", "repository")})
        event("Stop", last_assistant_message=answer, **more)
    ice.event, ice.exchange = event, exchange
    ice.kept = lambda session="s-1": [r.raw_text for r in ice.db.query(EpisodicMemory).filter_by(conversation_id=chat_uuid(session)).order_by(EpisodicMemory.timestamp)]
    ice.project = lambda session="s-1": (lambda c: c.project_id and ice.db.get(Project, c.project_id))(ice.db.get(Conversation, chat_uuid(session)))
    return ice


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "larder"
    root.mkdir()
    (root / "stock.py").write_text("def count():\n    return 1\n")
    for words in (["init", "-q"], ["add", "."], ["-c", "user.name=a", "-c", "user.email=a@localhost", "commit", "-qm", "one"], ["worktree", "add", "-q", str(tmp_path / "beside")]):
        subprocess.run(["git", *words], cwd=root, check=True, capture_output=True)
    return root


def git_folder(at):
    return subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=at, capture_output=True, text=True).stdout


def test_an_exchange_is_kept_once_and_in_its_project(agent, repository):
    agent.exchange("Prices go up to the next 5 cents", "Noted.", repository=git_folder(repository), turn_id="t1")
    agent.exchange("Prices go up to the next 5 cents", "Noted.", repository=git_folder(repository), turn_id="t1")
    assert agent.kept() == ["User: Prices go up to the next 5 cents\n\nAssistant: Noted."]
    assert agent.project().name == "larder" and agent.project().roots == [str(repository)]
    agent.exchange("And in the other checkout", "Yes.", session="s-2", repository=git_folder(repository.parent / "beside"))
    assert agent.project("s-2").id == agent.project().id and agent.db.query(Project).count() == 1


def test_what_the_person_wrote_while_it_worked_belongs_to_the_answer(agent):
    agent.event("UserPromptSubmit", prompt="Sort the shelves")
    agent.event("UserPromptSubmit", prompt="by name")
    agent.event("Stop", last_assistant_message="Sorted.")
    agent.event("Stop", last_assistant_message="Anything else?")                          # nothing was asked in between
    assert agent.kept() == ["User: Sort the shelves\n\nby name\n\nAssistant: Sorted."] and agent.project() is None


def test_the_agents_own_notices_are_not_the_persons_words(agent):
    agent.exchange("<task-notification>\n<task-id>7</task-id> build done\n</task-notification>", "The build is done.")
    assert agent.kept() == []
    agent.exchange("<system-reminder>be nice</system-reminder>Print the <task> tag", "Done.")
    assert agent.kept() == ["User: Print the <task> tag\n\nAssistant: Done."]


def test_other_events_and_empty_answers_change_nothing(agent):
    agent.event("SessionStart", source="startup")
    agent.event("UserPromptSubmit", prompt="Hello")
    agent.event("Stop", last_assistant_message=None)
    assert agent.kept() == []
    agent.event("Stop", last_assistant_message="Hi.")
    assert len(agent.kept()) == 1


def test_a_project_whose_sessions_are_not_kept(agent, repository):
    agent.exchange("one", "1", repository=git_folder(repository))
    name = str(agent.project().id)
    assert agent.client.put(f"/projects/{name}", json={"keep_sessions": False}).status_code == 200
    agent.exchange("two", "2", repository=git_folder(repository))
    agent.exchange("three", "3", session="s-9", repository=git_folder(repository))
    assert len(agent.kept()) == 1 and agent.kept("s-9") == []


def test_a_folder_ice_cannot_read_is_a_project_that_gets_its_code_later(agent, repository, tmp_path):
    away = tmp_path / "away"
    repository.rename(away)
    agent.exchange("Shelves by name", "Yes.", repository=f"{repository}/.git\n")
    project = agent.project()
    assert project.name == "larder" and project.roots == [] and projects.resolve_project(agent.db, f"{repository}/stock").id == project.id
    away.rename(repository)
    done = agent.client.post("/projects", json={"name": "larder", "folder": str(repository)})
    assert done.status_code == 200 and done.json()["project_id"] == str(project.id) and done.json()["graph"]["files"] == 1
    agent.db.expire_all()
    assert agent.project().roots == [str(repository)]


def test_two_repositories_with_one_name(agent):
    for n, where in enumerate(("/work/a/shop/.git", "/work/b/shop/.git", "/else/b/shop/.git")):
        agent.exchange("hello", "hi", session=f"r{n}", repository=where)
    assert [agent.project(f"r{n}").name for n in range(3)] == ["shop", "b shop", "b shop 2"]


def test_waiting_messages_do_not_pile_up(monkeypatch):
    agent_sessions.forget_waiting()
    monkeypatch.setattr(agent_sessions, "MOST_WAITING", 2)
    for n in range(4):
        agent_sessions.said(f"{n}", "x")
    assert [agent_sessions.answered(f"{n}") for n in range(4)] == ["", "", "x", "x"]


def test_repository_names():
    assert agent_sessions.repository_of("/a/b/.git\n") == "/a/b" and agent_sessions.repository_of("/a/b.git") == "/a/b.git"
    assert agent_sessions.repository_of("") == "" and agent_sessions.repository_of(".git") == "" and uuid.UUID(str(chat_uuid("x")))
