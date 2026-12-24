"""Versions of a chat: a message edited or answered again, and a chat begun from another. Run inside disposable_database.py."""
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from src.api import client_chat
from src.api.prompt_assembler import _recent_turn_rows, assemble_prompt
from src.memory import branches, portability
from src.memory.feedback import left_out, marks
from src.memory.models import CodexFact, CodexFactSource, Conversation, EpisodicMemory, Feedback, ReviewQueue
from src.memory.session import resolve_session_id
from src.memory.source import digest
from src.retrieval.orchestrator import HybridRetrievalOrchestrator
from src.services import chat_memory, chats, conversations, scoping
from src.services import feedback as feedback_svc
from src.services.errors import NotFoundError
from tests.smoke.test_any_app import chat as request
from tests.smoke.test_any_app import db, nothing_just_ended, store  # noqa: F401
from tests.smoke.test_look_again import asking  # noqa: F401
from tests.smoke.test_memory_for_agents import ice  # noqa: F401

ONE = [1.0] + [0.0] * 1023


@pytest.fixture
def shed(db):  # noqa: F811
    """One chat of three exchanges, the second of them edited: `old` holds steel, `new` holds cedar."""
    old = Conversation(id=uuid.uuid4(), title="Shed", memory_scope_type="auto")
    db.add(old)
    db.commit()
    sitting = uuid.uuid4()
    s = SimpleNamespace(db=db, old=old, start=store(db, old, "a shed", "ok", ago=50, session_id=sitting, embedding=ONE),
                        steel=store(db, old, "the roof is steel", "noted", ago=40, session_id=sitting, embedding=ONE), walls=store(db, old, "the walls are brick", "noted", ago=30, session_id=sitting, embedding=ONE))
    s.new = chats.branch(db, old.id, instead_of=s.steel.id)
    s.cedar = store(db, s.new, "the roof is cedar", "noted", ago=20, session_id=sitting, embedding=ONE)
    s.words = lambda conv: [m["user"] for m in chats.chat_messages(db, str(conv.id))["messages"]]
    s.found = lambda conv, **k: search(db, conv, **k)
    return s


def search(db, conv, look_in=None):  # noqa: F811
    """What the searches by words and by meaning bring for a chat."""
    scope = scoping.resolve_retrieval_scope(db, conv, look_in)
    it = HybridRetrievalOrchestrator(db, SimpleNamespace(encode=lambda *_a, **_k: ONE))
    it._active_timescope, it._scope_project_id = it._resolve_timescope(scope), None
    it._resolve_exclusion_sets(scope)
    asked = SimpleNamespace(prompt="roof walls shed", topic_tags=[], intent_tags=[], p_ltm=1.0)
    got = [*it._bm25_episodic(asked, scope, scope.get("conversation_id"), "roof walls shed"), *it._vector_episodic(ONE, asked, scope, scope.get("conversation_id"))]
    rows = {str(r.id): r.raw_text.split("\n")[0].removeprefix("User: ") for r in db.query(EpisodicMemory)}
    return {rows[f.source_batch_id] for f in got}


def fact(db, words, *turns, **more):  # noqa: F811
    row = CodexFact(id=uuid.uuid4(), text=words, text_sha256=digest(words), speaker="user", modality="asserted", mentioned_at=turns[0].timestamp, valid_from=turns[0].timestamp, embedding=ONE, **more)
    db.add(row)
    db.flush()
    for t in turns:
        db.add(CodexFactSource(fact_id=row.id, source_batch=t.batch_id, window_sha256=uuid.uuid4().hex, episodic_id=t.id, conversation_id=t.conversation_id, window={}, quote=words, verification={}))
    db.commit()
    return row


def facts(db, conv):  # noqa: F811
    scope = scoping.resolve_retrieval_scope(db, conv)
    it = HybridRetrievalOrchestrator(db, SimpleNamespace(encode=lambda *_a, **_k: ONE))
    it._active_timescope, it._scope_project_id, it._prompt_entities = it._resolve_timescope(scope), None, lambda *_a: []
    it._resolve_exclusion_sets(scope)
    return sorted(f.text.split("] ", 1)[1] + ("" if "; current]" in f.text else " (not current)") for f in it._facts_leg("roof", ONE, scope))


def test_each_version_has_the_beginning_and_its_own_words(shed):
    assert shed.words(shed.old) == ["a shed", "the roof is steel", "the walls are brick"] and shed.words(shed.new) == ["a shed", "the roof is cedar"]
    recent = lambda c: [r.raw_text.split("\n")[0][6:] for r in _recent_turn_rows(shed.db, c.id, "session", 1, 20)]
    assert recent(shed.new) == ["the roof is cedar", "a shed"] and recent(shed.old) == ["the walls are brick", "the roof is steel", "a shed"]


def test_neither_version_remembers_the_others_words(shed):
    assert shed.found(shed.new) == {"a shed", "the roof is cedar"}
    assert shed.found(shed.old) == {"a shed", "the roof is steel", "the walls are brick"}


def test_other_chats_use_the_version_last_written_in(shed):
    other = Conversation(id=uuid.uuid4(), memory_scope_type="auto")
    shed.db.add(other)
    shed.db.commit()
    assert shed.found(other) == search(shed.db, None) == {"a shed", "the roof is cedar"}
    assert shed.found(other, look_in=[shed.old.id]) == {"a shed", "the roof is steel", "the walls are brick"}      # picked by hand
    assert shed.found(other, look_in=[shed.new.id]) == {"a shed", "the roof is cedar"}
    store(shed.db, shed.old, "the walls are stone", "noted", embedding=ONE)                                         # back to the first one
    assert shed.found(other) == {"a shed", "the roof is steel", "the walls are brick", "the walls are stone"}
    assert shed.found(shed.new) == {"a shed", "the roof is cedar"}


@pytest.mark.parametrize("kind", ["this_chat", "private", "chosen"])
def test_a_chat_kept_to_itself_still_has_its_beginning(shed, kind):
    chat_memory.choose(shed.db, str(shed.new.id), use=kind)
    shed.db.expire_all()
    assert shed.old.memory_scope_type == shed.new.memory_scope_type                       # a choice holds for the whole chat
    assert shed.found(shed.new) == {"a shed", "the roof is cedar"}
    if kind == "private":
        assert search(shed.db, None) == set()


def test_a_fact_replaced_in_one_version_is_still_true_in_the_other(shed):
    cedar = fact(shed.db, "The roof is cedar.", shed.cedar)
    fact(shed.db, "The roof is steel.", shed.steel, valid_until=shed.cedar.timestamp, superseded_by=cedar.id)
    fact(shed.db, "There is a shed.", shed.start, shed.cedar)
    assert facts(shed.db, shed.new) == ["The roof is cedar.", "There is a shed."] == facts(shed.db, None)
    assert facts(shed.db, shed.old) == ["The roof is steel.", "There is a shed."]
    other = Conversation(id=uuid.uuid4(), memory_scope_type="auto")
    shed.db.add(other)
    shed.db.commit()
    slate = fact(shed.db, "The roof is slate.", store(shed.db, other, "slate now", "ok"))                          # and then another chat replaced it for good
    cedar.valid_until, cedar.superseded_by = datetime.now(timezone.utc), slate.id
    shed.db.commit()
    assert facts(shed.db, shed.old) == ["The roof is slate.", "There is a shed."]


def test_what_was_called_untrue_in_one_version_stays_in_the_other(shed):
    gone = fact(shed.db, "There is a shed.", shed.start, valid_until=shed.cedar.timestamp)
    mark = Feedback(id=uuid.uuid4(), conversation_id=shed.new.id, message_id=shed.start.id, verdict="wrong", noticed_by_ice=True)
    shed.db.add_all([mark, ReviewQueue(item_type="said_not_true", status="applied", item_content={"chat": str(shed.new.id), "reply": str(shed.cedar.id), "facts": [str(gone.id)], "marks": [str(mark.id)]})])
    shed.db.commit()
    assert facts(shed.db, shed.old) == ["There is a shed."] and facts(shed.db, shed.new) == []
    assert marks(shed.db, [shed.start.id], shed.old.id) == {} and "is wrong" in marks(shed.db, [shed.start.id], shed.new.id)[str(shed.start.id)]


def test_the_list_shows_a_chat_once_and_each_message_its_versions(shed):
    [row] = chats.list_chats(shed.db)
    assert row["chat"] == str(shed.old.id) and (row["id"], row["title"], row["messages"], row["versions"]) == (str(shed.new.id), "Shed", 2, 2)
    assert chats.list_chats(shed.db, search="brick")[0]["id"] == str(shed.old.id) and chats.list_chats(shed.db, search="cedar SHED")[0]["id"] == str(shed.new.id)
    both = [str(shed.old.id), str(shed.new.id)]
    versions = lambda c: [m["versions"] for m in chats.chat_messages(shed.db, str(c.id))["messages"]]
    assert versions(shed.old) == [None, dict(this=1, chats=both), None] and versions(shed.new) == [None, dict(this=2, chats=both)]
    third = chats.branch(shed.db, shed.new.id, instead_of=shed.cedar.id)                                             # a third version of the same message
    assert (third.branch_of, third.branch_until, third.version_of) == (shed.old.id, shed.start.timestamp, shed.old.id)
    assert versions(third) == [None] and versions(shed.new)[1]["chats"] == both                                       # nothing said in it yet
    store(shed.db, third, "the roof is glass", "noted", ago=5)
    assert versions(third)[1] == dict(this=3, chats=[*both, str(third.id)])
    chats.rename_chat(shed.db, str(third.id), "The shed")
    shed.db.expire_all()
    assert shed.old.title == shed.new.title == "The shed" and len(chats.list_chats(shed.db)) == 1


def test_the_first_message_can_be_edited_and_a_version_inside_a_version(shed):
    fresh = chats.branch(shed.db, shed.old.id, instead_of=shed.start.id)
    store(shed.db, fresh, "a barn", "ok", ago=4)
    assert shed.words(fresh) == ["a barn"] and shed.found(fresh) == set()                          # no vector and none of the words asked for
    again = store(shed.db, shed.new, "add a gutter", "ok", ago=10)
    inner = chats.branch(shed.db, shed.new.id, instead_of=again.id)
    store(shed.db, inner, "add a drain", "ok", ago=3)
    assert shed.words(inner) == ["a shed", "the roof is cedar", "add a drain"]
    assert chats.chat_messages(shed.db, str(shed.old.id))["messages"][1]["versions"]["chats"] == [str(shed.old.id), str(inner.id)]   # opens where one last was
    with pytest.raises(NotFoundError):
        chats.branch(shed.db, shed.new.id, instead_of=shed.walls.id)                                                 # not on its line


def test_a_new_chat_begun_from_a_chat_is_a_chat_like_any_other(shed):
    made = chats.branch(shed.db, shed.old.id, after=shed.steel.id, new_chat=True)
    store(shed.db, made, "the roof of the other house is slate", "ok", ago=1, embedding=ONE)
    assert shed.words(made) == ["a shed", "the roof is steel", "the roof of the other house is slate"] and made.version_of is None
    assert {c["versions"] for c in chats.list_chats(shed.db)} == {1, 2}
    assert shed.found(made) >= {"a shed", "the roof is steel", "the roof of the other house is slate"} and "the walls are brick" not in shed.found(made)
    assert "the roof of the other house is slate" in shed.found(shed.new)
    plan = conversations.delete_conversation(shed.db, str(shed.old.id), dry_run=True)
    assert (plan["versions"], plan["chats_begun_from_it"], plan["deleted"]["episodic_turns"]) == (2, 1, 4)
    conversations.delete_conversation(shed.db, str(shed.new.id))
    shed.db.expire_all()
    assert shed.words(made) == ["the roof of the other house is slate"] and shed.db.query(Conversation).count() == 1


def test_choices_made_in_one_version_hold_in_all(shed):
    memory = str(shed.start.id)
    feedback_svc.not_here(shed.db, str(shed.old.id), memory)
    assert left_out(shed.db, shed.new.id) == {memory}
    feedback_svc.not_here(shed.db, str(shed.new.id), memory, undo=True)
    assert left_out(shed.db, shed.old.id) == set()
    chat_memory.choose(shed.db, str(shed.new.id), used_elsewhere=False)
    assert search(shed.db, None) == set() and shed.found(shed.new) == {"a shed", "the roof is cedar"} and "a shed" in shed.found(shed.old)


def test_the_sitting_goes_on_in_a_version_of_an_old_message(shed):
    third = chats.branch(shed.db, shed.old.id, instead_of=shed.steel.id)
    assert resolve_session_id(shed.db, third.id, datetime.now(timezone.utc) + timedelta(days=9), 30)[:2] == (shed.start.session_id, False)


def test_a_private_chat_reads_its_own_last_messages(shed):
    recent = lambda: [r.raw_text.split("\n")[0][6:] for r in _recent_turn_rows(shed.db, shed.new.id, "session", 1, 20)]
    chat_memory.choose(shed.db, str(shed.new.id), use="private")
    assert recent() == ["the roof is cedar", "a shed"]
    made = chats.branch(shed.db, shed.new.id, after=shed.cedar.id, new_chat=True)
    chat_memory.choose(shed.db, str(made.id), use="everything")                                                      # an open chat does not carry private words out
    assert [r.raw_text for r in _recent_turn_rows(shed.db, made.id, "session", 1, 20)] == []


def test_a_note_of_a_chat_is_in_every_version_of_it(shed):
    note = SimpleNamespace(is_active=True, content="Measure in cm.", slot_name="rule", scope_tier="conversation", project_id=None, conversation_id=shed.old.id)
    asked = lambda c: str(assemble_prompt([note], [], "hi", db_session=shed.db, conversation_id=str(c.id)))
    other = Conversation(id=uuid.uuid4(), memory_scope_type="auto")
    shed.db.add(other)
    shed.db.commit()
    assert "Measure in cm." in asked(shed.new) and "Measure in cm." in asked(shed.old) and "Measure in cm." not in asked(other)


# ── apps that send the whole chat ───────────────────────────────────────────
def say(db, *said, headers=None, answer=None):  # noqa: F811
    """A message as such an app sends it, and its answer kept."""
    asked, own = request(*said), uuid.uuid4()
    conv = client_chat.resolve(db, headers or {}, asked, own)
    if answer:
        store(db, conv, asked.message, answer, id=own)
    return conv


@pytest.mark.parametrize("headers", [{}, {"X-OpenWebUI-Chat-Id": "abc"}])
def test_an_edited_message_is_seen_from_the_chat_itself(db, headers):  # noqa: F811
    first = say(db, "a", headers=headers, answer="1")
    assert say(db, "a", "1", "b", headers=headers, answer="2").id == first.id
    edited = say(db, "a", "1", "b, shorter", headers=headers, answer="3")
    assert edited.version_of == first.id and [m["user"] for m in chats.chat_messages(db, str(edited.id))["messages"]] == ["a", "b, shorter"]
    assert say(db, "a", "1", "b, shorter", "3", "c", headers=headers, answer="4").id == edited.id        # goes on in the version
    assert say(db, "a", "1", "b", "2", "c", headers=headers, answer="5").id == first.id                  # and back in the first
    again = say(db, "a", "1", "b", headers=headers, answer="2 again")                                     # answered again
    assert again.id not in (first.id, edited.id) and again.version_of == first.id
    assert say(db, "a", "1", "b", "2 again", "d", headers=headers, answer="6").id == again.id             # the same questions: told apart by the answer
    assert len(chats.list_chats(db)) == 1


def test_a_message_that_got_no_answer_is_only_sent_again(db):  # noqa: F811
    first = say(db, "a", answer="1")
    say(db, "a", "1", "b")
    assert say(db, "a", "1", "b", answer="2").id == first.id and db.query(Conversation).count() == 1


def test_a_copy_an_app_made_of_a_chat_begins_with_it(db):  # noqa: F811
    first = say(db, "a", headers={"X-OpenWebUI-Chat-Id": "abc"}, answer="1")
    copy = say(db, "a", "1", "b", headers={"X-OpenWebUI-Chat-Id": "copy"}, answer="2")
    assert (copy.branch_of, copy.version_of) == (first.id, None) and say(db, "a", "1", "b", "2", "c", headers={"X-OpenWebUI-Chat-Id": "copy"}).id == copy.id
    assert say(db, "a", "another answer", "b", headers={"X-OpenWebUI-Chat-Id": "third"}).branch_of is None


# ── ICE's own way ───────────────────────────────────────────────────────────
def test_an_app_says_which_message_it_replaces(asking):  # noqa: F811
    asking.wants = False
    asking.ask("The roof is steel")
    [first] = asking.client.get("/chats/" + asking.chat).json()["messages"]
    headers = {"X-ICE-Conversation-ID": asking.chat}
    body = {"model": "m", "messages": [{"role": "user", "content": "The roof is cedar"}], "instead_of": first["id"]}
    got = asking.client.post("/v1/chat/completions", json=body, headers=headers)
    new = got.headers["x-ice-conversation-id"]
    assert new != asking.chat and "steel" not in str(asking.said[-1])
    [message] = asking.client.get("/chats/" + new).json()["messages"]
    assert message["user"] == "The roof is cedar" and message["versions"] == {"this": 2, "chats": [asking.chat, new]}
    assert asking.client.post("/v1/chat/completions", json={**body, "instead_of": str(uuid.uuid4())}, headers=headers).status_code == 404
    assert asking.client.post("/v1/chat/completions", json={**body, "instead_of": "x"}, headers=headers).status_code in (400, 422)
    other = asking.client.post(f"/chats/{new}/branch", json={"after": message["id"], "new_chat": True, "id": "pi-session-9"}).json()
    assert other["begun_from"] == new and [m["user"] for m in other["messages"]] == ["The roof is cedar"]
    kept = asking.client.post("/memory/keep", json={"conversation_id": "pi-session-9", "id": "1", "message": "Add a gutter", "answer": "Done."})
    assert kept.status_code == 200 and len(asking.client.get("/chats/" + other["id"]).json()["messages"]) == 2
    assert asking.client.post(f"/chats/{new}/branch", json={"after": message["id"], "id": "pi-session-9"}).status_code == 409


def test_an_export_brings_the_versions_along(shed, tmp_path, monkeypatch):
    monkeypatch.setattr(portability, "_alembic_head", lambda _db: "x")
    portability.export_store(shed.db, tmp_path)
    ids = shed.old.id, shed.new.id
    conversations.delete_conversation(shed.db, str(shed.old.id))
    portability.import_store(shed.db, tmp_path, merge=True, skip_reembed=True)
    shed.db.expire_all()
    back = shed.db.get(Conversation, ids[1])
    assert (back.branch_of, back.version_of) == (ids[0], ids[0]) and shed.words(back) == ["a shed", "the roof is cedar"]


def test_a_store_without_versions_pays_one_question(db):  # noqa: F811
    conv = say(db, "a", answer="1")
    assert branches.unheard(db, conv.id) == branches.Unheard() and "exclude_message_ids" not in scoping.resolve_retrieval_scope(db, conv)
