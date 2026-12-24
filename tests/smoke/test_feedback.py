"""What a person says about an answer or a memory: thumbs, not in this chat, and "that's wrong" understood from a reply. Run inside disposable_database.py."""
import uuid
from datetime import timedelta

import pytest

from src.api.answers import about_the_search, used_memories
from src.api.memory_preparation import PreparedMemory
from src.memory.feedback import left_out, marks, with_marks
from src.memory.models import CodexFact, EpisodicMemory, Feedback, ReviewQueue
from src.memory.source import chat_provenance
from src.retrieval.orchestrator import ContextFragment, HybridRetrievalOrchestrator
from src.workers import not_true
from tests.smoke.test_facts_for_apps import NOW, app, chat, learn, recalled  # noqa: F401


def turn(db, where, asked, answer, minutes=0, used=None, private=False):
    row = EpisodicMemory(conversation_id=where.id, batch_id=uuid.uuid4(), idempotency_key=uuid.uuid4().hex, context_reliance="x", raw_text=f"User: {asked}\n\nAssistant: {answer}",
                         source_spans=chat_provenance(asked, answer), timestamp=NOW + timedelta(minutes=minutes), memories_used=used, is_private=private)
    db.add(row)
    db.commit()
    return row


def piece(row, text="the old words", **more):
    return ContextFragment(text, "episodic", 1.0, 3, source_batch_id=str(row.id), **more)


def test_a_thumb_is_kept_told_to_the_model_and_taken_back(app):
    db, http = app
    here = chat(db, "here")
    said = turn(db, here, "when does the shop open", "At nine.")
    url = f"/chats/messages/{said.id}/rating"
    assert http.put(url, json={"verdict": "wrong", "note": "It opens at ten."}).json()["verdict"] == "wrong"
    db.expire_all()
    shown = with_marks(db, [piece(said)])[0]
    assert shown.text.startswith("the old words\n[On ") and "is wrong. What is true: It opens at ten.]" in shown.text and shown.token_count > 3
    from src.api.prompt_assembler import get_recent_turns
    assert "It opens at ten." in get_recent_turns(db, str(here.id))[-1]["content"]
    assert http.put(url, json={"verdict": "good"}).status_code == 200 and marks(db, [str(said.id)]) == {}        # the later word stands, and praise adds nothing to a prompt
    assert [r["verdict"] for r in http.get("/chats/ratings", params={"chat_id": str(here.id)}).json()] == ["good"]
    assert http.get(f"/chats/{here.id}").json()["messages"][-1]["rating"] == {"verdict": "good", "note": "", "noticed_by_ice": False}
    assert http.put(url, json={"verdict": "none"}).json()["verdict"] == "none" and http.get("/chats/ratings").json() == []
    assert http.put(url, json={"verdict": "bad"}).status_code == 400 and http.put(f"/chats/messages/{uuid.uuid4()}/rating", json={"verdict": "good"}).status_code == 404


def test_not_in_this_chat_is_about_this_chat_only(app):
    db, http = app
    here, there = chat(db, "here"), chat(db, "there")
    fact, said = learn(db, there, "The user's cat is called Biscuit."), turn(db, there, "a", "b")
    for memory in (fact, str(said.id)):
        assert http.delete(f"/chats/{here.id}/uses/{memory}").json()["used_here"] is False
    assert left_out(db, here.id) == {fact, str(said.id)} and left_out(db, there.id) == set()
    search = HybridRetrievalOrchestrator(db, None)
    found = [piece(said), ContextFragment("cat", "codex", 1.0, 1, origin_fact_ids=(fact,))]
    search._left_out = left_out(db, here.id)
    assert search._without_shown(found) == []
    search._left_out = left_out(db, there.id)
    assert search._without_shown(found) == found
    assert http.put(f"/chats/{here.id}/uses/{fact}").json()["used_here"] is True and left_out(db, here.id) == {str(said.id)}
    assert http.delete(f"/chats/{here.id}/uses/{uuid.uuid4()}").status_code == 404


def test_a_fact_only_a_wrong_answer_claimed_is_not_used_but_the_persons_own_is(app):
    db, http = app
    here = chat(db, "here")
    theirs, own = learn(db, here, "The shop opens at nine."), learn(db, here, "The user has a cat.")
    db.get(CodexFact, uuid.UUID(theirs)).speaker = "assistant"
    db.commit()
    for row in db.query(EpisodicMemory).all():
        http.put(f"/chats/messages/{row.id}/rating", json={"verdict": "wrong"})
    search = HybridRetrievalOrchestrator(db, None)
    kept = search._without_shown([ContextFragment("x", "codex", 1.0, 1, origin_fact_ids=(i,)) for i in (theirs, own)])
    assert [f.origin_fact_ids for f in kept] == [(own,)]


@pytest.fixture
def noticing(app, monkeypatch):
    from src.api import db as database
    monkeypatch.setattr(not_true, "SessionLocal", database.SessionLocal)
    db, http = app
    here = chat(db, "here")
    fact, other = learn(db, here, "Priya works at a bakery.", ago=3), learn(db, here, "The user likes tea.", ago=2)
    source = db.query(EpisodicMemory).filter(EpisodicMemory.raw_text.contains("bakery")).one()
    used = [dict(id=other, kind="codex", text="The user likes tea.", place=2), dict(id=fact, kind="codex", text="Priya works at a bakery.", place=1),
            dict(id=str(source.id), kind="episodic", text="User: Priya works at a bakery.", place=3)]
    before = turn(db, here, "where does Priya work", "At a bakery.", 1, used)
    reply, asked = turn(db, here, "not any more", "Thanks.", 2), []

    monkeypatch.setattr(not_true, "_faulted", lambda asked, answer, reply: judge.agrees)

    def judge(says):
        monkeypatch.setattr(not_true, "_ask", lambda memories, *rest: asked.append((memories, rest)) or {"reply_means": "She left.", "answer": "holds", "now": "", **{f"memory_{n}": "holds" for n in range(1, len(memories) + 1)}, **says})
        got = not_true.notice(str(reply.id))
        db.expire_all()
        return got
    judge.__dict__.update(agrees=True, db=db, http=http, here=here, fact=fact, other=other, source=source, before=before, reply=reply, asked=asked)
    return judge


def test_a_reply_that_says_it_changed_takes_the_memory_out_of_use_and_can_be_undone(noticing):
    db, http = noticing.db, noticing.http
    assert noticing({"memory_1": "changed", "memory_3": "changed", "answer": "changed", "now": "Priya works at a school."}) == {"status": "ok", "facts": 1, "marks": 1}
    memories, (asked, answer, reply) = noticing.asked[0]
    assert [m["place"] for m in memories] == [1, 2, 3] and (asked, answer, reply) == ("where does Priya work", "At a bakery.", "not any more")
    assert "bakery" not in recalled(db, "where does Priya work") and "tea" in recalled(db, "tea")
    assert marks(db, [noticing.source.id])[str(noticing.source.id)].endswith("this is not true any more. What is true: Priya works at a school.]")
    assert noticing({"memory_1": "changed"})["status"] == "done_before"
    row = http.get("/chats/said-not-true").json()[0]
    assert row["reply_means"] == "She left." and {a["text"][:22] for a in row["about"]} == {"Priya works at a baker", "User: Priya works at a"}
    assert http.post(f"/user-control/review-queue/{row['id']}/undo").status_code == 200
    db.expire_all()
    assert "bakery" in recalled(db, "where does Priya work") and db.query(Feedback).count() == 0


def test_a_wrong_answer_is_marked_only_when_no_memory_is_to_blame(noticing):
    assert noticing({"answer": "never"}) == {"status": "ok", "facts": 0, "marks": 1}
    assert "is wrong" in marks(noticing.db, [noticing.before.id])[str(noticing.before.id)]


def test_a_blamed_answer_is_asked_about_twice_and_a_change_of_subject_marks_nothing(noticing):
    noticing.agrees = False
    assert noticing({"answer": "never"}) == {"status": "ok", "facts": 0, "marks": 0} and noticing.db.query(Feedback).count() == 0
    assert noticing({"memory_3": "never", "answer": "never"})["marks"] == 1          # a memory was judged by itself: no second question


def test_nothing_said_changes_nothing_and_the_persons_own_word_stands(noticing):
    assert noticing({}) == {"status": "ok", "facts": 0, "marks": 0} and noticing.db.query(ReviewQueue).count() == 0
    noticing.http.put(f"/chats/messages/{noticing.before.id}/rating", json={"verdict": "good"})
    assert noticing({"answer": "never"})["marks"] == 0


def test_deleting_the_chat_takes_what_was_understood_from_it(noticing):
    noticing({"memory_1": "changed", "memory_3": "never"})
    from src.services import conversations
    conversations.delete_conversation(noticing.db, str(noticing.here.id), dry_run=False)
    assert noticing.db.query(ReviewQueue).filter_by(item_type="said_not_true").count() == 0 and noticing.db.query(Feedback).count() == 0


def test_a_private_chat_is_not_read(noticing):
    noticing.reply.is_private = True
    noticing.db.commit()
    assert noticing({"answer": "never"}) == {"status": "private"} and not noticing.asked


def test_why_each_memory_was_used(app):
    db, _ = app
    here = chat(db, "Pets")
    fact = learn(db, here, "The user's cat is called Biscuit.")
    row = db.query(EpisodicMemory).one()
    exchange = ContextFragment("User: the cat sleeps", "episodic", 2.0, 5, source_batch_id=str(row.id), leg="bm25+vector", fit=0.0)
    known = ContextFragment("The user's cat is called Biscuit.", "codex", 5.0, 7, origin_fact_ids=(fact,), fact_source_row_ids=(str(row.id),), leg="facts", found_by=("words", "name"))
    first, second = used_memories(db, [exchange, known], "what is my cat called")
    assert (first["id"], first["found_by"], first["fit"], first["place"]) == (str(row.id), ["words", "meaning"], 0.5, 2)
    assert (second["id"], second["found_by"], second["fit"], second["place"]) == (fact, ["words", "name"], None, 1)
    assert "cat" in second["shared_words"] and second["said_in"][0]["title"] == "Pets" and second["said_in"][0]["message"] == str(row.id)
    nothing = about_the_search(PreparedMemory(None, [], False, "rescue_withheld", False, -3.0, {"found": 40, "read": 40}), [])
    assert nothing["looked"] and "nothing that fits" in nothing["why_none"] and nothing["given"] == 0
    assert "needs no memory" in about_the_search(PreparedMemory(None, [], False, "keep"), [])["why_none"]
    assert about_the_search(PreparedMemory(None, [exchange], True, "keep", False, None, {"found": 9, "read": 9}), [exchange])["why_none"] is None
